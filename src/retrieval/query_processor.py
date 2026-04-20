"""
Query preprocessing and dual-level retrieval (LightRAG).

Handles PII stripping, normalization, and LightRAG's dual-level retrieval
system that combines entity-level (local) and community-level (global)
graph traversal with dense vector search.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
  - llight2: Implement LightRAG dual-level retrieval + graph-vector fusion
             (arXiv 2410.05779)
"""
from __future__ import annotations

import logging
import re
from enum import Enum
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from src.retrieval.dense import DenseRetriever, RetrievedChunk
    from src.retrieval.indexer import KnowledgeGraph

logger = logging.getLogger(__name__)

# ── PII patterns ──────────────────────────────────────────────────────────────

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
_PHONE_RE = re.compile(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CC_RE = re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b")


def preprocess_query(query: str) -> str:
    """Clean and normalize a customer query before retrieval.

    Steps:
      1. Strip PII (emails, phone numbers, SSNs, credit cards)
      2. Lowercase
      3. Collapse whitespace

    Args:
        query: Raw customer message text.

    Returns:
        Cleaned query string safe for embedding and logging.
    """
    cleaned = query

    # Strip PII
    cleaned = _EMAIL_RE.sub("[EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[PHONE]", cleaned)
    cleaned = _SSN_RE.sub("[SSN]", cleaned)
    cleaned = _CC_RE.sub("[CC]", cleaned)

    # Normalize
    cleaned = cleaned.lower().strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    if cleaned != query.lower().strip():
        logger.debug("Query preprocessed: PII redacted")

    return cleaned


def expand_query(query: str) -> list[str]:
    """Generate expanded query variants for ambiguous inputs.

    NOT YET IMPLEMENTED. Returns only the original query.

    Experiment 9 will add LLM-based expansion here:
    - Detect if query is vague (< 20 tokens, no product names, no error codes)
    - If vague, generate 3 expanded variants using the LLM
    - Return [original] + expanded variants for multi-query retrieval
    """
    # TODO: Implement query expansion (Experiment 9)
    return [query]


# ── LightRAG dual-level retrieval ─────────────────────────────────────────────

class RetrievalMode(Enum):
    """Retrieval mode for LightRAG dual-level retrieval."""

    LOCAL = "local"    # Entity-level: nearby graph neighbours
    GLOBAL = "global"  # Community-level: high-level theme clusters
    HYBRID = "hybrid"  # Local + global graph context fused with dense vectors


class GraphRetriever:
    """Graph-based retrieval over the LightRAG knowledge graph.

    Implements both local retrieval (entity neighbourhood expansion) and
    global retrieval (entity-type community summarisation) as described in
    the LightRAG paper (arXiv 2410.05779).
    """

    def __init__(self, graph: "KnowledgeGraph") -> None:
        self.graph = graph

    # ── local retrieval ───────────────────────────────────────────────────

    def local_retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Entity-level retrieval: find matching entities and expand to
        their graph neighbourhood.

        Algorithm:
          1. Score every node by term-overlap between the query and the
             node's name + description.
          2. Take the top-3 seed nodes.
          3. Expand each seed to its immediate neighbours (depth-1).

        Returns:
            List of context dicts (type="entity" or type="neighbor") sorted
            by descending relevance score.
        """
        query_terms = set(query.lower().split())
        if not query_terms:
            return []

        # Score nodes by term overlap
        scored: list[tuple[float, object]] = []  # (score, GraphNode)
        for node in self.graph.nodes.values():
            node_text = (node.name + " " + node.description).lower()
            node_terms = set(node_text.split())
            overlap = len(query_terms & node_terms)
            if overlap > 0:
                scored.append((overlap / max(len(query_terms), 1), node))

        scored.sort(key=lambda x: x[0], reverse=True)

        results: list[dict] = []
        seen: set[str] = set()

        for score, node in scored[:3]:  # top-3 seeds
            if node.node_id in seen:
                continue
            seen.add(node.node_id)

            results.append(
                {
                    "type": "entity",
                    "name": node.name,
                    "entity_type": node.entity_type,
                    "description": node.description,
                    "score": score,
                    "source": "local",
                }
            )

            # Expand to immediate neighbours
            for neighbour_id in self.graph.adjacency.get(node.node_id, [])[:2]:
                if neighbour_id in seen:
                    continue
                seen.add(neighbour_id)
                neighbour = self.graph.nodes.get(neighbour_id)
                if not neighbour:
                    continue

                # Find the connecting edge description
                edge_desc = next(
                    (
                        e.description
                        for e in self.graph.edges
                        if (e.source == node.node_id and e.target == neighbour_id)
                        or (e.target == node.node_id and e.source == neighbour_id)
                    ),
                    "",
                )

                results.append(
                    {
                        "type": "neighbor",
                        "name": neighbour.name,
                        "entity_type": neighbour.entity_type,
                        "description": neighbour.description,
                        "relation": edge_desc,
                        "score": max(0.0, score - 0.1),
                        "source": "local",
                    }
                )

        return results[:top_k]

    # ── global retrieval ──────────────────────────────────────────────────

    def global_retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Community-level retrieval: surface high-level entity-type clusters
        that are relevant to the query.

        Groups all graph nodes by their entity_type, then scores each cluster
        by how many cluster member names appear in the query terms.  This
        mirrors LightRAG's global retrieval which aggregates community-level
        summaries for broad, thematic questions.

        Returns:
            List of context dicts (type="community").
        """
        query_terms = set(query.lower().split())

        # Build entity-type clusters
        clusters: dict[str, list[str]] = {}
        for node in self.graph.nodes.values():
            clusters.setdefault(node.entity_type, []).append(node.name)

        scored: list[tuple[float, str, list[str]]] = []
        for etype, names in clusters.items():
            all_text = " ".join(names).lower()
            cluster_terms = set(all_text.split())
            overlap = len(query_terms & cluster_terms)
            if overlap > 0:
                scored.append((overlap / max(len(query_terms), 1), etype, names))

        scored.sort(key=lambda x: x[0], reverse=True)

        results: list[dict] = []
        for score, etype, names in scored[:top_k]:
            preview = names[:5]
            results.append(
                {
                    "type": "community",
                    "entity_type": etype,
                    "entities": preview,
                    "description": (
                        f"Related {etype.lower()} concepts: {', '.join(preview)}"
                    ),
                    "score": score,
                    "source": "global",
                }
            )

        return results


# ── Graph-vector fusion ───────────────────────────────────────────────────────

def _boost_chunks_by_entities(
    chunks: "list[RetrievedChunk]",
    entity_names: set[str],
    boost_factor: float = 0.1,
) -> "list[RetrievedChunk]":
    """Boost dense-retrieval scores for chunks that mention graph entities.

    This is LightRAG's graph-vector fusion: chunks that are supported by
    the knowledge graph receive a higher ranking.
    """
    for chunk in chunks:
        text_lower = chunk.text.lower()
        hits = sum(1 for name in entity_names if name in text_lower)
        if hits > 0:
            chunk.score = min(1.0, chunk.score * (1.0 + boost_factor * hits))

    chunks.sort(key=lambda c: c.score, reverse=True)
    return chunks


def dual_level_retrieve(
    query: str,
    graph: "KnowledgeGraph",
    dense_retriever: "DenseRetriever",
    mode: RetrievalMode = RetrievalMode.HYBRID,
    top_k: int = 5,
) -> "tuple[list[RetrievedChunk], list[dict]]":
    """Dual-level retrieval with graph-vector fusion (LightRAG).

    Combines:
      - **Local retrieval**: entity neighbourhood expansion in the knowledge
        graph (finds specific, directly related entities and their peers).
      - **Global retrieval**: entity-type community summaries for broad,
        thematic context.
      - **Dense retrieval**: FAISS vector similarity over chunk embeddings.
      - **Graph-vector fusion**: dense chunk scores are boosted when the
        chunk text mentions entities found by the graph retriever.

    Args:
        query: Pre-processed customer query.
        graph: The KnowledgeGraph built during indexing.
        dense_retriever: The existing DenseRetriever instance.
        mode: LOCAL, GLOBAL, or HYBRID retrieval strategy.
        top_k: Number of dense chunks to retrieve and return.

    Returns:
        A tuple (dense_chunks, graph_context) where:
          - dense_chunks: Reranked list of RetrievedChunk objects.
          - graph_context: List of entity/community dicts from the graph.
    """
    graph_ret = GraphRetriever(graph)

    local_context: list[dict] = []
    global_context: list[dict] = []

    if mode in (RetrievalMode.LOCAL, RetrievalMode.HYBRID):
        local_context = graph_ret.local_retrieve(query, top_k=top_k)

    if mode in (RetrievalMode.GLOBAL, RetrievalMode.HYBRID):
        global_context = graph_ret.global_retrieve(query, top_k=3)

    # Dense retrieval (always)
    dense_chunks = dense_retriever.retrieve(query, top_k=top_k)

    # Graph-vector fusion: boost chunks that mention locally retrieved entities
    if local_context:
        entity_names = {
            ctx["name"].lower()
            for ctx in local_context
            if "name" in ctx
        }
        dense_chunks = _boost_chunks_by_entities(dense_chunks, entity_names)

    graph_context = local_context + global_context

    logger.info(
        "Dual-level retrieve [%s]: %d dense chunks, %d graph context items",
        mode.value,
        len(dense_chunks),
        len(graph_context),
    )

    return dense_chunks, graph_context


def load_graph_if_available(
    index_dir: str = "data/indices",
) -> "Optional[KnowledgeGraph]":
    """Load the knowledge graph from disk if it exists.

    Returns None when the graph has not yet been built (e.g. on first run
    before `build_index` has been called with build_graph=True).
    """
    from pathlib import Path

    from src.retrieval.indexer import KnowledgeGraph

    graph_path = Path(index_dir) / "knowledge_graph.json"
    if not graph_path.exists():
        logger.debug("Knowledge graph not found at %s; falling back to dense-only", graph_path)
        return None

    try:
        graph = KnowledgeGraph.load(str(graph_path))
        logger.info("Loaded knowledge graph: %d nodes, %d edges", len(graph.nodes), len(graph.edges))
        return graph
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load knowledge graph: %s", exc)
        return None
