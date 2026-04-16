"""
Query preprocessing before retrieval.

Handles PII stripping, normalization, and topology-enhanced retrieval.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
  - MRAGv3: Added TopologyEnhancedRetriever for graph-based knowledge discovery
    (MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation,
     arXiv:2501.06713v3)
"""
from __future__ import annotations

import re
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.dense import RetrievedChunk
    from src.retrieval.indexer import HeterogeneousGraphIndexer

logger = logging.getLogger(__name__)

# Patterns for PII we want to strip before embedding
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


# ── MRAGv3: Topology-Enhanced Retrieval ──────────────────────────────────────


class TopologyEnhancedRetriever:
    """Topology-enhanced retrieval using the heterogeneous knowledge graph.

    Implements the graph-based knowledge discovery from MiniRAG
    (arXiv:2501.06713v3, §3.3 Topology-Enhanced Retrieval).

    Algorithm:
    1. Dense retrieval: Get top-k seeds by semantic similarity (existing FAISS)
    2. Entity extraction: Extract entities from the preprocessed query
    3. Graph expansion:
       a. From seed chunks, follow shared-entity edges to neighboring chunks
       b. Also expand from query entities directly to their associated chunks
    4. Scoring: final_score = dense_score * decay^hops for expanded nodes
    5. Deduplicate and re-rank, return top-k

    This improves recall for queries where the exact answer chunk is not
    retrieved by dense retrieval alone, but is connected to seed chunks
    via shared named entities.
    """

    def __init__(
        self,
        graph: "HeterogeneousGraphIndexer",
        config: dict | None = None,
    ):
        self.graph = graph
        cfg = config or {}
        self.expansion_hops = cfg.get("expansion_hops", 2)
        self.decay_factor = cfg.get("decay_factor", 0.7)
        self.max_expanded = cfg.get("max_expanded_nodes", 20)

    def retrieve(
        self,
        query: str,
        dense_results: list["RetrievedChunk"],
        top_k: int = 5,
    ) -> list["RetrievedChunk"]:
        """Re-rank and expand dense retrieval results using graph topology.

        Args:
            query: Preprocessed query string.
            dense_results: Initial results from dense (FAISS) retrieval.
            top_k: Number of results to return.

        Returns:
            Re-ranked and topology-expanded list of RetrievedChunk objects.
        """
        from src.retrieval.indexer import extract_entities

        if not dense_results:
            return dense_results

        # Build score map: chunk_id -> best score so far
        chunk_scores: dict[str, float] = {}
        chunk_map: dict[str, "RetrievedChunk"] = {}

        for chunk in dense_results:
            chunk_scores[chunk.chunk_id] = chunk.score
            chunk_map[chunk.chunk_id] = chunk

        # BFS expansion from seed chunks through the graph
        frontier: list[tuple[str, float]] = [
            (cid, score) for cid, score in chunk_scores.items()
        ]

        for hop in range(1, self.expansion_hops + 1):
            next_frontier: list[tuple[str, float]] = []
            for seed_chunk_id, seed_score in frontier:
                node_id = f"chunk:{seed_chunk_id}"
                neighbors = self.graph.get_neighbors(
                    node_id, edge_types=["chunk_shares_entity"]
                )
                for neighbor_id, edge_weight in neighbors:
                    if not neighbor_id.startswith("chunk:"):
                        continue
                    neighbor_chunk_id = neighbor_id[len("chunk:"):]
                    expanded_score = seed_score * (self.decay_factor ** hop) * edge_weight
                    existing = chunk_scores.get(neighbor_chunk_id, 0.0)
                    if expanded_score > existing:
                        chunk_scores[neighbor_chunk_id] = expanded_score
                        next_frontier.append((neighbor_chunk_id, expanded_score))
                        # Synthesize a RetrievedChunk for new nodes
                        if neighbor_chunk_id not in chunk_map:
                            graph_node = self.graph.nodes.get(neighbor_id)
                            if graph_node:
                                chunk_map[neighbor_chunk_id] = _make_retrieved_chunk(
                                    neighbor_chunk_id, expanded_score, graph_node
                                )
            frontier = next_frontier[: self.max_expanded]

        # Also expand via query entities for direct entity-based retrieval
        query_entities = extract_entities(query)
        for entity in query_entities:
            entity_node_id = f"entity:{entity}"
            neighbors = self.graph.get_neighbors(
                entity_node_id, edge_types=["entity_in_chunk"]
            )
            for neighbor_id, edge_weight in neighbors:
                if not neighbor_id.startswith("chunk:"):
                    continue
                neighbor_chunk_id = neighbor_id[len("chunk:"):]
                # Entity-query match score: relatively low but non-zero
                entity_score = 0.5 * edge_weight
                existing = chunk_scores.get(neighbor_chunk_id, 0.0)
                if entity_score > existing:
                    chunk_scores[neighbor_chunk_id] = entity_score
                    if neighbor_chunk_id not in chunk_map:
                        graph_node = self.graph.nodes.get(neighbor_id)
                        if graph_node:
                            chunk_map[neighbor_chunk_id] = _make_retrieved_chunk(
                                neighbor_chunk_id, entity_score, graph_node
                            )

        # Re-rank by updated scores
        ranked = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for chunk_id, score in ranked:
            if chunk_id in chunk_map:
                rc = chunk_map[chunk_id]
                # Update score to the topology-enhanced value
                rc = rc.__class__(
                    chunk_id=rc.chunk_id,
                    article_id=rc.article_id,
                    article_title=rc.article_title,
                    category=rc.category,
                    text=rc.text,
                    score=score,
                    metadata=rc.metadata,
                )
                results.append(rc)

        logger.debug(
            "Topology retrieval: %d seeds -> %d candidates -> %d results",
            len(dense_results),
            len(chunk_scores),
            len(results),
        )
        return results


def _make_retrieved_chunk(
    chunk_id: str, score: float, graph_node: "object"
) -> "RetrievedChunk":
    """Construct a RetrievedChunk from a graph node (for expanded results)."""
    from src.retrieval.dense import RetrievedChunk

    meta = graph_node.metadata if hasattr(graph_node, "metadata") else {}
    return RetrievedChunk(
        chunk_id=chunk_id,
        article_id=meta.get("article_id", ""),
        article_title=meta.get("article_title", ""),
        category=meta.get("category", ""),
        text=graph_node.content,
        score=score,
        metadata={
            "source": meta.get("source_url", ""),
            "updated_at": meta.get("updated_at", ""),
            "retrieval_method": "graph_expansion",
        },
    )
