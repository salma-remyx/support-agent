"""
Query preprocessing before retrieval.

Handles PII stripping, normalization, and topology-enhanced retrieval
via the MiniRAG heterogeneous graph.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
  - Experiment mmmrag: Topology-enhanced retrieval using heterogeneous graph
    (MiniRAG: extract entities from query, walk graph to surface related chunks)
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.dense import RetrievedChunk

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


# ── MiniRAG: Topology-Enhanced Retrieval ──────────────────────────────────────

def extract_query_entities(query: str) -> list[tuple[str, str]]:
    """Extract named entities from a query for graph-based retrieval.

    Uses the same lightweight regex-based extractor as the indexer so
    entity keys match those stored in the graph.

    Args:
        query: Preprocessed customer query string.

    Returns:
        List of (normalized_text, entity_type) tuples.
    """
    from src.retrieval.indexer import extract_entities
    return extract_entities(query)


def load_graph(graph_path: str = "data/indices/help_center_graph.json") -> dict | None:
    """Load the heterogeneous graph from disk.

    Returns None if the graph file does not exist (graceful degradation:
    system falls back to dense-only retrieval).
    """
    p = Path(graph_path)
    if not p.exists():
        logger.debug("Graph index not found at %s; skipping topology expansion", graph_path)
        return None
    with open(p) as f:
        return json.load(f)


def topology_expand_chunks(
    initial_chunks: list["RetrievedChunk"],
    query: str,
    graph_data: dict | None,
    chunk_metadata: list[dict] | None,
    max_hops: int = 2,
    max_expanded: int = 3,
) -> list["RetrievedChunk"]:
    """Topology-Enhanced Retrieval: expand initial dense hits via the graph.

    MiniRAG approach (§3.2 of the paper):
      1. Extract named entities from the query.
      2. Find entity nodes in the graph matching query entities.
      3. For each matched entity, collect all connected chunk nodes.
      4. Walk up to ``max_hops`` hops from the initial dense-retrieval
         chunks through entity hubs to surface related chunks.
      5. Deduplicate and append the best new chunks to the result set.

    This allows a small language model to surface relevant context even
    when the query phrasing doesn't closely match the chunk text, because
    shared entity nodes act as semantic bridges.

    Args:
        initial_chunks: Top-k chunks from dense retrieval (baseline).
        query: Preprocessed query string.
        graph_data: Heterogeneous graph loaded from disk (or None).
        chunk_metadata: Flat list of chunk metadata dicts (from meta JSON).
        max_hops: Graph traversal depth.
        max_expanded: Max additional chunks to add via graph expansion.

    Returns:
        Augmented list of RetrievedChunk objects (initial + graph-expanded).
    """
    if graph_data is None or not initial_chunks:
        return initial_chunks

    from src.retrieval.dense import RetrievedChunk

    nodes: dict = graph_data.get("nodes", {})
    adjacency: dict = graph_data.get("adjacency", {})

    # Build a quick lookup from chunk_id → metadata dict
    meta_by_id: dict[str, dict] = {}
    if chunk_metadata:
        for m in chunk_metadata:
            meta_by_id[m["chunk_id"]] = m

    already_included = {c.chunk_id for c in initial_chunks}
    candidate_chunk_ids: dict[str, float] = {}  # chunk_id → relevance score

    # ── Step 1: entity-guided graph seeding ──────────────────────────────────
    query_entities = extract_query_entities(query)
    for ent_text, _ in query_entities:
        entity_id = f"entity:{re.sub(r'[^a-z0-9]+', '_', ent_text)}"
        if entity_id in nodes:
            # Connected chunks via entity hub
            for neighbour in adjacency.get(entity_id, []):
                if neighbour.startswith("chunk:"):
                    cid = neighbour[len("chunk:"):]
                    if cid not in already_included:
                        candidate_chunk_ids[cid] = candidate_chunk_ids.get(cid, 0.0) + 0.1

    # ── Step 2: multi-hop expansion from initial dense hits ───────────────────
    frontier = {f"chunk:{c.chunk_id}" for c in initial_chunks}
    visited = set(frontier)

    for _hop in range(max_hops):
        next_frontier: set[str] = set()
        for node_id in frontier:
            for neighbour in adjacency.get(node_id, []):
                if neighbour in visited:
                    continue
                visited.add(neighbour)

                if neighbour.startswith("entity:"):
                    # Through entity hub: collect its chunk neighbours
                    for entity_neighbour in adjacency.get(neighbour, []):
                        if entity_neighbour.startswith("chunk:"):
                            cid = entity_neighbour[len("chunk:"):]
                            if cid not in already_included:
                                candidate_chunk_ids[cid] = (
                                    candidate_chunk_ids.get(cid, 0.0) + 0.05
                                )
                                next_frontier.add(entity_neighbour)

                elif neighbour.startswith("chunk:"):
                    cid = neighbour[len("chunk:"):]
                    if cid not in already_included:
                        candidate_chunk_ids[cid] = (
                            candidate_chunk_ids.get(cid, 0.0) + 0.03
                        )
                    next_frontier.add(neighbour)

        frontier = next_frontier
        if not frontier:
            break

    # ── Step 3: rank and materialise expanded chunks ──────────────────────────
    ranked = sorted(candidate_chunk_ids.items(), key=lambda kv: kv[1], reverse=True)
    expanded: list[RetrievedChunk] = []

    for cid, boost_score in ranked[:max_expanded]:
        meta = meta_by_id.get(cid)
        if meta is None:
            # Try to pull from graph node directly
            node = nodes.get(f"chunk:{cid}")
            if node is None:
                continue
            meta = {
                "chunk_id": cid,
                "text": node.get("text", ""),
                "article_id": node.get("article_id", ""),
                "article_title": node.get("article_title", ""),
                "category": node.get("category", ""),
            }

        expanded.append(
            RetrievedChunk(
                chunk_id=meta["chunk_id"],
                text=meta.get("text", ""),
                score=boost_score,
                article_id=meta.get("article_id", ""),
                article_title=meta.get("article_title", ""),
                category=meta.get("category", ""),
                metadata={"graph_expanded": True},
            )
        )

    if expanded:
        logger.debug(
            "Topology expansion added %d chunks (query entities: %s)",
            len(expanded),
            [e[0] for e in query_entities],
        )

    return initial_chunks + expanded
