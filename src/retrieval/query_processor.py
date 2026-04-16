"""
Query preprocessing and dual-level retrieval orchestration (LightRAG).

LightRAG key methods implemented here:
  - Dual-level Knowledge Retrieval: local (dense) + global (graph-based).
  - Graph-enhanced Vector Representations: retrieved chunks are annotated
    with entity context from the knowledge graph.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
  - liiight3: Added dual-level retrieval (LightRAG)
"""
from __future__ import annotations

import json
import logging
import os
import re

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PII stripping (unchanged from baseline)
# ---------------------------------------------------------------------------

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
    cleaned = _EMAIL_RE.sub("[EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[PHONE]", cleaned)
    cleaned = _SSN_RE.sub("[SSN]", cleaned)
    cleaned = _CC_RE.sub("[CC]", cleaned)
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


# ---------------------------------------------------------------------------
# Dual-level retrieval (LightRAG)
# ---------------------------------------------------------------------------


def retrieve_dual_level(
    query: str,
    top_k: int = 5,
    config_path: str = "configs/retrieval.yaml",
) -> list[dict]:
    """
    Dual-level Knowledge Retrieval (LightRAG).

    Level 1 – Local (dense): embed the query, find the closest chunks via
    FAISS cosine similarity. Each returned chunk carries its entity annotations
    from the knowledge graph (Graph-enhanced Vector Representations).

    Level 2 – Global (graph): find entities whose names overlap with the query,
    walk one hop in the co-occurrence graph to discover thematically related
    content that may not score highly in pure vector search.

    Both result sets are merged and deduplicated.  Local results keep their
    FAISS cosine scores; graph results get a heuristic score in [0.4, 0.6].

    Returns:
        Merged list of chunk dicts sorted by score descending, length ≤ 2*top_k.
        Each dict has keys: chunk_id, text, score, article_id, article_title,
        category, source, metadata.
    """
    from src.retrieval.dense import retrieve_context

    # Level 1: local dense retrieval
    local_chunks = retrieve_context(query, top_k=top_k)
    seen_ids: set[str] = set()
    merged: list[dict] = []

    for chunk in local_chunks:
        seen_ids.add(chunk.chunk_id)
        merged.append(
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "score": chunk.score,
                "article_id": chunk.article_id,
                "article_title": chunk.article_title,
                "category": chunk.category,
                "source": "dense",
                "metadata": {
                    **chunk.metadata,
                    "entities": chunk.metadata.get("entities", []),
                },
            }
        )

    # Level 2: global graph retrieval
    graph_chunks = _graph_retrieve(query, top_k=top_k, config_path=config_path)
    for result in graph_chunks:
        if result["chunk_id"] not in seen_ids:
            seen_ids.add(result["chunk_id"])
            merged.append(result)

    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[: top_k * 2]


def _graph_retrieve(
    query: str,
    top_k: int = 5,
    config_path: str = "configs/retrieval.yaml",
) -> list[dict]:
    """
    Graph-based retrieval leg of LightRAG dual-level system.

    Algorithm:
      1. Tokenise query into words.
      2. Score each graph node by word-overlap with the query.
      3. Collect chunks from top-scoring nodes (local neighbourhood).
      4. Walk one hop through co-occurrence edges for broader coverage
         (global / community-level signal).

    Falls back to empty list if the graph file does not exist.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)["retrieval"]

    graph_path = cfg.get("graph", {}).get(
        "graph_path", "data/indices/knowledge_graph.json"
    )
    meta_path = cfg["index"]["metadata_path"]

    if not os.path.exists(graph_path) or not os.path.exists(meta_path):
        logger.debug("Graph or metadata not found; skipping graph retrieval leg")
        return []

    with open(graph_path) as f:
        graph_data: dict = json.load(f)
    with open(meta_path) as f:
        raw_meta: list[dict] = json.load(f)

    chunk_lookup: dict[str, dict] = {m["chunk_id"]: m for m in raw_meta}
    entity_to_chunks: dict[str, list[str]] = graph_data.get("entity_to_chunks", {})

    query_words = set(query.lower().split())

    # Score nodes by query word overlap
    scored_nodes: list[tuple[dict, int]] = []
    for node in graph_data.get("nodes", []):
        node_words = set(node["id"].lower().split())
        overlap = len(query_words & node_words)
        if overlap > 0:
            scored_nodes.append((node, overlap))

    scored_nodes.sort(key=lambda x: x[1], reverse=True)

    seen_chunks: set[str] = set()
    results: list[dict] = []

    # Local neighbourhood: up to 3 chunks per matching entity
    for node, overlap in scored_nodes[:top_k]:
        for cid in entity_to_chunks.get(node["id"], [])[:3]:
            if cid in seen_chunks:
                continue
            seen_chunks.add(cid)
            if cid in chunk_lookup:
                m = chunk_lookup[cid]
                results.append(_make_graph_result(m, score=0.5 + overlap * 0.05, source="graph_local"))

    # Global neighbourhood: one-hop neighbours of top-3 matched entities
    top_entity_names = {node["id"] for node, _ in scored_nodes[:3]}
    if top_entity_names:
        neighbour_names: set[str] = set()
        for edge in graph_data.get("edges", []):
            if edge["source"] in top_entity_names:
                neighbour_names.add(edge["target"])
            elif edge["target"] in top_entity_names:
                neighbour_names.add(edge["source"])

        for neighbour in list(neighbour_names)[:5]:
            for cid in entity_to_chunks.get(neighbour, [])[:2]:
                if cid in seen_chunks:
                    continue
                seen_chunks.add(cid)
                if cid in chunk_lookup:
                    m = chunk_lookup[cid]
                    results.append(_make_graph_result(m, score=0.4, source="graph_global"))

    return results[:top_k]


def _make_graph_result(meta: dict, score: float, source: str) -> dict:
    """Build a uniform result dict from chunk metadata."""
    return {
        "chunk_id": meta["chunk_id"],
        "text": meta["text"],
        "score": score,
        "article_id": meta["article_id"],
        "article_title": meta["article_title"],
        "category": meta.get("category", "general"),
        "source": source,
        "metadata": {"entities": meta.get("entities", [])},
    }
