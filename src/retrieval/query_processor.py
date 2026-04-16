"""
Query preprocessing before retrieval.

Handles PII stripping, normalization, and (future) query expansion.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - MMmmMRag: Added graph-aware retrieval via topology-enhanced reranking
    (MiniRAG).  `graph_retrieve()` supplements dense retrieval by reranking
    candidates using the heterogeneous graph built by graph_indexer.py.
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
"""
from __future__ import annotations

import re
import logging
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


def graph_retrieve(
    query: str,
    dense_chunks: "list[RetrievedChunk]",
    index_dir: str = "data/indices",
) -> "list[RetrievedChunk]":
    """Rerank dense retrieval results using MiniRAG topology-enhanced scoring.

    Implements the lightweight topology-enhanced retrieval from:
      "MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation"
      (arXiv:2501.06713)

    The combined score for each candidate chunk is:

        score = α * semantic_score + β * topology_score

    where topology_score reflects how many query entities appear in the
    chunk's neighbourhood in the heterogeneous graph.

    If the graph index has not been built yet (e.g., during testing without
    a real index), this function returns the original dense results unchanged.

    Args:
        query: Preprocessed query text (used for entity extraction).
        dense_chunks: Ranked list of chunks from dense retrieval.
        index_dir: Directory containing the graph index JSON file.

    Returns:
        Reranked list of RetrievedChunk objects.
    """
    from src.retrieval.graph_indexer import get_graph_indexer

    if not dense_chunks:
        return dense_chunks

    gi = get_graph_indexer(index_dir)

    # If graph is empty (not built), fall back to dense ordering
    if not gi.nodes:
        logger.debug("Graph index empty – returning dense results unchanged")
        return dense_chunks

    chunk_ids = [c.chunk_id for c in dense_chunks]
    semantic_scores = [c.score for c in dense_chunks]

    reranked = gi.rerank(chunk_ids, semantic_scores, query)

    # Build a lookup for fast access
    chunk_map = {c.chunk_id: c for c in dense_chunks}

    result = []
    for cid, combined_score in reranked:
        if cid in chunk_map:
            chunk = chunk_map[cid]
            # Update score to the topology-enhanced combined score
            updated = type(chunk)(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=combined_score,
                article_id=chunk.article_id,
                article_title=chunk.article_title,
                category=chunk.category,
                metadata={**chunk.metadata, "topology_enhanced": True},
            )
            result.append(updated)

    logger.info(
        "Graph reranking applied: %d chunks reranked (top combined score: %.3f)",
        len(result),
        result[0].score if result else 0.0,
    )
    return result
