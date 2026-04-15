"""
Query preprocessing before retrieval.

Handles PII stripping, normalization, and (future) query expansion.
Also provides graph-based retrieval via MiniRAG topology-enhanced search.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
  - MiniRAG: Added graph_retrieve() for topology-enhanced retrieval
"""
from __future__ import annotations

import re
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.graph_retrieval import GraphRetrievedChunk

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
    top_k: int = 5,
    graph_path: str = "data/indices/help_center_graph.json",
) -> "list[GraphRetrievedChunk]":
    """Retrieve relevant chunks using MiniRAG topology-enhanced graph search.

    Preprocesses the query, extracts named entities, traverses the heterogeneous
    graph to find connected chunks, and scores by entity coverage.

    Args:
        query: Raw customer message text.
        top_k: Number of results to return.
        graph_path: Path to the saved graph JSON index.

    Returns:
        List of GraphRetrievedChunk sorted by score (descending).
        Returns empty list if graph index is unavailable.
    """
    from src.retrieval.graph_retrieval import get_graph_retriever

    cleaned = preprocess_query(query)
    try:
        retriever = get_graph_retriever(graph_path=graph_path)
        return retriever.retrieve(cleaned, top_k=top_k)
    except FileNotFoundError:
        logger.warning("Graph index not found at %s; skipping graph retrieval", graph_path)
        return []
    except Exception as exc:
        logger.error("Graph retrieval failed: %s", exc)
        return []
