"""
Query preprocessing before retrieval.

Handles PII stripping, normalization, and (future) query expansion.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
"""
from __future__ import annotations

import re
import logging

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


def classify_query_scope(query: str) -> str:
    """Determine the appropriate LightRAG retrieval mode for a query.

    Classifies a query as:
      - "local"  – specific, entity-centric question (best served by graph
                   neighbor expansion around a few seed chunks)
      - "global" – broad or thematic question (best served by community-level
                   summaries across the whole knowledge graph)
      - "hybrid" – ambiguous; use both modes and merge results

    Heuristics:
      * Short queries with named entities / error codes → local
      * Queries asking "how", "what is", "overview", "all" → global
      * Everything else → hybrid

    Args:
        query: Preprocessed query string.

    Returns:
        One of "local", "global", or "hybrid".
    """
    tokens = query.lower().split()
    n_tokens = len(tokens)

    # Global indicators: conceptual / overview questions
    # Use word-boundary regex to avoid false substring matches (e.g. "all" in "calling").
    global_patterns = [
        r'\ball\b', r'\boverview\b', r'\bexplain\b', r'\bdescribe\b',
        r'\bwhat is\b', r'\bhow does\b', r'\bsummarize\b', r'\bsummary\b',
        r'\bgeneral\b', r'\bbroadly\b', r'\beverything\b',
        r'\blist\b', r'\btypes\b', r'\bkinds\b', r'\bcategories\b',
    ]
    q_lower = query.lower()
    for pattern in global_patterns:
        if re.search(pattern, q_lower):
            return "global"

    # Local indicators: specific references, error codes, short precise queries
    has_error_code = bool(re.search(r'\b(error|code|err)\s*\d+\b', query.lower()))
    has_specific_term = bool(re.search(r'\b[A-Z]{2,}\b', query))  # acronyms
    is_short_precise = n_tokens <= 8

    if has_error_code or (has_specific_term and is_short_precise):
        return "local"

    return "hybrid"
