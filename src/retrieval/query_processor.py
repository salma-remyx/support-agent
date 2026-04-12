"""
Query preprocessing before retrieval.

Handles PII stripping, normalization, and (future) query expansion.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
  - Experiment TabRAG (80c711ea): Added table-query detection so the retriever
    can prefer table chunks when the query targets structured/tabular data.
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


def is_table_query(query: str) -> bool:
    """Return True if the query is likely targeting tabular/structured data.

    TabRAG (Experiment 80c711ea): Detects signals that a customer is asking
    about comparison tables, pricing tiers, feature matrices, or any
    structured information that is typically presented in tabular form.
    This hint is passed to the retriever so it can boost table chunks.

    Args:
        query: The (already preprocessed) customer query.

    Returns:
        True when the query contains table-oriented vocabulary.
    """
    _TABLE_SIGNALS = [
        "compare", "comparison", "vs", "versus", "difference between",
        "plan", "tier", "pricing", "price", "cost per",
        "features", "which plan", "what plan", "how many",
        "limit", "limits", "quota", "max ", "maximum",
        "table", "list of", "all options", "available options",
        "specification", "spec ", "bandwidth", "threshold",
        "eligible", "eligibility", "included in",
    ]
    q_lower = query.lower()
    return any(signal in q_lower for signal in _TABLE_SIGNALS)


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
