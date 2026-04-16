"""
Query preprocessing before retrieval.

Handles PII stripping, normalization, and dual-level query construction
for LightRAG's local (entity-level) and global (concept-level) retrieval.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
  - Experiment 51: LightRAG dual-level query construction
"""
from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List

logger = logging.getLogger(__name__)

# Patterns for PII we want to strip before embedding
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
_PHONE_RE = re.compile(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CC_RE = re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b")

# Common words that are not useful for retrieval
_STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "not", "this",
    "that", "these", "those", "my", "your", "his", "her", "its", "our",
    "their", "what", "which", "who", "how", "when", "where", "why",
    "help", "need", "want", "like", "just", "dont", "cant", "wont",
    "please", "thank", "hello", "hi", "dear", "regards", "there",
}

# Patterns for entity extraction from queries
_CAMEL_CASE_RE = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_QUOTED_RE = re.compile(r'"([^"]+)"')
_ERROR_CODE_RE = re.compile(r"\b(?:error|err|code)[:\s]?\d+\b", re.IGNORECASE)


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


# ── LightRAG dual-level query construction ────────────────────────────────


class QueryMode(str, Enum):
    """Retrieval mode for LightRAG dual-level retrieval.

    LOCAL  — entity-level graph traversal: find specific entities from the
             query in the knowledge graph and retrieve their associated chunks.
    GLOBAL — concept-level retrieval: use high-frequency graph nodes as
             broad concept anchors and combine with dense similarity.
    HYBRID — combines local and global retrieval (default).
    """

    LOCAL = "local"
    GLOBAL = "global"
    HYBRID = "hybrid"


@dataclass
class DualLevelQuery:
    """A query prepared for LightRAG dual-level (local + global) retrieval."""

    original: str
    preprocessed: str
    mode: QueryMode
    local_terms: List[str] = field(default_factory=list)
    global_terms: List[str] = field(default_factory=list)


def build_dual_level_query(
    query: str, mode: QueryMode = QueryMode.HYBRID
) -> DualLevelQuery:
    """Decompose a customer query into local and global retrieval signals.

    Local terms: specific entities (CamelCase, acronyms, error codes, quoted
    strings) extracted from the raw query for graph entity lookup.

    Global terms: meaningful content words from the preprocessed query used
    for broad concept-level retrieval (high-frequency graph nodes).

    Args:
        query: Raw customer message.
        mode:  Retrieval mode (LOCAL, GLOBAL, or HYBRID).

    Returns:
        DualLevelQuery ready to be consumed by GraphAugmentedRetriever.
    """
    preprocessed = preprocess_query(query)

    local_terms = _extract_local_terms(query)
    global_terms = _extract_global_terms(preprocessed)

    logger.debug(
        "DualLevelQuery mode=%s local=%s global=%s",
        mode,
        local_terms,
        global_terms,
    )

    return DualLevelQuery(
        original=query,
        preprocessed=preprocessed,
        mode=mode,
        local_terms=local_terms,
        global_terms=global_terms,
    )


def _extract_local_terms(query: str) -> List[str]:
    """Extract specific entities from a query for local graph lookup."""
    terms: List[str] = []

    # CamelCase technical terms
    terms.extend(_CAMEL_CASE_RE.findall(query))
    # ALLCAPS acronyms
    terms.extend(
        t for t in _ACRONYM_RE.findall(query)
        if t not in {"I", "A", "OK", "AM", "PM"}
    )
    # Explicitly quoted terms
    terms.extend(_QUOTED_RE.findall(query))
    # Error codes
    terms.extend(_ERROR_CODE_RE.findall(query))

    # Long alphabetic words not in stop-words (likely domain terms)
    for word in query.split():
        w = re.sub(r"[^a-zA-Z]", "", word)
        if len(w) > 5 and w.lower() not in _STOP_WORDS:
            terms.append(w)

    # Deduplicate preserving order
    seen: set = set()
    unique: List[str] = []
    for t in terms:
        key = t.lower()
        if key not in seen:
            seen.add(key)
            unique.append(t)

    return unique


def _extract_global_terms(preprocessed: str) -> List[str]:
    """Extract content words from a preprocessed query for global retrieval."""
    return [
        w for w in preprocessed.split()
        if len(w) > 3 and w not in _STOP_WORDS
    ]
