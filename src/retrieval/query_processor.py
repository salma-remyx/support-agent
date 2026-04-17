"""
Query preprocessing before retrieval.

Handles PII stripping, normalization, and (future) query expansion.

Retro-li enhancements (Experiment 6):
  - optimize_semantic_search(): post-processes raw FAISS scores using score
    normalization and adaptive thresholding, improving neighbor accuracy for
    noisy queries and domain-shifted inputs (Retro-li §3.3).
  - The adaptive threshold dynamically lowers the similarity cutoff when the
    top score is itself low (domain shift), preventing empty result sets.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - Experiment 6: Retro-li semantic similarity search optimization
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
"""
from __future__ import annotations

import re
import logging
from typing import Any

import numpy as np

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


def optimize_semantic_search(
    scores: np.ndarray,
    indices: np.ndarray,
    hard_threshold: float = 0.72,
    adaptive_threshold: bool = True,
    adaptive_margin: float = 0.15,
    min_threshold: float = 0.45,
    score_normalization: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Retro-li semantic similarity search optimization to raw FAISS results.

    Two complementary mechanisms improve neighbor accuracy:

    1. Score normalization: rescales raw inner-product scores to [0, 1] using
       min-max normalization across the candidate set, reducing sensitivity to
       absolute embedding magnitude differences that arise under domain shift.

    2. Adaptive thresholding: sets the similarity cutoff dynamically as
       ``max(min_threshold, top_score - adaptive_margin)`` instead of a fixed
       value.  When the retriever encounters an out-of-distribution query whose
       best match is itself weak, the threshold drops gracefully rather than
       returning an empty result set.

    Args:
        scores: 1-D float32 array of raw similarity scores (descending order).
        indices: 1-D int64 array of corresponding FAISS indices.
        hard_threshold: Baseline similarity threshold (used when adaptive is off).
        adaptive_threshold: Enable adaptive thresholding.
        adaptive_margin: Gap below the top score that is still considered relevant.
        min_threshold: Absolute floor; prevents threshold from collapsing to 0.
        score_normalization: Rescale scores to [0, 1] before thresholding.

    Returns:
        (filtered_scores, filtered_indices) — arrays containing only the
        candidates that pass the threshold, in descending score order.
    """
    valid_mask = indices != -1
    scores = scores[valid_mask]
    indices = indices[valid_mask]

    if len(scores) == 0:
        return scores, indices

    if score_normalization:
        s_min, s_max = scores.min(), scores.max()
        if s_max > s_min:
            scores = (scores - s_min) / (s_max - s_min)
        else:
            scores = np.ones_like(scores)

    if adaptive_threshold and len(scores) > 0:
        top_score = float(scores[0])
        threshold = max(min_threshold, top_score - adaptive_margin)
    else:
        threshold = hard_threshold

    keep = scores >= threshold
    return scores[keep], indices[keep]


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
