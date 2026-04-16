"""
Query preprocessing and dual-level retrieval before retrieval.

Handles PII stripping, normalization, and LightRAG-style dual-level retrieval.

History:
  - Experiment 3: Basic preprocessing for RAG pipeline
  - Experiment 9: TODO - Add LLM-based query expansion for vague queries
  - Liiiiiiight5: Added DualLevelRetriever (local + global graph traversal)
"""
from __future__ import annotations

import re
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.dense import DenseRetriever, RetrievedChunk
    from src.retrieval.graph_indexer import KnowledgeGraph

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


class DualLevelRetriever:
    """
    LightRAG-style dual-level retrieval over the knowledge base.

    Combines dense vector search with graph structure traversal:
    - Local:  Find entities in the query → retrieve their chunk neighborhood.
    - Global: Use high-connectivity hub entities for broad thematic coverage.
    - Hybrid: Merge local + global results (default mode).

    Reference: LightRAG §3.2 – Dual-Level Retrieval Paradigm.
    """

    def __init__(
        self,
        dense_retriever: "DenseRetriever",
        graph: "KnowledgeGraph",
        mode: str = "hybrid",
        graph_boost_local: float = 0.10,
        graph_boost_global: float = 0.05,
    ) -> None:
        """
        Args:
            dense_retriever: Configured DenseRetriever instance.
            graph: Loaded KnowledgeGraph.
            mode: "local", "global", or "hybrid".
            graph_boost_local: Score bonus for locally graph-matched chunks.
            graph_boost_global: Score bonus for hub-connected chunks.
        """
        self.dense = dense_retriever
        self.graph = graph
        self.mode = mode
        self.graph_boost_local = graph_boost_local
        self.graph_boost_global = graph_boost_global

    def local_retrieve(self, query: str, top_k: int = 5) -> "list[RetrievedChunk]":
        """
        Local retrieval: entity-centric graph traversal.

        1. Extract entities from the query.
        2. Collect all chunk IDs from those entities and their 1-hop neighbors.
        3. Dense-retrieve with 2× candidates, then boost graph-matched chunks.
        """
        from src.retrieval.graph_indexer import extract_entities

        query_entities = extract_entities(query)
        graph_chunks: set[str] = set()

        for entity in query_entities:
            for cid in self.graph.get_chunks_for_entity(entity):
                graph_chunks.add(cid)
            for neighbor in self.graph.get_neighbors(entity):
                for cid in self.graph.get_chunks_for_entity(neighbor):
                    graph_chunks.add(cid)

        candidates = self.dense.retrieve(query, top_k=top_k * 2)
        scored = [
            (c, c.score + (self.graph_boost_local if c.chunk_id in graph_chunks else 0.0))
            for c in candidates
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored[:top_k]]

    def global_retrieve(self, query: str, top_k: int = 5) -> "list[RetrievedChunk]":
        """
        Global retrieval: hub-entity based broad coverage.

        Uses highly-connected entities (community representatives) to surface
        high-level thematic context alongside the dense results.
        """
        hub_entities = self.graph.get_hub_entities(top_k=15)
        hub_chunks: set[str] = set()
        for entity in hub_entities:
            for cid in self.graph.get_chunks_for_entity(entity)[:5]:
                hub_chunks.add(cid)

        candidates = self.dense.retrieve(query, top_k=top_k * 2)
        scored = [
            (c, c.score + (self.graph_boost_global if c.chunk_id in hub_chunks else 0.0))
            for c in candidates
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored[:top_k]]

    def retrieve(self, query: str, top_k: int = 5) -> "list[RetrievedChunk]":
        """Run retrieval in the configured mode."""
        if self.mode == "local":
            return self.local_retrieve(query, top_k)
        if self.mode == "global":
            return self.global_retrieve(query, top_k)

        # Hybrid: merge local + global, deduplicate, trim to top_k
        local = self.local_retrieve(query, top_k)
        global_ = self.global_retrieve(query, top_k)
        seen: set[str] = set()
        merged: list["RetrievedChunk"] = []
        for chunk in local + global_:
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                merged.append(chunk)
        return merged[:top_k]
