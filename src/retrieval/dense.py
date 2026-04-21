"""
Dense embedding retrieval over the help center knowledge base.

This is the primary retrieval path for the support agent. Customer messages
are embedded and matched against pre-indexed help center articles.

History:
  - Experiment 1: Built eval framework measuring this baseline
  - Experiment 3: Shipped RAG over knowledge base (this module)
  - Experiment 5: Tested chunk size 256/64, inconclusive, kept 512
  - Experiment 7: TODO - Add hybrid BM25 + dense with re-ranking
  - Experiment TabRAG (80c711ea): Surfaces table-chunk metadata in
    RetrievedChunk; retrieve() accepts prefer_tables flag that boosts
    table chunks when the query targets structured data.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A chunk of text retrieved from the knowledge base."""

    chunk_id: str
    text: str
    score: float
    article_id: str
    article_title: str
    category: str
    metadata: dict = field(default_factory=dict)
    # TabRAG (Experiment 80c711ea): set when the chunk originates from a table
    is_table_chunk: bool = False


class DenseRetriever:
    """Dense embedding retrieval using FAISS.

    Embeds the query with OpenAI text-embedding-3-small and searches
    the FAISS index for the top-k most similar chunks.
    """

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)["retrieval"]

        self.embedding_model = self.config["embedding_model"]
        self.top_k = self.config["top_k"]
        self.similarity_threshold = self.config["similarity_threshold"]
        self.index = None
        self.metadata = []

    def load_index(self):
        """Load the FAISS index and chunk metadata from disk."""
        import faiss

        index_path = self.config["index"]["index_path"]
        metadata_path = self.config["index"]["metadata_path"]

        if not Path(index_path).exists():
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}. "
                "Run `python -m scripts.index_knowledge_base` first."
            )

        self.index = faiss.read_index(index_path)
        with open(metadata_path) as f:
            self.metadata = json.load(f)

        logger.info(
            "Loaded FAISS index: %d vectors, %d metadata entries",
            self.index.ntotal,
            len(self.metadata),
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query string using the OpenAI embedding model."""
        import openai

        client = openai.OpenAI()
        response = client.embeddings.create(
            model=self.embedding_model,
            input=query,
        )
        embedding = np.array(response.data[0].embedding, dtype=np.float32)
        return embedding.reshape(1, -1)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        prefer_tables: bool = False,
    ) -> list[RetrievedChunk]:
        """Retrieve the most relevant chunks for a customer query.

        Args:
            query: The customer's message text.
            top_k: Override the default number of results.
            prefer_tables: TabRAG (Experiment 80c711ea).  When True, fetch a
                wider candidate pool and apply a score boost to table chunks
                before re-ranking and truncating to top_k.  Use this when
                ``query_processor.is_table_query()`` returns True.

        Returns:
            List of RetrievedChunk objects sorted by relevance (descending).
        """
        if self.index is None:
            self.load_index()

        k = top_k or self.top_k
        # Fetch a wider pool when table preference is requested so that
        # table chunks that narrowly miss the top-k can still be surfaced.
        fetch_k = k * 3 if prefer_tables else k
        query_embedding = self.embed_query(query)

        # Search FAISS index
        scores, indices = self.index.search(query_embedding, fetch_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if score < self.similarity_threshold:
                continue

            meta = self.metadata[idx]
            is_table = meta.get("is_table_chunk", False)

            # TabRAG: boost score for table chunks when the query prefers them
            effective_score = float(score)
            if prefer_tables and is_table:
                effective_score = min(effective_score * 1.15, 1.0)

            results.append(
                RetrievedChunk(
                    chunk_id=meta["chunk_id"],
                    text=meta["text"],
                    score=effective_score,
                    article_id=meta["article_id"],
                    article_title=meta["article_title"],
                    category=meta.get("category", "general"),
                    is_table_chunk=is_table,
                    metadata={
                        "source": meta.get("source_url", ""),
                        "updated_at": meta.get("updated_at", ""),
                        "table_representation": meta.get("table_representation"),
                    },
                )
            )

        # Re-sort after potential score adjustments and truncate to k
        results.sort(key=lambda c: c.score, reverse=True)
        results = results[:k]

        logger.info(
            "Retrieved %d chunks for query (top score: %.3f, prefer_tables=%s)",
            len(results),
            results[0].score if results else 0.0,
            prefer_tables,
        )
        return results


# ── Module-level convenience ──────────────────────────────────────────────

_retriever: Optional[DenseRetriever] = None


def get_retriever() -> DenseRetriever:
    """Get or create the singleton retriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = DenseRetriever()
    return _retriever


def retrieve_context(query: str, top_k: int = 5) -> list[RetrievedChunk]:
    """Convenience function: retrieve relevant chunks for a query.

    TabRAG (Experiment 80c711ea): automatically detects table queries and
    enables prefer_tables mode for structured-data-heavy questions.
    """
    from src.retrieval.query_processor import is_table_query

    prefer_tables = is_table_query(query)
    return get_retriever().retrieve(query, top_k=top_k, prefer_tables=prefer_tables)
