"""
Dense embedding retrieval over the help center knowledge base.

This is the primary retrieval path for the support agent. Customer messages
are embedded and matched against pre-indexed help center articles.

History:
  - Experiment 1: Built eval framework measuring this baseline
  - Experiment 3: Shipped RAG over knowledge base (this module)
  - Experiment 5: Tested chunk size 256/64, inconclusive, kept 512
  - Experiment 7: TODO - Add hybrid BM25 + dense with re-ranking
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

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        """Retrieve the most relevant chunks for a customer query.

        Args:
            query: The customer's message text.
            top_k: Override the default number of results.

        Returns:
            List of RetrievedChunk objects sorted by relevance (descending).
        """
        if self.index is None:
            self.load_index()

        k = top_k or self.top_k
        query_embedding = self.embed_query(query)

        # Search FAISS index
        scores, indices = self.index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if score < self.similarity_threshold:
                continue

            meta = self.metadata[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=meta["chunk_id"],
                    text=meta["text"],
                    score=float(score),
                    article_id=meta["article_id"],
                    article_title=meta["article_title"],
                    category=meta.get("category", "general"),
                    metadata={
                        "source": meta.get("source_url", ""),
                        "updated_at": meta.get("updated_at", ""),
                    },
                )
            )

        logger.info(
            "Retrieved %d chunks for query (top score: %.3f)",
            len(results),
            results[0].score if results else 0.0,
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
    """Convenience function: retrieve relevant chunks for a query."""
    return get_retriever().retrieve(query, top_k=top_k)
