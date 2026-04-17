"""
Dense embedding retrieval over the help center knowledge base.

This is the primary retrieval path for the support agent. Customer messages
are embedded and matched against pre-indexed help center articles.

Retro-li enhancements (Experiment 6):
  - Adaptive similarity thresholding via optimize_semantic_search() reduces
    empty result sets on domain-shifted queries.
  - Ensemble retrieval (query_noise_std > 0, ensemble_queries > 1) aggregates
    scores over multiple noisy perturbations of the query embedding, improving
    robustness to noisy similarity searches (Retro-li §3.4).

History:
  - Experiment 1: Built eval framework measuring this baseline
  - Experiment 3: Shipped RAG over knowledge base (this module)
  - Experiment 5: Tested chunk size 256/64, inconclusive, kept 512
  - Experiment 6: Retro-li noisy retrieval robustness + adaptive thresholds
  - Experiment 7: TODO - Add hybrid BM25 + dense with re-ranking
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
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

    When Retro-li is enabled in the config, retrieval uses:
      - Adaptive similarity thresholding (semantic search optimization)
      - Ensemble query perturbation for robust noisy retrieval
    """

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            full_cfg = yaml.safe_load(f)
        self.config = full_cfg["retrieval"]

        self.embedding_model = self.config["embedding_model"]
        self.top_k = self.config["top_k"]
        self.similarity_threshold = self.config["similarity_threshold"]
        self.index = None
        self.metadata = []

        retro_cfg = full_cfg.get("retro_li", {})
        self._retro_enabled: bool = retro_cfg.get("enabled", False)

        ss_cfg = retro_cfg.get("semantic_search", {})
        self._score_normalization: bool = ss_cfg.get("score_normalization", True)
        self._adaptive_threshold: bool = ss_cfg.get("adaptive_threshold", True)
        self._adaptive_margin: float = ss_cfg.get("adaptive_margin", 0.15)
        self._min_threshold: float = ss_cfg.get("min_threshold", 0.45)

        rob_cfg = retro_cfg.get("robustness", {})
        self._ensemble_queries: int = rob_cfg.get("ensemble_queries", 1)
        self._query_noise_std: float = rob_cfg.get("query_noise_std", 0.005)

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

    def _ensemble_search(
        self, query_vec: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retro-li ensemble retrieval: average scores over noisy query copies.

        Generates `ensemble_queries` perturbed versions of the query embedding,
        runs FAISS search on each, and returns aggregated (max-pooled) scores
        with the corresponding indices.  This reduces variance introduced by
        noise in the similarity search.
        """
        import faiss

        rng = np.random.default_rng(seed=0)
        score_acc: dict[int, list[float]] = defaultdict(list)

        for _ in range(self._ensemble_queries):
            if self._query_noise_std > 0 and self._ensemble_queries > 1:
                noise = rng.normal(0.0, self._query_noise_std, size=query_vec.shape).astype(np.float32)
                perturbed = query_vec + noise
                faiss.normalize_L2(perturbed)
            else:
                perturbed = query_vec

            scores, indices = self.index.search(perturbed, k)
            for score, idx in zip(scores[0], indices[0]):
                if idx != -1:
                    score_acc[int(idx)].append(float(score))

        if not score_acc:
            return np.array([], dtype=np.float32), np.array([], dtype=np.int64)

        # Max-pool across ensemble runs for each candidate
        sorted_items = sorted(score_acc.items(), key=lambda x: max(x[1]), reverse=True)[:k]
        agg_indices = np.array([i for i, _ in sorted_items], dtype=np.int64)
        agg_scores = np.array([max(v) for _, v in sorted_items], dtype=np.float32)
        return agg_scores, agg_indices

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        """Retrieve the most relevant chunks for a customer query.

        When Retro-li is enabled:
          - Uses ensemble search for robustness to noisy similarity searches.
          - Applies adaptive similarity thresholding for domain shift tolerance.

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

        if self._retro_enabled and self._ensemble_queries > 1:
            scores, indices = self._ensemble_search(query_embedding, k)
        else:
            raw_scores, raw_indices = self.index.search(query_embedding, k)
            scores = raw_scores[0]
            indices = raw_indices[0]

        if self._retro_enabled:
            from src.retrieval.query_processor import optimize_semantic_search

            scores, indices = optimize_semantic_search(
                scores=scores,
                indices=indices,
                hard_threshold=self.similarity_threshold,
                adaptive_threshold=self._adaptive_threshold,
                adaptive_margin=self._adaptive_margin,
                min_threshold=self._min_threshold,
                score_normalization=self._score_normalization,
            )
        else:
            valid = (indices != -1) & (scores >= self.similarity_threshold)
            scores = scores[valid]
            indices = indices[valid]

        results = []
        for score, idx in zip(scores, indices):
            meta = self.metadata[int(idx)]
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
