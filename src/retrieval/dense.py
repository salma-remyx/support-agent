"""
Dense embedding retrieval over the help center knowledge base.

This is the primary retrieval path for the support agent. Customer messages
are embedded and matched against pre-indexed help center articles.

History:
  - Experiment 1: Built eval framework measuring this baseline
  - Experiment 3: Shipped RAG over knowledge base (this module)
  - Experiment 5: Tested chunk size 256/64, inconclusive, kept 512
  - Experiment 7: TODO - Add hybrid BM25 + dense with re-ranking
  - Experiment TESTING: Added fine-tuning strategies and source bias analysis
    (Training-Induced Bias Toward LLM-Generated Content in Dense Retrieval,
    arXiv:2602.10833v1)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

logger = logging.getLogger(__name__)


class FineTuningStrategy(str, Enum):
    """Fine-tuning strategies for investigating training-induced retrieval bias.

    Based on: "Training-Induced Bias Toward LLM-Generated Content in Dense Retrieval"

    - NONE: No fine-tuning; use pre-trained embeddings only (baseline).
    - SUPERVISED: Supervised fine-tuning on labeled query-document pairs.
    - IN_DOMAIN: In-domain fine-tuning on domain-specific (support) corpora.
    - MS_MARCO: Fine-tuning on MS MARCO passage retrieval dataset.
      The paper identifies MS MARCO fine-tuning as a primary driver of bias
      toward LLM-generated content.
    """

    NONE = "none"
    SUPERVISED = "supervised"
    IN_DOMAIN = "in_domain"
    MS_MARCO = "ms_marco"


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
    # Source provenance for bias analysis (Experiment TESTING)
    # "human" = human-authored content, "llm" = LLM-generated content
    source_type: str = "human"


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

        # Fine-tuning strategy for bias analysis (Experiment TESTING)
        fine_tuning_cfg = self.config.get("fine_tuning", {})
        strategy_str = fine_tuning_cfg.get("strategy", FineTuningStrategy.NONE.value)
        try:
            self.fine_tuning_strategy = FineTuningStrategy(strategy_str)
        except ValueError:
            logger.warning(
                "Unknown fine-tuning strategy %r, defaulting to none", strategy_str
            )
            self.fine_tuning_strategy = FineTuningStrategy.NONE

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
                    source_type=meta.get("source_type", "human"),
                )
            )

        logger.info(
            "Retrieved %d chunks for query (top score: %.3f)",
            len(results),
            results[0].score if results else 0.0,
        )
        return results


class BiasAwareDenseRetriever(DenseRetriever):
    """Dense retriever with support for mixed human/LLM corpora and fine-tuning strategies.

    Extends DenseRetriever to support loading separate or merged indices for
    human-generated and LLM-generated content, enabling analysis of
    training-induced retrieval bias as described in arXiv:2602.10833v1.

    The paper finds that bias toward LLM-generated content is NOT inherent to
    dense retrievers but is *induced* by specific training data — especially
    MS MARCO fine-tuning and LLM-generated training corpora.

    Config keys under retrieval.corpus:
        mixed_mode (bool): Query both corpora and merge by score.
        human_index_path (str): Path to FAISS index for human-authored content.
        llm_index_path (str): Path to FAISS index for LLM-generated content.
        human_metadata_path (str): JSON metadata for human index.
        llm_metadata_path (str): JSON metadata for LLM index.

    Usage:
        retriever = BiasAwareDenseRetriever()
        chunks = retriever.retrieve(query)
        ratio = BiasAwareDenseRetriever.compute_llm_content_ratio(chunks)
        # ratio > 0.5 on a balanced corpus signals LLM-content bias
    """

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        super().__init__(config_path)
        corpus_cfg = self.config.get("corpus", {})
        self._mixed_mode: bool = corpus_cfg.get("mixed_mode", False)
        self._human_index_path: Optional[str] = corpus_cfg.get("human_index_path")
        self._llm_index_path: Optional[str] = corpus_cfg.get("llm_index_path")
        self._human_metadata_path: Optional[str] = corpus_cfg.get("human_metadata_path")
        self._llm_metadata_path: Optional[str] = corpus_cfg.get("llm_metadata_path")

        self._human_index = None
        self._llm_index = None
        self._human_metadata: list[dict] = []
        self._llm_metadata: list[dict] = []

    def load_index(self):
        """Load FAISS index(es) based on corpus configuration.

        In mixed mode, attempts to load both human and LLM indices. Falls back
        to the standard single-index behaviour if mixed-mode paths are absent.
        """
        if self._mixed_mode and self._human_index_path and self._llm_index_path:
            self._load_mixed_indices()
        else:
            super().load_index()

    def _load_mixed_indices(self):
        """Load both human-corpus and LLM-corpus FAISS indices."""
        import faiss

        specs = [
            ("human", self._human_index_path, self._human_metadata_path,
             "_human_index", "_human_metadata"),
            ("llm", self._llm_index_path, self._llm_metadata_path,
             "_llm_index", "_llm_metadata"),
        ]
        loaded = []
        for label, idx_path, meta_path, idx_attr, meta_attr in specs:
            if idx_path and Path(idx_path).exists():
                setattr(self, idx_attr, faiss.read_index(idx_path))
                if meta_path and Path(meta_path).exists():
                    with open(meta_path) as f:
                        setattr(self, meta_attr, json.load(f))
                loaded.append(label)
                logger.info("Loaded %s-corpus index from %s", label, idx_path)
            else:
                logger.warning(
                    "%s-corpus index not found at %s — skipping", label, idx_path
                )

        if not loaded:
            logger.warning("No mixed-corpus indices loaded; falling back to default index")
            super().load_index()

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        """Retrieve chunks from human and/or LLM corpora.

        In mixed mode both corpora are searched; results are merged and
        re-ranked by score so the natural bias of the embedding model is
        preserved unmodified, enabling clean measurement.
        """
        if not self._mixed_mode or (
            self._human_index is None and self._llm_index is None
        ):
            return super().retrieve(query, top_k=top_k)

        k = top_k or self.top_k
        query_embedding = self.embed_query(query)
        all_results: list[RetrievedChunk] = []

        for idx, metadata_list, source_type in [
            (self._human_index, self._human_metadata, "human"),
            (self._llm_index, self._llm_metadata, "llm"),
        ]:
            if idx is None:
                continue
            scores, indices = idx.search(query_embedding, k)
            for score, chunk_idx in zip(scores[0], indices[0]):
                if chunk_idx == -1:
                    continue
                if score < self.similarity_threshold:
                    continue
                meta = metadata_list[chunk_idx]
                all_results.append(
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
                        source_type=source_type,
                    )
                )

        # Sort by score descending and keep the top-k (preserves natural bias)
        all_results.sort(key=lambda c: c.score, reverse=True)
        results = all_results[:k]

        llm_count = sum(1 for c in results if c.source_type == "llm")
        logger.info(
            "Mixed retrieval: %d chunks total (human=%d, llm=%d, top_score=%.3f, "
            "strategy=%s)",
            len(results),
            len(results) - llm_count,
            llm_count,
            results[0].score if results else 0.0,
            self.fine_tuning_strategy.value,
        )
        return results

    @staticmethod
    def compute_llm_content_ratio(chunks: list[RetrievedChunk]) -> float:
        """Compute the proportion of top-k results sourced from LLM-generated content.

        This is the primary metric for measuring training-induced retrieval bias.
        On a perfectly balanced corpus, a neutral retriever should return ~0.5.
        A ratio significantly above 0.5 indicates the retriever favours
        LLM-generated content — a sign of training-induced bias.

        Args:
            chunks: Retrieved chunks annotated with source_type.

        Returns:
            Float in [0.0, 1.0]. Returns 0.0 for an empty list.
        """
        if not chunks:
            return 0.0
        llm_count = sum(1 for c in chunks if c.source_type == "llm")
        return llm_count / len(chunks)


def build_mixed_corpus_index(
    human_articles: list[dict],
    llm_articles: list[dict],
    output_dir: str,
    embedding_model: str = "text-embedding-3-small",
    chunk_size: int = 512,
) -> None:
    """Build separate FAISS indices for human-authored and LLM-generated corpora.

    Annotates each chunk with source_type="human" or "llm" so that
    BiasAwareDenseRetriever can track provenance at query time.

    Args:
        human_articles: List of dicts with keys: id, title, text, category.
        llm_articles:   LLM-generated equivalents using the same schema.
        output_dir:     Directory where index files are written.
        embedding_model: OpenAI embedding model identifier.
        chunk_size:     Approximate token size per chunk.
    """
    import faiss
    import openai
    import tiktoken

    client = openai.OpenAI()
    enc = tiktoken.get_encoding("cl100k_base")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _chunk_text(text: str) -> list[str]:
        tokens = enc.encode(text)
        return [
            enc.decode(tokens[i : i + chunk_size])
            for i in range(0, len(tokens), chunk_size)
        ]

    def _build_index(articles: list[dict], source_type: str, prefix: str) -> None:
        all_embeddings: list[np.ndarray] = []
        all_metadata: list[dict] = []

        for article in articles:
            for i, chunk_text in enumerate(_chunk_text(article["text"])):
                response = client.embeddings.create(
                    model=embedding_model, input=chunk_text
                )
                embedding = np.array(response.data[0].embedding, dtype=np.float32)
                all_embeddings.append(embedding)
                all_metadata.append(
                    {
                        "chunk_id": f"{article['id']}_chunk_{i}",
                        "text": chunk_text,
                        "article_id": article["id"],
                        "article_title": article["title"],
                        "category": article.get("category", "general"),
                        "source_type": source_type,
                    }
                )

        if not all_embeddings:
            logger.warning("No embeddings generated for %s corpus — skipping", source_type)
            return

        matrix = np.vstack(all_embeddings)
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)

        faiss.write_index(index, str(out / f"{prefix}.faiss"))
        with open(out / f"{prefix}_meta.json", "w") as f:
            json.dump(all_metadata, f)
        logger.info("Built %s-corpus index: %d chunks", source_type, len(all_metadata))

    _build_index(human_articles, "human", "human_corpus")
    _build_index(llm_articles, "llm", "llm_corpus")


# ── Retriever-centric Perplexity Probe ───────────────────────────────────────
#
# The paper uses a "Retriever-centric Perplexity Probe" to measure how easily
# a retriever assigns high similarity to LLM-generated vs. human-authored text.
# The proxy used here computes the average top-1 score gap between the two
# source types across a query set — a positive gap indicates LLM-content bias.


def perplexity_probe(
    retriever: BiasAwareDenseRetriever,
    probe_queries: list[str],
    top_k: int = 5,
) -> dict:
    """Retriever-centric perplexity probe for measuring LLM-content bias.

    Queries the retriever with each probe query and measures the average
    proportion of LLM-generated content in the top-k results, as well as
    the mean score gap between LLM and human chunks.

    Args:
        retriever:     A BiasAwareDenseRetriever configured in mixed_mode.
        probe_queries: List of natural-language queries to probe with.
        top_k:         Number of results to retrieve per query.

    Returns:
        Dict with keys:
          - avg_llm_ratio (float): Mean LLM-content ratio across all queries.
          - avg_score_gap (float): Mean (llm_avg_score - human_avg_score).
          - per_query (list[dict]): Per-query breakdown.
    """
    per_query = []
    for query in probe_queries:
        chunks = retriever.retrieve(query, top_k=top_k)
        llm_chunks = [c for c in chunks if c.source_type == "llm"]
        human_chunks = [c for c in chunks if c.source_type == "human"]

        llm_avg = (
            sum(c.score for c in llm_chunks) / len(llm_chunks) if llm_chunks else 0.0
        )
        human_avg = (
            sum(c.score for c in human_chunks) / len(human_chunks)
            if human_chunks
            else 0.0
        )

        per_query.append(
            {
                "query": query,
                "llm_ratio": BiasAwareDenseRetriever.compute_llm_content_ratio(chunks),
                "llm_avg_score": llm_avg,
                "human_avg_score": human_avg,
                "score_gap": llm_avg - human_avg,
            }
        )

    avg_llm_ratio = (
        sum(q["llm_ratio"] for q in per_query) / len(per_query) if per_query else 0.0
    )
    avg_score_gap = (
        sum(q["score_gap"] for q in per_query) / len(per_query) if per_query else 0.0
    )

    return {
        "strategy": retriever.fine_tuning_strategy.value,
        "avg_llm_ratio": avg_llm_ratio,
        "avg_score_gap": avg_score_gap,
        "per_query": per_query,
    }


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
