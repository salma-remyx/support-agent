"""
Knowledge base indexer.

Reads help center articles, chunks them, embeds them, and builds
the FAISS index used by dense.py for retrieval.

Retro-li enhancements (Experiment 6):
  - Non-parametric memory regularization: Gaussian noise is added to stored
    embeddings during index construction. This smooths the embedding space,
    improving robustness when incoming queries are noisy or from shifted domains.
  - Regularization parameters are controlled via configs/retrieval.yaml under
    the `retro_li.regularization` key.

Usage:
    python -m scripts.index_knowledge_base --source data/help_center/
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class Article:
    """A help center article."""

    article_id: str
    title: str
    body: str
    category: str
    source_url: str
    updated_at: str


@dataclass
class Chunk:
    """A chunk of an article, ready for embedding."""

    chunk_id: str
    article_id: str
    article_title: str
    category: str
    text: str
    source_url: str
    updated_at: str


def regularize_embeddings(
    vectors: np.ndarray,
    noise_std: float = 0.01,
    normalize: bool = True,
) -> np.ndarray:
    """Apply non-parametric memory regularization to embedding vectors.

    Adds small isotropic Gaussian noise to each stored embedding, smoothing
    the index manifold so that approximate nearest-neighbor search is more
    robust to noisy or domain-shifted query embeddings (Retro-li §3.2).

    Args:
        vectors: Float32 array of shape (N, D) — the raw embeddings.
        noise_std: Standard deviation of the Gaussian noise to add.
        normalize: Re-normalize to unit L2 norm after adding noise so the
                   inner-product index still approximates cosine similarity.

    Returns:
        Regularized float32 array of the same shape.
    """
    import faiss

    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0.0, noise_std, size=vectors.shape).astype(np.float32)
    regularized = vectors + noise
    if normalize:
        faiss.normalize_L2(regularized)
    return regularized


class KnowledgeBaseIndexer:
    """Chunks articles and builds a FAISS index.

    Retro-li regularization is applied during `build_index` when enabled
    in the config, inserting regularized embeddings into the FAISS store.
    """

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            full_cfg = yaml.safe_load(f)
        cfg = full_cfg["retrieval"]
        self.chunk_size = cfg["chunking"]["chunk_size"]
        self.overlap = cfg["chunking"]["overlap"]
        self.embedding_model = cfg["embedding_model"]

        retro_cfg = full_cfg.get("retro_li", {})
        reg_cfg = retro_cfg.get("regularization", {})
        self.regularization_enabled: bool = retro_cfg.get("enabled", False) and reg_cfg.get("enabled", False)
        self.noise_std: float = reg_cfg.get("noise_std", 0.01)
        self.normalize_after_noise: bool = reg_cfg.get("normalize_after_noise", True)

    def chunk_article(self, article: Article) -> Iterator[Chunk]:
        """Split an article body into fixed-size token chunks."""
        import tiktoken

        enc = tiktoken.encoding_for_model("gpt-4")
        tokens = enc.encode(article.body)

        step = max(self.chunk_size - self.overlap, 1)
        chunk_idx = 0

        for start in range(0, len(tokens), step):
            chunk_tokens = tokens[start : start + self.chunk_size]
            text = enc.decode(chunk_tokens)
            yield Chunk(
                chunk_id=f"{article.article_id}_chunk_{chunk_idx}",
                article_id=article.article_id,
                article_title=article.title,
                category=article.category,
                text=text,
                source_url=article.source_url,
                updated_at=article.updated_at,
            )
            chunk_idx += 1

    def build_index(self, articles: list[Article], output_dir: str = "data/indices"):
        """Chunk all articles, embed them, and write the FAISS index."""
        import faiss
        import numpy as np
        import openai

        client = openai.OpenAI()
        all_chunks = []

        for article in articles:
            for chunk in self.chunk_article(article):
                all_chunks.append(chunk)

        logger.info("Chunked %d articles into %d chunks", len(articles), len(all_chunks))

        # Batch embed
        texts = [c.text for c in all_chunks]
        embeddings = []
        batch_size = 100

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.embeddings.create(model=self.embedding_model, input=batch)
            embeddings.extend([d.embedding for d in resp.data])

        vectors = np.array(embeddings, dtype=np.float32)

        # Normalize first, then optionally apply Retro-li non-parametric regularization
        faiss.normalize_L2(vectors)
        if self.regularization_enabled:
            vectors = regularize_embeddings(
                vectors,
                noise_std=self.noise_std,
                normalize=self.normalize_after_noise,
            )
            logger.info(
                "Applied non-parametric memory regularization (noise_std=%.4f)",
                self.noise_std,
            )

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        # Write index and metadata
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        faiss.write_index(index, str(out / "help_center.faiss"))

        metadata = [
            {
                "chunk_id": c.chunk_id,
                "article_id": c.article_id,
                "article_title": c.article_title,
                "category": c.category,
                "text": c.text,
                "source_url": c.source_url,
                "updated_at": c.updated_at,
            }
            for c in all_chunks
        ]

        with open(out / "help_center_meta.json", "w") as f:
            json.dump(metadata, f)

        logger.info(
            "Index built: %d vectors, written to %s",
            index.ntotal,
            output_dir,
        )
