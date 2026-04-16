"""
Knowledge base indexer.

Reads help center articles, chunks them, embeds them, and builds
the FAISS index used by dense.py for retrieval.

LightRAG extension (Experiment 5 / Liiiiiiight5):
  - Builds a KnowledgeGraph alongside the FAISS index.
  - Supports LocalEmbedder (sentence-transformers) for offline / eval use.

Usage:
    python -m scripts.index_knowledge_base --source data/help_center/
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import yaml

from src.retrieval.graph_indexer import KnowledgeGraph, extract_entities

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


class LocalEmbedder:
    """
    Sentence-transformers embedder for offline/eval use.
    Drop-in replacement for OpenAI embeddings when EMBEDDING_BACKEND=local
    or when no OPENAI_API_KEY is available.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim: int = self.model.get_embedding_dimension() if hasattr(self.model, "get_embedding_dimension") else self.model.get_sentence_embedding_dimension()

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=64,
            show_progress_bar=False,
        )
        return np.array(vecs, dtype=np.float32)


class KnowledgeBaseIndexer:
    """Chunks articles and builds a FAISS index + KnowledgeGraph."""

    def __init__(
        self,
        config_path: str = "configs/retrieval.yaml",
        embedding_backend: Optional[str] = None,
    ):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)["retrieval"]
        self.chunk_size = cfg["chunking"]["chunk_size"]
        self.overlap = cfg["chunking"]["overlap"]
        self.embedding_model = cfg["embedding_model"]

        # Determine embedding backend: explicit arg > env var > config default
        backend = embedding_backend or os.environ.get("EMBEDDING_BACKEND", "openai")
        self._use_local = backend == "local"
        self._local_embedder: Optional[LocalEmbedder] = None

        # Graph config (added by LightRAG experiment)
        graph_cfg = cfg.get("graph", {})
        self.graph_enabled: bool = graph_cfg.get("enabled", True)
        self.graph_max_entities: int = graph_cfg.get("max_entities_per_chunk", 20)

    def _get_local_embedder(self) -> LocalEmbedder:
        if self._local_embedder is None:
            model_name = os.environ.get(
                "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            )
            self._local_embedder = LocalEmbedder(model_name)
        return self._local_embedder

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

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed texts using the configured backend."""
        if self._use_local:
            return self._get_local_embedder().embed_batch(texts)

        import openai

        client = openai.OpenAI()
        embeddings: list[list[float]] = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.embeddings.create(model=self.embedding_model, input=batch)
            embeddings.extend([d.embedding for d in resp.data])
        return np.array(embeddings, dtype=np.float32)

    def build_index(self, articles: list[Article], output_dir: str = "data/indices") -> None:
        """Chunk all articles, embed them, write FAISS index + knowledge graph."""
        import faiss

        all_chunks: list[Chunk] = []
        for article in articles:
            for chunk in self.chunk_article(article):
                all_chunks.append(chunk)

        logger.info("Chunked %d articles into %d chunks", len(articles), len(all_chunks))

        # Embed all chunks
        texts = [c.text for c in all_chunks]
        vectors = self._embed_texts(texts)

        # Build FAISS index (inner product on L2-normalised vectors = cosine)
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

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

        logger.info("FAISS index built: %d vectors → %s", index.ntotal, output_dir)

        # Build knowledge graph
        if self.graph_enabled:
            graph = KnowledgeGraph()
            for chunk in all_chunks:
                entities = extract_entities(chunk.text, max_entities=self.graph_max_entities)
                graph.add_chunk(chunk.chunk_id, entities)

            graph.save(str(out / "knowledge_graph.json"))
            logger.info("Knowledge graph: %s", graph.stats())

    def incremental_update(
        self,
        new_articles: list[Article],
        output_dir: str = "data/indices",
    ) -> None:
        """
        Incrementally add new articles to an existing index + graph.

        LightRAG key feature: avoids full rebuild for new documents.
        """
        import faiss

        out = Path(output_dir)
        index_path = out / "help_center.faiss"
        meta_path = out / "help_center_meta.json"
        graph_path = out / "knowledge_graph.json"

        if not index_path.exists():
            logger.warning("No existing index found; running full build.")
            self.build_index(new_articles, output_dir)
            return

        # Load existing artefacts
        index = faiss.read_index(str(index_path))
        with open(meta_path) as f:
            metadata = json.load(f)

        graph: Optional[KnowledgeGraph] = None
        if self.graph_enabled and graph_path.exists():
            graph = KnowledgeGraph.load(str(graph_path))

        # Process new articles
        new_chunks: list[Chunk] = []
        for article in new_articles:
            for chunk in self.chunk_article(article):
                new_chunks.append(chunk)

        if not new_chunks:
            return

        texts = [c.text for c in new_chunks]
        new_vectors = self._embed_texts(texts)
        faiss.normalize_L2(new_vectors)
        index.add(new_vectors)

        for c in new_chunks:
            metadata.append(
                {
                    "chunk_id": c.chunk_id,
                    "article_id": c.article_id,
                    "article_title": c.article_title,
                    "category": c.category,
                    "text": c.text,
                    "source_url": c.source_url,
                    "updated_at": c.updated_at,
                }
            )

        faiss.write_index(index, str(index_path))
        with open(meta_path, "w") as f:
            json.dump(metadata, f)

        if graph is not None:
            for chunk in new_chunks:
                entities = extract_entities(chunk.text, max_entities=self.graph_max_entities)
                graph.incremental_update(chunk.chunk_id, entities)
            graph.save(str(graph_path))

        logger.info(
            "Incremental update: added %d chunks (index now %d vectors)",
            len(new_chunks),
            index.ntotal,
        )
