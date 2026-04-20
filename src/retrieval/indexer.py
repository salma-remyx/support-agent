"""
Knowledge base indexer.

Reads help center articles, chunks them, embeds them, and builds
the FAISS index used by dense.py for retrieval.

History:
  - Experiment 3: Built FAISS index for dense retrieval
  - MMmmMRag: Added semantic-aware heterogeneous graph indexing (MiniRAG)
    alongside the FAISS index. The graph is stored as help_center_graph.json
    and used by graph_indexer.py for topology-enhanced retrieval reranking.

Usage:
    python -m scripts.index_knowledge_base --source data/help_center/
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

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


class KnowledgeBaseIndexer:
    """Chunks articles and builds a FAISS index."""

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)["retrieval"]
        self.chunk_size = cfg["chunking"]["chunk_size"]
        self.overlap = cfg["chunking"]["overlap"]
        self.embedding_model = cfg["embedding_model"]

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
        """Chunk all articles, embed them, write the FAISS index, and build the
        semantic-aware heterogeneous graph index (MiniRAG).

        In addition to the FAISS index (help_center.faiss) and chunk metadata
        (help_center_meta.json), this method now also produces the MiniRAG graph
        (help_center_graph.json) stored in the same output directory.
        """
        import faiss
        import numpy as np
        import openai

        from src.retrieval.graph_indexer import GraphIndexer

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

        # Build FAISS index (inner product for cosine similarity on normalized vectors)
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        # Write FAISS index and chunk metadata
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
            "FAISS index built: %d vectors, written to %s",
            index.ntotal,
            output_dir,
        )

        # ── MiniRAG: build the heterogeneous graph index ──────────────────
        # Pass the normalized embeddings so the graph builder can add
        # SIMILAR edges between semantically close chunk pairs.
        chunk_ids = [c.chunk_id for c in all_chunks]
        chunk_texts = [c.text for c in all_chunks]

        gi = GraphIndexer()
        gi.build_graph(
            chunk_ids=chunk_ids,
            chunk_texts=chunk_texts,
            embeddings=vectors.tolist(),  # already L2-normalized
        )
        gi.save(output_dir)

        logger.info("MiniRAG graph index built and written to %s", output_dir)
