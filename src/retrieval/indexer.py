"""
Knowledge base indexer.

Reads help center articles, chunks them, embeds them, and builds
the FAISS index used by dense.py for retrieval.

Also builds the MiniRAG heterogeneous graph index used by graph_retrieval.py
for topology-enhanced retrieval (arXiv 2501.06713).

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

        # Build FAISS index (inner product for cosine similarity on normalized vectors)
        faiss.normalize_L2(vectors)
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


class GraphKnowledgeBaseIndexer(KnowledgeBaseIndexer):
    """Extends KnowledgeBaseIndexer to also build a MiniRAG heterogeneous graph.

    In addition to the FAISS vector index, this indexer constructs a bipartite
    graph of text chunks and named entities (MiniRAG arXiv 2501.06713).
    The graph is used by GraphRetriever for topology-enhanced retrieval.
    """

    def build_index(self, articles: list[Article], output_dir: str = "data/indices"):
        """Build both FAISS index and heterogeneous graph index.

        Calls the parent build_index() for FAISS, then builds the graph
        from the same chunks and saves it to disk.
        """
        from src.retrieval.graph_retrieval import build_graph_from_chunks

        # Build FAISS index (parent class)
        super().build_index(articles, output_dir)

        # Re-chunk articles to build graph (same chunks as used in FAISS index)
        all_chunks = []
        for article in articles:
            for chunk in self.chunk_article(article):
                all_chunks.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                        "article_id": chunk.article_id,
                        "article_title": chunk.article_title,
                        "category": chunk.category,
                        "source_url": chunk.source_url,
                        "updated_at": chunk.updated_at,
                    }
                )

        # Build heterogeneous graph
        graph = build_graph_from_chunks(all_chunks)

        # Save graph
        graph_path = str(Path(output_dir) / "help_center_graph.json")
        graph.save(graph_path)

        logger.info("Graph index built and saved to %s", graph_path)
