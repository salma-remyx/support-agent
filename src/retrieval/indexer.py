"""
Knowledge base indexer.

Reads help center articles, chunks them, embeds them, and builds
the FAISS index used by dense.py for retrieval.

LightRAG additions (Experiment: arxiv:2410.05779):
  - build_graph_index(): builds knowledge graph alongside FAISS index
  - update_index(): incremental update — add/remove articles without full rebuild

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

    def build_graph_index(
        self, articles: list[Article], output_dir: str = "data/indices"
    ) -> None:
        """Chunk articles, build FAISS index, and persist a knowledge graph.

        The knowledge graph captures entity co-occurrences across chunks and
        enables LightRAG's high-level (graph) retrieval path. The graph is
        saved as ``graph.json`` alongside the existing FAISS artefacts.
        """
        from src.retrieval.graph import KnowledgeGraph

        self.build_index(articles, output_dir=output_dir)

        graph = KnowledgeGraph()
        out = Path(output_dir)
        with open(out / "help_center_meta.json") as f:
            metadata = json.load(f)

        for meta in metadata:
            graph.add_chunk(meta["chunk_id"], meta["text"])

        graph_path = out / "help_center_graph.json"
        with open(graph_path, "w") as f:
            json.dump(graph.to_dict(), f)

        logger.info(
            "Graph index built: %d entity nodes, written to %s",
            len(graph.nodes),
            graph_path,
        )

    def update_index(
        self,
        new_articles: list[Article],
        remove_article_ids: list[str] | None = None,
        output_dir: str = "data/indices",
    ) -> None:
        """Incrementally update the FAISS index and knowledge graph.

        Removes stale chunks for *remove_article_ids* and appends new chunks
        for *new_articles* — no full rebuild required.
        """
        import faiss
        import numpy as np
        import openai
        from src.retrieval.graph import KnowledgeGraph

        out = Path(output_dir)
        meta_path = out / "help_center_meta.json"
        index_path = out / "help_center.faiss"
        graph_path = out / "help_center_graph.json"

        if not index_path.exists():
            logger.warning("No existing index found; running full build.")
            self.build_graph_index(new_articles, output_dir=output_dir)
            return

        # Load existing artefacts
        index = faiss.read_index(str(index_path))
        with open(meta_path) as f:
            metadata: list[dict] = json.load(f)
        if graph_path.exists():
            with open(graph_path) as f:
                graph = KnowledgeGraph.from_dict(json.load(f))
        else:
            graph = KnowledgeGraph()
            for m in metadata:
                graph.add_chunk(m["chunk_id"], m["text"])

        # Remove stale articles — FAISS IDMap allows selective removal
        remove_ids = set(remove_article_ids or [])
        if remove_ids:
            surviving_meta = []
            surviving_vecs = []
            for i, m in enumerate(metadata):
                if m["article_id"] in remove_ids:
                    graph.remove_chunk(m["chunk_id"])
                else:
                    surviving_meta.append(m)
                    surviving_vecs.append(i)

            if surviving_vecs:
                # Rebuild index from surviving vectors (FAISS flat index has no delete)
                # Reconstruct all vectors then keep survivors
                all_vecs = np.vstack([
                    index.reconstruct(i).reshape(1, -1) for i in range(index.ntotal)
                ])
                kept = np.array([all_vecs[i] for i in surviving_vecs], dtype=np.float32)
                dim = kept.shape[1]
                new_index = faiss.IndexFlatIP(dim)
                new_index.add(kept)
                index = new_index
            else:
                dim = index.d
                index = faiss.IndexFlatIP(dim)
            metadata = surviving_meta

        # Append new articles
        if new_articles:
            client = openai.OpenAI()
            new_chunks = []
            for article in new_articles:
                for chunk in self.chunk_article(article):
                    new_chunks.append(chunk)

            texts = [c.text for c in new_chunks]
            embeddings = []
            for i in range(0, len(texts), 100):
                resp = client.embeddings.create(
                    model=self.embedding_model, input=texts[i : i + 100]
                )
                embeddings.extend([d.embedding for d in resp.data])

            new_vecs = np.array(embeddings, dtype=np.float32)
            faiss.normalize_L2(new_vecs)
            index.add(new_vecs)

            for chunk in new_chunks:
                m = {
                    "chunk_id": chunk.chunk_id,
                    "article_id": chunk.article_id,
                    "article_title": chunk.article_title,
                    "category": chunk.category,
                    "text": chunk.text,
                    "source_url": chunk.source_url,
                    "updated_at": chunk.updated_at,
                }
                metadata.append(m)
                graph.add_chunk(chunk.chunk_id, chunk.text)

        # Persist updated artefacts
        faiss.write_index(index, str(index_path))
        with open(meta_path, "w") as f:
            json.dump(metadata, f)
        with open(graph_path, "w") as f:
            json.dump(graph.to_dict(), f)

        logger.info(
            "Incremental update complete: %d total vectors, %d graph nodes",
            index.ntotal,
            len(graph.nodes),
        )
