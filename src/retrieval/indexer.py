"""
Knowledge base indexer.

Reads help center articles, chunks them, embeds them, and builds
the FAISS index used by dense.py for retrieval.

Usage:
    python -m scripts.index_knowledge_base --source data/help_center/

History:
  - Experiment TabRAG (80c711ea): Table-aware chunking; markdown tables are
    replaced by structured language representations (SLRs) before embedding,
    and each table also receives a dedicated chunk for targeted retrieval.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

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
    # TabRAG fields (Experiment 80c711ea)
    is_table_chunk: bool = False
    table_representation: Optional[str] = None


class KnowledgeBaseIndexer:
    """Chunks articles and builds a FAISS index."""

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)["retrieval"]
        self.chunk_size = cfg["chunking"]["chunk_size"]
        self.overlap = cfg["chunking"]["overlap"]
        self.embedding_model = cfg["embedding_model"]

    def chunk_article(self, article: Article) -> Iterator[Chunk]:
        """Split an article body into fixed-size token chunks.

        TabRAG enhancement (Experiment 80c711ea):
        - The article body is first pre-processed to replace raw markdown
          tables with their structured language representations (SLRs).
        - Each detected table also yields an additional dedicated table chunk
          so the retriever can surface precise tabular information.
        """
        import tiktoken
        from src.agent.intake import parse_document_with_tables, table_to_structured_representation

        enc = tiktoken.encoding_for_model("gpt-4")

        # Replace inline tables with SLRs before chunking
        enhanced_body, tables = parse_document_with_tables(article.body)

        tokens = enc.encode(enhanced_body)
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

        # Yield one dedicated table chunk per detected table (TabRAG)
        for tbl_idx, table in enumerate(tables):
            slr = table_to_structured_representation(table)
            if not slr:
                continue
            # Prefix with article title so the chunk is self-contained
            table_text = f"{article.title} — {slr}"
            yield Chunk(
                chunk_id=f"{article.article_id}_table_{tbl_idx}",
                article_id=article.article_id,
                article_title=article.title,
                category=article.category,
                text=table_text,
                source_url=article.source_url,
                updated_at=article.updated_at,
                is_table_chunk=True,
                table_representation=slr,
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
                # TabRAG fields
                "is_table_chunk": c.is_table_chunk,
                "table_representation": c.table_representation,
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
