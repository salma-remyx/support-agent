"""
Knowledge base indexer.

Reads help center articles, chunks them, embeds them, and builds
the FAISS index used by dense.py for retrieval.

Also builds a knowledge graph (LightRAG graph-structured indexing)
alongside the FAISS index, enabling dual-level and graph-vector
hybrid retrieval.

Usage:
    python -m scripts.index_knowledge_base --source data/help_center/

History:
  - Experiment 3: Initial FAISS indexing
  - Experiment 51: LightRAG graph construction and incremental update algorithm
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List

import yaml

from src.retrieval.graph_store import (
    GraphEdge,
    GraphNode,
    GraphStore,
    extract_entities,
)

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


class GraphBuilder:
    """Extracts entities from chunks and builds the LightRAG knowledge graph.

    Nodes represent entities (technical terms, acronyms, concept phrases).
    Edges represent co-occurrence relationships within the same chunk.
    """

    def build_graph(self, chunks: List[Chunk]) -> GraphStore:
        """Build a knowledge graph from a list of chunks.

        For each chunk:
          1. Extract entities using pattern matching.
          2. Add a node per entity (merge duplicates, track frequency).
          3. Add co-occurrence edges between entities that appear together.
        """
        store = GraphStore()

        for chunk in chunks:
            entities = extract_entities(chunk.text)
            node_ids: List[str] = []

            for entity, etype in entities:
                node_id = GraphStore.make_node_id(entity)
                # Use the first 200 chars of the chunk as context/description
                description = chunk.text[:200]
                node = GraphNode(
                    node_id=node_id,
                    entity=entity,
                    entity_type=etype,
                    description=description,
                    chunk_ids=[chunk.chunk_id],
                    article_ids=[chunk.article_id],
                    frequency=1,
                )
                store.add_node(node)
                node_ids.append(node_id)

            # Build co-occurrence edges for every pair in this chunk
            for i, src_id in enumerate(node_ids):
                for tgt_id in node_ids[i + 1 :]:
                    if src_id != tgt_id:
                        edge = GraphEdge(
                            source_id=src_id,
                            target_id=tgt_id,
                            relation="co_occurs_with",
                            weight=1.0,
                            chunk_ids=[chunk.chunk_id],
                        )
                        store.add_edge(edge)

        return store

    def update_graph(
        self, store: GraphStore, new_chunks: List[Chunk]
    ) -> GraphStore:
        """Incrementally add new chunks to an existing graph.

        Implements LightRAG's incremental update algorithm: new articles
        are merged into the graph without requiring a full rebuild.
        """
        delta = self.build_graph(new_chunks)

        for node in delta.nodes.values():
            store.add_node(node)
        for edge in delta.edges.values():
            store.add_edge(edge)

        return store


class KnowledgeBaseIndexer:
    """Chunks articles and builds a FAISS index + LightRAG knowledge graph."""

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

    def build_index(
        self,
        articles: list[Article],
        output_dir: str = "data/indices",
    ) -> None:
        """Chunk all articles, embed them, write FAISS index and knowledge graph."""
        import faiss
        import numpy as np
        import openai

        client = openai.OpenAI()
        all_chunks: List[Chunk] = []

        for article in articles:
            for chunk in self.chunk_article(article):
                all_chunks.append(chunk)

        logger.info(
            "Chunked %d articles into %d chunks", len(articles), len(all_chunks)
        )

        # Batch embed
        texts = [c.text for c in all_chunks]
        embeddings = []
        batch_size = 100

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.embeddings.create(
                model=self.embedding_model, input=batch
            )
            embeddings.extend([d.embedding for d in resp.data])

        vectors = np.array(embeddings, dtype=np.float32)

        # Build FAISS index (inner product for cosine on normalised vectors)
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        # ── LightRAG: build knowledge graph ──────────────────────────
        graph_builder = GraphBuilder()
        graph = graph_builder.build_graph(all_chunks)
        logger.info(
            "Built knowledge graph: %d nodes, %d edges",
            len(graph.nodes),
            len(graph.edges),
        )

        # Write outputs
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

        graph.save(str(out / "help_center_graph.json"))

        logger.info(
            "Index built: %d vectors, graph: %d nodes → %s",
            index.ntotal,
            len(graph),
            output_dir,
        )

    def update_index(
        self,
        new_articles: list[Article],
        index_dir: str = "data/indices",
    ) -> None:
        """Incrementally add new articles to the existing index and graph.

        Implements LightRAG's incremental update algorithm: new chunks are
        embedded and appended to the FAISS index, and the knowledge graph is
        updated without a full rebuild.
        """
        import faiss
        import numpy as np
        import openai

        out = Path(index_dir)
        index_path = out / "help_center.faiss"
        meta_path = out / "help_center_meta.json"
        graph_path = out / "help_center_graph.json"

        if not index_path.exists():
            logger.info(
                "No existing index found; building fresh index for %d articles.",
                len(new_articles),
            )
            self.build_index(new_articles, index_dir)
            return

        # Load existing artefacts
        existing_index = faiss.read_index(str(index_path))
        with open(meta_path) as f:
            existing_metadata = json.load(f)
        existing_graph = (
            GraphStore.load(str(graph_path))
            if graph_path.exists()
            else GraphStore()
        )

        # Chunk new articles
        new_chunks: List[Chunk] = []
        for article in new_articles:
            for chunk in self.chunk_article(article):
                new_chunks.append(chunk)

        if not new_chunks:
            logger.info("No new chunks to add.")
            return

        # Embed new chunks
        client = openai.OpenAI()
        texts = [c.text for c in new_chunks]
        embeddings = []
        for i in range(0, len(texts), 100):
            resp = client.embeddings.create(
                model=self.embedding_model, input=texts[i : i + 100]
            )
            embeddings.extend([d.embedding for d in resp.data])

        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)

        # Append to FAISS index
        existing_index.add(vectors)
        faiss.write_index(existing_index, str(index_path))

        # Append metadata
        for chunk in new_chunks:
            existing_metadata.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "article_id": chunk.article_id,
                    "article_title": chunk.article_title,
                    "category": chunk.category,
                    "text": chunk.text,
                    "source_url": chunk.source_url,
                    "updated_at": chunk.updated_at,
                }
            )
        with open(meta_path, "w") as f:
            json.dump(existing_metadata, f)

        # Incrementally update graph
        graph_builder = GraphBuilder()
        graph_builder.update_graph(existing_graph, new_chunks)
        existing_graph.save(str(graph_path))

        logger.info(
            "Incremental update: +%d chunks, graph now %d nodes",
            len(new_chunks),
            len(existing_graph),
        )
