"""
Knowledge base indexer with graph-structured text indexing (LightRAG).

Reads help center articles, chunks them, builds a knowledge graph of
entities/relations, embeds chunks, and writes a FAISS index.

LightRAG key methods implemented here:
  - Graph-Structured Text Indexing: extract entities + relations per chunk,
    build an entity co-occurrence graph stored alongside the FAISS index.
  - Incremental Graph Update Algorithm: add new articles without full rebuild.

Usage:
    python -m scripts.index_knowledge_base --source data/help_center/
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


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


@dataclass
class GraphNode:
    """An entity node in the knowledge graph."""

    name: str
    entity_type: str
    description: str
    chunk_ids: list[str] = field(default_factory=list)
    article_ids: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Match capitalized multi-word phrases as candidate entities
_ENTITY_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)\b")

_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "billing": ["billing", "invoice", "charge", "refund", "payment", "subscription"],
    "technical": ["api", "error", "crash", "integration", "sdk", "endpoint", "bug"],
    "account": ["account", "login", "password", "access", "user", "profile", "auth"],
    "product": ["feature", "dashboard", "export", "report", "settings", "workflow"],
}


def _infer_entity_type(context: str) -> str:
    lower = context.lower()
    for etype, kws in _CATEGORY_KEYWORDS.items():
        if any(kw in lower for kw in kws):
            return etype
    return "concept"


def _extract_entities_from_chunk(chunk: Chunk) -> list[GraphNode]:
    """Extract named entities from a chunk via regex heuristics."""
    seen: set[str] = set()
    entities: list[GraphNode] = []
    for match in _ENTITY_RE.finditer(chunk.text):
        name = match.group(1)
        if name in seen or len(name) < 4:
            continue
        seen.add(name)
        entities.append(
            GraphNode(
                name=name,
                entity_type=_infer_entity_type(chunk.text),
                description=f"Found in: {chunk.article_title}",
                chunk_ids=[chunk.chunk_id],
                article_ids=[chunk.article_id],
            )
        )
    return entities


def _build_graph_from_chunks(chunks: list[Chunk]) -> dict:
    """
    Build a knowledge graph dict from a list of chunks.

    Graph structure:
      nodes: list of node dicts (id, entity_type, description, chunk_ids, article_ids)
      edges: list of edge dicts (source, target, weight, relation_type)
      entity_to_chunks: {entity_name: [chunk_id, ...]}
      chunk_to_entities: {chunk_id: [entity_name, ...]}
    """
    node_map: dict[str, GraphNode] = {}
    chunk_to_entities: dict[str, list[str]] = {}

    for chunk in chunks:
        entities = _extract_entities_from_chunk(chunk)
        names_in_chunk: list[str] = []

        for ent in entities:
            if ent.name not in node_map:
                node_map[ent.name] = ent
            else:
                existing = node_map[ent.name]
                if chunk.chunk_id not in existing.chunk_ids:
                    existing.chunk_ids.append(chunk.chunk_id)
                if chunk.article_id not in existing.article_ids:
                    existing.article_ids.append(chunk.article_id)
            names_in_chunk.append(ent.name)

        chunk_to_entities[chunk.chunk_id] = names_in_chunk

    # Co-occurrence edges between entities sharing a chunk
    edge_weights: dict[tuple[str, str], int] = {}
    for names in chunk_to_entities.values():
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                key = (names[i], names[j])
                edge_weights[key] = edge_weights.get(key, 0) + 1

    nodes = [
        {
            "id": n.name,
            "entity_type": n.entity_type,
            "description": n.description,
            "chunk_ids": n.chunk_ids,
            "article_ids": n.article_ids,
        }
        for n in node_map.values()
    ]
    edges = [
        {
            "source": src,
            "target": tgt,
            "weight": w,
            "relation_type": "co-occurrence",
        }
        for (src, tgt), w in edge_weights.items()
    ]
    entity_to_chunks = {name: node.chunk_ids for name, node in node_map.items()}

    return {
        "nodes": nodes,
        "edges": edges,
        "entity_to_chunks": entity_to_chunks,
        "chunk_to_entities": chunk_to_entities,
    }


def _merge_graphs(existing: dict, new: dict) -> dict:
    """Merge a new graph dict into an existing one in-place and return it."""
    existing_node_ids = {n["id"] for n in existing["nodes"]}

    for node in new.get("nodes", []):
        if node["id"] not in existing_node_ids:
            existing["nodes"].append(node)
            existing_node_ids.add(node["id"])
        else:
            for en in existing["nodes"]:
                if en["id"] == node["id"]:
                    en["chunk_ids"] = list(set(en["chunk_ids"] + node["chunk_ids"]))
                    en["article_ids"] = list(set(en["article_ids"] + node["article_ids"]))
                    break

    existing_edge_keys = {(e["source"], e["target"]) for e in existing["edges"]}
    for edge in new.get("edges", []):
        key = (edge["source"], edge["target"])
        if key not in existing_edge_keys:
            existing["edges"].append(edge)
            existing_edge_keys.add(key)
        else:
            for ee in existing["edges"]:
                if (ee["source"], ee["target"]) == key:
                    ee["weight"] = ee.get("weight", 1) + edge.get("weight", 1)
                    break

    for entity, cids in new.get("entity_to_chunks", {}).items():
        existing["entity_to_chunks"][entity] = list(
            set(existing["entity_to_chunks"].get(entity, []) + cids)
        )

    for cid, entities in new.get("chunk_to_entities", {}).items():
        existing["chunk_to_entities"][cid] = list(
            set(existing["chunk_to_entities"].get(cid, []) + entities)
        )

    return existing


# ---------------------------------------------------------------------------
# Main indexer class
# ---------------------------------------------------------------------------


class KnowledgeBaseIndexer:
    """Chunks articles and builds a FAISS index + knowledge graph (LightRAG)."""

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)["retrieval"]
        self.chunk_size = cfg["chunking"]["chunk_size"]
        self.overlap = cfg["chunking"]["overlap"]
        self.embedding_model = cfg["embedding_model"]
        self.embedding_dim = cfg.get("embedding_dim", 1536)
        graph_cfg = cfg.get("graph", {})
        self.graph_path = graph_cfg.get(
            "graph_path", "data/indices/knowledge_graph.json"
        )
        self.index_path = cfg["index"]["index_path"]
        self.metadata_path = cfg["index"]["metadata_path"]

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
        """
        Chunk all articles, build the knowledge graph, embed, and write FAISS index.

        LightRAG Graph-Structured Text Indexing:
          1. Extract entities from each chunk.
          2. Build entity co-occurrence graph.
          3. Persist graph alongside FAISS index for dual-level retrieval.
        """
        import faiss
        import numpy as np
        import openai

        client = openai.OpenAI()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        all_chunks: list[Chunk] = []
        for article in articles:
            all_chunks.extend(self.chunk_article(article))

        logger.info("Chunked %d articles into %d chunks", len(articles), len(all_chunks))

        # --- Graph construction (LightRAG: Graph-Structured Text Indexing) ---
        graph_data = _build_graph_from_chunks(all_chunks)
        logger.info(
            "Graph: %d nodes, %d edges",
            len(graph_data["nodes"]),
            len(graph_data["edges"]),
        )

        # --- Embed chunks ---
        texts = [c.text for c in all_chunks]
        embeddings: list[list[float]] = []
        for i in range(0, len(texts), 100):
            batch = texts[i : i + 100]
            resp = client.embeddings.create(model=self.embedding_model, input=batch)
            embeddings.extend([d.embedding for d in resp.data])

        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        # --- Write FAISS index ---
        faiss.write_index(index, str(out / Path(self.index_path).name))

        # Metadata includes graph-enhanced entity annotations
        c2e = graph_data["chunk_to_entities"]
        metadata = [
            {
                "chunk_id": c.chunk_id,
                "article_id": c.article_id,
                "article_title": c.article_title,
                "category": c.category,
                "text": c.text,
                "source_url": c.source_url,
                "updated_at": c.updated_at,
                "entities": c2e.get(c.chunk_id, []),
            }
            for c in all_chunks
        ]
        with open(out / Path(self.metadata_path).name, "w") as f:
            json.dump(metadata, f)

        # --- Write knowledge graph ---
        with open(out / Path(self.graph_path).name, "w") as f:
            json.dump(graph_data, f)

        logger.info(
            "Index built: %d vectors, written to %s",
            index.ntotal,
            output_dir,
        )

    def incremental_update(
        self, new_articles: list[Article], output_dir: str = "data/indices"
    ) -> None:
        """
        Incrementally add new articles without rebuilding the full index.

        LightRAG Incremental Graph Update Algorithm:
          1. Load existing FAISS index, metadata, and graph.
          2. Skip articles already indexed.
          3. Chunk, graph-build, and embed only the new articles.
          4. Add new vectors to the existing FAISS index.
          5. Merge new graph data into the existing graph.
          6. Persist updated index, metadata, and graph.
        """
        import faiss
        import numpy as np
        import openai

        client = openai.OpenAI()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        index_file = out / Path(self.index_path).name
        meta_file = out / Path(self.metadata_path).name
        graph_file = out / Path(self.graph_path).name

        # Load existing state
        if index_file.exists():
            index = faiss.read_index(str(index_file))
            with open(meta_file) as f:
                metadata: list[dict] = json.load(f)
        else:
            index = faiss.IndexFlatIP(self.embedding_dim)
            metadata = []

        if graph_file.exists():
            with open(graph_file) as f:
                graph_data: dict = json.load(f)
        else:
            graph_data = {
                "nodes": [],
                "edges": [],
                "entity_to_chunks": {},
                "chunk_to_entities": {},
            }

        # Deduplicate: only process articles not yet indexed
        existing_article_ids = {m["article_id"] for m in metadata}
        articles_to_add = [
            a for a in new_articles if a.article_id not in existing_article_ids
        ]
        if not articles_to_add:
            logger.info("Incremental update: no new articles to add")
            return

        # Chunk + build sub-graph for new articles
        new_chunks: list[Chunk] = []
        for article in articles_to_add:
            new_chunks.extend(self.chunk_article(article))

        new_graph = _build_graph_from_chunks(new_chunks)
        graph_data = _merge_graphs(graph_data, new_graph)

        # Embed new chunks
        texts = [c.text for c in new_chunks]
        new_embeddings: list[list[float]] = []
        for i in range(0, len(texts), 100):
            batch = texts[i : i + 100]
            resp = client.embeddings.create(model=self.embedding_model, input=batch)
            new_embeddings.extend([d.embedding for d in resp.data])

        vectors = np.array(new_embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        index.add(vectors)

        c2e = graph_data["chunk_to_entities"]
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
                    "entities": c2e.get(c.chunk_id, []),
                }
            )

        # Persist updated state
        faiss.write_index(index, str(index_file))
        with open(meta_file, "w") as f:
            json.dump(metadata, f)
        with open(graph_file, "w") as f:
            json.dump(graph_data, f)

        logger.info(
            "Incremental update: added %d articles (%d new chunks)",
            len(articles_to_add),
            len(new_chunks),
        )
