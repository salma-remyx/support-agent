"""
Knowledge base indexer.

Reads help center articles, chunks them, embeds them, and builds
the FAISS index used by dense.py for retrieval.

History:
  - Experiment 3: Basic chunking + FAISS index
  - MRAGv3: Added HeterogeneousGraphIndexer for semantic-aware graph indexing
    (MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation,
     arXiv:2501.06713v3)

Usage:
    python -m scripts.index_knowledge_base --source data/help_center/
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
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


# ── MRAGv3: Heterogeneous graph structures ────────────────────────────────────


@dataclass
class GraphNode:
    """A node in the heterogeneous knowledge graph.

    Two node types are used per MiniRAG:
    - "chunk": a text chunk from the knowledge base
    - "entity": a named entity extracted from chunk text
    """

    node_id: str
    node_type: str  # "chunk" or "entity"
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class GraphEdge:
    """A directed edge in the heterogeneous graph."""

    source: str
    target: str
    edge_type: str  # "chunk_contains_entity", "entity_in_chunk", "chunk_shares_entity"
    weight: float = 1.0


# Regex patterns for lightweight entity extraction (no heavy NLP deps)
_CAPITALIZED_PHRASE_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_TECH_TERM_RE = re.compile(r"`([^`]+)`|\"([A-Z][^\"]+)\"")
_ERROR_CODE_RE = re.compile(r"\b(?:Error|Exception|Code)\s+[A-Z0-9_]{2,}\b", re.IGNORECASE)
_VERSION_RE = re.compile(r"\bv\d+\.\d+(?:\.\d+)?\b")


def extract_entities(text: str) -> list[str]:
    """Extract named entities from text using lightweight heuristics.

    Extracts:
    - Multi-word capitalized phrases (proper nouns)
    - Acronyms (2-6 uppercase letters)
    - Quoted technical terms
    - Error codes and version numbers

    Args:
        text: Raw text to extract entities from.

    Returns:
        Deduplicated list of entity strings (lowercased for consistency).
    """
    entities: set[str] = set()

    for match in _CAPITALIZED_PHRASE_RE.finditer(text):
        entities.add(match.group(0).lower())

    for match in _ACRONYM_RE.finditer(text):
        # Skip all-caps words that are likely sentence starters or common words
        word = match.group(0)
        if len(word) >= 2 and word not in {"I", "A"}:
            entities.add(word.lower())

    for match in _TECH_TERM_RE.finditer(text):
        term = match.group(1) or match.group(2)
        if term and len(term) > 2:
            entities.add(term.lower())

    for match in _ERROR_CODE_RE.finditer(text):
        entities.add(match.group(0).lower())

    for match in _VERSION_RE.finditer(text):
        entities.add(match.group(0).lower())

    return list(entities)


class HeterogeneousGraphIndexer:
    """Semantic-aware heterogeneous graph indexer from MiniRAG (arXiv:2501.06713v3).

    Builds a heterogeneous knowledge graph with two node types:
    - Chunk nodes: text chunks from help center articles
    - Entity nodes: named entities extracted from chunks

    And three edge types:
    - chunk_contains_entity: directed chunk -> entity edge
    - entity_in_chunk: directed entity -> chunk edge (reverse)
    - chunk_shares_entity: undirected chunk-chunk edges via shared entities

    The graph enables topology-enhanced retrieval by expanding search
    from dense retrieval seeds through shared-entity connections.
    """

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        graph_cfg = cfg.get("graph", {})
        self.max_entity_per_chunk = graph_cfg.get("max_entities_per_chunk", 20)
        self.min_entity_freq = graph_cfg.get("min_entity_freq", 1)

        # Graph storage
        self.nodes: dict[str, GraphNode] = {}
        self.adjacency: dict[str, list[GraphEdge]] = defaultdict(list)
        self.entity_to_chunks: dict[str, list[str]] = defaultdict(list)
        self.chunk_to_entities: dict[str, list[str]] = defaultdict(list)

    def _add_node(self, node: GraphNode) -> None:
        self.nodes[node.node_id] = node

    def _add_edge(self, edge: GraphEdge) -> None:
        self.adjacency[edge.source].append(edge)

    def build_graph(self, chunks: list[Chunk]) -> None:
        """Build the heterogeneous graph from a list of chunks.

        Algorithm (MiniRAG §3.2):
        1. Create chunk nodes for all text chunks
        2. Extract entities from each chunk
        3. Create entity nodes (deduplicated across chunks)
        4. Create chunk<->entity edges
        5. Create chunk<->chunk edges for chunks sharing entities
        """
        self.nodes.clear()
        self.adjacency.clear()
        self.entity_to_chunks.clear()
        self.chunk_to_entities.clear()

        # Count entity frequency across all chunks for filtering
        entity_freq: dict[str, int] = defaultdict(int)
        chunk_entities: dict[str, list[str]] = {}

        for chunk in chunks:
            ents = extract_entities(chunk.text)[: self.max_entity_per_chunk]
            chunk_entities[chunk.chunk_id] = ents
            for e in ents:
                entity_freq[e] += 1

        # Step 1: Add chunk nodes
        for chunk in chunks:
            node = GraphNode(
                node_id=f"chunk:{chunk.chunk_id}",
                node_type="chunk",
                content=chunk.text,
                metadata={
                    "chunk_id": chunk.chunk_id,
                    "article_id": chunk.article_id,
                    "article_title": chunk.article_title,
                    "category": chunk.category,
                    "source_url": chunk.source_url,
                    "updated_at": chunk.updated_at,
                },
            )
            self._add_node(node)

        # Step 2-4: Add entity nodes and chunk<->entity edges
        for chunk in chunks:
            cid = f"chunk:{chunk.chunk_id}"
            for entity in chunk_entities[chunk.chunk_id]:
                if entity_freq[entity] < self.min_entity_freq:
                    continue

                eid = f"entity:{entity}"
                if eid not in self.nodes:
                    self._add_node(
                        GraphNode(
                            node_id=eid,
                            node_type="entity",
                            content=entity,
                        )
                    )

                # chunk -> entity
                self._add_edge(GraphEdge(cid, eid, "chunk_contains_entity", weight=1.0))
                # entity -> chunk
                self._add_edge(GraphEdge(eid, cid, "entity_in_chunk", weight=1.0))

                self.entity_to_chunks[entity].append(chunk.chunk_id)
                self.chunk_to_entities[chunk.chunk_id].append(entity)

        # Step 5: chunk<->chunk edges via Jaccard similarity on shared entities
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        for i, cid_a in enumerate(chunk_ids):
            ents_a = set(chunk_entities.get(cid_a, []))
            if not ents_a:
                continue
            for cid_b in chunk_ids[i + 1 :]:
                ents_b = set(chunk_entities.get(cid_b, []))
                if not ents_b:
                    continue
                intersection = ents_a & ents_b
                if not intersection:
                    continue
                jaccard = len(intersection) / len(ents_a | ents_b)
                if jaccard > 0:
                    nid_a = f"chunk:{cid_a}"
                    nid_b = f"chunk:{cid_b}"
                    self._add_edge(
                        GraphEdge(nid_a, nid_b, "chunk_shares_entity", weight=jaccard)
                    )
                    self._add_edge(
                        GraphEdge(nid_b, nid_a, "chunk_shares_entity", weight=jaccard)
                    )

        logger.info(
            "Graph built: %d nodes (%d chunks, %d entities), %d edges",
            len(self.nodes),
            sum(1 for n in self.nodes.values() if n.node_type == "chunk"),
            sum(1 for n in self.nodes.values() if n.node_type == "entity"),
            sum(len(v) for v in self.adjacency.values()),
        )

    def get_neighbors(
        self, node_id: str, edge_types: list[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return (neighbor_id, weight) pairs for a node, optionally filtered by edge type."""
        edges = self.adjacency.get(node_id, [])
        if edge_types:
            edges = [e for e in edges if e.edge_type in edge_types]
        return [(e.target, e.weight) for e in edges]

    def save(self, output_dir: str) -> None:
        """Persist graph to JSON files."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        nodes_data = {
            nid: {
                "node_type": n.node_type,
                "content": n.content,
                "metadata": n.metadata,
            }
            for nid, n in self.nodes.items()
        }
        adj_data = {
            src: [
                {"target": e.target, "edge_type": e.edge_type, "weight": e.weight}
                for e in edges
            ]
            for src, edges in self.adjacency.items()
        }
        index_data = {
            "entity_to_chunks": dict(self.entity_to_chunks),
            "chunk_to_entities": dict(self.chunk_to_entities),
        }

        with open(out / "graph_nodes.json", "w") as f:
            json.dump(nodes_data, f)
        with open(out / "graph_edges.json", "w") as f:
            json.dump(adj_data, f)
        with open(out / "graph_index.json", "w") as f:
            json.dump(index_data, f)

        logger.info("Graph saved to %s", output_dir)

    def load(self, index_dir: str) -> None:
        """Load graph from JSON files."""
        d = Path(index_dir)

        with open(d / "graph_nodes.json") as f:
            nodes_data = json.load(f)
        with open(d / "graph_edges.json") as f:
            adj_data = json.load(f)
        with open(d / "graph_index.json") as f:
            index_data = json.load(f)

        self.nodes = {
            nid: GraphNode(
                node_id=nid,
                node_type=v["node_type"],
                content=v["content"],
                metadata=v.get("metadata", {}),
            )
            for nid, v in nodes_data.items()
        }
        self.adjacency = defaultdict(list)
        for src, edges in adj_data.items():
            for e in edges:
                self.adjacency[src].append(
                    GraphEdge(src, e["target"], e["edge_type"], e["weight"])
                )
        self.entity_to_chunks = defaultdict(list, index_data.get("entity_to_chunks", {}))
        self.chunk_to_entities = defaultdict(list, index_data.get("chunk_to_entities", {}))

        logger.info("Graph loaded: %d nodes from %s", len(self.nodes), index_dir)


# ── Original KnowledgeBaseIndexer (Experiment 3) ─────────────────────────────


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
