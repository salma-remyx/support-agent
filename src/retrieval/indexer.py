"""
Knowledge base indexer.

Reads help center articles, chunks them, embeds them, and builds
the FAISS index used by dense.py for retrieval.

History:
  - Experiment 3: Initial FAISS index over chunked articles
  - Experiment mmmrag: Added heterogeneous graph indexing (MiniRAG)
    Builds a semantic-aware graph linking text chunks ↔ named entities,
    enabling topology-enhanced retrieval for SLM-compatible RAG.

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


@dataclass
class EntityNode:
    """A named entity extracted from a text chunk.

    MiniRAG: Entities act as lightweight semantic anchors that bridge
    multiple chunks discussing the same concept (Named Entity-Text Chunk
    Unification). This allows retrieval to find relevant chunks even when
    surface-level similarity is low.
    """

    entity_id: str       # e.g. "entity:password_reset"
    text: str            # normalized entity text
    entity_type: str     # e.g. "PRODUCT", "ERROR", "FEATURE", "CONCEPT"
    source_chunks: list[str] = field(default_factory=list)  # chunk_ids


@dataclass
class HeterogeneousGraph:
    """Semantic-aware heterogeneous graph for MiniRAG indexing.

    Nodes:
      - chunk nodes  (type="chunk")
      - entity nodes (type="entity")

    Edges:
      - chunk → entity  (chunk contains this entity)
      - entity → chunk  (entity appears in this chunk)
      - chunk → chunk   (sequential adjacency within same article)

    This structure enables topology-enhanced retrieval: given an initial
    dense-retrieval hit, we can expand to semantically related chunks via
    shared entity hubs.
    """

    # node_id → {"type": "chunk"|"entity", ...metadata}
    nodes: dict[str, dict] = field(default_factory=dict)
    # node_id → list of neighbour node_ids
    adjacency: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    def add_chunk_node(self, chunk: Chunk) -> None:
        node_id = f"chunk:{chunk.chunk_id}"
        self.nodes[node_id] = {
            "type": "chunk",
            "chunk_id": chunk.chunk_id,
            "article_id": chunk.article_id,
            "article_title": chunk.article_title,
            "category": chunk.category,
            "text": chunk.text,
        }

    def add_entity_node(self, entity: EntityNode) -> None:
        self.nodes[entity.entity_id] = {
            "type": "entity",
            "text": entity.text,
            "entity_type": entity.entity_type,
        }

    def add_edge(self, src: str, dst: str) -> None:
        if dst not in self.adjacency[src]:
            self.adjacency[src].append(dst)
        if src not in self.adjacency[dst]:
            self.adjacency[dst].append(src)

    def to_dict(self) -> dict:
        return {
            "nodes": self.nodes,
            "adjacency": dict(self.adjacency),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "HeterogeneousGraph":
        g = cls()
        g.nodes = data["nodes"]
        g.adjacency = defaultdict(list, data["adjacency"])
        return g


# ── Named-entity extraction ────────────────────────────────────────────────────
# Lightweight regex-based NER tailored to support-agent content.
# Handles: product/feature names, HTTP error codes, version strings,
# money amounts, and generic capitalized noun phrases.

_ERROR_CODE_RE = re.compile(
    r"\b(?:ERR(?:OR)?[-_]\w+|HTTP\s*[45]\d{2}|[45]\d{2}\s+(?:error|Error)|"
    r"error\s+code\s*[:\-]?\s*\w+)\b",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?\b")
_MONEY_RE = re.compile(r"\$\d+(?:\.\d{2})?")
_CAPS_PHRASE_RE = re.compile(
    # Two-or-more consecutive capitalized words (likely a proper noun / product name)
    r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b"
)
_SINGLE_CAP_RE = re.compile(
    # Single capitalized word that looks like a product/feature (not sentence start)
    r"(?<!\.\s)(?<!\!\s)(?<!\?\s)(?<=\s)[A-Z][a-z]{2,}\b"
)


def extract_entities(text: str) -> list[tuple[str, str]]:
    """Extract (normalized_text, entity_type) pairs from a text chunk.

    Returns a deduplicated list of entities found via regex patterns.
    No external NLP library is required, keeping the system lightweight
    and compatible with SLM-friendly deployment targets (per MiniRAG goals).
    """
    found: dict[str, str] = {}  # normalized_text → entity_type

    for m in _ERROR_CODE_RE.finditer(text):
        key = m.group().lower().strip()
        found[key] = "ERROR"

    for m in _VERSION_RE.finditer(text):
        key = m.group().lower().strip()
        found[key] = "VERSION"

    for m in _MONEY_RE.finditer(text):
        key = m.group().strip()
        found[key] = "AMOUNT"

    for m in _CAPS_PHRASE_RE.finditer(text):
        key = m.group().lower().strip()
        if len(key) > 3 and key not in found:
            found[key] = "CONCEPT"

    for m in _SINGLE_CAP_RE.finditer(text):
        key = m.group().lower().strip()
        if len(key) > 3 and key not in found:
            found[key] = "CONCEPT"

    return list(found.items())


# ── Indexer ────────────────────────────────────────────────────────────────────

class KnowledgeBaseIndexer:
    """Chunks articles and builds a FAISS index + heterogeneous graph index.

    MiniRAG addition (mmmrag experiment):
      - build_graph_index() constructs the heterogeneous graph alongside the
        FAISS index so topology-enhanced retrieval can be used at query time.
    """

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)["retrieval"]
        self.chunk_size = cfg["chunking"]["chunk_size"]
        self.overlap = cfg["chunking"]["overlap"]
        self.embedding_model = cfg["embedding_model"]
        graph_cfg = cfg.get("graph", {})
        self.graph_enabled = graph_cfg.get("enabled", True)
        self.graph_max_hops = graph_cfg.get("max_hops", 2)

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
        """Chunk all articles, embed them, and write the FAISS index.

        Also calls build_graph_index() when graph indexing is enabled.
        """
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

        # MiniRAG: build heterogeneous graph index
        if self.graph_enabled:
            self.build_graph_index(all_chunks, output_dir)

    def build_graph_index(
        self, chunks: list[Chunk], output_dir: str = "data/indices"
    ) -> HeterogeneousGraph:
        """Build the MiniRAG heterogeneous graph index.

        Implements Named Entity-Text Chunk Unification:
          1. Extract named entities from each chunk.
          2. Create entity nodes in the graph.
          3. Connect each chunk to its entities (and vice-versa).
          4. Connect sequential chunks within the same article.

        The resulting graph is serialised to ``help_center_graph.json``
        so it can be loaded at query time for topology-enhanced retrieval.

        Args:
            chunks: All text chunks from the knowledge base.
            output_dir: Directory where graph JSON will be written.

        Returns:
            The populated HeterogeneousGraph instance.
        """
        graph = HeterogeneousGraph()

        # entity text → EntityNode (deduplication across chunks)
        entity_registry: dict[str, EntityNode] = {}

        # Add all chunk nodes first
        for chunk in chunks:
            graph.add_chunk_node(chunk)

        # Build entity nodes and chunk↔entity edges
        for chunk in chunks:
            chunk_node_id = f"chunk:{chunk.chunk_id}"
            entities = extract_entities(chunk.text)

            for ent_text, ent_type in entities:
                entity_id = f"entity:{re.sub(r'[^a-z0-9]+', '_', ent_text)}"

                if entity_id not in entity_registry:
                    entity_node = EntityNode(
                        entity_id=entity_id,
                        text=ent_text,
                        entity_type=ent_type,
                        source_chunks=[],
                    )
                    entity_registry[entity_id] = entity_node
                    graph.add_entity_node(entity_node)

                entity_registry[entity_id].source_chunks.append(chunk.chunk_id)
                graph.add_edge(chunk_node_id, entity_id)

        # Add sequential adjacency edges within each article
        article_chunks: dict[str, list[str]] = defaultdict(list)
        for chunk in chunks:
            article_chunks[chunk.article_id].append(f"chunk:{chunk.chunk_id}")

        for chunk_ids in article_chunks.values():
            for i in range(len(chunk_ids) - 1):
                graph.add_edge(chunk_ids[i], chunk_ids[i + 1])

        # Update source_chunks lists in entity node metadata
        for entity_id, entity_node in entity_registry.items():
            if entity_id in graph.nodes:
                graph.nodes[entity_id]["source_chunks"] = entity_node.source_chunks

        # Persist graph
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        graph_path = out / "help_center_graph.json"
        with open(graph_path, "w") as f:
            json.dump(graph.to_dict(), f)

        logger.info(
            "Graph index built: %d nodes (%d chunks, %d entities), written to %s",
            len(graph.nodes),
            sum(1 for n in graph.nodes.values() if n["type"] == "chunk"),
            sum(1 for n in graph.nodes.values() if n["type"] == "entity"),
            graph_path,
        )
        return graph
