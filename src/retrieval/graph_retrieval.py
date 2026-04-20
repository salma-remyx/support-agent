"""
MiniRAG: Semantic-aware heterogeneous graph retrieval.

Implements the core ideas from MiniRAG (arXiv 2501.06713):
  - Heterogeneous graph indexing: unified graph of text chunks and named entities
  - Named entity-text chunk unification: edges between entity nodes and chunk nodes
  - Topology-enhanced retrieval: graph traversal to find relevant chunks

Graph structure (bipartite):
  Nodes:
    - ChunkNode (text chunk from knowledge base)
    - EntityNode (named entity extracted from chunk text)
  Edges:
    - CHUNK_HAS_ENTITY: chunk -> entity (entity appears in chunk)
    - ENTITY_CO_OCCURS: entity -> entity (both appear in same chunk)

History:
  - Experiment: MiniRAG heterogeneous graph retrieval
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Entity extraction patterns ────────────────────────────────────────────────

# Capitalized multi-word phrases (product names, proper nouns)
_CAPITALIZED_PHRASE_RE = re.compile(
    r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)+\b"
)
# Version numbers
_VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?\b")
# Technical acronyms and product terms
_TECH_TERM_RE = re.compile(
    r"\b(?:API|SDK|OAuth|SSO|2FA|MFA|JWT|SSL|TLS|HTTPS?|UI|UX|JSON|CSV|PDF|"
    r"SAML|LDAP|REST|GraphQL|webhook|CLI|IDE|SLA|SLO|KPI|ROI)\b",
    re.IGNORECASE,
)
# Error codes / numeric codes
_ERROR_CODE_RE = re.compile(
    r"\b(?:error|err|code|status)[_\s-]?\d{3,}\b", re.IGNORECASE
)
# Domain-specific support terms
_DOMAIN_TERM_RE = re.compile(
    r"\b(?:subscription|invoice|refund|billing|payment|charge|credit|debit|"
    r"upgrade|downgrade|cancel|renewal|trial|license|account|password|login|"
    r"logout|2fa|mfa|authentication|authorization|permission|role|admin|"
    r"export|import|integration|sync|backup|restore|dashboard|widget|"
    r"notification|alert|webhook|deployment|instance|cluster|node|"
    r"quota|limit|throttle|rate\s+limit|timeout|latency)\b",
    re.IGNORECASE,
)


def extract_entities(text: str) -> list[tuple[str, str]]:
    """Extract named entities from text as (entity_text, entity_type) pairs.

    Uses lightweight pattern matching — no heavy NLP dependencies.
    Returns deduplicated entities, normalized to lowercase.

    Args:
        text: Raw text to extract entities from.

    Returns:
        List of (entity_text, entity_type) tuples.
    """
    found: dict[str, str] = {}  # normalized_text -> entity_type

    def _add(raw: str, etype: str) -> None:
        key = raw.strip().lower()
        if len(key) >= 2 and key not in found:
            found[key] = etype

    for m in _CAPITALIZED_PHRASE_RE.finditer(text):
        _add(m.group(), "PROPER_NOUN")

    for m in _VERSION_RE.finditer(text):
        _add(m.group(), "VERSION")

    for m in _TECH_TERM_RE.finditer(text):
        _add(m.group(), "TECH_TERM")

    for m in _ERROR_CODE_RE.finditer(text):
        _add(m.group(), "ERROR_CODE")

    for m in _DOMAIN_TERM_RE.finditer(text):
        _add(m.group(), "DOMAIN_TERM")

    return list(found.items())


# ── Graph data structures ─────────────────────────────────────────────────────


@dataclass
class EntityNode:
    """A named entity node in the heterogeneous graph."""

    entity_id: str
    text: str         # normalized (lowercase)
    entity_type: str  # PROPER_NOUN, VERSION, TECH_TERM, ERROR_CODE, DOMAIN_TERM
    chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "text": self.text,
            "entity_type": self.entity_type,
            "chunk_ids": self.chunk_ids,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EntityNode":
        return cls(
            entity_id=d["entity_id"],
            text=d["text"],
            entity_type=d["entity_type"],
            chunk_ids=d.get("chunk_ids", []),
        )


@dataclass
class ChunkNode:
    """A text chunk node in the heterogeneous graph."""

    chunk_id: str
    text: str
    article_id: str
    article_title: str
    category: str
    source_url: str
    updated_at: str
    entity_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "article_id": self.article_id,
            "article_title": self.article_title,
            "category": self.category,
            "source_url": self.source_url,
            "updated_at": self.updated_at,
            "entity_ids": self.entity_ids,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChunkNode":
        return cls(
            chunk_id=d["chunk_id"],
            text=d["text"],
            article_id=d["article_id"],
            article_title=d["article_title"],
            category=d.get("category", "general"),
            source_url=d.get("source_url", ""),
            updated_at=d.get("updated_at", ""),
            entity_ids=d.get("entity_ids", []),
        )


@dataclass
class HeterogeneousGraph:
    """Bipartite graph of chunk nodes and entity nodes.

    This is the core data structure from MiniRAG's heterogeneous graph indexing.
    Chunks and entities are unified into a single graph for topology-enhanced retrieval.
    """

    chunks: dict[str, ChunkNode] = field(default_factory=dict)
    entities: dict[str, EntityNode] = field(default_factory=dict)
    # Inverted index: entity_text -> entity_id for fast query-time lookup
    entity_text_index: dict[str, str] = field(default_factory=dict)

    def add_chunk(self, chunk: ChunkNode) -> None:
        self.chunks[chunk.chunk_id] = chunk

    def add_entity(self, entity: EntityNode) -> None:
        self.entities[entity.entity_id] = entity
        self.entity_text_index[entity.text] = entity.entity_id

    def link(self, chunk_id: str, entity_id: str) -> None:
        """Create bidirectional edge between chunk and entity."""
        if chunk_id in self.chunks and entity_id in self.entities:
            chunk = self.chunks[chunk_id]
            entity = self.entities[entity_id]
            if entity_id not in chunk.entity_ids:
                chunk.entity_ids.append(entity_id)
            if chunk_id not in entity.chunk_ids:
                entity.chunk_ids.append(chunk_id)

    def save(self, path: str) -> None:
        """Serialize graph to JSON."""
        data = {
            "chunks": {k: v.to_dict() for k, v in self.chunks.items()},
            "entities": {k: v.to_dict() for k, v in self.entities.items()},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f)
        logger.info(
            "Graph saved: %d chunks, %d entities -> %s",
            len(self.chunks),
            len(self.entities),
            path,
        )

    @classmethod
    def load(cls, path: str) -> "HeterogeneousGraph":
        """Deserialize graph from JSON."""
        with open(path) as f:
            data = json.load(f)

        graph = cls()
        for chunk_dict in data["chunks"].values():
            graph.chunks[chunk_dict["chunk_id"]] = ChunkNode.from_dict(chunk_dict)
        for entity_dict in data["entities"].values():
            entity = EntityNode.from_dict(entity_dict)
            graph.entities[entity.entity_id] = entity
            graph.entity_text_index[entity.text] = entity.entity_id

        logger.info(
            "Graph loaded: %d chunks, %d entities from %s",
            len(graph.chunks),
            len(graph.entities),
            path,
        )
        return graph


# ── Graph builder ─────────────────────────────────────────────────────────────


def build_graph_from_chunks(chunks: list[dict]) -> HeterogeneousGraph:
    """Build a heterogeneous graph from a list of chunk metadata dicts.

    Each chunk dict should have keys: chunk_id, text, article_id,
    article_title, category, source_url, updated_at.

    Args:
        chunks: List of chunk metadata dicts (e.g., from help_center_meta.json).

    Returns:
        Populated HeterogeneousGraph.
    """
    graph = HeterogeneousGraph()
    entity_counter: dict[str, int] = {}  # entity_text -> incrementing id

    for chunk_dict in chunks:
        chunk_node = ChunkNode.from_dict(chunk_dict)
        graph.add_chunk(chunk_node)

        # Extract entities from this chunk
        entities = extract_entities(chunk_dict["text"])

        for entity_text, entity_type in entities:
            # Reuse existing entity node or create new one
            if entity_text in graph.entity_text_index:
                entity_id = graph.entity_text_index[entity_text]
            else:
                count = entity_counter.get(entity_type, 0)
                entity_id = f"{entity_type.lower()}_{count}"
                entity_counter[entity_type] = count + 1
                entity_node = EntityNode(
                    entity_id=entity_id,
                    text=entity_text,
                    entity_type=entity_type,
                )
                graph.add_entity(entity_node)

            graph.link(chunk_dict["chunk_id"], entity_id)

    logger.info(
        "Built graph: %d chunks, %d entities, avg %.1f entities/chunk",
        len(graph.chunks),
        len(graph.entities),
        sum(len(c.entity_ids) for c in graph.chunks.values()) / max(len(graph.chunks), 1),
    )
    return graph


# ── Topology-enhanced retrieval ───────────────────────────────────────────────


@dataclass
class GraphRetrievedChunk:
    """A chunk retrieved via graph-based topology traversal."""

    chunk_id: str
    text: str
    score: float           # topology-enhanced score
    entity_score: float    # fraction of query entities matched
    article_id: str
    article_title: str
    category: str
    matched_entities: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class GraphRetriever:
    """Topology-enhanced retrieval over the heterogeneous graph.

    Implements MiniRAG's query algorithm:
      1. Extract entities from query
      2. Find matching entity nodes in the graph (via text index)
      3. Collect candidate chunks connected to matched entities
      4. Score chunks by entity coverage (# matched / # query entities)
      5. Return top-k chunks sorted by score
    """

    def __init__(self, graph_path: str = "data/indices/help_center_graph.json"):
        self.graph_path = graph_path
        self.graph: Optional[HeterogeneousGraph] = None

    def load_graph(self) -> None:
        if not Path(self.graph_path).exists():
            raise FileNotFoundError(
                f"Graph index not found at {self.graph_path}. "
                "Run `python -m scripts.index_knowledge_base` with graph indexing enabled."
            )
        self.graph = HeterogeneousGraph.load(self.graph_path)

    def _match_query_entities(
        self, query_entities: list[tuple[str, str]]
    ) -> list[str]:
        """Find entity IDs in the graph that match query entities.

        Uses exact and substring matching against the entity text index.

        Args:
            query_entities: List of (entity_text, entity_type) from query.

        Returns:
            List of matched entity_ids.
        """
        if self.graph is None:
            return []

        matched_ids: list[str] = []
        query_texts = [text for text, _ in query_entities]

        for query_text in query_texts:
            # Exact match
            if query_text in self.graph.entity_text_index:
                matched_ids.append(self.graph.entity_text_index[query_text])
                continue
            # Substring match: find graph entities that contain query term
            for entity_text, entity_id in self.graph.entity_text_index.items():
                if query_text in entity_text or entity_text in query_text:
                    matched_ids.append(entity_id)
                    break

        return list(set(matched_ids))

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[GraphRetrievedChunk]:
        """Retrieve chunks using topology-enhanced graph traversal.

        Args:
            query: The customer's (preprocessed) message text.
            top_k: Maximum number of results to return.
            min_score: Minimum entity coverage score to include a chunk.

        Returns:
            List of GraphRetrievedChunk sorted by score (descending).
        """
        if self.graph is None:
            self.load_graph()

        # Step 1: extract entities from query
        query_entities = extract_entities(query)
        if not query_entities:
            # No entities found — fall back to returning empty list
            # (caller should fall back to dense retrieval)
            logger.debug("No entities extracted from query; graph retrieval skipped")
            return []

        # Step 2: find matching entity nodes
        matched_entity_ids = self._match_query_entities(query_entities)
        if not matched_entity_ids:
            logger.debug("No matching entities in graph for query")
            return []

        matched_entity_texts = [
            self.graph.entities[eid].text
            for eid in matched_entity_ids
            if eid in self.graph.entities
        ]

        # Step 3: collect candidate chunks via graph traversal
        chunk_entity_hits: dict[str, list[str]] = {}  # chunk_id -> [matched entity texts]
        for entity_id in matched_entity_ids:
            if entity_id not in self.graph.entities:
                continue
            entity_node = self.graph.entities[entity_id]
            for chunk_id in entity_node.chunk_ids:
                if chunk_id not in chunk_entity_hits:
                    chunk_entity_hits[chunk_id] = []
                chunk_entity_hits[chunk_id].append(entity_node.text)

        # Step 4: score chunks by entity coverage
        n_query_entities = len(query_entities)
        results: list[GraphRetrievedChunk] = []

        for chunk_id, matched_texts in chunk_entity_hits.items():
            if chunk_id not in self.graph.chunks:
                continue

            chunk_node = self.graph.chunks[chunk_id]
            entity_score = len(set(matched_texts)) / n_query_entities
            # Topology bonus: chunks with more entity connections rank higher
            topology_bonus = min(len(chunk_node.entity_ids) / 20.0, 0.1)
            score = entity_score + topology_bonus

            if score < min_score:
                continue

            results.append(
                GraphRetrievedChunk(
                    chunk_id=chunk_id,
                    text=chunk_node.text,
                    score=score,
                    entity_score=entity_score,
                    article_id=chunk_node.article_id,
                    article_title=chunk_node.article_title,
                    category=chunk_node.category,
                    matched_entities=list(set(matched_texts)),
                    metadata={
                        "source": chunk_node.source_url,
                        "updated_at": chunk_node.updated_at,
                        "retrieval_method": "graph",
                    },
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        results = results[:top_k]

        logger.info(
            "Graph retrieval: %d query entities, %d matched, %d candidate chunks, %d returned",
            n_query_entities,
            len(matched_entity_ids),
            len(chunk_entity_hits),
            len(results),
        )
        return results


# ── Module-level convenience ──────────────────────────────────────────────────

_graph_retriever: Optional[GraphRetriever] = None


def get_graph_retriever(
    graph_path: str = "data/indices/help_center_graph.json",
) -> GraphRetriever:
    """Get or create the singleton graph retriever instance."""
    global _graph_retriever
    if _graph_retriever is None:
        _graph_retriever = GraphRetriever(graph_path=graph_path)
    return _graph_retriever


def graph_retrieve_context(
    query: str,
    top_k: int = 5,
    graph_path: str = "data/indices/help_center_graph.json",
) -> list[GraphRetrievedChunk]:
    """Convenience function: retrieve via graph for a given query."""
    retriever = get_graph_retriever(graph_path=graph_path)
    return retriever.retrieve(query, top_k=top_k)
