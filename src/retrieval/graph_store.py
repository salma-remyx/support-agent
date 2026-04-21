"""
Knowledge graph store for LightRAG graph-structured retrieval.

Implements the graph data structures described in:
  LightRAG: Simple and Fast Retrieval-Augmented Generation (arXiv:2410.05779)

Nodes represent entities/concepts extracted from help center articles.
Edges represent co-occurrence relationships between entities within the same chunk.

History:
  - Experiment 51: LightRAG graph-structured indexing and dual-level retrieval
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class GraphNode:
    """A node in the knowledge graph representing an entity or concept."""

    node_id: str
    entity: str
    entity_type: str   # "technical", "concept", "acronym"
    description: str   # Context snippet from first occurrence
    chunk_ids: List[str] = field(default_factory=list)
    article_ids: List[str] = field(default_factory=list)
    frequency: int = 1

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "entity": self.entity,
            "entity_type": self.entity_type,
            "description": self.description,
            "chunk_ids": self.chunk_ids,
            "article_ids": self.article_ids,
            "frequency": self.frequency,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GraphNode":
        return cls(**data)


@dataclass
class GraphEdge:
    """An undirected edge representing co-occurrence between two entities."""

    source_id: str
    target_id: str
    relation: str   # e.g. "co_occurs_with"
    weight: float = 1.0
    chunk_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation": self.relation,
            "weight": self.weight,
            "chunk_ids": self.chunk_ids,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GraphEdge":
        return cls(**data)


# Patterns for entity extraction
_CAMEL_CASE = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b")
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")
_TITLE_PHRASE = re.compile(r"\b(?:[A-Z][a-z]{2,}\s+){1,2}[A-Z][a-z]{2,}\b")
_SKIP_WORDS = {
    "The", "This", "That", "These", "Those", "When", "Where", "What",
    "How", "Why", "Who", "For", "But", "And", "Or", "Not", "Are", "Was",
    "Were", "Has", "Have", "Had", "Will", "Can", "May", "Should",
}
_SKIP_ACRONYMS = {"I", "A", "OK", "AM", "PM", "THE", "AND", "OR", "IF", "IN", "OF"}


def extract_entities(text: str) -> List[Tuple[str, str]]:
    """Extract (entity_text, entity_type) pairs from text using pattern matching.

    Recognises:
      - CamelCase technical terms (e.g. ``PasswordReset``)
      - ALLCAPS acronyms (e.g. ``API``, ``SSO``)
      - Title Case concept phrases (e.g. ``Knowledge Base``)
    """
    entities: List[Tuple[str, str]] = []

    for m in _CAMEL_CASE.finditer(text):
        if m.group() not in _SKIP_WORDS:
            entities.append((m.group(), "technical"))

    for m in _ACRONYM.finditer(text):
        if m.group() not in _SKIP_ACRONYMS:
            entities.append((m.group(), "acronym"))

    for m in _TITLE_PHRASE.finditer(text):
        phrase = m.group().strip()
        if phrase not in _SKIP_WORDS:
            entities.append((phrase, "concept"))

    # Deduplicate while preserving order
    seen: Set[str] = set()
    unique: List[Tuple[str, str]] = []
    for entity, etype in entities:
        key = entity.lower()
        if key not in seen and len(entity) >= 3:
            seen.add(key)
            unique.append((entity, etype))

    return unique


class GraphStore:
    """In-memory knowledge graph with JSON persistence.

    Supports efficient entity lookup, BFS neighbourhood traversal,
    and frequency-based global concept ranking — the building blocks
    for LightRAG's dual-level (local + global) retrieval.
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: Dict[Tuple[str, str], GraphEdge] = {}
        self._entity_index: Dict[str, str] = {}        # lower(entity) -> node_id
        self._adjacency: Dict[str, Set[str]] = defaultdict(set)

    # ── Static helpers ────────────────────────────────────────────────

    @staticmethod
    def make_node_id(entity: str) -> str:
        return hashlib.md5(entity.lower().encode()).hexdigest()[:12]

    # ── Mutation ──────────────────────────────────────────────────────

    def add_node(self, node: GraphNode) -> None:
        if node.node_id not in self.nodes:
            self.nodes[node.node_id] = node
            self._entity_index[node.entity.lower()] = node.node_id
            self._adjacency.setdefault(node.node_id, set())
        else:
            existing = self.nodes[node.node_id]
            existing.frequency += 1
            for cid in node.chunk_ids:
                if cid not in existing.chunk_ids:
                    existing.chunk_ids.append(cid)
            for aid in node.article_ids:
                if aid not in existing.article_ids:
                    existing.article_ids.append(aid)

    def add_edge(self, edge: GraphEdge) -> None:
        key = (edge.source_id, edge.target_id)
        if key not in self.edges:
            self.edges[key] = edge
            self._adjacency[edge.source_id].add(edge.target_id)
            self._adjacency[edge.target_id].add(edge.source_id)
        else:
            self.edges[key].weight += edge.weight
            for cid in edge.chunk_ids:
                if cid not in self.edges[key].chunk_ids:
                    self.edges[key].chunk_ids.append(cid)

    # ── Query ─────────────────────────────────────────────────────────

    def find_node(self, entity: str) -> Optional[GraphNode]:
        node_id = self._entity_index.get(entity.lower())
        return self.nodes.get(node_id) if node_id else None

    def get_neighbors(self, node_id: str, depth: int = 1) -> List[GraphNode]:
        """BFS neighbourhood up to *depth* hops."""
        if node_id not in self.nodes:
            return []
        visited: Set[str] = {node_id}
        frontier: Set[str] = {node_id}
        for _ in range(depth):
            next_frontier: Set[str] = set()
            for nid in frontier:
                for nbr in self._adjacency.get(nid, set()):
                    if nbr not in visited:
                        next_frontier.add(nbr)
                        visited.add(nbr)
            frontier = next_frontier
        return [self.nodes[nid] for nid in visited - {node_id} if nid in self.nodes]

    def get_top_global_nodes(self, n: int = 10) -> List[GraphNode]:
        """Return top-n nodes by frequency (global-level concept retrieval)."""
        return sorted(self.nodes.values(), key=lambda x: x.frequency, reverse=True)[:n]

    def get_chunks_for_entities(
        self, entity_names: List[str], max_chunks: int = 10
    ) -> List[str]:
        """Return chunk IDs associated with entity names and their neighbours."""
        chunk_ids: List[str] = []
        seen: Set[str] = set()

        for name in entity_names:
            node = self.find_node(name)
            if not node:
                continue
            for cid in node.chunk_ids:
                if cid not in seen:
                    seen.add(cid)
                    chunk_ids.append(cid)
            for nbr in self.get_neighbors(node.node_id, depth=1):
                for cid in nbr.chunk_ids:
                    if cid not in seen:
                        seen.add(cid)
                        chunk_ids.append(cid)

        return chunk_ids[:max_chunks]

    def format_graph_context(
        self, node_ids: List[str], max_chars: int = 800
    ) -> str:
        """Format a subgraph as human-readable text for LLM context injection."""
        lines: List[str] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for nid in node_ids:
            node = self.nodes.get(nid)
            if not node:
                continue
            lines.append(f"• {node.entity} ({node.entity_type})")
            if node.description:
                lines.append(f"  Context: {node.description[:150]}")
            for nbr_id in list(self._adjacency.get(nid, set()))[:3]:
                pair = (min(nid, nbr_id), max(nid, nbr_id))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    nbr = self.nodes.get(nbr_id)
                    if nbr:
                        edge = self.edges.get((nid, nbr_id)) or self.edges.get(
                            (nbr_id, nid)
                        )
                        if edge:
                            lines.append(
                                f"  ↔ {edge.relation} ↔ {nbr.entity}"
                            )

        return "\n".join(lines)[:max_chars]

    # ── Persistence ───────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "edges": {
                f"{k[0]}|{k[1]}": e.to_dict() for k, e in self.edges.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GraphStore":
        store = cls()
        for node_data in data.get("nodes", {}).values():
            node = GraphNode.from_dict(node_data)
            store.nodes[node.node_id] = node
            store._entity_index[node.entity.lower()] = node.node_id
            store._adjacency.setdefault(node.node_id, set())
        for edge_data in data.get("edges", {}).values():
            edge = GraphEdge.from_dict(edge_data)
            key = (edge.source_id, edge.target_id)
            store.edges[key] = edge
            store._adjacency[edge.source_id].add(edge.target_id)
            store._adjacency[edge.target_id].add(edge.source_id)
        return store

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: str) -> "GraphStore":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def __len__(self) -> int:
        return len(self.nodes)
