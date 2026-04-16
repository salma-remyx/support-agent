"""
Semantic-aware heterogeneous graph indexer for MiniRAG.

Implements the heterogeneous graph construction described in:
  "MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation"
  (arXiv:2501.06713)

The graph has two node types:
  - Chunk nodes: text segments from articles
  - Entity nodes: named entities extracted from chunks

And three edge types:
  - CONTAINS: chunk → entity  (chunk contains this entity)
  - CO_OCCURS: entity → entity  (entities co-occur in the same chunk)
  - SIMILAR: chunk → chunk  (chunks share above-threshold semantic similarity)

Usage:
    from src.retrieval.graph_indexer import GraphIndexer
    gi = GraphIndexer()
    gi.build_graph(chunks, embeddings)
    gi.save(output_dir)
    gi.load(output_dir)
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── Entity extraction ─────────────────────────────────────────────────────────

# Patterns for simple rule-based NER (no heavy model needed)
_CAPITALIZED_PHRASE_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b")
_ERROR_CODE_RE = re.compile(r"\b(ERR[-_]?\d+|error\s+\d+|HTTP\s+\d{3}|[A-Z]{2,}\d{4,})\b", re.I)
_VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?\b")
_ACRO_RE = re.compile(r"\b[A-Z]{2,6}\b")

# Support-domain stop words to exclude from entity set
_STOP_ENTITIES = frozenset(
    {
        "I", "We", "You", "The", "A", "An", "In", "Is", "It", "If",
        "For", "To", "Of", "On", "At", "By", "As", "Or", "And", "But",
        "Not", "Yes", "No", "OK", "Hi", "Please", "Thank", "Thanks",
        "Email", "Phone", "Note", "Step", "Steps", "Example",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
        "Saturday", "Sunday", "January", "February", "March", "April",
        "May", "June", "July", "August", "September", "October",
        "November", "December",
        "API", "URL", "FAQ", "ID", "UI", "UX",
    }
)


def extract_entities(text: str) -> list[str]:
    """Extract named entities from a text using lightweight rules.

    Returns a deduplicated list of entity strings found in *text*.
    Entity types targeted:
      - Capitalized proper-noun phrases (≤ 4 words)
      - Error codes and version strings
      - Domain acronyms

    Args:
        text: Raw text to extract entities from.

    Returns:
        List of unique entity strings.
    """
    found: set[str] = set()

    for m in _CAPITALIZED_PHRASE_RE.finditer(text):
        ent = m.group(1).strip()
        if ent not in _STOP_ENTITIES and len(ent) > 2:
            found.add(ent)

    for m in _ERROR_CODE_RE.finditer(text):
        found.add(m.group(1).strip())

    for m in _VERSION_RE.finditer(text):
        found.add(m.group(0).strip())

    for m in _ACRO_RE.finditer(text):
        ent = m.group(0).strip()
        if ent not in _STOP_ENTITIES and len(ent) >= 2:
            found.add(ent)

    return list(found)


# ── Graph data structures ─────────────────────────────────────────────────────


@dataclass
class GraphNode:
    """A node in the heterogeneous graph."""

    node_id: str
    node_type: str  # "chunk" or "entity"
    label: str  # chunk_id or entity text
    metadata: dict = field(default_factory=dict)


@dataclass
class GraphEdge:
    """A directed edge in the heterogeneous graph."""

    src: str
    dst: str
    edge_type: str  # "CONTAINS", "CO_OCCURS", "SIMILAR"
    weight: float = 1.0


# ── Graph indexer ─────────────────────────────────────────────────────────────


class GraphIndexer:
    """Build and query a semantic-aware heterogeneous graph over chunks.

    Graph topology:
        chunk ──CONTAINS──► entity
        entity ──CO_OCCURS──► entity   (if they share a chunk)
        chunk ──SIMILAR──► chunk        (if cosine-similarity ≥ threshold)

    The topology-enhanced retrieval score for a chunk c given a query q is:

        score(c, q) = α * semantic_score(c, q)
                    + β * topology_score(c, q_entities)

    where topology_score counts how many of q's entities appear in c's
    1-hop entity neighbourhood.
    """

    SIMILARITY_THRESHOLD = 0.85   # chunk–chunk edge threshold (high to keep sparse)
    ALPHA = 0.7                    # weight for semantic similarity
    BETA = 0.3                     # weight for topology score

    def __init__(self):
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        # Adjacency for fast traversal: node_id → {edge_type: [dst_node_id]}
        self._adj: dict[str, dict[str, list[str]]] = {}
        # Reverse map: entity_label → entity_node_id
        self._entity_label_to_id: dict[str, str] = {}
        # Chunk node_id → list of entity labels in that chunk
        self._chunk_entities: dict[str, list[str]] = {}

    # ── Build ─────────────────────────────────────────────────────────────

    def build_graph(
        self,
        chunk_ids: list[str],
        chunk_texts: list[str],
        embeddings: Optional[list] = None,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
    ) -> None:
        """Construct the heterogeneous graph from chunks.

        Args:
            chunk_ids: Unique identifiers for each chunk (same order as texts).
            chunk_texts: Raw text for each chunk.
            embeddings: Optional numpy arrays (n_chunks × dim) for chunk–chunk
                        similarity edges. If None, SIMILAR edges are skipped.
            similarity_threshold: Minimum cosine similarity to add SIMILAR edge.
        """
        import numpy as np

        self.nodes.clear()
        self.edges.clear()
        self._adj.clear()
        self._entity_label_to_id.clear()
        self._chunk_entities.clear()

        # ── 1. Add chunk nodes ────────────────────────────────────────────
        for cid, text in zip(chunk_ids, chunk_texts):
            node = GraphNode(
                node_id=f"chunk::{cid}",
                node_type="chunk",
                label=cid,
                metadata={"text_preview": text[:120]},
            )
            self.nodes[node.node_id] = node
            self._adj[node.node_id] = {}

        # ── 2. Extract entities and add entity nodes + CONTAINS edges ────
        for cid, text in zip(chunk_ids, chunk_texts):
            entities = extract_entities(text)
            self._chunk_entities[f"chunk::{cid}"] = entities

            for ent in entities:
                ent_node_id = f"entity::{ent.lower()}"
                if ent_node_id not in self.nodes:
                    ent_node = GraphNode(
                        node_id=ent_node_id,
                        node_type="entity",
                        label=ent,
                    )
                    self.nodes[ent_node_id] = ent_node
                    self._adj[ent_node_id] = {}
                    self._entity_label_to_id[ent.lower()] = ent_node_id

                # CONTAINS edge: chunk → entity
                self._add_edge(GraphEdge(
                    src=f"chunk::{cid}",
                    dst=ent_node_id,
                    edge_type="CONTAINS",
                ))

        # ── 3. CO_OCCURS edges (entity–entity within same chunk) ──────────
        for chunk_node_id, entities in self._chunk_entities.items():
            for i, e1 in enumerate(entities):
                for e2 in entities[i + 1:]:
                    eid1 = f"entity::{e1.lower()}"
                    eid2 = f"entity::{e2.lower()}"
                    if eid1 in self.nodes and eid2 in self.nodes:
                        self._add_edge(GraphEdge(src=eid1, dst=eid2, edge_type="CO_OCCURS"))
                        self._add_edge(GraphEdge(src=eid2, dst=eid1, edge_type="CO_OCCURS"))

        # ── 4. SIMILAR edges (chunk–chunk cosine similarity) ──────────────
        if embeddings is not None:
            vecs = np.array(embeddings, dtype=np.float32)
            # Normalize for cosine similarity
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            normed = vecs / norms
            sim_matrix = normed @ normed.T

            n = len(chunk_ids)
            for i in range(n):
                for j in range(i + 1, n):
                    sim = float(sim_matrix[i, j])
                    if sim >= similarity_threshold:
                        ci = f"chunk::{chunk_ids[i]}"
                        cj = f"chunk::{chunk_ids[j]}"
                        self._add_edge(GraphEdge(src=ci, dst=cj, edge_type="SIMILAR", weight=sim))
                        self._add_edge(GraphEdge(src=cj, dst=ci, edge_type="SIMILAR", weight=sim))

        logger.info(
            "Graph built: %d nodes (%d chunks, %d entities), %d edges",
            len(self.nodes),
            sum(1 for n in self.nodes.values() if n.node_type == "chunk"),
            sum(1 for n in self.nodes.values() if n.node_type == "entity"),
            len(self.edges),
        )

    def _add_edge(self, edge: GraphEdge) -> None:
        self.edges.append(edge)
        if edge.src not in self._adj:
            self._adj[edge.src] = {}
        self._adj[edge.src].setdefault(edge.edge_type, []).append(edge.dst)

    # ── Retrieval ─────────────────────────────────────────────────────────

    def topology_score(self, chunk_node_id: str, query_entities: list[str]) -> float:
        """Compute topology score for a chunk given query entities.

        Score = (# of query entities that appear in chunk's entity neighbourhood)
                / (len(query_entities) + 1)

        Uses 1-hop CONTAINS edges from the chunk node.

        Args:
            chunk_node_id: The graph node ID (f"chunk::{chunk_id}").
            query_entities: Entities extracted from the query.

        Returns:
            Float in [0, 1].
        """
        if not query_entities or chunk_node_id not in self._adj:
            return 0.0

        chunk_entity_node_ids = set(
            self._adj[chunk_node_id].get("CONTAINS", [])
        )
        # Also include 1-hop via SIMILAR chunks
        similar_chunk_ids = self._adj[chunk_node_id].get("SIMILAR", [])
        for sim_chunk in similar_chunk_ids:
            chunk_entity_node_ids.update(self._adj.get(sim_chunk, {}).get("CONTAINS", []))

        # Convert query entity labels to node IDs and check overlap
        query_ent_node_ids = {
            f"entity::{e.lower()}" for e in query_entities
        }
        overlap = len(query_ent_node_ids & chunk_entity_node_ids)
        return overlap / (len(query_entities) + 1)

    def rerank(
        self,
        chunk_ids: list[str],
        semantic_scores: list[float],
        query_text: str,
    ) -> list[tuple[str, float]]:
        """Rerank chunks using combined semantic + topology score.

        Args:
            chunk_ids: Chunk IDs from dense retrieval (same order as scores).
            semantic_scores: Cosine similarity scores from FAISS.
            query_text: Original (preprocessed) query for entity extraction.

        Returns:
            List of (chunk_id, combined_score) sorted descending by score.
        """
        query_entities = extract_entities(query_text)
        logger.debug("Query entities extracted: %s", query_entities)

        results = []
        for cid, sem_score in zip(chunk_ids, semantic_scores):
            node_id = f"chunk::{cid}"
            topo = self.topology_score(node_id, query_entities)
            combined = self.ALPHA * sem_score + self.BETA * topo
            results.append((cid, combined))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, output_dir: str) -> None:
        """Serialize the graph to JSON files in output_dir."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        graph_data = {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "node_type": n.node_type,
                    "label": n.label,
                    "metadata": n.metadata,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "src": e.src,
                    "dst": e.dst,
                    "edge_type": e.edge_type,
                    "weight": e.weight,
                }
                for e in self.edges
            ],
        }

        graph_path = out / "help_center_graph.json"
        with open(graph_path, "w") as f:
            json.dump(graph_data, f)

        logger.info("Graph saved to %s (%d nodes, %d edges)", graph_path, len(self.nodes), len(self.edges))

    def load(self, output_dir: str) -> None:
        """Deserialize the graph from JSON files in output_dir."""
        graph_path = Path(output_dir) / "help_center_graph.json"
        if not graph_path.exists():
            raise FileNotFoundError(f"Graph file not found at {graph_path}")

        with open(graph_path) as f:
            graph_data = json.load(f)

        self.nodes.clear()
        self.edges.clear()
        self._adj.clear()
        self._entity_label_to_id.clear()
        self._chunk_entities.clear()

        for nd in graph_data["nodes"]:
            node = GraphNode(
                node_id=nd["node_id"],
                node_type=nd["node_type"],
                label=nd["label"],
                metadata=nd.get("metadata", {}),
            )
            self.nodes[node.node_id] = node
            self._adj[node.node_id] = {}
            if node.node_type == "entity":
                self._entity_label_to_id[node.label.lower()] = node.node_id

        for ed in graph_data["edges"]:
            edge = GraphEdge(
                src=ed["src"],
                dst=ed["dst"],
                edge_type=ed["edge_type"],
                weight=ed.get("weight", 1.0),
            )
            self.edges.append(edge)
            self._adj[edge.src].setdefault(edge.edge_type, []).append(edge.dst)
            # Reconstruct chunk_entities mapping
            if edge.edge_type == "CONTAINS":
                self._chunk_entities.setdefault(edge.src, []).append(
                    self.nodes[edge.dst].label
                )

        logger.info(
            "Graph loaded: %d nodes, %d edges",
            len(self.nodes),
            len(self.edges),
        )


# ── Module-level singleton ────────────────────────────────────────────────────

_graph_indexer: Optional[GraphIndexer] = None


def get_graph_indexer(index_dir: str = "data/indices") -> GraphIndexer:
    """Get or create the singleton GraphIndexer, loading from disk."""
    global _graph_indexer
    if _graph_indexer is None:
        gi = GraphIndexer()
        try:
            gi.load(index_dir)
            _graph_indexer = gi
        except FileNotFoundError:
            logger.warning(
                "Graph index not found in %s – graph-based reranking disabled. "
                "Run `python -m scripts.index_knowledge_base` to build the graph.",
                index_dir,
            )
            _graph_indexer = gi  # empty graph; topology scores will be 0
    return _graph_indexer
