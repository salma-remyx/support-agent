"""
Graph-based knowledge index for LightRAG.

Implements graph construction from document chunks following the approach in:
  LightRAG: Simple and Fast Retrieval-Augmented Generation (arXiv:2410.05779v3)

The graph stores:
  - Nodes: document chunks with extracted entities
  - Edges: relationships (same article, shared entities)

Supports incremental updates without full index rebuild.
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class GraphNode:
    """A node in the knowledge graph, representing a document chunk."""

    node_id: str
    chunk_id: str
    text: str
    article_id: str
    article_title: str
    category: str
    entities: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class GraphEdge:
    """An edge in the knowledge graph connecting two related chunks."""

    source_id: str
    target_id: str
    relation_type: str  # "same_article" | "shared_entity"
    weight: float = 1.0
    shared_entities: list[str] = field(default_factory=list)


class KnowledgeGraph:
    """In-memory knowledge graph for LightRAG retrieval."""

    def __init__(self):
        self.nodes: dict[str, GraphNode] = {}
        self.adjacency: dict[str, list[tuple[str, GraphEdge]]] = defaultdict(list)
        self._entity_to_nodes: dict[str, list[str]] = defaultdict(list)
        # Track edge pairs to avoid duplicates
        self._edge_pairs: set[tuple[str, str]] = set()

    def add_node(self, node: GraphNode) -> None:
        self.nodes[node.node_id] = node
        for entity in node.entities:
            self._entity_to_nodes[entity].append(node.node_id)

    def add_edge(self, edge: GraphEdge) -> None:
        key = (min(edge.source_id, edge.target_id), max(edge.source_id, edge.target_id))
        if key in self._edge_pairs:
            return
        self._edge_pairs.add(key)
        self.adjacency[edge.source_id].append((edge.target_id, edge))
        self.adjacency[edge.target_id].append((edge.source_id, edge))

    def get_neighbors(self, node_id: str, max_hops: int = 1) -> list[GraphNode]:
        """Get neighboring nodes within max_hops distance."""
        visited = {node_id}
        frontier = [node_id]
        result = []

        for _ in range(max_hops):
            next_frontier = []
            for nid in frontier:
                for neighbor_id, _ in self.adjacency.get(nid, []):
                    if neighbor_id not in visited:
                        visited.add(neighbor_id)
                        next_frontier.append(neighbor_id)
                        if neighbor_id in self.nodes:
                            result.append(self.nodes[neighbor_id])
            frontier = next_frontier

        return result

    def get_nodes_by_entity(self, entity: str) -> list[GraphNode]:
        """Find all nodes containing a specific entity."""
        node_ids = self._entity_to_nodes.get(entity.lower(), [])
        return [self.nodes[nid] for nid in node_ids if nid in self.nodes]

    def find_communities(self) -> list[list[str]]:
        """Find connected components via BFS."""
        visited: set[str] = set()
        communities: list[list[str]] = []

        for node_id in self.nodes:
            if node_id in visited:
                continue
            community: list[str] = []
            queue = [node_id]
            while queue:
                curr = queue.pop(0)
                if curr in visited:
                    continue
                visited.add(curr)
                community.append(curr)
                for neighbor_id, _ in self.adjacency.get(curr, []):
                    if neighbor_id not in visited:
                        queue.append(neighbor_id)
            communities.append(community)

        return sorted(communities, key=len, reverse=True)

    def save(self, path: str) -> None:
        """Persist graph to disk as JSON."""
        data = {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "chunk_id": n.chunk_id,
                    "text": n.text,
                    "article_id": n.article_id,
                    "article_title": n.article_title,
                    "category": n.category,
                    "entities": n.entities,
                    "metadata": n.metadata,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "source_id": e.source_id,
                    "target_id": e.target_id,
                    "relation_type": e.relation_type,
                    "weight": e.weight,
                    "shared_entities": e.shared_entities,
                }
                for src_id, neighbors in self.adjacency.items()
                for target_id, e in neighbors
                if e.source_id == src_id  # avoid duplicate serialization
            ],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f)
        logger.info(
            "Graph saved: %d nodes, %d edges to %s",
            len(data["nodes"]),
            len(data["edges"]),
            path,
        )

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        """Load graph from disk."""
        with open(path) as f:
            data = json.load(f)
        graph = cls()
        for n in data["nodes"]:
            graph.add_node(GraphNode(**n))
        for e in data["edges"]:
            graph.add_edge(GraphEdge(**e))
        logger.info(
            "Graph loaded: %d nodes, %d edges from %s",
            len(graph.nodes),
            len(data["edges"]),
            path,
        )
        return graph


# ── Entity extraction ─────────────────────────────────────────────────────

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "up", "about", "into", "through", "during",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "this", "that", "these", "those", "it", "its", "you", "your", "we", "our",
    "they", "their", "he", "she", "i", "my", "me", "us", "them", "him", "her",
    "I", "We", "You", "They", "He", "She", "It", "Its",
    "The", "A", "An", "If", "When", "As", "So", "But", "And", "Or", "For",
    "Not", "With", "To", "In", "On", "At", "By", "Of", "This", "That",
    "These", "Those", "Please", "Note", "Also", "Just", "Can", "Go",
})

_ENTITY_PATTERN = re.compile(
    r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b'  # Multi-word capitalized phrases
    r'|\b([A-Z]{2,})\b'                        # Acronyms (API, SSO, etc.)
    r'|\b(\w+Error)\b'                         # Error types
    r'|\b(\w+(?:_\w+){2,})\b'                 # snake_case identifiers
)


def extract_entities(text: str, max_entities: int = 20) -> list[str]:
    """Extract key entities from text using pattern matching.

    Finds capitalized phrases, acronyms, error names, and technical identifiers
    without requiring external NLP libraries.
    """
    entities: set[str] = set()

    for match in _ENTITY_PATTERN.finditer(text):
        term = match.group(0).strip()
        if term and len(term) > 1 and term not in _STOPWORDS:
            entities.add(term.lower())

    # Also extract individual capitalized words (proper nouns)
    for word in text.split():
        clean = re.sub(r"[^\w]", "", word)
        if clean and len(clean) > 2 and clean[0].isupper() and clean not in _STOPWORDS:
            entities.add(clean.lower())

    return sorted(entities)[:max_entities]


# ── Graph builder ─────────────────────────────────────────────────────────


class GraphIndexBuilder:
    """Builds a knowledge graph from document chunks.

    Implements LightRAG's graph-based indexing:
    1. Extract entities from each chunk node
    2. Connect chunks from the same article (structural edges)
    3. Connect chunks sharing sufficient entities (semantic edges)
    """

    def __init__(self, entity_overlap_threshold: int = 2):
        self.entity_overlap_threshold = entity_overlap_threshold

    def build_graph(self, chunks: list[dict]) -> KnowledgeGraph:
        """Build knowledge graph from a list of chunk metadata dicts.

        Args:
            chunks: List of chunk dicts (same schema as FAISS metadata JSON).

        Returns:
            Populated KnowledgeGraph.
        """
        graph = KnowledgeGraph()

        # 1. Create nodes with extracted entities
        for chunk in chunks:
            entities = extract_entities(chunk["text"])
            node = GraphNode(
                node_id=chunk["chunk_id"],
                chunk_id=chunk["chunk_id"],
                text=chunk["text"],
                article_id=chunk["article_id"],
                article_title=chunk["article_title"],
                category=chunk.get("category", "general"),
                entities=entities,
                metadata={
                    "source_url": chunk.get("source_url", ""),
                    "updated_at": chunk.get("updated_at", ""),
                },
            )
            graph.add_node(node)

        # 2. Structural edges: connect sequential chunks from same article
        article_chunks: dict[str, list[str]] = defaultdict(list)
        for node in graph.nodes.values():
            article_chunks[node.article_id].append(node.node_id)

        for node_ids in article_chunks.values():
            for i, nid1 in enumerate(node_ids):
                for nid2 in node_ids[i + 1:]:
                    graph.add_edge(GraphEdge(
                        source_id=nid1,
                        target_id=nid2,
                        relation_type="same_article",
                        weight=0.8,
                    ))

        # 3. Semantic edges: connect chunks sharing enough entities
        entity_to_nodes: dict[str, list[str]] = defaultdict(list)
        for node in graph.nodes.values():
            for entity in node.entities:
                entity_to_nodes[entity].append(node.node_id)

        pair_shared: dict[tuple[str, str], list[str]] = defaultdict(list)
        for entity, node_ids in entity_to_nodes.items():
            for i, nid1 in enumerate(node_ids):
                for nid2 in node_ids[i + 1:]:
                    key = (min(nid1, nid2), max(nid1, nid2))
                    pair_shared[key].append(entity)

        for (nid1, nid2), shared in pair_shared.items():
            if len(shared) >= self.entity_overlap_threshold:
                graph.add_edge(GraphEdge(
                    source_id=nid1,
                    target_id=nid2,
                    relation_type="shared_entity",
                    weight=min(1.0, len(shared) / 5.0),
                    shared_entities=shared,
                ))

        logger.info(
            "Graph built: %d nodes, %d entity-pair connections",
            len(graph.nodes),
            len(pair_shared),
        )
        return graph

    def update_graph(
        self,
        graph: KnowledgeGraph,
        new_chunks: list[dict],
    ) -> KnowledgeGraph:
        """Incrementally add new chunks to an existing graph.

        Implements LightRAG's incremental update algorithm: only processes
        new chunks and integrates them with the existing graph structure.
        """
        existing_ids = set(graph.nodes.keys())
        new_nodes: list[GraphNode] = []

        for chunk in new_chunks:
            if chunk["chunk_id"] in existing_ids:
                continue
            entities = extract_entities(chunk["text"])
            node = GraphNode(
                node_id=chunk["chunk_id"],
                chunk_id=chunk["chunk_id"],
                text=chunk["text"],
                article_id=chunk["article_id"],
                article_title=chunk["article_title"],
                category=chunk.get("category", "general"),
                entities=entities,
                metadata={
                    "source_url": chunk.get("source_url", ""),
                    "updated_at": chunk.get("updated_at", ""),
                },
            )
            graph.add_node(node)
            new_nodes.append(node)

        # Connect new nodes to the existing graph
        all_nodes = list(graph.nodes.values())
        for new_node in new_nodes:
            new_entity_set = set(new_node.entities)
            for existing_node in all_nodes:
                if existing_node.node_id == new_node.node_id:
                    continue
                shared = new_entity_set & set(existing_node.entities)
                if len(shared) >= self.entity_overlap_threshold:
                    graph.add_edge(GraphEdge(
                        source_id=new_node.node_id,
                        target_id=existing_node.node_id,
                        relation_type="shared_entity",
                        weight=min(1.0, len(shared) / 5.0),
                        shared_entities=list(shared),
                    ))
                elif new_node.article_id == existing_node.article_id:
                    graph.add_edge(GraphEdge(
                        source_id=new_node.node_id,
                        target_id=existing_node.node_id,
                        relation_type="same_article",
                        weight=0.8,
                    ))

        logger.info("Incremental update: added %d new nodes", len(new_nodes))
        return graph
