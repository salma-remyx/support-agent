"""
LightRAG-style graph-based indexer.

Builds a knowledge graph where nodes are entities extracted from text chunks
and edges represent co-occurrence relationships. Supports incremental updates.

Reference: LightRAG (arXiv:2410.05779) - Graph-based indexing for RAG.
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

# Stopwords to filter from entity extraction
_STOPWORDS = {
    "the", "this", "that", "with", "from", "your", "our", "for", "and", "but",
    "you", "can", "are", "was", "has", "have", "will", "not", "all", "any",
    "may", "its", "into", "been", "also", "more", "when", "then", "than",
    "their", "they", "them", "some", "how", "what", "why", "who", "where",
    "The", "This", "That", "With", "From", "Your", "Our", "For", "And", "But",
    "You", "Can", "Are", "Was", "Has", "Have", "Will", "Not", "All", "Any",
    "May", "Its", "How", "What", "Why", "Who", "Where", "When", "Then",
}


def extract_entities(text: str, max_entities: int = 20) -> list[str]:
    """
    Extract named entities and technical terms from text.

    Uses heuristics inspired by LightRAG's entity extraction:
    - Capitalized phrases (proper nouns, product/feature names)
    - Acronyms
    - Hyphenated technical terms
    """
    seen: set[str] = set()
    results: list[str] = []

    def _add(term: str) -> None:
        norm = term.strip()
        if len(norm) >= 3 and norm not in _STOPWORDS and norm.lower() not in seen:
            seen.add(norm.lower())
            results.append(norm)

    # Capitalized multi-word phrases
    for m in re.finditer(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)\b", text):
        _add(m.group(1))

    # ALL-CAPS acronyms (2–5 chars)
    for m in re.finditer(r"\b([A-Z]{2,5})\b", text):
        _add(m.group(1))

    # Hyphenated or underscored technical terms (lowercase)
    for m in re.finditer(r"\b([a-z]{3,}[-_][a-z]{2,}(?:[-_][a-z]{2,})*)\b", text):
        _add(m.group(1))

    return results[:max_entities]


class KnowledgeGraph:
    """
    In-memory knowledge graph for LightRAG dual-level retrieval.

    Nodes: entities (strings, lowercased keys)
    Edges: weighted co-occurrence within the same chunk
    """

    def __init__(self) -> None:
        # entity_lower -> {"chunk_ids": [...]}
        self.entities: dict[str, dict] = {}
        # entity_lower -> {neighbor_lower -> weight}
        self.adjacency: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        # chunk_id -> [entity_lower, ...]
        self.chunk_entities: dict[str, list[str]] = defaultdict(list)

    def add_chunk(self, chunk_id: str, entities: list[str]) -> None:
        """Register entities from a chunk and add co-occurrence edges."""
        normed = [e.lower() for e in entities]

        for e in normed:
            if e not in self.entities:
                self.entities[e] = {"chunk_ids": []}
            self.entities[e]["chunk_ids"].append(chunk_id)

        self.chunk_entities[chunk_id].extend(normed)

        # Co-occurrence edges (undirected)
        for i, e1 in enumerate(normed):
            for e2 in normed[i + 1 :]:
                self.adjacency[e1][e2] += 1.0
                self.adjacency[e2][e1] += 1.0

    def get_neighbors(self, entity: str) -> list[str]:
        return list(self.adjacency.get(entity.lower(), {}).keys())

    def get_chunks_for_entity(self, entity: str) -> list[str]:
        info = self.entities.get(entity.lower())
        return info["chunk_ids"] if info else []

    def get_hub_entities(self, top_k: int = 15) -> list[str]:
        """Return entities with highest total edge weight (connectivity hubs)."""
        degrees = {e: sum(self.adjacency[e].values()) for e in self.entities}
        return sorted(degrees, key=lambda x: degrees[x], reverse=True)[:top_k]

    def incremental_update(self, chunk_id: str, entities: list[str]) -> None:
        """Add new chunk to an existing graph without full rebuild."""
        self.add_chunk(chunk_id, entities)

    def save(self, path: str) -> None:
        data = {
            "entities": self.entities,
            "adjacency": {k: dict(v) for k, v in self.adjacency.items()},
            "chunk_entities": dict(self.chunk_entities),
        }
        with open(path, "w") as f:
            json.dump(data, f)
        logger.info("Knowledge graph saved: %d entities → %s", len(self.entities), path)

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        with open(path) as f:
            data = json.load(f)
        g = cls()
        g.entities = data["entities"]
        g.adjacency = defaultdict(
            lambda: defaultdict(float),
            {k: defaultdict(float, v) for k, v in data["adjacency"].items()},
        )
        g.chunk_entities = defaultdict(list, data["chunk_entities"])
        logger.info("Knowledge graph loaded: %d entities from %s", len(g.entities), path)
        return g

    def stats(self) -> dict:
        return {
            "num_entities": len(self.entities),
            "num_edges": sum(len(v) for v in self.adjacency.values()) // 2,
            "num_chunks": len(self.chunk_entities),
        }
