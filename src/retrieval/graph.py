"""
LightRAG: Graph-structured retrieval with dual-level search.

Implements the core LightRAG concepts from arxiv:2410.05779:
  - Graph-structured indexing: entity co-occurrence knowledge graph
  - Dual-level retrieval: low-level (dense/specific) + high-level (graph/broad)
  - Graph-vector representation fusion: weighted score combination
  - Incremental index updating: add new chunks without full rebuild
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset({
    "the", "and", "for", "are", "was", "you", "can", "our", "your", "that",
    "this", "with", "from", "have", "will", "not", "use", "all", "per", "its",
    "via", "any", "how", "get", "also", "does", "into", "each", "may", "when",
    "than", "then", "been", "they", "their", "what", "which", "where", "who",
    "after", "first", "last", "next", "still", "such", "used", "uses", "make",
    "made", "full", "long", "run", "set", "send", "sent", "take", "time",
    "would", "should", "could", "about", "more", "some", "most", "other",
    "just", "like", "over", "only", "both", "few", "very", "same", "too",
})


@dataclass
class GraphNode:
    """Entity node in the knowledge graph."""

    entity: str
    chunk_ids: list[str] = field(default_factory=list)
    neighbors: list[str] = field(default_factory=list)


@dataclass
class GraphRetrievedChunk:
    """A chunk returned by dual-level retrieval."""

    chunk_id: str
    text: str
    score: float
    article_id: str
    article_title: str
    category: str
    retrieval_level: str  # "low", "high", or "both"
    metadata: dict = field(default_factory=dict)


class KnowledgeGraph:
    """Entity co-occurrence graph built from document chunks."""

    def __init__(self):
        self.nodes: dict[str, GraphNode] = {}
        self.chunk_entities: dict[str, list[str]] = {}

    def extract_entities(self, text: str) -> list[str]:
        """Extract content keywords as entities from text."""
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        return list({w for w in words if w not in _STOPWORDS})

    def add_chunk(self, chunk_id: str, text: str) -> None:
        """Register a chunk's entities and connect co-occurring ones."""
        entities = self.extract_entities(text)
        self.chunk_entities[chunk_id] = entities

        for entity in entities:
            if entity not in self.nodes:
                self.nodes[entity] = GraphNode(entity=entity)
            node = self.nodes[entity]
            if chunk_id not in node.chunk_ids:
                node.chunk_ids.append(chunk_id)

        for i, e1 in enumerate(entities):
            for e2 in entities[i + 1 :]:
                if e2 not in self.nodes[e1].neighbors:
                    self.nodes[e1].neighbors.append(e2)
                if e1 not in self.nodes[e2].neighbors:
                    self.nodes[e2].neighbors.append(e1)

    def remove_chunk(self, chunk_id: str) -> None:
        """Remove a chunk from the graph (for incremental updates)."""
        entities = self.chunk_entities.pop(chunk_id, [])
        for entity in entities:
            if entity in self.nodes:
                node = self.nodes[entity]
                if chunk_id in node.chunk_ids:
                    node.chunk_ids.remove(chunk_id)
                if not node.chunk_ids:
                    del self.nodes[entity]

    def get_related_chunks(
        self, query_entities: list[str], max_hops: int = 1
    ) -> dict[str, float]:
        """Graph traversal: return chunk_id -> relevance score."""
        chunk_scores: dict[str, float] = defaultdict(float)
        for entity in query_entities:
            if entity not in self.nodes:
                continue
            node = self.nodes[entity]
            for cid in node.chunk_ids:
                chunk_scores[cid] += 1.0
            if max_hops > 0:
                for neighbor in node.neighbors:
                    if neighbor in self.nodes:
                        for cid in self.nodes[neighbor].chunk_ids:
                            chunk_scores[cid] += 0.5
        return dict(chunk_scores)

    def to_dict(self) -> dict:
        return {
            "nodes": {
                e: {"entity": n.entity, "chunk_ids": n.chunk_ids, "neighbors": n.neighbors}
                for e, n in self.nodes.items()
            },
            "chunk_entities": self.chunk_entities,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "KnowledgeGraph":
        g = cls()
        for entity, nd in data["nodes"].items():
            g.nodes[entity] = GraphNode(
                entity=nd["entity"],
                chunk_ids=nd["chunk_ids"],
                neighbors=nd["neighbors"],
            )
        g.chunk_entities = data.get("chunk_entities", {})
        return g


class LightRAGRetriever:
    """
    Dual-level retriever following LightRAG (arxiv:2410.05779).

    Combines:
      - Low-level retrieval: dense FAISS vector search (specific facts)
      - High-level retrieval: knowledge graph traversal (broad context)
      - Score fusion: weighted combination of both signals
    """

    def __init__(
        self,
        index,
        metadata: list[dict],
        graph: KnowledgeGraph,
        embed_fn: Callable[[str], np.ndarray],
        top_k: int = 5,
        similarity_threshold: float = 0.0,
        graph_weight: float = 0.3,
        dense_weight: float = 0.7,
    ):
        self.index = index
        self.metadata = metadata
        self._chunk_meta: dict[str, dict] = {m["chunk_id"]: m for m in metadata}
        self.graph = graph
        self.embed_fn = embed_fn
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.graph_weight = graph_weight
        self.dense_weight = dense_weight

    def _low_level_retrieve(self, query: str) -> dict[str, float]:
        """Dense vector search; returns chunk_id -> cosine score."""
        query_vec = self.embed_fn(query)
        scores, indices = self.index.search(query_vec, self.top_k * 2)
        results: dict[str, float] = {}
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or score < self.similarity_threshold:
                continue
            cid = self.metadata[idx]["chunk_id"]
            results[cid] = float(score)
        return results

    def _high_level_retrieve(self, query: str) -> dict[str, float]:
        """Graph traversal; returns chunk_id -> graph relevance score."""
        entities = self.graph.extract_entities(query)
        return self.graph.get_related_chunks(entities, max_hops=1)

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> list[GraphRetrievedChunk]:
        """Dual-level retrieval with score fusion."""
        k = top_k or self.top_k

        low_scores = self._low_level_retrieve(query)
        high_scores = self._high_level_retrieve(query)

        # Normalize graph scores to [0, 1]
        if high_scores:
            max_h = max(high_scores.values())
            if max_h > 0:
                high_scores = {cid: v / max_h for cid, v in high_scores.items()}

        all_ids = set(low_scores) | set(high_scores)
        fused: dict[str, float] = {
            cid: (
                self.dense_weight * low_scores.get(cid, 0.0)
                + self.graph_weight * high_scores.get(cid, 0.0)
            )
            for cid in all_ids
        }

        top = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
        results: list[GraphRetrievedChunk] = []
        for cid, score in top:
            meta = self._chunk_meta.get(cid)
            if meta is None:
                continue
            level = (
                "both" if (cid in low_scores and cid in high_scores)
                else "low" if cid in low_scores
                else "high"
            )
            results.append(
                GraphRetrievedChunk(
                    chunk_id=cid,
                    text=meta["text"],
                    score=score,
                    article_id=meta["article_id"],
                    article_title=meta["article_title"],
                    category=meta.get("category", "general"),
                    retrieval_level=level,
                    metadata={
                        "source": meta.get("source_url", ""),
                        "updated_at": meta.get("updated_at", ""),
                    },
                )
            )
        return results


def build_lightrag_index(
    articles: list[dict],
    embed_fn: Callable[[list[str]], np.ndarray],
    top_k: int = 5,
    graph_weight: float = 0.3,
    dense_weight: float = 0.7,
) -> LightRAGRetriever:
    """
    Build an in-memory LightRAG index from a list of article dicts.

    Args:
        articles: List of dicts with keys: article_id, title, category, body.
        embed_fn: Callable that takes a list of strings and returns an np.ndarray
                  of shape (N, dim) with normalized embeddings.
        top_k: Number of results to return.
        graph_weight: Weight for graph-based scores in fusion.
        dense_weight: Weight for dense scores in fusion.

    Returns:
        A configured LightRAGRetriever.
    """
    import faiss

    graph = KnowledgeGraph()
    metadata: list[dict] = []
    texts: list[str] = []

    for art in articles:
        cid = f"{art['article_id']}_chunk_0"
        meta = {
            "chunk_id": cid,
            "article_id": art["article_id"],
            "article_title": art["title"],
            "category": art.get("category", "general"),
            "text": art["body"],
            "source_url": art.get("source_url", ""),
            "updated_at": art.get("updated_at", ""),
        }
        metadata.append(meta)
        texts.append(art["body"])
        graph.add_chunk(cid, art["body"])

    embeddings = embed_fn(texts)
    embeddings = np.array(embeddings, dtype=np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    def _embed_query(query: str) -> np.ndarray:
        vec = embed_fn([query])
        return np.array(vec, dtype=np.float32)

    return LightRAGRetriever(
        index=index,
        metadata=metadata,
        graph=graph,
        embed_fn=_embed_query,
        top_k=top_k,
        graph_weight=graph_weight,
        dense_weight=dense_weight,
    )
