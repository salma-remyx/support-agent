"""
LightRAG dual-level retrieval.

Implements the dual-level retrieval system from:
  LightRAG: Simple and Fast Retrieval-Augmented Generation (arXiv:2410.05779v3)

Two retrieval modes:
  - Local:  dense seed search + graph neighbor expansion (entity-centric)
  - Global: connected-component communities for broad/thematic queries
  - Hybrid: merges local + global results (default)

History:
  - Experiment 4 (Liiiiight4): Added graph-based indexing and dual-level retrieval
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import yaml

from src.retrieval.dense import RetrievedChunk
from src.retrieval.graph_indexer import GraphIndexBuilder, KnowledgeGraph

logger = logging.getLogger(__name__)


@dataclass
class GraphRetrievedChunk(RetrievedChunk):
    """A retrieved chunk enriched with graph context."""

    retrieval_mode: str = "dense"          # "local" | "global" | "hybrid"
    graph_path: list[str] = field(default_factory=list)
    neighbor_context: list[str] = field(default_factory=list)


class LightRAGRetriever:
    """Dual-level retrieval combining graph traversal and dense vector search.

    Implements the LightRAG framework:
      1. Local mode  – embed query, find seed chunks, expand via graph edges
      2. Global mode – detect connected communities, rank representative chunks
      3. Hybrid mode – merge local + global (default)

    The retriever accepts an optional `embed_fn` so it can be used with any
    embedding backend (OpenAI, sentence-transformers, etc.).
    """

    def __init__(
        self,
        config_path: str = "configs/retrieval.yaml",
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
    ):
        with open(config_path) as f:
            full_cfg = yaml.safe_load(f)

        self.config = full_cfg["retrieval"]
        self.graph_config = full_cfg.get("graph", {})

        self.top_k: int = self.config["top_k"]
        self.graph_hops: int = self.graph_config.get("max_hops", 1)
        self.local_top_k: int = self.graph_config.get("local_top_k", 3)
        self.global_top_k: int = self.graph_config.get("global_top_k", 3)
        self.min_community_size: int = self.graph_config.get("min_community_size", 2)
        self.entity_overlap_threshold: int = self.graph_config.get(
            "entity_overlap_threshold", 2
        )

        self._embed_fn = embed_fn
        self.graph: Optional[KnowledgeGraph] = None
        self._embeddings: Optional[np.ndarray] = None  # (N, D) float32
        self._node_ids: list[str] = []                 # index → node_id

    # ── Setup ─────────────────────────────────────────────────────────────

    def _get_embed_fn(self) -> Callable[[str], np.ndarray]:
        if self._embed_fn is not None:
            return self._embed_fn
        import openai

        client = openai.OpenAI()
        model = self.config["embedding_model"]

        def _openai_embed(text: str) -> np.ndarray:
            resp = client.embeddings.create(model=model, input=text)
            return np.array(resp.data[0].embedding, dtype=np.float32)

        return _openai_embed

    def load_graph(self, graph_path: Optional[str] = None) -> None:
        """Load a pre-built KnowledgeGraph from disk."""
        path = graph_path or self.graph_config.get(
            "graph_path", "data/indices/help_center_graph.json"
        )
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Graph index not found at {path}. "
                "Run index_knowledge_base with graph_enabled=true first."
            )
        self.graph = KnowledgeGraph.load(path)
        self._embeddings = None  # invalidate cached embeddings

    def load_graph_from_metadata(self, metadata: list[dict]) -> None:
        """Build an in-memory KnowledgeGraph directly from chunk metadata.

        Useful for testing or when the serialized graph is unavailable.
        """
        builder = GraphIndexBuilder(
            entity_overlap_threshold=self.entity_overlap_threshold
        )
        self.graph = builder.build_graph(metadata)
        self._embeddings = None

    def _ensure_embeddings(self, embed_fn: Callable[[str], np.ndarray]) -> None:
        """Lazily compute and normalize node embeddings."""
        if self._embeddings is not None and self._node_ids:
            return
        if self.graph is None:
            return

        nodes = list(self.graph.nodes.values())
        self._node_ids = [n.node_id for n in nodes]

        vecs = np.stack([embed_fn(n.text) for n in nodes], axis=0).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._embeddings = vecs / norms

    def _node_idx(self, node_id: str) -> Optional[int]:
        try:
            return self._node_ids.index(node_id)
        except ValueError:
            return None

    def _cosine_scores(self, query_emb: np.ndarray) -> np.ndarray:
        """Return cosine similarity scores for all nodes."""
        q = query_emb / (np.linalg.norm(query_emb) + 1e-8)
        return (self._embeddings @ q).ravel()

    # ── Local retrieval ───────────────────────────────────────────────────

    def retrieve_local(
        self,
        query: str,
        top_k: Optional[int] = None,
        embed_fn: Optional[Callable] = None,
    ) -> list[GraphRetrievedChunk]:
        """Local retrieval: dense seed search + graph neighbor expansion.

        1. Embed query and find top-k seed nodes via cosine similarity.
        2. Expand each seed's neighborhood (up to max_hops edges).
        3. Re-score all candidates by actual cosine similarity and return top-k.
        """
        if self.graph is None:
            raise RuntimeError("Graph not loaded. Call load_graph() or load_graph_from_metadata() first.")

        k = top_k or self.local_top_k
        fn = embed_fn or self._get_embed_fn()
        self._ensure_embeddings(fn)

        query_emb = fn(query).astype(np.float32)
        scores = self._cosine_scores(query_emb)

        # Seed: top-k by raw dense similarity
        seed_indices = np.argsort(scores)[::-1][:k]

        # Expand via graph
        candidates: set[str] = set()
        for idx in seed_indices:
            nid = self._node_ids[idx]
            candidates.add(nid)
            for neighbor in self.graph.get_neighbors(nid, max_hops=self.graph_hops):
                candidates.add(neighbor.node_id)

        # Re-rank candidates by cosine similarity
        ranked: list[tuple[str, float]] = []
        for nid in candidates:
            i = self._node_idx(nid)
            if i is not None:
                ranked.append((nid, float(scores[i])))

        ranked.sort(key=lambda x: x[1], reverse=True)

        results = []
        for nid, score in ranked[: self.top_k]:
            node = self.graph.nodes[nid]
            results.append(GraphRetrievedChunk(
                chunk_id=node.chunk_id,
                text=node.text,
                score=score,
                article_id=node.article_id,
                article_title=node.article_title,
                category=node.category,
                metadata=node.metadata,
                retrieval_mode="local",
                graph_path=[node.node_id],
            ))
        return results

    # ── Global retrieval ──────────────────────────────────────────────────

    def retrieve_global(
        self,
        query: str,
        top_k: Optional[int] = None,
        embed_fn: Optional[Callable] = None,
    ) -> list[GraphRetrievedChunk]:
        """Global retrieval: community-level ranking for broad queries.

        1. Detect connected components (communities) in the graph.
        2. For each community, select its most query-relevant representative.
        3. Return top-k communities ranked by representative similarity.
        """
        if self.graph is None:
            raise RuntimeError("Graph not loaded.")

        k = top_k or self.global_top_k
        fn = embed_fn or self._get_embed_fn()
        self._ensure_embeddings(fn)

        query_emb = fn(query).astype(np.float32)
        scores = self._cosine_scores(query_emb)

        communities = self.graph.find_communities()

        community_reps: list[tuple[str, float, list[str]]] = []
        for community in communities:
            if len(community) < self.min_community_size:
                continue
            best_nid, best_score = None, -float("inf")
            for nid in community:
                i = self._node_idx(nid)
                if i is not None and scores[i] > best_score:
                    best_score = scores[i]
                    best_nid = nid
            if best_nid is not None:
                community_reps.append((best_nid, best_score, community))

        community_reps.sort(key=lambda x: x[1], reverse=True)

        results = []
        for nid, score, community in community_reps[:k]:
            node = self.graph.nodes[nid]
            neighbor_titles = [
                self.graph.nodes[n].article_title
                for n in community[:4]
                if n != nid and n in self.graph.nodes
            ]
            results.append(GraphRetrievedChunk(
                chunk_id=node.chunk_id,
                text=node.text,
                score=score,
                article_id=node.article_id,
                article_title=node.article_title,
                category=node.category,
                metadata={**node.metadata, "community_size": len(community)},
                retrieval_mode="global",
                graph_path=community[:5],
                neighbor_context=neighbor_titles,
            ))
        return results

    # ── Hybrid (dual-level) retrieval ─────────────────────────────────────

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: Optional[int] = None,
        embed_fn: Optional[Callable] = None,
    ) -> list[GraphRetrievedChunk]:
        """Dual-level retrieval combining local and global modes.

        Args:
            query:     Customer query string.
            mode:      "local", "global", or "hybrid" (default).
            top_k:     Override the default number of results.
            embed_fn:  Optional custom embedding function.

        Returns:
            Deduplicated list of GraphRetrievedChunk sorted by relevance.
        """
        k = top_k or self.top_k
        fn = embed_fn or self._get_embed_fn()

        if mode == "local":
            return self.retrieve_local(query, top_k=k, embed_fn=fn)
        if mode == "global":
            return self.retrieve_global(query, top_k=k, embed_fn=fn)

        # Hybrid: merge local + global, deduplicate, re-rank
        half = max(1, k // 2 + 1)
        local_results = self.retrieve_local(query, top_k=half, embed_fn=fn)
        global_results = self.retrieve_global(query, top_k=half, embed_fn=fn)

        seen: dict[str, GraphRetrievedChunk] = {}
        for chunk in local_results + global_results:
            if chunk.chunk_id not in seen or chunk.score > seen[chunk.chunk_id].score:
                seen[chunk.chunk_id] = chunk

        merged = sorted(seen.values(), key=lambda x: x.score, reverse=True)
        return merged[:k]
