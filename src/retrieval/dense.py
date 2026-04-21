"""
Dense embedding retrieval over the help center knowledge base.

This is the primary retrieval path for the support agent. Customer messages
are embedded and matched against pre-indexed help center articles.

Also provides GraphAugmentedRetriever implementing LightRAG's graph-vector
hybrid retrieval: combines FAISS dense search with knowledge graph traversal
for dual-level (local entity + global concept) retrieval.

History:
  - Experiment 1: Built eval framework measuring this baseline
  - Experiment 3: Shipped RAG over knowledge base (this module)
  - Experiment 5: Tested chunk size 256/64, inconclusive, kept 512
  - Experiment 7: TODO - Add hybrid BM25 + dense with re-ranking
  - Experiment 51: LightRAG graph-vector hybrid retrieval
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A chunk of text retrieved from the knowledge base."""

    chunk_id: str
    text: str
    score: float
    article_id: str
    article_title: str
    category: str
    metadata: dict = field(default_factory=dict)


class DenseRetriever:
    """Dense embedding retrieval using FAISS.

    Embeds the query with OpenAI text-embedding-3-small and searches
    the FAISS index for the top-k most similar chunks.
    """

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)["retrieval"]

        self.embedding_model = self.config["embedding_model"]
        self.top_k = self.config["top_k"]
        self.similarity_threshold = self.config["similarity_threshold"]
        self.index = None
        self.metadata: List[dict] = []

    def load_index(self):
        """Load the FAISS index and chunk metadata from disk."""
        import faiss

        index_path = self.config["index"]["index_path"]
        metadata_path = self.config["index"]["metadata_path"]

        if not Path(index_path).exists():
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}. "
                "Run `python -m scripts.index_knowledge_base` first."
            )

        self.index = faiss.read_index(index_path)
        with open(metadata_path) as f:
            self.metadata = json.load(f)

        logger.info(
            "Loaded FAISS index: %d vectors, %d metadata entries",
            self.index.ntotal,
            len(self.metadata),
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query string using the OpenAI embedding model."""
        import openai

        client = openai.OpenAI()
        response = client.embeddings.create(
            model=self.embedding_model,
            input=query,
        )
        embedding = np.array(response.data[0].embedding, dtype=np.float32)
        return embedding.reshape(1, -1)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        """Retrieve the most relevant chunks for a customer query.

        Args:
            query: The customer's message text.
            top_k: Override the default number of results.

        Returns:
            List of RetrievedChunk objects sorted by relevance (descending).
        """
        if self.index is None:
            self.load_index()

        k = top_k or self.top_k
        query_embedding = self.embed_query(query)

        # Search FAISS index
        scores, indices = self.index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if score < self.similarity_threshold:
                continue

            meta = self.metadata[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=meta["chunk_id"],
                    text=meta["text"],
                    score=float(score),
                    article_id=meta["article_id"],
                    article_title=meta["article_title"],
                    category=meta.get("category", "general"),
                    metadata={
                        "source": meta.get("source_url", ""),
                        "updated_at": meta.get("updated_at", ""),
                    },
                )
            )

        logger.info(
            "Retrieved %d chunks for query (top score: %.3f)",
            len(results),
            results[0].score if results else 0.0,
        )
        return results


# ── LightRAG: Graph-Vector Hybrid Retrieval ───────────────────────────────


class GraphAugmentedRetriever:
    """Graph-vector hybrid retriever implementing LightRAG dual-level retrieval.

    Combines:
      - Dense FAISS retrieval (vector similarity)
      - Local graph retrieval: entity-level graph traversal for specific facts
      - Global graph retrieval: frequency-based concept nodes for broad context

    The ``mode`` parameter selects which levels are active:
      - "local"  — entity traversal only (+ dense base)
      - "global" — concept-frequency only (+ dense base)
      - "hybrid" — both local and global augmentation (default)

    Reference: LightRAG (arXiv:2410.05779)
    """

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            full_cfg = yaml.safe_load(f)
        self._retrieval_cfg = full_cfg["retrieval"]
        self._graph_cfg = full_cfg.get("graph", {})

        self._dense = DenseRetriever(config_path)
        self._graph = None
        self._meta_by_chunk_id: Optional[Dict[str, dict]] = None

    def load(self) -> None:
        """Load the FAISS index and knowledge graph from disk."""
        from src.retrieval.graph_store import GraphStore

        self._dense.load_index()
        self._meta_by_chunk_id = {
            m["chunk_id"]: m for m in self._dense.metadata
        }

        graph_path = self._graph_cfg.get(
            "graph_path", "data/indices/help_center_graph.json"
        )
        if Path(graph_path).exists():
            self._graph = GraphStore.load(graph_path)
            logger.info(
                "Loaded knowledge graph: %d nodes, %d edges",
                len(self._graph.nodes),
                len(self._graph.edges),
            )
        else:
            logger.warning(
                "No graph found at %s — falling back to dense-only retrieval",
                graph_path,
            )
            self._graph = None

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Dual-level retrieval: graph traversal + dense similarity.

        Args:
            query: Customer message text.
            mode:  "local", "global", or "hybrid".
            top_k: Number of results to return.

        Returns:
            Ranked list of RetrievedChunk objects.
        """
        from src.retrieval.query_processor import (
            QueryMode,
            build_dual_level_query,
        )

        if self._dense.index is None:
            self.load()

        k = top_k or self._dense.top_k
        dual_query = build_dual_level_query(
            query,
            QueryMode(mode) if mode in ("local", "global") else QueryMode.HYBRID,
        )

        # Dense retrieval is always the base
        dense_results = self._dense.retrieve(dual_query.preprocessed, top_k=k)

        if self._graph is None:
            return dense_results

        graph_chunk_ids: List[str] = []

        if mode in ("local", "hybrid"):
            # Local: find query entities in graph, retrieve their chunks + neighbours
            local_ids = self._graph.get_chunks_for_entities(
                dual_query.local_terms, max_chunks=k
            )
            graph_chunk_ids.extend(local_ids)

        if mode in ("global", "hybrid"):
            # Global: top-frequency concept nodes as broad context anchors
            top_nodes = self._graph.get_top_global_nodes(n=5)
            for node in top_nodes:
                for cid in node.chunk_ids[:2]:
                    if cid not in graph_chunk_ids:
                        graph_chunk_ids.append(cid)

        if graph_chunk_ids and self._meta_by_chunk_id:
            graph_results = self._build_graph_chunks(graph_chunk_ids)
            return self._merge_results(dense_results, graph_results, top_k=k)

        return dense_results

    def get_graph_context(self, query: str) -> str:
        """Return a text summary of the relevant graph neighbourhood.

        Used by context_builder to inject graph relationship context
        into the LLM prompt alongside retrieved chunks.
        """
        if self._graph is None:
            return ""

        from src.retrieval.query_processor import build_dual_level_query

        dual_query = build_dual_level_query(query)

        node_ids: List[str] = []
        for term in dual_query.local_terms:
            node = self._graph.find_node(term)
            if node:
                node_ids.append(node.node_id)

        if not node_ids:
            # Fall back to top global nodes
            node_ids = [
                n.node_id for n in self._graph.get_top_global_nodes(n=3)
            ]

        return self._graph.format_graph_context(node_ids)

    # ── Private helpers ───────────────────────────────────────────────

    def _build_graph_chunks(self, chunk_ids: List[str]) -> List[RetrievedChunk]:
        results: List[RetrievedChunk] = []
        for cid in chunk_ids:
            meta = self._meta_by_chunk_id.get(cid) if self._meta_by_chunk_id else None
            if meta:
                results.append(
                    RetrievedChunk(
                        chunk_id=meta["chunk_id"],
                        text=meta["text"],
                        score=0.5,  # Graph-derived chunks get a baseline score
                        article_id=meta["article_id"],
                        article_title=meta["article_title"],
                        category=meta.get("category", "general"),
                        metadata={
                            "source": meta.get("source_url", ""),
                            "updated_at": meta.get("updated_at", ""),
                            "retrieval_method": "graph",
                        },
                    )
                )
        return results

    def _merge_results(
        self,
        dense: List[RetrievedChunk],
        graph: List[RetrievedChunk],
        top_k: int,
    ) -> List[RetrievedChunk]:
        """Merge dense and graph results, deduplicating by chunk_id."""
        seen: Set[str] = set()
        merged: List[RetrievedChunk] = []

        for chunk in dense:
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                merged.append(chunk)

        for chunk in graph:
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                merged.append(chunk)

        return merged[:top_k]


# ── Module-level convenience ──────────────────────────────────────────────

_retriever: Optional[DenseRetriever] = None
_graph_retriever: Optional[GraphAugmentedRetriever] = None


def get_retriever() -> DenseRetriever:
    """Get or create the singleton dense retriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = DenseRetriever()
    return _retriever


def get_graph_retriever() -> GraphAugmentedRetriever:
    """Get or create the singleton graph-augmented retriever instance."""
    global _graph_retriever
    if _graph_retriever is None:
        _graph_retriever = GraphAugmentedRetriever()
    return _graph_retriever


def retrieve_context(query: str, top_k: int = 5) -> list[RetrievedChunk]:
    """Convenience function: retrieve relevant chunks for a query.

    Uses the GraphAugmentedRetriever when a graph index is available,
    falling back gracefully to dense-only retrieval.
    """
    try:
        retriever = get_graph_retriever()
        return retriever.retrieve(query, mode="hybrid", top_k=top_k)
    except FileNotFoundError:
        # No index built yet — return empty list (pipeline handles this)
        logger.warning("No index found; returning empty retrieval results.")
        return []
