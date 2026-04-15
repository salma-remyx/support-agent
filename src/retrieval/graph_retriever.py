"""
Topology-enhanced graph retrieval for MiniRAG (Experiment 6).

Implements semantic-aware heterogeneous graph indexing and lightweight
topology-enhanced retrieval from:
  MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation
  arXiv: 2501.06713v3

Key ideas:
  1. Build a heterogeneous graph G = (V_c ∪ V_e, E) where
     V_c = text chunk nodes, V_e = named entity nodes
  2. Edges: chunk↔entity (chunk contains entity), chunk↔chunk (same article
     or shared entities), entity↔entity (co-occurrence in same chunk)
  3. At query time, find seed chunks via dense retrieval then expand through
     graph topology to surface related content that may score lower densely

History:
  - Experiment 6: MiniRAG heterogeneous graph retrieval (this module)
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import yaml

from src.retrieval.dense import RetrievedChunk, get_retriever

logger = logging.getLogger(__name__)


# ── Named entity extraction ────────────────────────────────────────────────

# Lightweight regex-based NER patterns — avoids heavy NLP dependencies
# while capturing the entity types most relevant to support tickets.
_PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")  # multi-word proper nouns
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")                          # API, SDK, SLA, etc.
_VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?\b")               # v1.2, 2.0.1
_PRODUCT_CODE_RE = re.compile(r"\b[A-Z][A-Za-z0-9]+-\d+\b")         # ACM-123, ERR-404


def extract_entities(text: str) -> list[str]:
    """Extract named entities from text using lightweight pattern matching.

    Captures proper nouns, technical acronyms, version numbers, and
    product/error codes without requiring heavy NLP libraries.
    """
    entities: set[str] = set()

    for match in _PROPER_NOUN_RE.finditer(text):
        e = match.group(0).strip()
        if len(e) > 4:
            entities.add(e)

    for match in _ACRONYM_RE.finditer(text):
        e = match.group(0)
        # Skip single common English words that happen to be caps
        if e not in {"I", "A", "IT", "OK", "NO", "US", "TO"}:
            entities.add(e)

    for match in _VERSION_RE.finditer(text):
        entities.add(match.group(0))

    for match in _PRODUCT_CODE_RE.finditer(text):
        entities.add(match.group(0))

    return list(entities)


# ── Heterogeneous graph ────────────────────────────────────────────────────


class HeterogeneousGraph:
    """A lightweight heterogeneous graph of chunks and named entities.

    Nodes
    -----
    - chunk nodes  keyed as ``"chunk:<chunk_id>"``
    - entity nodes keyed as ``"entity:<normalised_entity>"``

    Edges
    -----
    Stored as weighted undirected adjacency lists.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}
        # node_id → {neighbor_id: edge_weight}
        self.adj: dict[str, dict[str, float]] = defaultdict(dict)

    # ── Node helpers ──────────────────────────────────────────────────

    def add_chunk_node(self, chunk_id: str, article_id: str, category: str) -> None:
        self.nodes[f"chunk:{chunk_id}"] = {
            "type": "chunk",
            "chunk_id": chunk_id,
            "article_id": article_id,
            "category": category,
        }

    def add_entity_node(self, entity: str) -> None:
        node_id = f"entity:{entity.lower()}"
        if node_id not in self.nodes:
            self.nodes[node_id] = {"type": "entity", "name": entity}

    # ── Edge helpers ──────────────────────────────────────────────────

    def add_edge(self, src: str, dst: str, weight: float = 1.0) -> None:
        self.adj[src][dst] = self.adj[src].get(dst, 0.0) + weight
        self.adj[dst][src] = self.adj[dst].get(src, 0.0) + weight

    def neighbors(self, node_id: str) -> dict[str, float]:
        return self.adj.get(node_id, {})

    # ── Serialisation ─────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "nodes": self.nodes,
            "adj": {k: dict(v) for k, v in self.adj.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "HeterogeneousGraph":
        g = cls()
        g.nodes = data["nodes"]
        g.adj = defaultdict(dict, {k: dict(v) for k, v in data["adj"].items()})
        return g

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)
        logger.info("Saved graph to %s (%d nodes)", path, len(self.nodes))

    @classmethod
    def load(cls, path: str) -> "HeterogeneousGraph":
        with open(path) as f:
            return cls.from_dict(json.load(f))


# ── Graph construction ─────────────────────────────────────────────────────


def build_heterogeneous_graph(metadata: list[dict]) -> HeterogeneousGraph:
    """Build the MiniRAG heterogeneous graph from chunk metadata.

    Graph construction (Section 3.1 of the paper):
      1. Add every chunk as a node
      2. Extract entities from each chunk; add as nodes
      3. Chunk ↔ entity edges (chunk contains entity)
      4. Chunk ↔ chunk edges for sibling chunks (consecutive in same article)
      5. Chunk ↔ chunk edges for semantically linked chunks (shared entities)
         — weighted inversely by entity frequency so rare entities create
           stronger links than common stopword-like entities

    Parameters
    ----------
    metadata:
        List of chunk dicts as written by ``KnowledgeBaseIndexer.build_index``
        (keys: chunk_id, article_id, category, text, …).

    Returns
    -------
    HeterogeneousGraph ready to persist via ``graph.save()``.
    """
    graph = HeterogeneousGraph()

    # article_id → ordered list of chunk_ids (order preserved from metadata)
    article_chunks: dict[str, list[str]] = defaultdict(list)
    # normalised_entity → list of chunk_ids that contain it
    entity_chunks: dict[str, list[str]] = defaultdict(list)

    # Pass 1: nodes + chunk↔entity edges
    for meta in metadata:
        chunk_id = meta["chunk_id"]
        article_id = meta["article_id"]
        category = meta.get("category", "general")
        text = meta.get("text", "")

        graph.add_chunk_node(chunk_id, article_id, category)
        article_chunks[article_id].append(chunk_id)

        for entity in extract_entities(text):
            entity_norm = entity.lower()
            graph.add_entity_node(entity)
            entity_chunks[entity_norm].append(chunk_id)

            chunk_node = f"chunk:{chunk_id}"
            entity_node = f"entity:{entity_norm}"
            graph.add_edge(chunk_node, entity_node, weight=1.0)

    # Pass 2: sibling edges (consecutive chunks in the same article)
    for article_id, chunks in article_chunks.items():
        for i in range(len(chunks) - 1):
            graph.add_edge(f"chunk:{chunks[i]}", f"chunk:{chunks[i + 1]}", weight=0.8)

    # Pass 3: shared-entity co-occurrence edges between chunks
    for entity_norm, chunks in entity_chunks.items():
        if len(chunks) < 2:
            continue
        # Weight inversely proportional to entity frequency (discriminative entities
        # create stronger cross-chunk links than ubiquitous ones)
        weight = 1.0 / len(chunks)
        for i in range(len(chunks)):
            for j in range(i + 1, len(chunks)):
                graph.add_edge(
                    f"chunk:{chunks[i]}",
                    f"chunk:{chunks[j]}",
                    weight=weight,
                )

    n_chunks = sum(1 for n in graph.nodes.values() if n["type"] == "chunk")
    n_entities = sum(1 for n in graph.nodes.values() if n["type"] == "entity")
    n_edges = sum(len(v) for v in graph.adj.values()) // 2
    logger.info(
        "Built heterogeneous graph: %d chunk nodes, %d entity nodes, %d edges",
        n_chunks,
        n_entities,
        n_edges,
    )
    return graph


# ── GraphRetriever ─────────────────────────────────────────────────────────


class GraphRetriever:
    """Topology-enhanced retrieval using the heterogeneous graph.

    Algorithm (MiniRAG Section 3.2 — lightweight topology-enhanced retrieval):
      1. Embed the query; run dense FAISS search to get *seed* chunks
      2. Expand each seed node's neighbourhood in the heterogeneous graph
      3. Score candidates: dense similarity score + topology contribution
         from the seed's score propagated along edge weights
      4. Return top-k re-ranked chunks

    Falls back to plain dense retrieval when the graph has not been built.
    """

    def __init__(self, config_path: str = "configs/retrieval.yaml") -> None:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)["retrieval"]
        self.top_k: int = cfg["top_k"]
        self.graph_path: str = cfg.get("graph", {}).get(
            "graph_path", "data/indices/help_center_graph.json"
        )
        self.graph: Optional[HeterogeneousGraph] = None
        self._dense_retriever = None

    @property
    def dense_retriever(self):
        if self._dense_retriever is None:
            self._dense_retriever = get_retriever()
        return self._dense_retriever

    def load_graph(self) -> None:
        if not Path(self.graph_path).exists():
            raise FileNotFoundError(
                f"Graph not found at {self.graph_path}. "
                "Run `python -m scripts.index_knowledge_base` first."
            )
        self.graph = HeterogeneousGraph.load(self.graph_path)
        logger.info("Loaded heterogeneous graph: %d nodes", len(self.graph.nodes))

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        """Return topology-enhanced results for *query*.

        Parameters
        ----------
        query:
            Raw customer message (pre-processed upstream).
        top_k:
            Override default number of results.

        Returns
        -------
        List of RetrievedChunk objects sorted by combined score descending.
        """
        if self.graph is None:
            try:
                self.load_graph()
            except FileNotFoundError:
                logger.warning(
                    "Heterogeneous graph not found — falling back to dense retrieval"
                )
                return self.dense_retriever.retrieve(query, top_k=top_k)

        k = top_k or self.top_k

        # Step 1: seed candidates via dense retrieval (fetch more than needed)
        seed_k = min(k * 3, 20)
        seeds = self.dense_retriever.retrieve(query, top_k=seed_k)
        if not seeds:
            return []

        # Step 2: graph expansion — accumulate scores for seed + neighbour chunks
        candidate_scores: dict[str, float] = {}

        for seed in seeds:
            node_id = f"chunk:{seed.chunk_id}"
            # Seed gets its full dense score
            candidate_scores[seed.chunk_id] = max(
                candidate_scores.get(seed.chunk_id, 0.0), seed.score
            )

            # Propagate a fraction of the seed score to neighbours
            for neighbor_id, edge_weight in self.graph.neighbors(node_id).items():
                node_attrs = self.graph.nodes.get(neighbor_id)
                if node_attrs is None or node_attrs["type"] != "chunk":
                    continue  # skip entity nodes in final ranking

                neighbor_chunk_id = node_attrs["chunk_id"]
                topology_score = seed.score * edge_weight * 0.5
                candidate_scores[neighbor_chunk_id] = max(
                    candidate_scores.get(neighbor_chunk_id, 0.0),
                    topology_score,
                )

        # Step 3: resolve chunk_id → full RetrievedChunk from dense retriever metadata
        # Ensure dense index is loaded
        if self.dense_retriever.index is None:
            self.dense_retriever.load_index()

        meta_by_chunk: dict[str, dict] = {
            m["chunk_id"]: m for m in self.dense_retriever.metadata
        }

        results: list[RetrievedChunk] = []
        for chunk_id, score in sorted(
            candidate_scores.items(), key=lambda kv: -kv[1]
        ):
            meta = meta_by_chunk.get(chunk_id)
            if meta is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=meta["chunk_id"],
                    text=meta["text"],
                    score=score,
                    article_id=meta["article_id"],
                    article_title=meta["article_title"],
                    category=meta.get("category", "general"),
                    metadata={
                        "source": meta.get("source_url", ""),
                        "updated_at": meta.get("updated_at", ""),
                        "retrieval_method": "graph_topology",
                    },
                )
            )
            if len(results) >= k:
                break

        logger.info(
            "GraphRetriever: %d seeds → %d candidates → %d results",
            len(seeds),
            len(candidate_scores),
            len(results),
        )
        return results


# ── Module-level convenience ───────────────────────────────────────────────

_graph_retriever: Optional[GraphRetriever] = None


def get_graph_retriever() -> GraphRetriever:
    """Get or create the singleton GraphRetriever instance."""
    global _graph_retriever
    if _graph_retriever is None:
        _graph_retriever = GraphRetriever()
    return _graph_retriever


def retrieve_with_graph(query: str, top_k: int = 5) -> list[RetrievedChunk]:
    """Convenience wrapper: topology-enhanced retrieval for *query*."""
    return get_graph_retriever().retrieve(query, top_k=top_k)
