"""
Knowledge base indexer with LightRAG graph-based indexing.

Reads help center articles, chunks them, embeds them, and builds
the FAISS index used by dense.py for retrieval.

Also extracts entities and relationships to build a knowledge graph
for dual-level retrieval (LightRAG: arXiv 2410.05779).

Usage:
    python -m scripts.index_knowledge_base --source data/help_center/
"""
from __future__ import annotations

import json
import logging
import re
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


# ── Knowledge Graph data structures (LightRAG) ───────────────────────────────

@dataclass
class GraphNode:
    """A node in the knowledge graph representing an entity."""

    node_id: str
    name: str
    entity_type: str  # PRODUCT, FEATURE, ERROR, PROCESS, POLICY
    description: str
    chunk_ids: list[str] = field(default_factory=list)


@dataclass
class GraphEdge:
    """A directed edge representing a relationship between entities."""

    source: str   # node_id
    target: str   # node_id
    relation: str  # e.g. CAUSES, RESOLVES, REQUIRES, RELATED_TO
    description: str
    weight: float = 1.0


class KnowledgeGraph:
    """Lightweight in-memory knowledge graph for the support domain.

    Nodes are entities extracted from help center content; edges capture
    how those entities relate to one another.  The graph is persisted as
    JSON alongside the FAISS index so it can be loaded on demand.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        # adjacency: node_id -> list[neighbor node_ids]
        self.adjacency: dict[str, list[str]] = {}

    # ── mutation ──────────────────────────────────────────────────────────

    def add_node(self, node: GraphNode) -> None:
        if node.node_id in self.nodes:
            # Merge chunk references instead of overwriting
            self.nodes[node.node_id].chunk_ids = list(
                set(self.nodes[node.node_id].chunk_ids + node.chunk_ids)
            )
        else:
            self.nodes[node.node_id] = node
            self.adjacency.setdefault(node.node_id, [])

    def add_edge(self, edge: GraphEdge) -> None:
        self.edges.append(edge)
        self.adjacency.setdefault(edge.source, [])
        self.adjacency.setdefault(edge.target, [])
        if edge.target not in self.adjacency[edge.source]:
            self.adjacency[edge.source].append(edge.target)
        if edge.source not in self.adjacency[edge.target]:
            self.adjacency[edge.target].append(edge.source)

    # ── serialisation ─────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "name": n.name,
                    "entity_type": n.entity_type,
                    "description": n.description,
                    "chunk_ids": n.chunk_ids,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "relation": e.relation,
                    "description": e.description,
                    "weight": e.weight,
                }
                for e in self.edges
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "KnowledgeGraph":
        graph = cls()
        for n in data.get("nodes", []):
            graph.add_node(GraphNode(**n))
        for e in data.get("edges", []):
            graph.add_edge(GraphEdge(**e))
        return graph

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def __len__(self) -> int:
        return len(self.nodes)


# ── Indexer ───────────────────────────────────────────────────────────────────

class KnowledgeBaseIndexer:
    """Chunks articles, builds a FAISS index, and constructs a knowledge graph.

    The knowledge graph is built by extracting entities and relationships
    from each chunk using an LLM (gpt-4o-mini), following the LightRAG
    paper's graph-based indexing approach.
    """

    def __init__(self, config_path: str = "configs/retrieval.yaml"):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)["retrieval"]
        self.chunk_size = cfg["chunking"]["chunk_size"]
        self.overlap = cfg["chunking"]["overlap"]
        self.embedding_model = cfg["embedding_model"]

    # ── chunking ──────────────────────────────────────────────────────────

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

    # ── graph extraction ──────────────────────────────────────────────────

    def extract_entities_and_relations(
        self, chunk: Chunk, client  # openai.OpenAI
    ) -> tuple[list[GraphNode], list[GraphEdge]]:
        """Extract entities and relationships from a chunk using an LLM.

        Implements LightRAG's graph-based indexing step: the LLM identifies
        key entities (products, features, errors, processes) and the
        relationships between them within the chunk.
        """
        prompt = (
            "Extract key entities and relationships from this support documentation.\n\n"
            f"Text:\n{chunk.text[:1500]}\n\n"
            "Return JSON with:\n"
            '{"entities": [{"name": "...", "type": "PRODUCT|FEATURE|ERROR|PROCESS|POLICY", '
            '"description": "..."}], '
            '"relations": [{"source": "entity name", "target": "entity name", '
            '"relation": "CAUSES|RESOLVES|REQUIRES|PART_OF|RELATED_TO", '
            '"description": "..."}]}\n\n'
            "Focus on: product features, common errors, support processes, billing policies."
        )

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=600,
                temperature=0,
            )
            data = json.loads(response.choices[0].message.content)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Entity extraction failed for chunk %s: %s", chunk.chunk_id, exc)
            return [], []

        def _node_id(name: str) -> str:
            return re.sub(r"\W+", "_", name.lower()).strip("_")

        nodes: list[GraphNode] = []
        for ent in data.get("entities", []):
            name = ent.get("name", "").strip()
            if not name:
                continue
            nodes.append(
                GraphNode(
                    node_id=_node_id(name),
                    name=name,
                    entity_type=ent.get("type", "GENERAL"),
                    description=ent.get("description", ""),
                    chunk_ids=[chunk.chunk_id],
                )
            )

        edges: list[GraphEdge] = []
        for rel in data.get("relations", []):
            src = rel.get("source", "").strip()
            tgt = rel.get("target", "").strip()
            if not src or not tgt:
                continue
            edges.append(
                GraphEdge(
                    source=_node_id(src),
                    target=_node_id(tgt),
                    relation=rel.get("relation", "RELATED_TO"),
                    description=rel.get("description", ""),
                    weight=1.0,
                )
            )

        return nodes, edges

    # ── index build ───────────────────────────────────────────────────────

    def build_index(
        self,
        articles: list[Article],
        output_dir: str = "data/indices",
        build_graph: bool = True,
    ) -> KnowledgeGraph:
        """Chunk all articles, embed them, write the FAISS index, and build
        the knowledge graph.

        Args:
            articles: List of help center articles to index.
            output_dir: Directory for the FAISS index, metadata, and graph.
            build_graph: If True (default), also extract entities and build
                the knowledge graph using the LightRAG approach.

        Returns:
            The constructed KnowledgeGraph (empty if build_graph=False).
        """
        import faiss
        import numpy as np
        import openai

        client = openai.OpenAI()
        all_chunks: list[Chunk] = []

        for article in articles:
            for chunk in self.chunk_article(article):
                all_chunks.append(chunk)

        logger.info("Chunked %d articles into %d chunks", len(articles), len(all_chunks))

        # ── Batch embed ────────────────────────────────────────────────
        texts = [c.text for c in all_chunks]
        embeddings = []
        batch_size = 100

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.embeddings.create(model=self.embedding_model, input=batch)
            embeddings.extend([d.embedding for d in resp.data])

        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        # ── Write FAISS index and metadata ─────────────────────────────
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

        # ── Build knowledge graph (LightRAG) ───────────────────────────
        graph = KnowledgeGraph()

        if build_graph:
            logger.info("Building knowledge graph for %d chunks…", len(all_chunks))
            for chunk in all_chunks:
                nodes, edges = self.extract_entities_and_relations(chunk, client)
                for node in nodes:
                    graph.add_node(node)
                for edge in edges:
                    graph.add_edge(edge)

            graph.save(str(out / "knowledge_graph.json"))
            logger.info(
                "Knowledge graph saved: %d nodes, %d edges",
                len(graph.nodes),
                len(graph.edges),
            )

        return graph

    # ── Incremental update (LightRAG) ─────────────────────────────────────

    def update_index(
        self,
        new_articles: list[Article],
        output_dir: str = "data/indices",
        build_graph: bool = True,
    ) -> KnowledgeGraph:
        """Incrementally update the index with new articles.

        Implements LightRAG's incremental update algorithm: only new articles
        are processed and their embeddings/graph nodes are merged into the
        existing index without a full rebuild.

        Args:
            new_articles: Articles to add (articles already indexed are skipped).
            output_dir: Directory containing the existing index.
            build_graph: Whether to also update the knowledge graph.

        Returns:
            The updated KnowledgeGraph.
        """
        import faiss
        import numpy as np
        import openai

        out = Path(output_dir)
        meta_path = out / "help_center_meta.json"
        index_path = out / "help_center.faiss"
        graph_path = out / "knowledge_graph.json"

        # ── Load existing state ────────────────────────────────────────
        existing_meta: list[dict] = []
        if meta_path.exists():
            with open(meta_path) as f:
                existing_meta = json.load(f)

        existing_article_ids = {m["article_id"] for m in existing_meta}
        truly_new = [a for a in new_articles if a.article_id not in existing_article_ids]

        if not truly_new:
            logger.info("Incremental update: no new articles to index")
            if graph_path.exists():
                return KnowledgeGraph.load(str(graph_path))
            return KnowledgeGraph()

        logger.info(
            "Incremental update: indexing %d new articles (skipping %d existing)",
            len(truly_new),
            len(new_articles) - len(truly_new),
        )

        client = openai.OpenAI()

        # ── Chunk and embed new articles ───────────────────────────────
        new_chunks: list[Chunk] = []
        for article in truly_new:
            for chunk in self.chunk_article(article):
                new_chunks.append(chunk)

        texts = [c.text for c in new_chunks]
        embeddings = []
        for i in range(0, len(texts), 100):
            resp = client.embeddings.create(
                model=self.embedding_model, input=texts[i : i + 100]
            )
            embeddings.extend([d.embedding for d in resp.data])

        new_vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(new_vectors)

        # ── Merge into FAISS index ─────────────────────────────────────
        if index_path.exists():
            index = faiss.read_index(str(index_path))
        else:
            index = faiss.IndexFlatIP(new_vectors.shape[1])

        index.add(new_vectors)
        faiss.write_index(index, str(index_path))

        # ── Merge metadata ─────────────────────────────────────────────
        new_meta = [
            {
                "chunk_id": c.chunk_id,
                "article_id": c.article_id,
                "article_title": c.article_title,
                "category": c.category,
                "text": c.text,
                "source_url": c.source_url,
                "updated_at": c.updated_at,
            }
            for c in new_chunks
        ]
        with open(meta_path, "w") as f:
            json.dump(existing_meta + new_meta, f)

        logger.info(
            "Incremental update complete: added %d new vectors (total: %d)",
            len(new_chunks),
            index.ntotal,
        )

        # ── Update knowledge graph ─────────────────────────────────────
        graph = KnowledgeGraph.load(str(graph_path)) if graph_path.exists() else KnowledgeGraph()

        if build_graph:
            for chunk in new_chunks:
                nodes, edges = self.extract_entities_and_relations(chunk, client)
                for node in nodes:
                    graph.add_node(node)
                for edge in edges:
                    graph.add_edge(edge)

            graph.save(str(graph_path))
            logger.info(
                "Knowledge graph updated: %d nodes, %d edges",
                len(graph.nodes),
                len(graph.edges),
            )

        return graph
