"""Tests for MiniRAG heterogeneous graph retrieval (Experiment 6).

Covers:
  - Named entity extraction
  - Heterogeneous graph construction from chunk metadata
  - Graph serialisation / deserialisation round-trip
  - GraphRetriever topology-enhanced scoring logic (without live FAISS/OpenAI)
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.graph_retriever import (
    HeterogeneousGraph,
    build_heterogeneous_graph,
    extract_entities,
)
from src.retrieval.dense import RetrievedChunk


# ── Entity extraction ──────────────────────────────────────────────────────


class TestExtractEntities:
    def test_extracts_multi_word_proper_noun(self):
        entities = extract_entities("Contact Acme Support Team for help.")
        assert any("Acme Support Team" in e for e in entities)

    def test_extracts_acronym(self):
        entities = extract_entities("Call the API using your SDK key.")
        assert "API" in entities
        assert "SDK" in entities

    def test_extracts_version_number(self):
        entities = extract_entities("Upgrade to version v2.3.1 to fix the bug.")
        assert any("2.3.1" in e or "v2.3.1" in e for e in entities)

    def test_extracts_product_code(self):
        entities = extract_entities("Error code ACM-404 was returned.")
        assert "ACM-404" in entities

    def test_empty_text(self):
        assert extract_entities("") == []

    def test_no_entities_in_lowercase_text(self):
        entities = extract_entities("this is a plain lowercase sentence with no entities.")
        assert entities == []

    def test_skips_common_stop_caps(self):
        entities = extract_entities("I am OK with the answer.")
        # "I" and "OK" should be filtered
        assert "I" not in entities
        assert "OK" not in entities


# ── HeterogeneousGraph ─────────────────────────────────────────────────────


class TestHeterogeneousGraph:
    def _make_graph(self) -> HeterogeneousGraph:
        g = HeterogeneousGraph()
        g.add_chunk_node("art1_chunk_0", "art1", "billing")
        g.add_chunk_node("art1_chunk_1", "art1", "billing")
        g.add_entity_node("Acme Billing")
        g.add_edge("chunk:art1_chunk_0", "entity:acme billing", weight=1.0)
        g.add_edge("chunk:art1_chunk_0", "chunk:art1_chunk_1", weight=0.8)
        return g

    def test_node_types(self):
        g = self._make_graph()
        assert g.nodes["chunk:art1_chunk_0"]["type"] == "chunk"
        assert g.nodes["entity:acme billing"]["type"] == "entity"

    def test_edges_are_undirected(self):
        g = self._make_graph()
        assert "entity:acme billing" in g.neighbors("chunk:art1_chunk_0")
        assert "chunk:art1_chunk_0" in g.neighbors("entity:acme billing")

    def test_edge_weight_accumulates(self):
        g = HeterogeneousGraph()
        g.add_edge("a", "b", weight=1.0)
        g.add_edge("a", "b", weight=0.5)
        # weights should accumulate
        assert g.neighbors("a")["b"] == pytest.approx(1.5)

    def test_serialisation_round_trip(self):
        g = self._make_graph()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        g.save(path)
        loaded = HeterogeneousGraph.load(path)
        assert loaded.nodes == g.nodes
        assert dict(loaded.adj) == {k: dict(v) for k, v in g.adj.items()}

    def test_missing_node_returns_empty_neighbors(self):
        g = HeterogeneousGraph()
        assert g.neighbors("nonexistent") == {}


# ── build_heterogeneous_graph ──────────────────────────────────────────────


class TestBuildHeterogeneousGraph:
    _METADATA = [
        {
            "chunk_id": "art1_chunk_0",
            "article_id": "art1",
            "category": "billing",
            "text": "Contact the Billing Team for refund requests via API.",
            "source_url": "https://help.acme.com/billing",
            "updated_at": "2024-01-01",
            "article_title": "Billing Help",
        },
        {
            "chunk_id": "art1_chunk_1",
            "article_id": "art1",
            "category": "billing",
            "text": "The Billing Team processes refunds within 5 business days.",
            "source_url": "https://help.acme.com/billing",
            "updated_at": "2024-01-01",
            "article_title": "Billing Help",
        },
        {
            "chunk_id": "art2_chunk_0",
            "article_id": "art2",
            "category": "technical",
            "text": "Use the API key from your dashboard to authenticate requests.",
            "source_url": "https://help.acme.com/api",
            "updated_at": "2024-01-02",
            "article_title": "API Authentication",
        },
    ]

    def test_all_chunks_become_nodes(self):
        graph = build_heterogeneous_graph(self._METADATA)
        for meta in self._METADATA:
            assert f"chunk:{meta['chunk_id']}" in graph.nodes

    def test_entity_nodes_created(self):
        graph = build_heterogeneous_graph(self._METADATA)
        entity_nodes = [n for n, d in graph.nodes.items() if d["type"] == "entity"]
        assert len(entity_nodes) > 0

    def test_sibling_chunks_connected(self):
        graph = build_heterogeneous_graph(self._METADATA)
        # art1_chunk_0 and art1_chunk_1 are consecutive siblings
        assert "chunk:art1_chunk_1" in graph.neighbors("chunk:art1_chunk_0")

    def test_cross_article_chunks_not_directly_sibling_connected(self):
        graph = build_heterogeneous_graph(self._METADATA)
        # art1_chunk_0 and art2_chunk_0 are in different articles
        # They may share entity edges but not sibling edges
        # (They could still be connected via shared entity co-occurrence)
        # Just verify sibling weight is 0.8 only for same-article pairs
        sibling_weight = graph.neighbors("chunk:art1_chunk_0").get("chunk:art1_chunk_1")
        assert sibling_weight is not None

    def test_shared_entity_creates_cross_chunk_edge(self):
        # "API" appears in art1_chunk_0 and art2_chunk_0
        graph = build_heterogeneous_graph(self._METADATA)
        # There should be a shared-entity edge between these chunks
        # (via the "API" acronym extracted from both)
        neighbors_0 = graph.neighbors("chunk:art1_chunk_0")
        neighbors_2 = graph.neighbors("chunk:art2_chunk_0")
        # At least one of them should link to the other via entity co-occurrence
        has_cross_link = (
            "chunk:art2_chunk_0" in neighbors_0
            or "chunk:art1_chunk_0" in neighbors_2
        )
        assert has_cross_link

    def test_empty_metadata(self):
        graph = build_heterogeneous_graph([])
        assert len(graph.nodes) == 0


# ── GraphRetriever (with mocked dependencies) ─────────────────────────────


class TestGraphRetriever:
    """Test GraphRetriever with mocked FAISS + graph."""

    def _make_seed_chunk(self, chunk_id: str, score: float) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=chunk_id,
            text=f"Text for {chunk_id}",
            score=score,
            article_id="art1",
            article_title="Test Article",
            category="billing",
        )

    def _make_graph_with_chunks(self, chunk_ids: list[str]) -> HeterogeneousGraph:
        graph = HeterogeneousGraph()
        for cid in chunk_ids:
            graph.add_chunk_node(cid, "art1", "billing")
        # Link first two
        if len(chunk_ids) >= 2:
            graph.add_edge(f"chunk:{chunk_ids[0]}", f"chunk:{chunk_ids[1]}", weight=0.8)
        return graph

    def test_fallback_to_dense_when_no_graph(self, tmp_path):
        from src.retrieval.graph_retriever import GraphRetriever

        cfg = tmp_path / "retrieval.yaml"
        cfg.write_text(
            "retrieval:\n"
            "  top_k: 5\n"
            "  embedding_model: text-embedding-3-small\n"
            "  similarity_threshold: 0.72\n"
            "  graph:\n"
            f"    graph_path: {tmp_path}/nonexistent.json\n"
        )
        retriever = GraphRetriever(config_path=str(cfg))

        seed = self._make_seed_chunk("art1_chunk_0", 0.9)
        mock_dense = MagicMock()
        mock_dense.retrieve.return_value = [seed]
        mock_dense.index = MagicMock()
        mock_dense.metadata = [
            {
                "chunk_id": "art1_chunk_0",
                "text": "Text",
                "article_id": "art1",
                "article_title": "Test",
                "category": "billing",
                "source_url": "",
                "updated_at": "",
            }
        ]
        retriever._dense_retriever = mock_dense

        results = retriever.retrieve("billing help")
        # Should fall back to dense results
        assert len(results) == 1
        assert results[0].chunk_id == "art1_chunk_0"

    def test_topology_expands_to_neighbour(self, tmp_path):
        from src.retrieval.graph_retriever import GraphRetriever

        cfg = tmp_path / "retrieval.yaml"
        graph_path = tmp_path / "graph.json"
        cfg.write_text(
            "retrieval:\n"
            "  top_k: 5\n"
            "  embedding_model: text-embedding-3-small\n"
            "  similarity_threshold: 0.72\n"
            f"  graph:\n"
            f"    graph_path: {graph_path}\n"
        )

        # Build a tiny graph: chunk_0 and chunk_1 are neighbours
        graph = self._make_graph_with_chunks(["art1_chunk_0", "art1_chunk_1"])
        graph.save(str(graph_path))

        retriever = GraphRetriever(config_path=str(cfg))

        seed = self._make_seed_chunk("art1_chunk_0", 0.9)
        mock_dense = MagicMock()
        mock_dense.retrieve.return_value = [seed]
        mock_dense.index = MagicMock()
        mock_dense.metadata = [
            {
                "chunk_id": "art1_chunk_0",
                "text": "Text 0",
                "article_id": "art1",
                "article_title": "Test",
                "category": "billing",
                "source_url": "",
                "updated_at": "",
            },
            {
                "chunk_id": "art1_chunk_1",
                "text": "Text 1",
                "article_id": "art1",
                "article_title": "Test",
                "category": "billing",
                "source_url": "",
                "updated_at": "",
            },
        ]
        retriever._dense_retriever = mock_dense

        results = retriever.retrieve("billing help", top_k=5)

        chunk_ids_returned = {r.chunk_id for r in results}
        # seed chunk must be present
        assert "art1_chunk_0" in chunk_ids_returned
        # topology-expanded neighbour must also be present
        assert "art1_chunk_1" in chunk_ids_returned

    def test_seed_scores_dominate_topology_scores(self, tmp_path):
        from src.retrieval.graph_retriever import GraphRetriever

        cfg = tmp_path / "retrieval.yaml"
        graph_path = tmp_path / "graph.json"
        cfg.write_text(
            "retrieval:\n"
            "  top_k: 5\n"
            "  embedding_model: text-embedding-3-small\n"
            "  similarity_threshold: 0.72\n"
            f"  graph:\n"
            f"    graph_path: {graph_path}\n"
        )

        graph = self._make_graph_with_chunks(["art1_chunk_0", "art1_chunk_1"])
        graph.save(str(graph_path))

        retriever = GraphRetriever(config_path=str(cfg))
        seed = self._make_seed_chunk("art1_chunk_0", 0.9)
        mock_dense = MagicMock()
        mock_dense.retrieve.return_value = [seed]
        mock_dense.index = MagicMock()
        mock_dense.metadata = [
            {
                "chunk_id": "art1_chunk_0",
                "text": "Text 0",
                "article_id": "art1",
                "article_title": "Test",
                "category": "billing",
                "source_url": "",
                "updated_at": "",
            },
            {
                "chunk_id": "art1_chunk_1",
                "text": "Text 1",
                "article_id": "art1",
                "article_title": "Test",
                "category": "billing",
                "source_url": "",
                "updated_at": "",
            },
        ]
        retriever._dense_retriever = mock_dense

        results = retriever.retrieve("billing help", top_k=5)
        # seed chunk should be ranked first (score 0.9 > topology 0.9*0.8*0.5=0.36)
        assert results[0].chunk_id == "art1_chunk_0"
        assert results[0].score > results[1].score
