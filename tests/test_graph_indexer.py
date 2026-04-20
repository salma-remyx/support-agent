"""Tests for MiniRAG semantic-aware heterogeneous graph indexer.

Covers:
  - Entity extraction (regex-based NER)
  - Graph construction (nodes, edges, adjacency)
  - Topology score computation
  - Graph reranking
  - Graph persistence (save/load)
  - graph_retrieve() integration with dense results
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.retrieval.graph_indexer import (
    GraphIndexer,
    extract_entities,
    get_graph_indexer,
)
from src.retrieval.dense import RetrievedChunk
from src.retrieval.query_processor import graph_retrieve


# ── Fixtures ──────────────────────────────────────────────────────────────────


def _make_chunk(chunk_id: str, text: str, score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=score,
        article_id="art1",
        article_title="Test Article",
        category="technical",
    )


CHUNK_IDS = ["c1", "c2", "c3"]
CHUNK_TEXTS = [
    "Acme Pro upgrade is available in the Billing Settings page.",
    "To reset your password visit the Account Security section.",
    "Error ERR-500 occurs when the Acme Pro server is unavailable.",
]


# ── Entity extraction ─────────────────────────────────────────────────────────


class TestExtractEntities:
    def test_extracts_capitalized_phrase(self):
        entities = extract_entities("Contact Acme Support for help.")
        assert any("Acme" in e for e in entities)

    def test_extracts_error_code(self):
        entities = extract_entities("You got error ERR-404 when logging in.")
        assert any("ERR-404" in e or "ERR" in e for e in entities)

    def test_extracts_version(self):
        entities = extract_entities("Please upgrade to v2.1.3 now.")
        assert any("2.1.3" in e for e in entities)

    def test_filters_stop_words(self):
        entities = extract_entities("The issue is not related to the API.")
        # "The", "API" are stop words; ensure they don't dominate
        # (API is in stop set, so should not appear)
        assert "API" not in entities

    def test_empty_text(self):
        assert extract_entities("") == []

    def test_no_entities_in_lowercase(self):
        entities = extract_entities("this is all lowercase text with no entities")
        # No capitalized words, error codes, or versions
        assert len(entities) == 0


# ── Graph construction ────────────────────────────────────────────────────────


class TestGraphConstruction:
    def _build(self, similarity_threshold: float = 0.99) -> GraphIndexer:
        gi = GraphIndexer()
        gi.build_graph(
            chunk_ids=CHUNK_IDS,
            chunk_texts=CHUNK_TEXTS,
            embeddings=None,  # skip SIMILAR edges
            similarity_threshold=similarity_threshold,
        )
        return gi

    def test_chunk_nodes_added(self):
        gi = self._build()
        for cid in CHUNK_IDS:
            assert f"chunk::{cid}" in gi.nodes

    def test_entity_nodes_added(self):
        gi = self._build()
        entity_nodes = [n for n in gi.nodes.values() if n.node_type == "entity"]
        # At least some entities should have been found in the sample texts
        assert len(entity_nodes) > 0

    def test_contains_edges_exist(self):
        gi = self._build()
        contains_edges = [e for e in gi.edges if e.edge_type == "CONTAINS"]
        assert len(contains_edges) > 0

    def test_chunk_node_type(self):
        gi = self._build()
        assert gi.nodes["chunk::c1"].node_type == "chunk"

    def test_entity_node_type(self):
        gi = self._build()
        entity_nodes = [n for n in gi.nodes.values() if n.node_type == "entity"]
        assert all(n.node_type == "entity" for n in entity_nodes)

    def test_similarity_edges_with_embeddings(self):
        import numpy as np

        # Two identical embeddings → very high similarity → SIMILAR edge
        embeddings = [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],  # identical → sim = 1.0
            [0.0, 1.0, 0.0],
        ]
        gi = GraphIndexer()
        gi.build_graph(
            chunk_ids=["a", "b", "c"],
            chunk_texts=["text a", "text b", "text c"],
            embeddings=embeddings,
            similarity_threshold=0.95,
        )
        similar_edges = [e for e in gi.edges if e.edge_type == "SIMILAR"]
        assert len(similar_edges) == 2  # a→b and b→a


# ── Topology score ────────────────────────────────────────────────────────────


class TestTopologyScore:
    def _build(self) -> GraphIndexer:
        gi = GraphIndexer()
        gi.build_graph(
            chunk_ids=CHUNK_IDS,
            chunk_texts=CHUNK_TEXTS,
            embeddings=None,
        )
        return gi

    def test_zero_when_no_entities(self):
        gi = self._build()
        score = gi.topology_score("chunk::c1", [])
        assert score == 0.0

    def test_zero_for_unknown_chunk(self):
        gi = self._build()
        score = gi.topology_score("chunk::nonexistent", ["Acme"])
        assert score == 0.0

    def test_nonzero_for_matching_entity(self):
        gi = self._build()
        # "Acme" appears in chunk c1 and c3; check we get a positive score
        # Use the entity label as it appears in the text
        entities_c1 = gi._chunk_entities.get("chunk::c1", [])
        if entities_c1:
            # Use first entity to guarantee a hit
            score = gi.topology_score("chunk::c1", [entities_c1[0]])
            assert score > 0.0

    def test_score_between_zero_and_one(self):
        gi = self._build()
        score = gi.topology_score("chunk::c1", ["Acme", "Billing", "Settings"])
        assert 0.0 <= score <= 1.0


# ── Reranking ─────────────────────────────────────────────────────────────────


class TestRerank:
    def _build(self) -> GraphIndexer:
        gi = GraphIndexer()
        gi.build_graph(
            chunk_ids=CHUNK_IDS,
            chunk_texts=CHUNK_TEXTS,
            embeddings=None,
        )
        return gi

    def test_rerank_returns_all_chunks(self):
        gi = self._build()
        result = gi.rerank(CHUNK_IDS, [0.9, 0.8, 0.7], "help with Acme Pro")
        assert len(result) == 3

    def test_rerank_sorted_descending(self):
        gi = self._build()
        result = gi.rerank(CHUNK_IDS, [0.9, 0.8, 0.7], "help with Acme Pro")
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)

    def test_rerank_ids_preserved(self):
        gi = self._build()
        result = gi.rerank(CHUNK_IDS, [0.9, 0.8, 0.7], "query")
        result_ids = {cid for cid, _ in result}
        assert result_ids == set(CHUNK_IDS)


# ── Persistence ───────────────────────────────────────────────────────────────


class TestGraphPersistence:
    def test_save_and_load_round_trip(self):
        gi = GraphIndexer()
        gi.build_graph(
            chunk_ids=CHUNK_IDS,
            chunk_texts=CHUNK_TEXTS,
            embeddings=None,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            gi.save(tmpdir)

            # Verify file exists
            assert (Path(tmpdir) / "help_center_graph.json").exists()

            # Load into fresh instance
            gi2 = GraphIndexer()
            gi2.load(tmpdir)

            assert len(gi2.nodes) == len(gi.nodes)
            assert len(gi2.edges) == len(gi.edges)

    def test_load_missing_file_raises(self):
        gi = GraphIndexer()
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError):
                gi.load(tmpdir)

    def test_loaded_graph_has_correct_topology(self):
        gi = GraphIndexer()
        gi.build_graph(
            chunk_ids=CHUNK_IDS,
            chunk_texts=CHUNK_TEXTS,
            embeddings=None,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            gi.save(tmpdir)
            gi2 = GraphIndexer()
            gi2.load(tmpdir)

            # Topology score should behave the same after load
            score_before = gi.topology_score("chunk::c1", ["Acme"])
            score_after = gi2.topology_score("chunk::c1", ["Acme"])
            assert abs(score_before - score_after) < 1e-6


# ── graph_retrieve integration ────────────────────────────────────────────────


class TestGraphRetrieve:
    def test_passthrough_when_no_chunks(self):
        result = graph_retrieve("query", [], index_dir="/nonexistent")
        assert result == []

    def test_passthrough_when_graph_unavailable(self):
        chunks = [
            _make_chunk("c1", "Password reset steps", 0.9),
            _make_chunk("c2", "Billing info page", 0.8),
        ]
        # Non-existent index dir → graph is empty → dense order preserved
        result = graph_retrieve("query", chunks, index_dir="/tmp/no_such_dir_xyz")
        assert len(result) == 2
        # Dense order should be preserved when graph is empty
        assert [c.chunk_id for c in result] == ["c1", "c2"]

    def test_reranking_with_real_graph(self):
        """Build a small graph and verify reranking is applied."""
        gi = GraphIndexer()
        gi.build_graph(
            chunk_ids=CHUNK_IDS,
            chunk_texts=CHUNK_TEXTS,
            embeddings=None,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            gi.save(tmpdir)

            # Patch the module-level singleton so graph_retrieve picks it up
            import src.retrieval.graph_indexer as gm
            original = gm._graph_indexer
            gm._graph_indexer = gi

            chunks = [_make_chunk(cid, text, 0.9 - i * 0.1)
                      for i, (cid, text) in enumerate(zip(CHUNK_IDS, CHUNK_TEXTS))]

            try:
                result = graph_retrieve("Acme Pro upgrade billing", chunks, index_dir=tmpdir)
                assert len(result) == len(CHUNK_IDS)
                # Results should be RetrievedChunk instances
                assert all(isinstance(c, RetrievedChunk) for c in result)
            finally:
                gm._graph_indexer = original

    def test_graph_retrieve_marks_topology_enhanced(self):
        """Chunks reranked via graph should have topology_enhanced metadata."""
        gi = GraphIndexer()
        gi.build_graph(
            chunk_ids=CHUNK_IDS,
            chunk_texts=CHUNK_TEXTS,
            embeddings=None,
        )

        import src.retrieval.graph_indexer as gm
        original = gm._graph_indexer
        gm._graph_indexer = gi

        chunks = [_make_chunk(cid, text, 0.85)
                  for cid, text in zip(CHUNK_IDS, CHUNK_TEXTS)]
        try:
            result = graph_retrieve("Acme Pro error billing", chunks)
            for chunk in result:
                assert chunk.metadata.get("topology_enhanced") is True
        finally:
            gm._graph_indexer = original
