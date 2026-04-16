"""Tests for LightRAG graph-based indexing and dual-level retrieval."""
from __future__ import annotations

import pytest
from src.retrieval.graph_indexer import KnowledgeGraph, extract_entities


class TestExtractEntities:
    def test_extracts_capitalized_phrases(self):
        text = "Go to Account Settings and click Security Options."
        entities = extract_entities(text)
        lower = [e.lower() for e in entities]
        assert "account settings" in lower or any("account" in e.lower() for e in entities)

    def test_extracts_acronyms(self):
        text = "Enable MFA via TOTP or SMS."
        entities = extract_entities(text)
        upper = [e.upper() for e in entities]
        assert "MFA" in upper or "TOTP" in upper or "SMS" in upper

    def test_extracts_hyphenated_terms(self):
        text = "Use two-factor authentication and rate-limiting."
        entities = extract_entities(text)
        lower = [e.lower() for e in entities]
        assert any("two-factor" in e or "rate-limiting" in e for e in lower)

    def test_filters_short_terms(self):
        entities = extract_entities("to be or not to be")
        assert all(len(e) >= 3 for e in entities)

    def test_deduplicates(self):
        text = "Settings Settings Settings"
        entities = extract_entities(text)
        lower = [e.lower() for e in entities]
        assert lower.count("settings") <= 1

    def test_respects_max_entities(self):
        long_text = " ".join(f"Entity{i}" for i in range(100))
        entities = extract_entities(long_text, max_entities=5)
        assert len(entities) <= 5

    def test_empty_text(self):
        assert extract_entities("") == []


class TestKnowledgeGraph:
    def _make_graph(self) -> KnowledgeGraph:
        g = KnowledgeGraph()
        g.add_chunk("chunk_1", ["password", "reset", "security"])
        g.add_chunk("chunk_2", ["billing", "refund", "payment"])
        g.add_chunk("chunk_3", ["password", "security", "two-factor"])
        return g

    def test_entities_added(self):
        g = self._make_graph()
        assert "password" in g.entities
        assert "billing" in g.entities

    def test_chunk_entity_mapping(self):
        g = self._make_graph()
        chunks = g.get_chunks_for_entity("password")
        assert "chunk_1" in chunks
        assert "chunk_3" in chunks

    def test_co_occurrence_edges(self):
        g = self._make_graph()
        neighbors = g.get_neighbors("password")
        assert "reset" in neighbors
        assert "security" in neighbors

    def test_hub_entities_ordering(self):
        g = self._make_graph()
        hubs = g.get_hub_entities(top_k=3)
        # "password" and "security" appear in 2 chunks each — should rank high
        assert len(hubs) <= 3
        assert "password" in hubs or "security" in hubs

    def test_incremental_update(self):
        g = self._make_graph()
        initial_entity_count = len(g.entities)
        g.incremental_update("chunk_4", ["webhook", "api"])
        assert len(g.entities) > initial_entity_count
        assert "webhook" in g.entities

    def test_save_and_load(self, tmp_path):
        g = self._make_graph()
        path = str(tmp_path / "graph.json")
        g.save(path)
        g2 = KnowledgeGraph.load(path)
        assert set(g2.entities.keys()) == set(g.entities.keys())
        assert g2.get_chunks_for_entity("password") == g.get_chunks_for_entity("password")

    def test_stats(self):
        g = self._make_graph()
        stats = g.stats()
        assert stats["num_entities"] > 0
        assert stats["num_chunks"] == 3
        assert stats["num_edges"] > 0

    def test_unknown_entity_returns_empty(self):
        g = self._make_graph()
        assert g.get_chunks_for_entity("nonexistent") == []
        assert g.get_neighbors("nonexistent") == []


class TestDualLevelRetriever:
    """Tests for DualLevelRetriever using a mock DenseRetriever."""

    def _make_chunks(self):
        from src.retrieval.dense import RetrievedChunk

        return [
            RetrievedChunk(
                chunk_id="c1",
                text="To reset your password, go to Security Settings.",
                score=0.85,
                article_id="art1",
                article_title="Password Reset",
                category="account",
            ),
            RetrievedChunk(
                chunk_id="c2",
                text="Refunds are processed in 5-7 business days.",
                score=0.80,
                article_id="art2",
                article_title="Billing",
                category="billing",
            ),
            RetrievedChunk(
                chunk_id="c3",
                text="Security settings also cover two-factor authentication.",
                score=0.75,
                article_id="art3",
                article_title="Security",
                category="security",
            ),
        ]

    def _make_retriever(self, mode: str = "hybrid"):
        from unittest.mock import MagicMock
        from src.retrieval.query_processor import DualLevelRetriever

        chunks = self._make_chunks()
        mock_dense = MagicMock()
        mock_dense.retrieve.return_value = chunks

        g = KnowledgeGraph()
        g.add_chunk("c1", ["password", "security", "settings"])
        g.add_chunk("c2", ["billing", "refund"])
        g.add_chunk("c3", ["security", "two-factor"])

        return DualLevelRetriever(mock_dense, g, mode=mode)

    def test_local_retrieve_returns_list(self):
        r = self._make_retriever("local")
        results = r.local_retrieve("reset password", top_k=3)
        assert isinstance(results, list)
        assert len(results) <= 3

    def test_global_retrieve_returns_list(self):
        r = self._make_retriever("global")
        results = r.global_retrieve("security issue", top_k=3)
        assert isinstance(results, list)

    def test_hybrid_deduplicates(self):
        r = self._make_retriever("hybrid")
        results = r.retrieve("password security", top_k=5)
        chunk_ids = [c.chunk_id for c in results]
        assert len(chunk_ids) == len(set(chunk_ids))

    def test_mode_local(self):
        r = self._make_retriever("local")
        results = r.retrieve("password", top_k=3)
        assert isinstance(results, list)

    def test_mode_global(self):
        r = self._make_retriever("global")
        results = r.retrieve("password", top_k=3)
        assert isinstance(results, list)

    def test_top_k_respected(self):
        r = self._make_retriever("hybrid")
        results = r.retrieve("anything", top_k=2)
        assert len(results) <= 2
