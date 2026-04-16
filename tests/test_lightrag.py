"""
Tests for the LightRAG implementation (llight2 experiment).

Covers:
  - KnowledgeGraph datastructures and serialisation
  - GraphRetriever local and global retrieval
  - Graph-vector fusion (_boost_chunks_by_entities)
  - dual_level_retrieve integration (mocked dense retriever)
  - context_builder graph context formatting
  - Incremental update logic (article deduplication)
"""
from __future__ import annotations

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.indexer import (
    Article,
    Chunk,
    GraphEdge,
    GraphNode,
    KnowledgeBaseIndexer,
    KnowledgeGraph,
)
from src.retrieval.query_processor import (
    GraphRetriever,
    RetrievalMode,
    _boost_chunks_by_entities,
    dual_level_retrieve,
    load_graph_if_available,
)
from src.retrieval.dense import RetrievedChunk
from src.agent.context_builder import _format_graph_context, build_context
from src.agent.intake import Ticket, TicketCategory, Sentiment


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_graph() -> KnowledgeGraph:
    """Build a small test graph with 3 nodes and 2 edges."""
    graph = KnowledgeGraph()
    graph.add_node(GraphNode("password_reset", "Password Reset", "PROCESS",
                             "Steps to reset a lost password", []))
    graph.add_node(GraphNode("login_failure", "Login Failure", "ERROR",
                             "Unable to log in to account", []))
    graph.add_node(GraphNode("two_factor_auth", "Two-Factor Auth", "FEATURE",
                             "Two-factor authentication for security", []))
    graph.add_edge(GraphEdge("login_failure", "password_reset", "RESOLVES",
                             "Reset password to fix login failure", 1.0))
    graph.add_edge(GraphEdge("two_factor_auth", "login_failure", "CAUSES",
                             "2FA can cause login failures if misconfigured", 0.8))
    return graph


def _make_chunk(chunk_id: str, text: str, score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=score,
        article_id="art1",
        article_title="Account Help",
        category="account",
    )


# ── KnowledgeGraph tests ──────────────────────────────────────────────────────

class TestKnowledgeGraph:
    def test_add_node(self):
        graph = KnowledgeGraph()
        graph.add_node(GraphNode("id1", "Feature A", "FEATURE", "desc", []))
        assert "id1" in graph.nodes
        assert len(graph) == 1

    def test_add_node_merges_chunk_ids(self):
        graph = KnowledgeGraph()
        graph.add_node(GraphNode("id1", "Feature A", "FEATURE", "desc", ["chunk1"]))
        graph.add_node(GraphNode("id1", "Feature A", "FEATURE", "desc", ["chunk2"]))
        assert set(graph.nodes["id1"].chunk_ids) == {"chunk1", "chunk2"}

    def test_add_edge_creates_adjacency(self):
        graph = _make_graph()
        assert "password_reset" in graph.adjacency["login_failure"]
        assert "login_failure" in graph.adjacency["password_reset"]

    def test_serialise_round_trip(self):
        graph = _make_graph()
        data = graph.to_dict()
        restored = KnowledgeGraph.from_dict(data)

        assert set(restored.nodes.keys()) == set(graph.nodes.keys())
        assert len(restored.edges) == len(graph.edges)
        assert "password_reset" in restored.adjacency["login_failure"]

    def test_save_and_load(self, tmp_path):
        graph = _make_graph()
        path = str(tmp_path / "graph.json")
        graph.save(path)

        loaded = KnowledgeGraph.load(path)
        assert len(loaded) == len(graph)
        assert len(loaded.edges) == len(graph.edges)


# ── GraphRetriever – local retrieval ─────────────────────────────────────────

class TestGraphRetrieverLocal:
    def test_returns_entity_for_matching_query(self):
        graph = _make_graph()
        ret = GraphRetriever(graph)
        results = ret.local_retrieve("password reset help")
        names = [r["name"] for r in results]
        assert "Password Reset" in names

    def test_expands_to_neighbours(self):
        graph = _make_graph()
        ret = GraphRetriever(graph)
        # "login failure" should expand to its neighbour "Password Reset"
        results = ret.local_retrieve("login failure problem")
        types_names = [(r["type"], r["name"]) for r in results]
        assert any(t == "neighbor" for t, _ in types_names)

    def test_no_match_returns_empty(self):
        graph = _make_graph()
        ret = GraphRetriever(graph)
        results = ret.local_retrieve("completely unrelated xyzzy query")
        assert results == []

    def test_top_k_respected(self):
        graph = _make_graph()
        ret = GraphRetriever(graph)
        results = ret.local_retrieve("password login auth reset", top_k=2)
        assert len(results) <= 2

    def test_source_field_is_local(self):
        graph = _make_graph()
        ret = GraphRetriever(graph)
        results = ret.local_retrieve("password reset")
        assert all(r["source"] == "local" for r in results)


# ── GraphRetriever – global retrieval ────────────────────────────────────────

class TestGraphRetrieverGlobal:
    def test_returns_community_type(self):
        graph = _make_graph()
        ret = GraphRetriever(graph)
        results = ret.global_retrieve("password reset process error")
        assert all(r["type"] == "community" for r in results)

    def test_source_field_is_global(self):
        graph = _make_graph()
        ret = GraphRetriever(graph)
        results = ret.global_retrieve("login password")
        assert all(r["source"] == "global" for r in results)

    def test_no_match_returns_empty(self):
        graph = _make_graph()
        ret = GraphRetriever(graph)
        results = ret.global_retrieve("unrelated xyzzy 99999")
        assert results == []


# ── Graph-vector fusion ───────────────────────────────────────────────────────

class TestGraphVectorFusion:
    def test_boosts_chunks_with_entity_mentions(self):
        chunks = [
            _make_chunk("c1", "To resolve login failure reset your password.", 0.80),
            _make_chunk("c2", "Contact support for billing enquiries.", 0.82),
        ]
        entity_names = {"login failure", "password reset"}
        boosted = _boost_chunks_by_entities(list(chunks), entity_names)

        # c1 mentions entities so its score should be boosted above c2
        scores = {c.chunk_id: c.score for c in boosted}
        assert scores["c1"] > scores["c2"]

    def test_no_entity_mentions_unchanged_order(self):
        chunks = [
            _make_chunk("c1", "Billing and invoices guide.", 0.90),
            _make_chunk("c2", "Subscription management.", 0.85),
        ]
        entity_names = {"login", "password"}
        boosted = _boost_chunks_by_entities(list(chunks), entity_names)
        assert boosted[0].chunk_id == "c1"

    def test_score_capped_at_1(self):
        chunks = [_make_chunk("c1", "password reset login failure auth reset.", 1.0)]
        entity_names = {"password", "login", "auth", "reset"}
        boosted = _boost_chunks_by_entities(list(chunks), entity_names)
        assert boosted[0].score <= 1.0


# ── dual_level_retrieve ───────────────────────────────────────────────────────

class TestDualLevelRetrieve:
    def _make_mock_dense_retriever(self):
        retriever = MagicMock()
        retriever.retrieve.return_value = [
            _make_chunk("c1", "Password reset instructions for locked accounts.", 0.88),
            _make_chunk("c2", "Two-factor authentication setup guide.", 0.75),
        ]
        return retriever

    def test_hybrid_mode_returns_chunks_and_graph_context(self):
        graph = _make_graph()
        retriever = self._make_mock_dense_retriever()
        chunks, graph_ctx = dual_level_retrieve(
            "login failure password", graph, retriever, mode=RetrievalMode.HYBRID
        )
        assert len(chunks) > 0
        assert len(graph_ctx) > 0

    def test_local_mode_no_global_context(self):
        graph = _make_graph()
        retriever = self._make_mock_dense_retriever()
        _, graph_ctx = dual_level_retrieve(
            "password reset", graph, retriever, mode=RetrievalMode.LOCAL
        )
        assert all(c.get("source") == "local" for c in graph_ctx)

    def test_global_mode_no_local_context(self):
        graph = _make_graph()
        retriever = self._make_mock_dense_retriever()
        _, graph_ctx = dual_level_retrieve(
            "password reset", graph, retriever, mode=RetrievalMode.GLOBAL
        )
        assert all(c.get("source") == "global" for c in graph_ctx)

    def test_dense_retriever_called_once(self):
        graph = _make_graph()
        retriever = self._make_mock_dense_retriever()
        dual_level_retrieve("password reset", graph, retriever)
        retriever.retrieve.assert_called_once()


# ── load_graph_if_available ───────────────────────────────────────────────────

class TestLoadGraphIfAvailable:
    def test_returns_none_when_file_missing(self, tmp_path):
        graph = load_graph_if_available(str(tmp_path))
        assert graph is None

    def test_loads_existing_graph(self, tmp_path):
        g = _make_graph()
        g.save(str(tmp_path / "knowledge_graph.json"))
        loaded = load_graph_if_available(str(tmp_path))
        assert loaded is not None
        assert len(loaded) == len(g)

    def test_returns_none_on_corrupt_file(self, tmp_path):
        path = tmp_path / "knowledge_graph.json"
        path.write_text("not valid json {{{")
        result = load_graph_if_available(str(tmp_path))
        assert result is None


# ── context_builder graph context formatting ──────────────────────────────────

class TestFormatGraphContext:
    def test_formats_entities(self):
        ctx = [
            {"type": "entity", "name": "Password Reset", "entity_type": "PROCESS",
             "description": "Reset steps", "score": 0.9, "source": "local"},
        ]
        text = _format_graph_context(ctx)
        assert "Password Reset" in text
        assert "PROCESS" in text

    def test_formats_neighbors_with_relation(self):
        ctx = [
            {"type": "neighbor", "name": "Login Failure", "entity_type": "ERROR",
             "description": "Can't log in", "relation": "RESOLVES",
             "score": 0.7, "source": "local"},
        ]
        text = _format_graph_context(ctx)
        assert "Login Failure" in text
        assert "RESOLVES" in text

    def test_formats_communities(self):
        ctx = [
            {"type": "community", "entity_type": "PROCESS",
             "entities": ["Password Reset"], "description": "Related process concepts",
             "score": 0.5, "source": "global"},
        ]
        text = _format_graph_context(ctx)
        assert "Topic Communities" in text
        assert "Related process concepts" in text

    def test_empty_context_returns_empty_string(self):
        assert _format_graph_context([]) == ""

    def test_unknown_type_ignored(self):
        ctx = [{"type": "unknown", "name": "Foo"}]
        result = _format_graph_context(ctx)
        assert result == ""


class TestBuildContextWithGraphContext:
    def _make_ticket(self) -> Ticket:
        return Ticket(
            ticket_id="t1",
            customer_id="c1",
            message="I cannot log in",
            subject="Login issue",
            category=TicketCategory.ACCOUNT,
            sentiment=Sentiment.FRUSTRATED,
        )

    def test_graph_section_present_when_context_provided(self):
        ticket = self._make_ticket()
        chunks = [_make_chunk("c1", "Reset password guide.", 0.90)]
        graph_ctx = [
            {"type": "entity", "name": "Password Reset", "entity_type": "PROCESS",
             "description": "Steps", "score": 0.9, "source": "local"},
        ]
        result = build_context(ticket, chunks, graph_context=graph_ctx)
        assert "Knowledge Graph Context" in result
        assert "Password Reset" in result

    def test_no_graph_section_when_no_graph_context(self):
        ticket = self._make_ticket()
        chunks = [_make_chunk("c1", "Reset password guide.", 0.90)]
        result = build_context(ticket, chunks)
        assert "Knowledge Graph Context" not in result

    def test_kb_articles_still_present_with_graph_context(self):
        ticket = self._make_ticket()
        chunks = [_make_chunk("c1", "Reset password guide.", 0.90)]
        graph_ctx = [
            {"type": "entity", "name": "Password Reset", "entity_type": "PROCESS",
             "description": "Steps", "score": 0.9, "source": "local"},
        ]
        result = build_context(ticket, chunks, graph_context=graph_ctx)
        assert "Relevant Knowledge Base Articles" in result
        assert "Reset password guide" in result


# ── Incremental update deduplication ─────────────────────────────────────────

class TestKnowledgeBaseIndexerIncremental:
    def test_skips_already_indexed_articles(self, tmp_path):
        """update_index should skip articles whose IDs are already in metadata."""
        # Write fake existing metadata
        existing_meta = [{"article_id": "art1", "chunk_id": "art1_chunk_0",
                           "article_title": "T", "category": "g", "text": "hello",
                           "source_url": "", "updated_at": ""}]
        meta_path = tmp_path / "help_center_meta.json"
        meta_path.write_text(json.dumps(existing_meta))

        new_articles = [
            Article("art1", "T", "body1", "g", "", "2024-01-01"),  # already indexed
            Article("art2", "T2", "body2", "g", "", "2024-01-02"),  # new
        ]

        indexer = KnowledgeBaseIndexer.__new__(KnowledgeBaseIndexer)
        indexer.chunk_size = 512
        indexer.overlap = 0
        indexer.embedding_model = "text-embedding-3-small"

        # Build a mock faiss module to avoid needing the C extension installed
        mock_faiss = MagicMock()
        mock_faiss_index = MagicMock()
        mock_faiss_index.ntotal = 1
        mock_faiss.read_index.side_effect = FileNotFoundError
        mock_faiss.IndexFlatIP.return_value = mock_faiss_index

        import sys
        import numpy as np

        mock_openai_module = MagicMock()

        with patch.object(indexer, "chunk_article") as mock_chunk, \
             patch("src.retrieval.indexer.KnowledgeGraph.load", side_effect=FileNotFoundError), \
             patch.dict(sys.modules, {"faiss": mock_faiss, "openai": mock_openai_module}), \
             patch("openai.OpenAI") as mock_openai:

            # Setup mock embedding response
            mock_embedding = MagicMock()
            mock_embedding.data = [MagicMock(embedding=[0.1] * 10)]
            mock_openai.return_value.embeddings.create.return_value = mock_embedding

            mock_chunk.return_value = iter([
                Chunk("art2_chunk_0", "art2", "T2", "g", "body2", "", "2024-01-02")
            ])

            with patch("numpy.array", return_value=np.zeros((1, 10), dtype=np.float32)):
                indexer.update_index(new_articles, output_dir=str(tmp_path), build_graph=False)

            # chunk_article should only be called for art2 (not art1)
            mock_chunk.assert_called_once()
            called_article = mock_chunk.call_args[0][0]
            assert called_article.article_id == "art2"
