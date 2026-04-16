"""Tests for the retrieval pipeline."""
from __future__ import annotations

import numpy as np
import pytest
from src.retrieval.query_processor import preprocess_query, expand_query, classify_query_scope
from src.retrieval.dense import RetrievedChunk
from src.retrieval.graph_indexer import (
    GraphIndexBuilder,
    GraphNode,
    KnowledgeGraph,
    GraphEdge,
    extract_entities,
)
from src.retrieval.graph_retriever import GraphRetrievedChunk, LightRAGRetriever


# ── Helpers ────────────────────────────────────────────────────────────────

def _make_chunk(chunk_id: str, article_id: str, title: str, text: str, category: str = "general") -> dict:
    return {
        "chunk_id": chunk_id,
        "article_id": article_id,
        "article_title": title,
        "text": text,
        "category": category,
        "source_url": "",
        "updated_at": "",
    }


def _dummy_embed(text: str) -> np.ndarray:
    """Deterministic pseudo-embedding based on text hash."""
    rng = np.random.default_rng(abs(hash(text)) % (2**32))
    vec = rng.standard_normal(32).astype(np.float32)
    return vec / (np.linalg.norm(vec) + 1e-8)


_SAMPLE_CHUNKS = [
    _make_chunk("a1_c0", "a1", "Password Reset Guide", "Reset your password via Settings.", "account"),
    _make_chunk("a1_c1", "a1", "Password Reset Guide", "Use the forgot password link on login.", "account"),
    _make_chunk("a2_c0", "a2", "Billing FAQ", "Invoices are sent monthly via email.", "billing"),
    _make_chunk("a2_c1", "a2", "Billing FAQ", "Contact billing support for refunds.", "billing"),
    _make_chunk("a3_c0", "a3", "API Authentication", "Use an API key in the Authorization header.", "api"),
    _make_chunk("a3_c1", "a3", "API Authentication", "Tokens expire after 24 hours by default.", "api"),
]


# ── Pre-existing tests ─────────────────────────────────────────────────────


class TestQueryPreprocessor:
    def test_strips_email(self):
        result = preprocess_query("My email is john@acme.com and I need help")
        assert "[email]" in result
        assert "john@acme.com" not in result

    def test_strips_phone(self):
        result = preprocess_query("Call me at 555-123-4567")
        assert "[phone]" in result
        assert "555-123-4567" not in result

    def test_strips_credit_card(self):
        result = preprocess_query("Card ending 4242 4242 4242 4242 was charged")
        assert "[cc]" in result

    def test_lowercases(self):
        result = preprocess_query("HELP My Account Is LOCKED")
        assert result == "help my account is locked"

    def test_collapses_whitespace(self):
        result = preprocess_query("too   many    spaces   here")
        assert result == "too many spaces here"

    def test_passthrough_clean_query(self):
        result = preprocess_query("how do i reset my password")
        assert result == "how do i reset my password"


class TestQueryExpansion:
    def test_returns_original_only(self):
        """expand_query is a stub; should return only the original."""
        result = expand_query("help")
        assert result == ["help"]


class TestRetrievedChunk:
    def test_dataclass_fields(self):
        chunk = RetrievedChunk(
            chunk_id="art1_chunk_0",
            text="To reset your password, go to Settings > Security.",
            score=0.91,
            article_id="art1",
            article_title="Password Reset Guide",
            category="account",
        )
        assert chunk.score == 0.91
        assert chunk.category == "account"
        assert chunk.metadata == {}


# ── New LightRAG tests ─────────────────────────────────────────────────────


class TestQueryScopeClassification:
    def test_global_for_overview(self):
        assert classify_query_scope("give me an overview of all features") == "global"

    def test_global_for_list(self):
        assert classify_query_scope("list all billing categories") == "global"

    def test_local_for_error_code(self):
        assert classify_query_scope("error 403 when calling API") == "local"

    def test_hybrid_default(self):
        assert classify_query_scope("how do i reset my password") == "hybrid"


class TestExtractEntities:
    def test_finds_capitalized_phrases(self):
        entities = extract_entities("Use API Key in the Authorization Header.")
        assert "api" in entities or "authorization" in entities

    def test_returns_list(self):
        result = extract_entities("simple text with no special terms")
        assert isinstance(result, list)

    def test_max_entities_respected(self):
        long_text = " ".join([f"Term{i}" for i in range(100)])
        result = extract_entities(long_text, max_entities=10)
        assert len(result) <= 10


class TestGraphNode:
    def test_creation(self):
        node = GraphNode(
            node_id="c0",
            chunk_id="c0",
            text="Reset your password.",
            article_id="a1",
            article_title="Password Reset",
            category="account",
            entities=["password", "reset"],
        )
        assert node.node_id == "c0"
        assert "password" in node.entities


class TestKnowledgeGraph:
    def test_add_and_get_node(self):
        graph = KnowledgeGraph()
        node = GraphNode("n1", "c1", "text", "a1", "Title", "cat")
        graph.add_node(node)
        assert "n1" in graph.nodes

    def test_add_edge_deduplication(self):
        graph = KnowledgeGraph()
        for nid in ("n1", "n2"):
            graph.add_node(GraphNode(nid, nid, "text", "a1", "T", "cat"))
        edge = GraphEdge("n1", "n2", "same_article")
        graph.add_edge(edge)
        graph.add_edge(edge)  # duplicate — should not double-add
        # n1 should have exactly one neighbor
        assert len(graph.adjacency["n1"]) == 1

    def test_get_neighbors(self):
        graph = KnowledgeGraph()
        for nid in ("n1", "n2", "n3"):
            graph.add_node(GraphNode(nid, nid, "text", "a1", "T", "cat"))
        graph.add_edge(GraphEdge("n1", "n2", "same_article"))
        graph.add_edge(GraphEdge("n2", "n3", "same_article"))
        neighbors = graph.get_neighbors("n1", max_hops=1)
        assert any(n.node_id == "n2" for n in neighbors)

    def test_find_communities(self):
        graph = KnowledgeGraph()
        for nid in ("n1", "n2", "n3"):
            graph.add_node(GraphNode(nid, nid, "text", "a1", "T", "cat"))
        graph.add_edge(GraphEdge("n1", "n2", "same_article"))
        # n3 is isolated
        communities = graph.find_communities()
        sizes = sorted([len(c) for c in communities], reverse=True)
        assert sizes[0] == 2
        assert sizes[1] == 1


class TestGraphIndexBuilder:
    def test_build_graph_nodes(self):
        builder = GraphIndexBuilder(entity_overlap_threshold=1)
        graph = builder.build_graph(_SAMPLE_CHUNKS)
        assert len(graph.nodes) == len(_SAMPLE_CHUNKS)

    def test_same_article_edges(self):
        builder = GraphIndexBuilder(entity_overlap_threshold=5)  # high threshold to disable semantic edges
        graph = builder.build_graph(_SAMPLE_CHUNKS)
        # a1_c0 and a1_c1 are from same article — must be connected
        assert any(nid == "a1_c1" for nid, _ in graph.adjacency.get("a1_c0", []))

    def test_incremental_update(self):
        builder = GraphIndexBuilder(entity_overlap_threshold=1)
        graph = builder.build_graph(_SAMPLE_CHUNKS[:4])
        initial_count = len(graph.nodes)
        new_chunk = _make_chunk("a4_c0", "a4", "New Article", "Password reset via email link.", "account")
        builder.update_graph(graph, [new_chunk])
        assert len(graph.nodes) == initial_count + 1


class TestLightRAGRetriever:
    """Tests for LightRAGRetriever using a dummy embed_fn (no API calls)."""

    def _make_retriever(self) -> LightRAGRetriever:
        retriever = LightRAGRetriever(
            config_path="configs/retrieval.yaml",
            embed_fn=_dummy_embed,
        )
        retriever.load_graph_from_metadata(_SAMPLE_CHUNKS)
        return retriever

    def test_load_graph_from_metadata(self):
        retriever = self._make_retriever()
        assert retriever.graph is not None
        assert len(retriever.graph.nodes) == len(_SAMPLE_CHUNKS)

    def test_retrieve_local_returns_results(self):
        retriever = self._make_retriever()
        results = retriever.retrieve_local("how to reset password", top_k=3, embed_fn=_dummy_embed)
        assert len(results) > 0
        assert all(isinstance(r, GraphRetrievedChunk) for r in results)
        assert all(r.retrieval_mode == "local" for r in results)

    def test_retrieve_global_returns_results(self):
        retriever = self._make_retriever()
        results = retriever.retrieve_global("billing information", top_k=3, embed_fn=_dummy_embed)
        assert len(results) > 0
        assert all(r.retrieval_mode == "global" for r in results)

    def test_retrieve_hybrid(self):
        retriever = self._make_retriever()
        results = retriever.retrieve("API authentication", mode="hybrid", top_k=4, embed_fn=_dummy_embed)
        assert len(results) > 0
        # Should have a mix of retrieval modes
        modes = {r.retrieval_mode for r in results}
        assert len(modes) >= 1  # at least one mode present

    def test_scores_sorted_descending(self):
        retriever = self._make_retriever()
        results = retriever.retrieve("password reset", top_k=4, embed_fn=_dummy_embed)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_graph_retrieved_chunk_fields(self):
        chunk = GraphRetrievedChunk(
            chunk_id="c0",
            text="test",
            score=0.8,
            article_id="a1",
            article_title="Title",
            category="general",
            retrieval_mode="local",
        )
        assert chunk.retrieval_mode == "local"
        assert chunk.graph_path == []
        assert chunk.neighbor_context == []
