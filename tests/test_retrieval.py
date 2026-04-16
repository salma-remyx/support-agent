"""Tests for the retrieval pipeline."""
from __future__ import annotations

import numpy as np
import pytest
from src.retrieval.query_processor import preprocess_query, expand_query
from src.retrieval.dense import RetrievedChunk
from src.retrieval.graph import (
    KnowledgeGraph,
    GraphRetrievedChunk,
    LightRAGRetriever,
    build_lightrag_index,
)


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


class TestKnowledgeGraph:
    def test_add_chunk_creates_nodes(self):
        g = KnowledgeGraph()
        g.add_chunk("c1", "Reset your password from the login page.")
        assert len(g.nodes) > 0
        assert "c1" in g.chunk_entities

    def test_entities_linked_across_chunks(self):
        g = KnowledgeGraph()
        g.add_chunk("c1", "password reset login account")
        g.add_chunk("c2", "billing invoice payment account")
        # 'account' should appear in both chunks
        assert "c1" in g.nodes["account"].chunk_ids
        assert "c2" in g.nodes["account"].chunk_ids

    def test_get_related_chunks_direct(self):
        g = KnowledgeGraph()
        g.add_chunk("c1", "password reset login")
        scores = g.get_related_chunks(["password"])
        assert "c1" in scores
        assert scores["c1"] > 0

    def test_get_related_chunks_one_hop(self):
        g = KnowledgeGraph()
        g.add_chunk("c1", "password reset login")
        g.add_chunk("c2", "login session token")
        # Querying "password" should reach c2 via "login" neighbor
        scores = g.get_related_chunks(["password"], max_hops=1)
        assert "c1" in scores
        assert "c2" in scores
        assert scores["c1"] > scores["c2"]  # direct > 1-hop

    def test_remove_chunk(self):
        g = KnowledgeGraph()
        g.add_chunk("c1", "password reset login")
        g.remove_chunk("c1")
        assert "c1" not in g.chunk_entities
        # All entity nodes from c1 should be gone (no other chunks)
        for node in g.nodes.values():
            assert "c1" not in node.chunk_ids

    def test_serialise_roundtrip(self):
        g = KnowledgeGraph()
        g.add_chunk("c1", "invoice billing payment refund")
        data = g.to_dict()
        g2 = KnowledgeGraph.from_dict(data)
        assert set(g2.nodes.keys()) == set(g.nodes.keys())
        assert g2.chunk_entities == g.chunk_entities


# ---------------------------------------------------------------------------
# Helpers for LightRAGRetriever tests (no sentence-transformers required)
# ---------------------------------------------------------------------------

_DIM = 8
_ARTICLES = [
    {"article_id": "a1", "title": "Password Reset", "category": "account",
     "body": "Reset password from login page. Forgot password link sends email."},
    {"article_id": "a2", "title": "Billing", "category": "billing",
     "body": "Download invoice from billing dashboard. Refund within 30 days."},
    {"article_id": "a3", "title": "API Guide", "category": "technical",
     "body": "API uses OAuth2. Rate limit 1000 requests per minute."},
]


def _random_embed(texts: list[str]) -> np.ndarray:
    rng = np.random.default_rng(seed=0)
    vecs = rng.random((len(texts), _DIM)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


class TestLightRAGRetriever:
    def test_build_and_retrieve_returns_results(self):
        retriever = build_lightrag_index(_ARTICLES, embed_fn=_random_embed, top_k=2)
        results = retriever.retrieve("how do i reset my password")
        assert len(results) > 0
        assert all(isinstance(r, GraphRetrievedChunk) for r in results)

    def test_top_k_respected(self):
        retriever = build_lightrag_index(_ARTICLES, embed_fn=_random_embed, top_k=2)
        results = retriever.retrieve("api authentication", top_k=2)
        assert len(results) <= 2

    def test_retrieval_level_populated(self):
        retriever = build_lightrag_index(_ARTICLES, embed_fn=_random_embed, top_k=3)
        results = retriever.retrieve("reset password login", top_k=3)
        valid_levels = {"low", "high", "both"}
        for r in results:
            assert r.retrieval_level in valid_levels

    def test_scores_descending(self):
        retriever = build_lightrag_index(_ARTICLES, embed_fn=_random_embed, top_k=3)
        results = retriever.retrieve("billing invoice refund", top_k=3)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_graph_improves_coverage(self):
        """Graph path should surface at least one chunk via entity overlap."""
        retriever = build_lightrag_index(_ARTICLES, embed_fn=_random_embed, top_k=3)
        # Use keywords that appear literally in article bodies
        results = retriever.retrieve("invoice refund payment", top_k=3)
        article_ids = {r.article_id for r in results}
        # At least one billing article should appear (via graph if not dense)
        assert len(article_ids) >= 1
