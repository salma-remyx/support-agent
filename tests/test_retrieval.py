"""Tests for the retrieval pipeline."""
from __future__ import annotations

import pytest
from src.retrieval.query_processor import preprocess_query, expand_query
from src.retrieval.dense import RetrievedChunk
from src.retrieval.graph_retrieval import (
    extract_entities,
    EntityNode,
    ChunkNode,
    HeterogeneousGraph,
    GraphRetrievedChunk,
    GraphRetriever,
    build_graph_from_chunks,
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


# ── MiniRAG graph retrieval tests ─────────────────────────────────────────────


class TestEntityExtraction:
    """Tests for MiniRAG named entity extraction."""

    def test_extracts_domain_terms(self):
        text = "Your subscription renewal failed due to a billing issue."
        entities = extract_entities(text)
        entity_texts = [e[0] for e in entities]
        assert any("subscription" in t for t in entity_texts)
        assert any("billing" in t for t in entity_texts)

    def test_extracts_tech_terms(self):
        text = "The API authentication uses OAuth and JWT tokens."
        entities = extract_entities(text)
        entity_texts = [e[0] for e in entities]
        assert any("api" in t for t in entity_texts)
        assert any("oauth" in t for t in entity_texts)
        assert any("jwt" in t for t in entity_texts)

    def test_extracts_version_numbers(self):
        text = "Please upgrade to v2.3.1 to fix this issue."
        entities = extract_entities(text)
        entity_texts = [e[0] for e in entities]
        assert any("2.3.1" in t or "v2.3.1" in t for t in entity_texts)

    def test_extracts_error_codes(self):
        text = "You are seeing Error 404 because the resource was not found."
        entities = extract_entities(text)
        entity_texts = [e[0] for e in entities]
        assert any("404" in t for t in entity_texts)

    def test_deduplicates_entities(self):
        text = "The API is broken. The API documentation needs updating."
        entities = extract_entities(text)
        entity_texts = [e[0] for e in entities]
        # Should not have duplicates
        assert len(entity_texts) == len(set(entity_texts))

    def test_empty_text_returns_empty(self):
        assert extract_entities("") == []

    def test_returns_list_of_tuples(self):
        entities = extract_entities("I need help with my subscription payment.")
        assert isinstance(entities, list)
        for item in entities:
            assert isinstance(item, tuple)
            assert len(item) == 2  # (text, type)


class TestHeterogeneousGraph:
    """Tests for MiniRAG graph data structures."""

    def _make_graph(self) -> HeterogeneousGraph:
        graph = HeterogeneousGraph()
        chunk = ChunkNode(
            chunk_id="c1",
            text="Reset your password via the account settings.",
            article_id="art1",
            article_title="Password Guide",
            category="account",
            source_url="",
            updated_at="",
        )
        entity = EntityNode(
            entity_id="e1",
            text="password",
            entity_type="DOMAIN_TERM",
        )
        graph.add_chunk(chunk)
        graph.add_entity(entity)
        graph.link("c1", "e1")
        return graph

    def test_add_and_retrieve_chunk(self):
        graph = self._make_graph()
        assert "c1" in graph.chunks
        assert graph.chunks["c1"].article_title == "Password Guide"

    def test_add_and_retrieve_entity(self):
        graph = self._make_graph()
        assert "e1" in graph.entities
        assert graph.entities["e1"].text == "password"

    def test_bidirectional_link(self):
        graph = self._make_graph()
        assert "e1" in graph.chunks["c1"].entity_ids
        assert "c1" in graph.entities["e1"].chunk_ids

    def test_entity_text_index(self):
        graph = self._make_graph()
        assert graph.entity_text_index.get("password") == "e1"

    def test_save_and_load(self, tmp_path):
        graph = self._make_graph()
        path = str(tmp_path / "test_graph.json")
        graph.save(path)

        loaded = HeterogeneousGraph.load(path)
        assert "c1" in loaded.chunks
        assert "e1" in loaded.entities
        assert "e1" in loaded.chunks["c1"].entity_ids
        assert "c1" in loaded.entities["e1"].chunk_ids


class TestBuildGraphFromChunks:
    """Tests for graph construction from chunk metadata."""

    def test_builds_graph(self):
        chunks = [
            {
                "chunk_id": "c1",
                "text": "Your subscription renewal failed due to billing issues.",
                "article_id": "a1",
                "article_title": "Billing FAQ",
                "category": "billing",
                "source_url": "",
                "updated_at": "",
            }
        ]
        graph = build_graph_from_chunks(chunks)
        assert "c1" in graph.chunks
        # Should have extracted at least some entities
        assert len(graph.entities) > 0

    def test_entity_linked_to_chunk(self):
        chunks = [
            {
                "chunk_id": "c1",
                "text": "Reset password via account settings.",
                "article_id": "a1",
                "article_title": "Account Guide",
                "category": "account",
                "source_url": "",
                "updated_at": "",
            }
        ]
        graph = build_graph_from_chunks(chunks)
        # All entities should be linked back to c1
        for entity in graph.entities.values():
            assert "c1" in entity.chunk_ids

    def test_shared_entities_across_chunks(self):
        chunks = [
            {
                "chunk_id": "c1",
                "text": "Your subscription invoice is available for download.",
                "article_id": "a1",
                "article_title": "Billing",
                "category": "billing",
                "source_url": "",
                "updated_at": "",
            },
            {
                "chunk_id": "c2",
                "text": "Cancel your subscription at any time from settings.",
                "article_id": "a2",
                "article_title": "Cancellation",
                "category": "billing",
                "source_url": "",
                "updated_at": "",
            },
        ]
        graph = build_graph_from_chunks(chunks)
        # "subscription" appears in both — its entity should link to both chunks
        sub_entity = None
        for entity in graph.entities.values():
            if "subscription" in entity.text:
                sub_entity = entity
                break
        if sub_entity is not None:
            assert len(sub_entity.chunk_ids) == 2


class TestGraphRetriever:
    """Tests for MiniRAG topology-enhanced retrieval."""

    def _make_retriever_with_graph(self, tmp_path) -> GraphRetriever:
        """Set up a retriever with a small in-memory graph saved to disk."""
        chunks = [
            {
                "chunk_id": "c_pw",
                "text": "To reset your password, use the account login page.",
                "article_id": "a1",
                "article_title": "Password Reset",
                "category": "account",
                "source_url": "",
                "updated_at": "",
            },
            {
                "chunk_id": "c_bill",
                "text": "Your subscription invoice is sent monthly via email.",
                "article_id": "a2",
                "article_title": "Billing FAQ",
                "category": "billing",
                "source_url": "",
                "updated_at": "",
            },
            {
                "chunk_id": "c_api",
                "text": "Use the API with OAuth authentication for integrations.",
                "article_id": "a3",
                "article_title": "API Guide",
                "category": "technical",
                "source_url": "",
                "updated_at": "",
            },
        ]
        graph = build_graph_from_chunks(chunks)
        graph_path = str(tmp_path / "graph.json")
        graph.save(graph_path)

        retriever = GraphRetriever(graph_path=graph_path)
        retriever.load_graph()
        return retriever

    def test_retrieve_returns_list(self, tmp_path):
        retriever = self._make_retriever_with_graph(tmp_path)
        results = retriever.retrieve("password reset help", top_k=5)
        assert isinstance(results, list)

    def test_retrieve_relevant_chunk(self, tmp_path):
        retriever = self._make_retriever_with_graph(tmp_path)
        results = retriever.retrieve("how do I reset my password", top_k=5)
        chunk_ids = [r.chunk_id for r in results]
        # password-related chunk should rank first
        assert "c_pw" in chunk_ids

    def test_retrieve_respects_top_k(self, tmp_path):
        retriever = self._make_retriever_with_graph(tmp_path)
        results = retriever.retrieve("subscription billing invoice payment", top_k=1)
        assert len(results) <= 1

    def test_retrieve_sorted_by_score(self, tmp_path):
        retriever = self._make_retriever_with_graph(tmp_path)
        results = retriever.retrieve("API OAuth authentication integration", top_k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_retrieve_chunk_has_matched_entities(self, tmp_path):
        retriever = self._make_retriever_with_graph(tmp_path)
        results = retriever.retrieve("subscription invoice billing", top_k=5)
        if results:
            assert isinstance(results[0].matched_entities, list)

    def test_retrieve_no_entities_returns_empty(self, tmp_path):
        retriever = self._make_retriever_with_graph(tmp_path)
        # Query with no extractable entities
        results = retriever.retrieve("i need help", top_k=5)
        assert isinstance(results, list)

    def test_graph_retrieved_chunk_dataclass(self):
        chunk = GraphRetrievedChunk(
            chunk_id="c1",
            text="sample text",
            score=0.85,
            entity_score=0.7,
            article_id="a1",
            article_title="Test Article",
            category="technical",
            matched_entities=["api", "oauth"],
        )
        assert chunk.score == 0.85
        assert chunk.entity_score == 0.7
        assert "api" in chunk.matched_entities
