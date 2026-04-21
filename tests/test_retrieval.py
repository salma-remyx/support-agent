"""Tests for the retrieval pipeline, including LightRAG graph-structured retrieval."""
from __future__ import annotations

import pytest
from src.retrieval.query_processor import (
    preprocess_query,
    expand_query,
    build_dual_level_query,
    QueryMode,
    DualLevelQuery,
)
from src.retrieval.dense import RetrievedChunk
from src.retrieval.graph_store import (
    GraphNode,
    GraphEdge,
    GraphStore,
    extract_entities,
)
from src.retrieval.indexer import Article, Chunk, GraphBuilder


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


# ── LightRAG: Dual-Level Query Tests ─────────────────────────────────────


class TestDualLevelQuery:
    def test_returns_dual_level_query(self):
        result = build_dual_level_query("How do I reset my PasswordManager?")
        assert isinstance(result, DualLevelQuery)
        assert result.original == "How do I reset my PasswordManager?"
        assert result.preprocessed == "how do i reset my passwordmanager?"

    def test_local_terms_extract_camel_case(self):
        result = build_dual_level_query("PasswordReset is broken for my AccountSettings")
        assert "PasswordReset" in result.local_terms
        assert "AccountSettings" in result.local_terms

    def test_local_terms_extract_acronyms(self):
        result = build_dual_level_query("Getting an SSO error with the API")
        assert "SSO" in result.local_terms
        assert "API" in result.local_terms

    def test_global_terms_are_content_words(self):
        result = build_dual_level_query("how do i cancel my subscription plan")
        # Stop words should be excluded
        assert "how" not in result.global_terms
        assert "the" not in result.global_terms
        assert "my" not in result.global_terms
        # Content words should be included
        assert "cancel" in result.global_terms or "subscription" in result.global_terms

    def test_query_mode_hybrid_default(self):
        result = build_dual_level_query("billing issue")
        assert result.mode == QueryMode.HYBRID

    def test_query_mode_local(self):
        result = build_dual_level_query("billing issue", mode=QueryMode.LOCAL)
        assert result.mode == QueryMode.LOCAL

    def test_query_mode_global(self):
        result = build_dual_level_query("billing issue", mode=QueryMode.GLOBAL)
        assert result.mode == QueryMode.GLOBAL

    def test_pii_stripped_in_preprocessed(self):
        result = build_dual_level_query("Email me at user@example.com about my API issue")
        assert "[email]" in result.preprocessed
        assert "user@example.com" not in result.preprocessed


# ── LightRAG: Graph Store Tests ───────────────────────────────────────────


class TestExtractEntities:
    def test_extracts_camel_case(self):
        entities = dict(extract_entities("Use PasswordReset to fix AccountLockout issues"))
        assert "PasswordReset" in entities
        assert "AccountLockout" in entities
        assert entities["PasswordReset"] == "technical"

    def test_extracts_acronyms(self):
        entities = dict(extract_entities("The API uses SSO for authentication"))
        assert "API" in entities
        assert "SSO" in entities
        assert entities["API"] == "acronym"

    def test_extracts_title_phrases(self):
        entities = dict(extract_entities("Visit the Help Center for Knowledge Base articles"))
        assert "Help Center" in entities or "Knowledge Base" in entities

    def test_deduplicates_entities(self):
        entities = extract_entities("PasswordReset PasswordReset PasswordReset")
        entity_names = [e for e, _ in entities]
        assert entity_names.count("PasswordReset") == 1

    def test_empty_text(self):
        assert extract_entities("") == []

    def test_plain_text_no_entities(self):
        # Sentence with no capitalized terms, acronyms, or CamelCase
        result = extract_entities("how do i reset the password for my account")
        assert result == []


class TestGraphNode:
    def test_serialization_round_trip(self):
        node = GraphNode(
            node_id="abc123",
            entity="PasswordReset",
            entity_type="technical",
            description="Use PasswordReset to recover access",
            chunk_ids=["art1_chunk_0"],
            article_ids=["art1"],
            frequency=2,
        )
        data = node.to_dict()
        restored = GraphNode.from_dict(data)
        assert restored.node_id == node.node_id
        assert restored.entity == node.entity
        assert restored.frequency == node.frequency
        assert restored.chunk_ids == node.chunk_ids


class TestGraphEdge:
    def test_serialization_round_trip(self):
        edge = GraphEdge(
            source_id="abc123",
            target_id="def456",
            relation="co_occurs_with",
            weight=2.5,
            chunk_ids=["art1_chunk_0"],
        )
        data = edge.to_dict()
        restored = GraphEdge.from_dict(data)
        assert restored.source_id == edge.source_id
        assert restored.weight == edge.weight


class TestGraphStore:
    def _make_store(self) -> GraphStore:
        store = GraphStore()
        node_a = GraphNode(
            node_id=GraphStore.make_node_id("PasswordReset"),
            entity="PasswordReset",
            entity_type="technical",
            description="Use PasswordReset to recover access.",
            chunk_ids=["art1_chunk_0"],
            article_ids=["art1"],
        )
        node_b = GraphNode(
            node_id=GraphStore.make_node_id("AccountLockout"),
            entity="AccountLockout",
            entity_type="technical",
            description="AccountLockout occurs after failed logins.",
            chunk_ids=["art1_chunk_0", "art2_chunk_0"],
            article_ids=["art1", "art2"],
        )
        edge = GraphEdge(
            source_id=node_a.node_id,
            target_id=node_b.node_id,
            relation="co_occurs_with",
            weight=1.0,
            chunk_ids=["art1_chunk_0"],
        )
        store.add_node(node_a)
        store.add_node(node_b)
        store.add_edge(edge)
        return store

    def test_add_and_find_node(self):
        store = self._make_store()
        node = store.find_node("PasswordReset")
        assert node is not None
        assert node.entity == "PasswordReset"

    def test_find_node_case_insensitive(self):
        store = self._make_store()
        assert store.find_node("passwordreset") is not None
        assert store.find_node("PASSWORDRESET") is not None

    def test_find_nonexistent_node(self):
        store = self._make_store()
        assert store.find_node("nonexistent") is None

    def test_get_neighbors(self):
        store = self._make_store()
        node_a_id = GraphStore.make_node_id("PasswordReset")
        neighbors = store.get_neighbors(node_a_id, depth=1)
        assert len(neighbors) == 1
        assert neighbors[0].entity == "AccountLockout"

    def test_node_frequency_increments_on_duplicate(self):
        store = GraphStore()
        node_id = GraphStore.make_node_id("API")
        for _ in range(3):
            store.add_node(
                GraphNode(
                    node_id=node_id,
                    entity="API",
                    entity_type="acronym",
                    description="API call failed",
                    chunk_ids=[f"chunk_{_}"],
                    article_ids=[f"art{_}"],
                )
            )
        assert store.nodes[node_id].frequency == 3

    def test_edge_weight_increments_on_duplicate(self):
        store = GraphStore()
        nid_a = GraphStore.make_node_id("Foo")
        nid_b = GraphStore.make_node_id("Bar")
        store.add_node(GraphNode(nid_a, "Foo", "technical", "", [], []))
        store.add_node(GraphNode(nid_b, "Bar", "technical", "", [], []))
        for i in range(3):
            store.add_edge(GraphEdge(nid_a, nid_b, "co_occurs_with", 1.0, [f"c{i}"]))
        key = (nid_a, nid_b)
        assert store.edges[key].weight == 3.0

    def test_get_top_global_nodes(self):
        store = self._make_store()
        # AccountLockout appears in 2 chunks; bump its frequency
        node_id = GraphStore.make_node_id("AccountLockout")
        store.nodes[node_id].frequency = 5
        top = store.get_top_global_nodes(n=1)
        assert top[0].entity == "AccountLockout"

    def test_get_chunks_for_entities(self):
        store = self._make_store()
        chunks = store.get_chunks_for_entities(["PasswordReset"])
        assert "art1_chunk_0" in chunks

    def test_get_chunks_for_entities_includes_neighbors(self):
        store = self._make_store()
        # PasswordReset's neighbour AccountLockout has art2_chunk_0
        chunks = store.get_chunks_for_entities(["PasswordReset"])
        assert "art2_chunk_0" in chunks

    def test_len(self):
        store = self._make_store()
        assert len(store) == 2

    def test_json_persistence(self, tmp_path):
        store = self._make_store()
        path = str(tmp_path / "graph.json")
        store.save(path)
        loaded = GraphStore.load(path)
        assert len(loaded) == len(store)
        assert loaded.find_node("PasswordReset") is not None
        assert loaded.find_node("AccountLockout") is not None

    def test_format_graph_context_non_empty(self):
        store = self._make_store()
        node_id = GraphStore.make_node_id("PasswordReset")
        ctx = store.format_graph_context([node_id])
        assert "PasswordReset" in ctx


# ── LightRAG: GraphBuilder Tests ─────────────────────────────────────────


class TestGraphBuilder:
    def _make_chunks(self) -> list[Chunk]:
        return [
            Chunk(
                chunk_id="art1_chunk_0",
                article_id="art1",
                article_title="Password Reset Guide",
                category="account",
                text="Use PasswordReset feature to recover your account. "
                     "The API endpoint returns an AccountLockout error after 5 failures.",
                source_url="https://help.example.com/password-reset",
                updated_at="2024-01-01",
            ),
            Chunk(
                chunk_id="art2_chunk_0",
                article_id="art2",
                article_title="Billing FAQ",
                category="billing",
                text="Contact our BillingSupport team for RefundPolicy questions. "
                     "The API handles PaymentProcessing automatically.",
                source_url="https://help.example.com/billing",
                updated_at="2024-01-02",
            ),
        ]

    def test_build_graph_creates_nodes(self):
        builder = GraphBuilder()
        graph = builder.build_graph(self._make_chunks())
        assert len(graph) > 0
        # PasswordReset should be extracted from the first chunk
        node = graph.find_node("PasswordReset")
        assert node is not None

    def test_build_graph_creates_edges(self):
        builder = GraphBuilder()
        graph = builder.build_graph(self._make_chunks())
        assert len(graph.edges) > 0

    def test_build_graph_tracks_chunk_ids(self):
        builder = GraphBuilder()
        graph = builder.build_graph(self._make_chunks())
        node = graph.find_node("PasswordReset")
        assert node is not None
        assert "art1_chunk_0" in node.chunk_ids

    def test_build_graph_tracks_article_ids(self):
        builder = GraphBuilder()
        graph = builder.build_graph(self._make_chunks())
        node = graph.find_node("PasswordReset")
        assert node is not None
        assert "art1" in node.article_ids

    def test_incremental_update_merges_nodes(self):
        builder = GraphBuilder()
        initial_chunks = self._make_chunks()[:1]
        update_chunks = self._make_chunks()[1:]

        graph = builder.build_graph(initial_chunks)
        initial_size = len(graph)

        builder.update_graph(graph, update_chunks)
        assert len(graph) > initial_size

    def test_incremental_update_preserves_existing_nodes(self):
        builder = GraphBuilder()
        chunks = self._make_chunks()
        graph = builder.build_graph(chunks[:1])

        # Ensure PasswordReset is in graph before update
        assert graph.find_node("PasswordReset") is not None

        # Incremental update with new chunk
        builder.update_graph(graph, chunks[1:])

        # PasswordReset should still be in graph
        assert graph.find_node("PasswordReset") is not None


# ── Integration: GraphAugmentedRetriever (no I/O) ────────────────────────


class TestGraphAugmentedRetrieverUnit:
    """Unit-level tests for GraphAugmentedRetriever that do not hit disk or APIs."""

    def test_merge_results_deduplicates(self):
        from src.retrieval.dense import GraphAugmentedRetriever

        retriever = GraphAugmentedRetriever.__new__(GraphAugmentedRetriever)

        def make_chunk(chunk_id: str, score: float) -> RetrievedChunk:
            return RetrievedChunk(
                chunk_id=chunk_id,
                text="...",
                score=score,
                article_id="art1",
                article_title="Title",
                category="general",
            )

        dense = [make_chunk("c1", 0.9), make_chunk("c2", 0.8)]
        graph = [make_chunk("c2", 0.5), make_chunk("c3", 0.5)]  # c2 is duplicate

        merged = retriever._merge_results(dense, graph, top_k=5)
        ids = [c.chunk_id for c in merged]
        assert ids.count("c2") == 1  # deduplicated
        assert len(merged) == 3      # c1, c2, c3

    def test_merge_results_respects_top_k(self):
        from src.retrieval.dense import GraphAugmentedRetriever

        retriever = GraphAugmentedRetriever.__new__(GraphAugmentedRetriever)

        def make_chunk(chunk_id: str) -> RetrievedChunk:
            return RetrievedChunk(
                chunk_id=chunk_id, text="...", score=0.9,
                article_id="a", article_title="T", category="g",
            )

        dense = [make_chunk(f"d{i}") for i in range(5)]
        graph = [make_chunk(f"g{i}") for i in range(5)]

        merged = retriever._merge_results(dense, graph, top_k=3)
        assert len(merged) == 3
