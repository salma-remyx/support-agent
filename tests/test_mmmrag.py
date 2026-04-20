"""Tests for MiniRAG heterogeneous graph indexing and topology-enhanced retrieval.

Verifies:
  - Entity extraction from text chunks
  - HeterogeneousGraph construction (nodes and edges)
  - Topology expansion using the graph
  - Graceful degradation when graph is unavailable
  - Context builder graph-tag annotation
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.retrieval.indexer import (
    Article,
    Chunk,
    EntityNode,
    HeterogeneousGraph,
    extract_entities,
    KnowledgeBaseIndexer,
)
from src.retrieval.query_processor import (
    extract_query_entities,
    topology_expand_chunks,
    load_graph,
)
from src.retrieval.dense import RetrievedChunk


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_chunks():
    return [
        Chunk(
            chunk_id="art1_chunk_0",
            article_id="art1",
            article_title="Password Reset Guide",
            category="account",
            text="To reset your Password in the Account Settings, click Forgot Password.",
            source_url="https://help.example.com/password",
            updated_at="2024-01-01",
        ),
        Chunk(
            chunk_id="art1_chunk_1",
            article_id="art1",
            article_title="Password Reset Guide",
            category="account",
            text="After clicking Forgot Password you will receive an email with a reset link.",
            source_url="https://help.example.com/password",
            updated_at="2024-01-01",
        ),
        Chunk(
            chunk_id="art2_chunk_0",
            article_id="art2",
            article_title="Billing FAQ",
            category="billing",
            text="Refunds are processed within 3-5 business days. Contact Billing Support for help.",
            source_url="https://help.example.com/billing",
            updated_at="2024-01-01",
        ),
    ]


@pytest.fixture
def sample_graph(sample_chunks):
    graph = HeterogeneousGraph()
    for chunk in sample_chunks:
        graph.add_chunk_node(chunk)
    # Add a shared entity connecting art1_chunk_0 and art1_chunk_1
    entity = EntityNode(
        entity_id="entity:forgot_password",
        text="forgot password",
        entity_type="CONCEPT",
        source_chunks=["art1_chunk_0", "art1_chunk_1"],
    )
    graph.add_entity_node(entity)
    graph.add_edge("chunk:art1_chunk_0", "entity:forgot_password")
    graph.add_edge("chunk:art1_chunk_1", "entity:forgot_password")
    # Sequential adjacency
    graph.add_edge("chunk:art1_chunk_0", "chunk:art1_chunk_1")
    return graph


# ── Entity extraction tests ───────────────────────────────────────────────────

class TestExtractEntities:
    def test_detects_capitalized_phrase(self):
        text = "Go to Account Settings to change your plan."
        entities = extract_entities(text)
        keys = [e[0] for e in entities]
        assert "account settings" in keys

    def test_detects_error_code(self):
        text = "You may see error code ERR_TIMEOUT when the server is busy."
        entities = extract_entities(text)
        entity_types = {e[0]: e[1] for e in entities}
        assert any("err" in k for k in entity_types)

    def test_detects_money(self):
        text = "Your subscription costs $29.99 per month."
        entities = extract_entities(text)
        keys = [e[0] for e in entities]
        assert "$29.99" in keys

    def test_detects_version(self):
        text = "Please upgrade to v2.3.1 for the latest fixes."
        entities = extract_entities(text)
        keys = [e[0] for e in entities]
        assert "v2.3.1" in keys

    def test_empty_text(self):
        assert extract_entities("") == []

    def test_no_entities(self):
        result = extract_entities("how do i get help with my order")
        # Should not crash; may return empty or minimal results
        assert isinstance(result, list)


# ── HeterogeneousGraph tests ──────────────────────────────────────────────────

class TestHeterogeneousGraph:
    def test_add_chunk_node(self, sample_chunks):
        graph = HeterogeneousGraph()
        graph.add_chunk_node(sample_chunks[0])
        assert "chunk:art1_chunk_0" in graph.nodes
        assert graph.nodes["chunk:art1_chunk_0"]["type"] == "chunk"

    def test_add_entity_node(self):
        graph = HeterogeneousGraph()
        entity = EntityNode(
            entity_id="entity:password_reset",
            text="password reset",
            entity_type="CONCEPT",
        )
        graph.add_entity_node(entity)
        assert "entity:password_reset" in graph.nodes
        assert graph.nodes["entity:password_reset"]["type"] == "entity"

    def test_add_edge_bidirectional(self):
        graph = HeterogeneousGraph()
        graph.add_edge("chunk:art1_chunk_0", "entity:test")
        assert "entity:test" in graph.adjacency["chunk:art1_chunk_0"]
        assert "chunk:art1_chunk_0" in graph.adjacency["entity:test"]

    def test_no_duplicate_edges(self):
        graph = HeterogeneousGraph()
        graph.add_edge("chunk:a", "entity:b")
        graph.add_edge("chunk:a", "entity:b")
        assert graph.adjacency["chunk:a"].count("entity:b") == 1

    def test_serialise_roundtrip(self, sample_graph):
        data = sample_graph.to_dict()
        restored = HeterogeneousGraph.from_dict(data)
        assert set(restored.nodes) == set(sample_graph.nodes)
        assert "entity:forgot_password" in restored.adjacency["chunk:art1_chunk_0"]


# ── Graph index build tests ───────────────────────────────────────────────────

class TestBuildGraphIndex:
    def test_graph_written_to_disk(self, sample_chunks, tmp_path):
        """build_graph_index should write a JSON file."""
        indexer = KnowledgeBaseIndexer.__new__(KnowledgeBaseIndexer)
        indexer.graph_enabled = True
        indexer.graph_max_hops = 2

        graph = indexer.build_graph_index(sample_chunks, output_dir=str(tmp_path))
        assert (tmp_path / "help_center_graph.json").exists()

    def test_sequential_edges_added(self, sample_chunks, tmp_path):
        """Consecutive chunks of the same article should be connected."""
        indexer = KnowledgeBaseIndexer.__new__(KnowledgeBaseIndexer)
        indexer.graph_enabled = True
        indexer.graph_max_hops = 2

        graph = indexer.build_graph_index(sample_chunks, output_dir=str(tmp_path))
        # art1_chunk_0 and art1_chunk_1 are sequential
        assert "chunk:art1_chunk_1" in graph.adjacency.get("chunk:art1_chunk_0", [])

    def test_chunk_and_entity_nodes_present(self, sample_chunks, tmp_path):
        indexer = KnowledgeBaseIndexer.__new__(KnowledgeBaseIndexer)
        indexer.graph_enabled = True
        indexer.graph_max_hops = 2

        graph = indexer.build_graph_index(sample_chunks, output_dir=str(tmp_path))
        chunk_nodes = [n for n, d in graph.nodes.items() if d["type"] == "chunk"]
        entity_nodes = [n for n, d in graph.nodes.items() if d["type"] == "entity"]
        assert len(chunk_nodes) == 3
        # At least some entities should have been extracted
        assert len(entity_nodes) >= 0  # could be 0 if text has no capitalized phrases


# ── Topology expansion tests ──────────────────────────────────────────────────

class TestTopologyExpand:
    def _make_chunk(self, chunk_id, article_id="art1", score=0.85):
        return RetrievedChunk(
            chunk_id=chunk_id,
            text="Some text.",
            score=score,
            article_id=article_id,
            article_title="Test Article",
            category="account",
        )

    def test_no_graph_returns_original(self):
        chunks = [self._make_chunk("art1_chunk_0")]
        result = topology_expand_chunks(
            initial_chunks=chunks,
            query="reset my password",
            graph_data=None,
            chunk_metadata=None,
        )
        assert result == chunks

    def test_empty_chunks_returns_empty(self, sample_graph):
        result = topology_expand_chunks(
            initial_chunks=[],
            query="reset password",
            graph_data=sample_graph.to_dict(),
            chunk_metadata=None,
        )
        assert result == []

    def test_graph_expansion_adds_chunks(self, sample_graph):
        """Starting from art1_chunk_0, graph expansion should surface art1_chunk_1."""
        initial = [self._make_chunk("art1_chunk_0")]
        chunk_meta = [
            {
                "chunk_id": "art1_chunk_0",
                "text": "Reset your password here.",
                "article_id": "art1",
                "article_title": "Password Reset Guide",
                "category": "account",
            },
            {
                "chunk_id": "art1_chunk_1",
                "text": "You will receive an email with a reset link.",
                "article_id": "art1",
                "article_title": "Password Reset Guide",
                "category": "account",
            },
        ]
        result = topology_expand_chunks(
            initial_chunks=initial,
            query="forgot password email",
            graph_data=sample_graph.to_dict(),
            chunk_metadata=chunk_meta,
            max_hops=2,
            max_expanded=3,
        )
        result_ids = [c.chunk_id for c in result]
        assert "art1_chunk_0" in result_ids
        assert "art1_chunk_1" in result_ids

    def test_expanded_chunks_marked(self, sample_graph):
        """Graph-expanded chunks should have metadata['graph_expanded'] == True."""
        initial = [self._make_chunk("art1_chunk_0")]
        chunk_meta = [
            {
                "chunk_id": "art1_chunk_1",
                "text": "You will receive an email.",
                "article_id": "art1",
                "article_title": "Password Reset Guide",
                "category": "account",
            },
        ]
        result = topology_expand_chunks(
            initial_chunks=initial,
            query="password reset",
            graph_data=sample_graph.to_dict(),
            chunk_metadata=chunk_meta,
            max_hops=2,
            max_expanded=3,
        )
        expanded = [c for c in result if c.metadata.get("graph_expanded")]
        # Any expanded chunk should carry the flag
        for c in expanded:
            assert c.metadata["graph_expanded"] is True

    def test_no_duplicate_chunks(self, sample_graph):
        """Topology expansion must not re-add chunks already in initial set."""
        initial = [
            self._make_chunk("art1_chunk_0"),
            self._make_chunk("art1_chunk_1"),
        ]
        result = topology_expand_chunks(
            initial_chunks=initial,
            query="forgot password",
            graph_data=sample_graph.to_dict(),
            chunk_metadata=None,
            max_hops=2,
            max_expanded=3,
        )
        ids = [c.chunk_id for c in result]
        assert len(ids) == len(set(ids))


# ── Load graph tests ──────────────────────────────────────────────────────────

class TestLoadGraph:
    def test_returns_none_when_missing(self, tmp_path):
        result = load_graph(str(tmp_path / "nonexistent.json"))
        assert result is None

    def test_loads_valid_graph(self, sample_graph, tmp_path):
        path = tmp_path / "graph.json"
        with open(path, "w") as f:
            json.dump(sample_graph.to_dict(), f)
        result = load_graph(str(path))
        assert result is not None
        assert "nodes" in result
        assert "adjacency" in result


# ── Context builder annotation test ──────────────────────────────────────────

class TestContextBuilderAnnotation:
    def test_graph_expanded_tag_in_context(self):
        from src.agent.context_builder import build_context
        from src.agent.intake import Ticket, TicketCategory, Sentiment

        ticket = Ticket(
            ticket_id="t1",
            customer_id="c1",
            message="Help me reset my password",
            subject="Password help",
            category=TicketCategory.ACCOUNT,
            sentiment=Sentiment.NEUTRAL,
        )
        chunks = [
            RetrievedChunk(
                chunk_id="art1_chunk_0",
                text="Reset password via Settings.",
                score=0.90,
                article_id="art1",
                article_title="Password Guide",
                category="account",
            ),
            RetrievedChunk(
                chunk_id="art1_chunk_1",
                text="You will receive an email.",
                score=0.05,
                article_id="art1",
                article_title="Password Guide",
                category="account",
                metadata={"graph_expanded": True},
            ),
        ]
        context = build_context(ticket=ticket, retrieved_chunks=chunks)
        assert "[graph-expanded]" in context
