"""
Unit tests for LightRAG graph-structured indexing and dual-level retrieval.

Tests run without OpenAI API or FAISS — they exercise only the graph
construction, incremental merge, and in-memory graph retrieval logic.
"""
from __future__ import annotations

import pytest

from src.retrieval.indexer import (
    Article,
    Chunk,
    _build_graph_from_chunks,
    _extract_entities_from_chunk,
    _merge_graphs,
)
from src.retrieval.query_processor import preprocess_query, _make_graph_result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_chunk(
    chunk_id: str = "art_001_chunk_0",
    article_id: str = "art_001",
    text: str = "The Password Reset feature requires Email verification.",
    category: str = "account",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        article_id=article_id,
        article_title="Account Help",
        category=category,
        text=text,
        source_url="",
        updated_at="",
    )


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------


class TestEntityExtraction:
    def test_extracts_capitalized_phrases(self):
        chunk = make_chunk(text="The Password Reset feature requires Email verification.")
        entities = _extract_entities_from_chunk(chunk)
        names = [e.name for e in entities]
        # Entity regex captures capitalized phrases; "Password Reset" may appear
        # standalone or as part of a longer phrase like "The Password Reset".
        assert any("Password" in name for name in names)

    def test_skips_short_tokens(self):
        chunk = make_chunk(text="Ok Go Do It Now")
        entities = _extract_entities_from_chunk(chunk)
        # Words < 4 chars should not be extracted (e.g. "Ok", "Go", "Do")
        names = [e.name for e in entities]
        for name in names:
            assert len(name) >= 4

    def test_no_duplicates(self):
        chunk = make_chunk(
            text="Email verification. Email is required for Email reset."
        )
        entities = _extract_entities_from_chunk(chunk)
        names = [e.name for e in entities]
        assert len(names) == len(set(names))

    def test_entity_references_chunk(self):
        chunk = make_chunk(chunk_id="art_001_chunk_0")
        entities = _extract_entities_from_chunk(chunk)
        for ent in entities:
            assert "art_001_chunk_0" in ent.chunk_ids

    def test_entity_references_article(self):
        chunk = make_chunk(article_id="art_001")
        entities = _extract_entities_from_chunk(chunk)
        for ent in entities:
            assert "art_001" in ent.article_ids


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


class TestGraphConstruction:
    def _two_chunks(self) -> list[Chunk]:
        return [
            make_chunk(
                chunk_id="art_001_chunk_0",
                article_id="art_001",
                text="Billing Invoice refund process and Payment method.",
            ),
            make_chunk(
                chunk_id="art_002_chunk_0",
                article_id="art_002",
                text="API Endpoint Authentication using OAuth tokens.",
            ),
        ]

    def test_graph_has_nodes_and_edges_keys(self):
        graph = _build_graph_from_chunks(self._two_chunks())
        assert "nodes" in graph
        assert "edges" in graph
        assert "entity_to_chunks" in graph
        assert "chunk_to_entities" in graph

    def test_entity_to_chunks_populated(self):
        graph = _build_graph_from_chunks(self._two_chunks())
        for entity, chunk_ids in graph["entity_to_chunks"].items():
            assert isinstance(chunk_ids, list)
            assert len(chunk_ids) >= 1

    def test_chunk_to_entities_populated(self):
        graph = _build_graph_from_chunks(self._two_chunks())
        for cid, entities in graph["chunk_to_entities"].items():
            assert isinstance(entities, list)

    def test_co_occurrence_edges_created(self):
        # A chunk with multiple entities should produce at least one edge
        chunks = [
            make_chunk(
                text="Password Reset requires Email verification from Account Manager."
            )
        ]
        graph = _build_graph_from_chunks(chunks)
        # If ≥2 entities extracted, there should be an edge
        entity_names = graph["chunk_to_entities"].get("art_001_chunk_0", [])
        if len(entity_names) >= 2:
            assert len(graph["edges"]) >= 1

    def test_empty_input_returns_empty_graph(self):
        graph = _build_graph_from_chunks([])
        assert graph["nodes"] == []
        assert graph["edges"] == []
        assert graph["entity_to_chunks"] == {}
        assert graph["chunk_to_entities"] == {}


# ---------------------------------------------------------------------------
# Incremental merge
# ---------------------------------------------------------------------------


class TestMergeGraphs:
    def _base_graph(self) -> dict:
        return {
            "nodes": [
                {
                    "id": "Password",
                    "entity_type": "account",
                    "description": "d",
                    "chunk_ids": ["art_001_chunk_0"],
                    "article_ids": ["art_001"],
                }
            ],
            "edges": [{"source": "Password", "target": "Email", "weight": 1, "relation_type": "co-occurrence"}],
            "entity_to_chunks": {"Password": ["art_001_chunk_0"]},
            "chunk_to_entities": {"art_001_chunk_0": ["Password"]},
        }

    def test_new_node_added(self):
        base = self._base_graph()
        new = {
            "nodes": [
                {
                    "id": "Invoice",
                    "entity_type": "billing",
                    "description": "d",
                    "chunk_ids": ["art_002_chunk_0"],
                    "article_ids": ["art_002"],
                }
            ],
            "edges": [],
            "entity_to_chunks": {"Invoice": ["art_002_chunk_0"]},
            "chunk_to_entities": {"art_002_chunk_0": ["Invoice"]},
        }
        merged = _merge_graphs(base, new)
        node_ids = [n["id"] for n in merged["nodes"]]
        assert "Password" in node_ids
        assert "Invoice" in node_ids

    def test_existing_node_chunk_ids_merged(self):
        base = self._base_graph()
        new = {
            "nodes": [
                {
                    "id": "Password",
                    "entity_type": "account",
                    "description": "d",
                    "chunk_ids": ["art_003_chunk_0"],
                    "article_ids": ["art_003"],
                }
            ],
            "edges": [],
            "entity_to_chunks": {"Password": ["art_003_chunk_0"]},
            "chunk_to_entities": {"art_003_chunk_0": ["Password"]},
        }
        merged = _merge_graphs(base, new)
        pw_node = next(n for n in merged["nodes"] if n["id"] == "Password")
        assert "art_001_chunk_0" in pw_node["chunk_ids"]
        assert "art_003_chunk_0" in pw_node["chunk_ids"]

    def test_edge_weight_incremented_on_merge(self):
        base = self._base_graph()
        new = {
            "nodes": [],
            "edges": [{"source": "Password", "target": "Email", "weight": 2, "relation_type": "co-occurrence"}],
            "entity_to_chunks": {},
            "chunk_to_entities": {},
        }
        merged = _merge_graphs(base, new)
        edge = next(
            e for e in merged["edges"]
            if e["source"] == "Password" and e["target"] == "Email"
        )
        assert edge["weight"] >= 3

    def test_idempotent_on_same_data(self):
        base = self._base_graph()
        merged = _merge_graphs(base, {
            "nodes": [], "edges": [], "entity_to_chunks": {}, "chunk_to_entities": {}
        })
        assert len(merged["nodes"]) == len(base["nodes"])


# ---------------------------------------------------------------------------
# Query processor helpers
# ---------------------------------------------------------------------------


class TestMakeGraphResult:
    def test_result_has_required_keys(self):
        meta = {
            "chunk_id": "art_001_chunk_0",
            "text": "some text",
            "article_id": "art_001",
            "article_title": "Title",
            "category": "account",
            "entities": ["Password"],
        }
        result = _make_graph_result(meta, score=0.55, source="graph_local")
        for key in ("chunk_id", "text", "score", "article_id", "article_title", "category", "source", "metadata"):
            assert key in result

    def test_score_set_correctly(self):
        meta = {
            "chunk_id": "c1",
            "text": "t",
            "article_id": "a1",
            "article_title": "T",
            "category": "general",
            "entities": [],
        }
        result = _make_graph_result(meta, score=0.42, source="graph_global")
        assert result["score"] == 0.42
        assert result["source"] == "graph_global"

    def test_entities_in_metadata(self):
        meta = {
            "chunk_id": "c1",
            "text": "t",
            "article_id": "a1",
            "article_title": "T",
            "category": "general",
            "entities": ["Password", "Reset"],
        }
        result = _make_graph_result(meta, score=0.5, source="graph_local")
        assert result["metadata"]["entities"] == ["Password", "Reset"]


# ---------------------------------------------------------------------------
# preprocess_query (regression — ensure baseline still works)
# ---------------------------------------------------------------------------


class TestPreprocessQueryRegression:
    def test_pii_stripped(self):
        q = preprocess_query("My email is user@example.com and phone 555-123-4567")
        assert "user@example.com" not in q
        assert "555-123-4567" not in q

    def test_lowercased(self):
        assert preprocess_query("HELP ME") == "help me"

    def test_whitespace_collapsed(self):
        assert preprocess_query("  too   many   spaces  ") == "too many spaces"
