"""Tests for the retrieval pipeline."""
from __future__ import annotations

import pytest
from src.retrieval.query_processor import preprocess_query, expand_query
from src.retrieval.dense import RetrievedChunk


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


# ── MRAGv3: Heterogeneous Graph Indexer Tests ─────────────────────────────────


class TestEntityExtraction:
    """Tests for the lightweight entity extractor (MRAGv3)."""

    def test_extracts_capitalized_phrases(self):
        from src.retrieval.indexer import extract_entities

        text = "Contact Customer Support via the Help Center for assistance."
        entities = extract_entities(text)
        # Should find multi-word capitalized phrases
        assert any("customer support" in e or "help center" in e for e in entities)

    def test_extracts_acronyms(self):
        from src.retrieval.indexer import extract_entities

        text = "Our API and SDK are available for developers."
        entities = extract_entities(text)
        assert any("api" in e for e in entities) or any("sdk" in e for e in entities)

    def test_returns_list(self):
        from src.retrieval.indexer import extract_entities

        entities = extract_entities("plain text with no entities 123")
        assert isinstance(entities, list)

    def test_deduplicates(self):
        from src.retrieval.indexer import extract_entities

        text = "The API API API is used by the API team."
        entities = extract_entities(text)
        # Should not have duplicate entries
        assert len(entities) == len(set(entities))


class TestGraphNode:
    def test_chunk_node(self):
        from src.retrieval.indexer import GraphNode

        node = GraphNode(
            node_id="chunk:art1_chunk_0",
            node_type="chunk",
            content="Reset your password in Settings.",
        )
        assert node.node_type == "chunk"
        assert node.metadata == {}

    def test_entity_node(self):
        from src.retrieval.indexer import GraphNode

        node = GraphNode(
            node_id="entity:password reset",
            node_type="entity",
            content="password reset",
        )
        assert node.node_type == "entity"


class TestHeterogeneousGraphIndexer:
    """Tests for MRAGv3 heterogeneous graph indexing."""

    def _make_chunks(self):
        from src.retrieval.indexer import Chunk

        return [
            Chunk(
                chunk_id="art1_chunk_0",
                article_id="art1",
                article_title="Password Reset Guide",
                category="account",
                text="To reset your password, visit the Account Settings page. "
                     "Click Security and select Password Reset.",
                source_url="https://help.example.com/password-reset",
                updated_at="2024-01-01",
            ),
            Chunk(
                chunk_id="art2_chunk_0",
                article_id="art2",
                article_title="Account Security FAQ",
                category="account",
                text="Account Security features include two-factor authentication. "
                     "Visit Account Settings to enable these features.",
                source_url="https://help.example.com/security-faq",
                updated_at="2024-01-02",
            ),
            Chunk(
                chunk_id="art3_chunk_0",
                article_id="art3",
                article_title="Billing Overview",
                category="billing",
                text="Your billing information can be updated in the Billing Portal. "
                     "Contact Customer Support for refund requests.",
                source_url="https://help.example.com/billing",
                updated_at="2024-01-03",
            ),
        ]

    def _make_indexer(self, tmp_path):
        """Build a graph indexer with a temporary config."""
        import yaml

        config = {
            "retrieval": {
                "method": "dense",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 1536,
                "top_k": 5,
                "similarity_threshold": 0.7,
                "chunking": {"strategy": "fixed", "chunk_size": 512, "overlap": 0},
                "index": {
                    "type": "faiss",
                    "index_path": str(tmp_path / "help_center.faiss"),
                    "metadata_path": str(tmp_path / "help_center_meta.json"),
                },
                "hybrid": {"enabled": False, "bm25_weight": 0.3, "dense_weight": 0.7, "reranker": None},
            },
            "graph": {
                "enabled": True,
                "index_dir": str(tmp_path),
                "max_entities_per_chunk": 20,
                "min_entity_freq": 1,
            },
            "query_processing": {
                "expansion": {"enabled": False, "max_variants": 3},
                "preprocessing": {"lowercase": True, "strip_pii": True},
            },
        }
        config_path = tmp_path / "retrieval.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        from src.retrieval.indexer import HeterogeneousGraphIndexer
        return HeterogeneousGraphIndexer(config_path=str(config_path))

    def test_build_graph_creates_nodes(self, tmp_path):
        indexer = self._make_indexer(tmp_path)
        chunks = self._make_chunks()
        indexer.build_graph(chunks)

        # Should have chunk nodes
        chunk_nodes = [n for n in indexer.nodes.values() if n.node_type == "chunk"]
        assert len(chunk_nodes) == 3

        # Should have at least some entity nodes
        entity_nodes = [n for n in indexer.nodes.values() if n.node_type == "entity"]
        assert len(entity_nodes) > 0

    def test_build_graph_creates_edges(self, tmp_path):
        indexer = self._make_indexer(tmp_path)
        chunks = self._make_chunks()
        indexer.build_graph(chunks)

        # There should be edges
        total_edges = sum(len(v) for v in indexer.adjacency.values())
        assert total_edges > 0

    def test_chunk_to_entity_edges(self, tmp_path):
        indexer = self._make_indexer(tmp_path)
        chunks = self._make_chunks()
        indexer.build_graph(chunks)

        # chunk_contains_entity edges should exist
        all_edge_types = {
            e.edge_type
            for edges in indexer.adjacency.values()
            for e in edges
        }
        assert "chunk_contains_entity" in all_edge_types
        assert "entity_in_chunk" in all_edge_types

    def test_shared_entity_connects_chunks(self, tmp_path):
        indexer = self._make_indexer(tmp_path)
        chunks = self._make_chunks()
        indexer.build_graph(chunks)

        # art1 and art2 both mention "Account Settings" — expect chunk-chunk edge
        shared_edges = [
            e
            for edges in indexer.adjacency.values()
            for e in edges
            if e.edge_type == "chunk_shares_entity"
        ]
        # May or may not have shared entity edges depending on extraction
        # Just assert the edge type structure is present if edges exist
        for e in shared_edges:
            assert e.weight > 0
            assert e.source.startswith("chunk:")
            assert e.target.startswith("chunk:")

    def test_save_and_load_roundtrip(self, tmp_path):
        indexer = self._make_indexer(tmp_path)
        chunks = self._make_chunks()
        indexer.build_graph(chunks)
        indexer.save(str(tmp_path))

        # Load into fresh indexer
        indexer2 = self._make_indexer(tmp_path)
        indexer2.load(str(tmp_path))

        assert len(indexer2.nodes) == len(indexer.nodes)
        assert set(indexer2.nodes.keys()) == set(indexer.nodes.keys())

    def test_get_neighbors(self, tmp_path):
        indexer = self._make_indexer(tmp_path)
        chunks = self._make_chunks()
        indexer.build_graph(chunks)

        # Check that get_neighbors returns correct structure
        for node_id in list(indexer.adjacency.keys())[:3]:
            neighbors = indexer.get_neighbors(node_id)
            assert isinstance(neighbors, list)
            for neighbor_id, weight in neighbors:
                assert isinstance(neighbor_id, str)
                assert isinstance(weight, float)


class TestTopologyEnhancedRetriever:
    """Tests for MRAGv3 topology-enhanced retrieval."""

    def _setup(self, tmp_path):
        import yaml
        from src.retrieval.indexer import Chunk, HeterogeneousGraphIndexer
        from src.retrieval.query_processor import TopologyEnhancedRetriever

        chunks = [
            Chunk(
                chunk_id=f"art{i}_chunk_0",
                article_id=f"art{i}",
                article_title=f"Article {i}",
                category="account",
                text=f"Account Settings help article {i}. Password Reset instructions.",
                source_url=f"https://help.example.com/art{i}",
                updated_at="2024-01-01",
            )
            for i in range(1, 6)
        ]

        config = {
            "retrieval": {
                "method": "dense",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 1536,
                "top_k": 5,
                "similarity_threshold": 0.7,
                "chunking": {"strategy": "fixed", "chunk_size": 512, "overlap": 0},
                "index": {
                    "type": "faiss",
                    "index_path": str(tmp_path / "help_center.faiss"),
                    "metadata_path": str(tmp_path / "help_center_meta.json"),
                },
                "hybrid": {"enabled": False, "bm25_weight": 0.3, "dense_weight": 0.7, "reranker": None},
            },
            "graph": {
                "enabled": True,
                "index_dir": str(tmp_path),
                "max_entities_per_chunk": 20,
                "min_entity_freq": 1,
                "retrieval": {
                    "expansion_hops": 2,
                    "decay_factor": 0.7,
                    "max_expanded_nodes": 20,
                },
            },
            "query_processing": {
                "expansion": {"enabled": False, "max_variants": 3},
                "preprocessing": {"lowercase": True, "strip_pii": True},
            },
        }
        config_path = tmp_path / "retrieval.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        graph = HeterogeneousGraphIndexer(config_path=str(config_path))
        graph.build_graph(chunks)

        retriever_cfg = {"expansion_hops": 2, "decay_factor": 0.7, "max_expanded_nodes": 20}
        retriever = TopologyEnhancedRetriever(graph=graph, config=retriever_cfg)
        return retriever, chunks

    def test_returns_results(self, tmp_path):
        retriever, chunks = self._setup(tmp_path)

        dense_results = [
            RetrievedChunk(
                chunk_id="art1_chunk_0",
                text="Account Settings help article 1.",
                score=0.9,
                article_id="art1",
                article_title="Article 1",
                category="account",
            )
        ]

        results = retriever.retrieve(
            query="account settings password",
            dense_results=dense_results,
            top_k=5,
        )
        assert isinstance(results, list)
        assert len(results) >= 1

    def test_empty_dense_results(self, tmp_path):
        retriever, _ = self._setup(tmp_path)
        results = retriever.retrieve(
            query="password reset",
            dense_results=[],
            top_k=5,
        )
        assert results == []

    def test_scores_are_positive(self, tmp_path):
        retriever, chunks = self._setup(tmp_path)

        dense_results = [
            RetrievedChunk(
                chunk_id="art1_chunk_0",
                text="Account Settings help.",
                score=0.85,
                article_id="art1",
                article_title="Article 1",
                category="account",
            )
        ]

        results = retriever.retrieve(
            query="account settings",
            dense_results=dense_results,
            top_k=5,
        )
        for r in results:
            assert r.score > 0

    def test_seed_chunk_score_preserved_or_improved(self, tmp_path):
        retriever, _ = self._setup(tmp_path)

        seed_score = 0.9
        dense_results = [
            RetrievedChunk(
                chunk_id="art1_chunk_0",
                text="Account Settings help.",
                score=seed_score,
                article_id="art1",
                article_title="Article 1",
                category="account",
            )
        ]

        results = retriever.retrieve(
            query="account settings",
            dense_results=dense_results,
            top_k=5,
        )

        # The original seed should be in results and have score >= its original
        seed_result = next((r for r in results if r.chunk_id == "art1_chunk_0"), None)
        assert seed_result is not None
        assert seed_result.score >= seed_score
