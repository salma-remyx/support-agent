"""Tests for the retrieval pipeline."""
from __future__ import annotations

import numpy as np
import pytest
from src.retrieval.query_processor import preprocess_query, expand_query, optimize_semantic_search
from src.retrieval.dense import RetrievedChunk
from src.retrieval.indexer import regularize_embeddings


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


# ---------------------------------------------------------------------------
# Retro-li: non-parametric memory regularization tests
# ---------------------------------------------------------------------------

class TestRegularizeEmbeddings:
    def test_output_shape_unchanged(self):
        vecs = np.random.randn(10, 64).astype(np.float32)
        out = regularize_embeddings(vecs, noise_std=0.01, normalize=False)
        assert out.shape == vecs.shape

    def test_noise_changes_values(self):
        vecs = np.ones((5, 32), dtype=np.float32)
        out = regularize_embeddings(vecs, noise_std=0.1, normalize=False)
        assert not np.allclose(vecs, out), "Regularization should alter embedding values"

    def test_normalize_produces_unit_vectors(self):
        vecs = np.random.randn(8, 16).astype(np.float32)
        out = regularize_embeddings(vecs, noise_std=0.05, normalize=True)
        norms = np.linalg.norm(out, axis=1)
        np.testing.assert_allclose(norms, np.ones(8), atol=1e-5)

    def test_zero_noise_with_normalize_is_unit(self):
        vecs = np.random.randn(4, 8).astype(np.float32)
        out = regularize_embeddings(vecs, noise_std=0.0, normalize=True)
        norms = np.linalg.norm(out, axis=1)
        np.testing.assert_allclose(norms, np.ones(4), atol=1e-5)


# ---------------------------------------------------------------------------
# Retro-li: semantic similarity search optimization tests
# ---------------------------------------------------------------------------

class TestOptimizeSemanticSearch:
    def _make_inputs(self, scores_list, indices_list=None):
        scores = np.array(scores_list, dtype=np.float32)
        if indices_list is None:
            indices = np.arange(len(scores_list), dtype=np.int64)
        else:
            indices = np.array(indices_list, dtype=np.int64)
        return scores, indices

    def test_filters_low_scores_hard_threshold(self):
        scores, indices = self._make_inputs([0.9, 0.8, 0.4, 0.3])
        out_s, out_i = optimize_semantic_search(
            scores, indices,
            hard_threshold=0.6,
            adaptive_threshold=False,
            score_normalization=False,
        )
        assert all(s >= 0.6 for s in out_s)

    def test_adaptive_threshold_keeps_top_results(self):
        scores, indices = self._make_inputs([0.5, 0.45, 0.3, 0.1])
        out_s, out_i = optimize_semantic_search(
            scores, indices,
            hard_threshold=0.72,   # hard threshold would cut everything
            adaptive_threshold=True,
            adaptive_margin=0.15,
            min_threshold=0.3,
            score_normalization=False,
        )
        # Top-score=0.5, threshold = max(0.3, 0.5-0.15)=0.35 → keeps 0.5, 0.45
        assert len(out_s) >= 1
        assert float(out_s[0]) == pytest.approx(0.5, abs=1e-4)

    def test_score_normalization_rescales_to_unit_range(self):
        scores, indices = self._make_inputs([0.8, 0.6, 0.4])
        out_s, out_i = optimize_semantic_search(
            scores, indices,
            hard_threshold=0.0,
            adaptive_threshold=False,
            score_normalization=True,
        )
        if len(out_s) > 0:
            assert float(out_s[0]) <= 1.0 + 1e-5
            assert float(out_s[-1]) >= 0.0 - 1e-5

    def test_empty_input_returns_empty(self):
        scores = np.array([], dtype=np.float32)
        indices = np.array([], dtype=np.int64)
        out_s, out_i = optimize_semantic_search(scores, indices)
        assert len(out_s) == 0
        assert len(out_i) == 0

    def test_invalid_indices_filtered(self):
        scores, indices = self._make_inputs([0.9, 0.8], [-1, 2])
        out_s, out_i = optimize_semantic_search(
            scores, indices,
            hard_threshold=0.0,
            adaptive_threshold=False,
            score_normalization=False,
        )
        assert -1 not in out_i
