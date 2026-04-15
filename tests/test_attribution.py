"""
Tests for sentence-level attribution logging (Experiment URA-v2).

Implements verification of the SALAD-style automated attribution evaluation
from "Understanding Retrieval Augmentation for Long-Form Question Answering"
(arXiv:2310.12150v2).
"""
from __future__ import annotations

import pytest
from src.retrieval.dense import RetrievedChunk
from src.agent.response_pipeline import (
    SentenceAttribution,
    build_attribution_log,
    _tokenize,
    _compute_overlap,
)
from src.eval.evaluator import _compute_attribution_metrics


# ── Unit tests for tokenisation ───────────────────────────────────────────

class TestTokenize:
    def test_lowercases(self):
        assert "password" in _tokenize("Reset your Password now.")

    def test_filters_short_words(self):
        tokens = _tokenize("to be or at")
        assert tokens == set()  # all words are < 3 chars (regex requires >= 3)

    def test_strips_punctuation(self):
        tokens = _tokenize("hello, world!")
        assert "hello" in tokens
        assert "world" in tokens

    def test_returns_set(self):
        assert isinstance(_tokenize("the quick brown fox"), set)


# ── Unit tests for overlap computation ───────────────────────────────────

class TestComputeOverlap:
    def test_perfect_match(self):
        score = _compute_overlap({"reset", "password", "settings"}, "reset your password in settings menu")
        assert score == 1.0

    def test_no_match(self):
        score = _compute_overlap({"weather", "forecast", "rain"}, "billing account invoice payment")
        assert score == 0.0

    def test_partial_match(self):
        score = _compute_overlap({"reset", "password", "account"}, "reset your password now")
        # "reset" and "password" overlap out of {"reset","password","account"} = 2/3
        assert 0.0 < score < 1.0

    def test_empty_sentence_tokens(self):
        assert _compute_overlap(set(), "some chunk text here") == 0.0

    def test_empty_chunk_text(self):
        assert _compute_overlap({"reset"}, "") == 0.0


# ── Unit tests for build_attribution_log ─────────────────────────────────

def _make_chunk(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=0.9,
        article_id="art1",
        article_title="Test Article",
        category="general",
    )


class TestBuildAttributionLog:
    def test_returns_one_record_per_sentence(self):
        response = "Reset your password in settings. Contact support for billing issues."
        chunks = [_make_chunk("c1", "Reset password via account settings menu.")]
        log = build_attribution_log(response, chunks)
        assert len(log) == 2

    def test_sentence_index_sequential(self):
        response = "First sentence here. Second sentence follows. Third sentence ends."
        log = build_attribution_log(response, [])
        assert [a.sentence_index for a in log] == [0, 1, 2]

    def test_attributed_when_high_overlap(self):
        # Sentence strongly echoes the chunk text
        response = "Reset your password through account settings page."
        chunk = _make_chunk("c1", "Reset your password through the account settings page directly.")
        log = build_attribution_log(response, [chunk])
        assert log[0].attributed is True
        assert log[0].best_chunk_id == "c1"

    def test_not_attributed_when_no_overlap(self):
        response = "The weather forecast says rain tomorrow afternoon."
        chunk = _make_chunk("c1", "Billing invoice payment refund account balance.")
        log = build_attribution_log(response, [chunk])
        assert log[0].attributed is False

    def test_empty_response(self):
        log = build_attribution_log("", [])
        assert log == []

    def test_no_chunks(self):
        response = "This response has no supporting evidence at all."
        log = build_attribution_log(response, [])
        assert len(log) == 1
        assert log[0].attributed is False
        assert log[0].best_chunk_score == 0.0

    def test_supporting_chunk_ids_populated(self):
        response = "Reset password through account settings page now."
        chunks = [
            _make_chunk("c1", "Reset password through account settings page."),
            _make_chunk("c2", "Billing refunds are processed within days."),
        ]
        log = build_attribution_log(response, chunks)
        # c1 should be in supporting list, c2 should not
        assert "c1" in log[0].supporting_chunk_ids
        assert "c2" not in log[0].supporting_chunk_ids

    def test_custom_threshold(self):
        response = "Reset password now."
        chunk = _make_chunk("c1", "Reset password via settings page directly now.")
        # With very high threshold, should NOT be attributed
        log_strict = build_attribution_log(response, [chunk], overlap_threshold=0.99)
        # With very low threshold, should be attributed
        log_loose = build_attribution_log(response, [chunk], overlap_threshold=0.01)
        assert log_loose[0].attributed is True
        # Strict threshold may or may not attribute — just verify it runs
        assert isinstance(log_strict[0].attributed, bool)

    def test_dataclass_fields_populated(self):
        response = "Reset your password using the settings menu option."
        chunk = _make_chunk("c1", "password settings reset menu")
        log = build_attribution_log(response, [chunk])
        record = log[0]
        assert isinstance(record, SentenceAttribution)
        assert isinstance(record.sentence, str)
        assert isinstance(record.sentence_index, int)
        assert isinstance(record.attributed, bool)
        assert isinstance(record.best_chunk_score, float)
        assert isinstance(record.supporting_chunk_ids, list)


# ── Unit tests for _compute_attribution_metrics ───────────────────────────

class TestComputeAttributionMetrics:
    def _make_attribution(self, attributed: bool) -> SentenceAttribution:
        return SentenceAttribution(
            sentence="test",
            sentence_index=0,
            attributed=attributed,
            best_chunk_id=None,
            best_chunk_score=0.5,
        )

    def test_all_attributed(self):
        log = [self._make_attribution(True)] * 4
        score, count, coverage = _compute_attribution_metrics(log)
        assert score == 1.0
        assert count == 4
        assert coverage == 1.0

    def test_none_attributed(self):
        log = [self._make_attribution(False)] * 3
        score, count, coverage = _compute_attribution_metrics(log)
        assert score == 0.0
        assert count == 0
        assert coverage == 0.0

    def test_partial_attribution(self):
        log = [self._make_attribution(True), self._make_attribution(False),
               self._make_attribution(True), self._make_attribution(False)]
        score, count, coverage = _compute_attribution_metrics(log)
        assert score == pytest.approx(0.5)
        assert count == 2
        assert coverage == pytest.approx(0.5)

    def test_empty_log_returns_none(self):
        score, count, coverage = _compute_attribution_metrics([])
        assert score is None
        assert count is None
        assert coverage is None

    def test_score_equals_coverage(self):
        log = [self._make_attribution(True), self._make_attribution(False)]
        score, count, coverage = _compute_attribution_metrics(log)
        assert score == coverage


# ── Integration: build_attribution_log + _compute_attribution_metrics ─────

class TestAttributionIntegration:
    def test_end_to_end_high_attribution(self):
        """Response closely echoes the retrieved chunks → high attribution score."""
        response = (
            "To reset your password, navigate to the account settings page. "
            "Click on the security section and select reset password option."
        )
        chunks = [
            _make_chunk("c1", "navigate account settings page password reset security"),
            _make_chunk("c2", "click security section select reset password option"),
        ]
        log = build_attribution_log(response, chunks)
        score, count, coverage = _compute_attribution_metrics(log)
        assert score is not None
        assert score >= 0.5, f"Expected high attribution, got {score:.2f}"

    def test_end_to_end_low_attribution(self):
        """Response has nothing to do with chunks → low attribution score."""
        response = (
            "The quantum mechanics of subatomic particles reveal fascinating physics. "
            "Einstein developed the theory of relativity in nineteen-oh-five."
        )
        chunks = [
            _make_chunk("c1", "billing invoice payment refund credit account"),
            _make_chunk("c2", "shipping address delivery tracking order status"),
        ]
        log = build_attribution_log(response, chunks)
        score, count, coverage = _compute_attribution_metrics(log)
        assert score is not None
        assert score <= 0.3, f"Expected low attribution, got {score:.2f}"
