"""Tests for sentence-level attribution mapping (arXiv:2310.12150).

Covers:
  - compute_attribution_score in evaluator.py
  - compute_sentence_attributions in response_pipeline.py
  - SentenceAttribution dataclass
  - Attribution fields on EvalResult / EvalSummary
"""
from __future__ import annotations

import pytest

from src.eval.evaluator import compute_attribution_score, EvalResult, EvalSummary, summarize
from src.agent.response_pipeline import (
    compute_sentence_attributions,
    SentenceAttribution,
    ATTRIBUTION_THRESHOLD,
)
from src.retrieval.dense import RetrievedChunk


# ── Helpers ───────────────────────────────────────────────────────────────

def _make_chunk(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=0.9,
        article_id="art1",
        article_title="Test Article",
        category="general",
    )


def _make_result(attribution_score=None, attributed=None, total=None) -> EvalResult:
    return EvalResult(
        case_id="test-001",
        category="billing",
        resolved=True,
        response_text="Some response.",
        latency_ms=100.0,
        attribution_score=attribution_score,
        attributed_sentence_count=attributed,
        total_sentence_count=total,
    )


# ── compute_attribution_score ─────────────────────────────────────────────

class TestComputeAttributionScore:
    def test_fully_attributed(self):
        """Every sentence shares tokens with context → score 1.0."""
        response = "To reset your password go to settings. Click the security tab."
        context = ["reset your password by going to settings and clicking security tab"]
        result = compute_attribution_score(response, context)
        assert result["attribution_score"] == 1.0
        assert result["total_sentences"] == 2
        assert result["attributed_sentences"] == 2

    def test_unattributed(self):
        """Response tokens share nothing with context → score 0.0."""
        response = "Absolutely nothing relevant here whatsoever."
        context = ["xyz abc def ghi jkl mno pqr"]
        result = compute_attribution_score(response, context, threshold=0.5)
        assert result["attribution_score"] == 0.0
        assert result["attributed_sentences"] == 0

    def test_partial_attribution(self):
        """Only one of two sentences is attributed."""
        response = "Your refund has been processed. Please visit the moon tomorrow."
        context = ["refund processed for your account"]
        result = compute_attribution_score(response, context)
        assert 0.0 < result["attribution_score"] < 1.0
        assert result["total_sentences"] == 2

    def test_empty_response(self):
        result = compute_attribution_score("", ["some context text"])
        assert result["attribution_score"] == 0.0
        assert result["total_sentences"] == 0

    def test_empty_context(self):
        result = compute_attribution_score("Some response sentence.", [])
        assert result["attribution_score"] == 0.0

    def test_sentence_details_structure(self):
        response = "Reset your password here."
        context = ["reset your password by clicking here"]
        result = compute_attribution_score(response, context)
        details = result["sentence_details"]
        assert len(details) == 1
        detail = details[0]
        assert "index" in detail
        assert "text" in detail
        assert "best_overlap" in detail
        assert "is_attributed" in detail
        assert isinstance(detail["best_overlap"], float)

    def test_threshold_respected(self):
        """A high threshold should prevent attribution."""
        response = "Reset password."
        context = ["reset your password in settings"]
        low = compute_attribution_score(response, context, threshold=0.01)
        high = compute_attribution_score(response, context, threshold=0.99)
        assert low["attribution_score"] >= high["attribution_score"]

    def test_multiple_context_passages(self):
        """The best-matching passage is used for each sentence."""
        response = "Your bill is due on the 15th."
        context = [
            "completely unrelated content about weather",
            "your bill payment is due on the 15th of each month",
        ]
        result = compute_attribution_score(response, context)
        assert result["attributed_sentences"] >= 1


# ── compute_sentence_attributions ─────────────────────────────────────────

class TestComputeSentenceAttributions:
    def test_returns_one_per_sentence(self):
        response = "Hello there. How are you? I am fine."
        chunks = [_make_chunk("c1", "hello there how are you i am fine")]
        attributions = compute_sentence_attributions(response, chunks)
        assert len(attributions) == 3

    def test_dataclass_fields(self):
        response = "Reset your password."
        chunks = [_make_chunk("c1", "reset your password by clicking here")]
        attrs = compute_sentence_attributions(response, chunks)
        assert len(attrs) == 1
        sa = attrs[0]
        assert isinstance(sa, SentenceAttribution)
        assert sa.sentence_index == 0
        assert sa.sentence_text == "Reset your password."
        assert isinstance(sa.supporting_chunks, dict)
        assert isinstance(sa.is_attributed, bool)

    def test_attributed_sentence_has_chunk_id(self):
        response = "You can reset your password in settings."
        chunks = [_make_chunk("chunk-001", "reset your password in settings")]
        attrs = compute_sentence_attributions(response, chunks)
        attributed = [a for a in attrs if a.is_attributed]
        assert len(attributed) >= 1
        assert "chunk-001" in attributed[0].supporting_chunks

    def test_empty_response(self):
        attrs = compute_sentence_attributions("", [])
        assert attrs == []

    def test_no_chunks(self):
        attrs = compute_sentence_attributions("Some response sentence.", [])
        assert all(not a.is_attributed for a in attrs)

    def test_overlap_score_range(self):
        response = "Your account has been updated."
        chunks = [_make_chunk("c1", "account updated successfully")]
        attrs = compute_sentence_attributions(response, chunks)
        for sa in attrs:
            for score in sa.supporting_chunks.values():
                assert 0.0 <= score <= 1.0


# ── EvalResult / EvalSummary attribution fields ───────────────────────────

class TestEvalResultAttributionFields:
    def test_defaults_are_none(self):
        r = EvalResult(
            case_id="x",
            category="billing",
            resolved=True,
            response_text="hi",
            latency_ms=50.0,
        )
        assert r.attribution_score is None
        assert r.attributed_sentence_count is None
        assert r.total_sentence_count is None

    def test_can_set_attribution(self):
        r = _make_result(attribution_score=0.75, attributed=3, total=4)
        assert r.attribution_score == 0.75
        assert r.attributed_sentence_count == 3
        assert r.total_sentence_count == 4


class TestSummarizeAttributionMetrics:
    def test_avg_attribution_score_computed(self):
        results = [
            _make_result(attribution_score=0.5),
            _make_result(attribution_score=1.0),
        ]
        summary = summarize("test-suite", results)
        assert summary.avg_attribution_score == pytest.approx(0.75)

    def test_attribution_coverage_partial(self):
        results = [
            _make_result(attribution_score=0.8),
            _make_result(attribution_score=None),  # no attribution data
        ]
        summary = summarize("test-suite", results)
        assert summary.attribution_coverage == pytest.approx(0.5)

    def test_no_attribution_data(self):
        results = [_make_result(), _make_result()]
        summary = summarize("test-suite", results)
        assert summary.avg_attribution_score is None

    def test_full_coverage(self):
        results = [_make_result(attribution_score=0.6), _make_result(attribution_score=0.4)]
        summary = summarize("test-suite", results)
        assert summary.attribution_coverage == pytest.approx(1.0)
