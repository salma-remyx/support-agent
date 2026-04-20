"""Tests for PrismRAG distractor-aware filtering and reasoning prompt (Experiment 15).

Verifies that:
  - _filter_distractors correctly splits chunks by score threshold
  - _build_distractor_note produces appropriate warnings
  - AgentResponse includes distractor_chunks_filtered field
"""
from __future__ import annotations

import pytest
from src.retrieval.dense import RetrievedChunk
from src.agent.response_pipeline import (
    _filter_distractors,
    _build_distractor_note,
    DISTRACTOR_SCORE_THRESHOLD,
    PRISM_REASONING_INSTRUCTIONS,
    AgentResponse,
)
from src.agent.intake import TicketCategory, Sentiment


def _make_chunk(score: float, title: str = "Article") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk_{score}",
        text="Some knowledge base content.",
        score=score,
        article_id="art1",
        article_title=title,
        category="general",
    )


class TestFilterDistractors:
    def test_all_above_threshold(self):
        chunks = [_make_chunk(0.9), _make_chunk(0.7), _make_chunk(0.6)]
        high, distractors = _filter_distractors(chunks)
        assert len(high) == 3
        assert len(distractors) == 0

    def test_all_below_threshold(self):
        chunks = [_make_chunk(0.1), _make_chunk(0.3), _make_chunk(0.4)]
        high, distractors = _filter_distractors(chunks)
        assert len(high) == 0
        assert len(distractors) == 3

    def test_mixed_scores(self):
        chunks = [_make_chunk(0.8), _make_chunk(0.3), _make_chunk(0.6), _make_chunk(0.2)]
        high, distractors = _filter_distractors(chunks)
        assert len(high) == 2
        assert len(distractors) == 2
        assert all(c.score >= DISTRACTOR_SCORE_THRESHOLD for c in high)
        assert all(c.score < DISTRACTOR_SCORE_THRESHOLD for c in distractors)

    def test_exactly_at_threshold(self):
        chunk = _make_chunk(DISTRACTOR_SCORE_THRESHOLD)
        high, distractors = _filter_distractors([chunk])
        assert len(high) == 1
        assert len(distractors) == 0

    def test_empty_chunks(self):
        high, distractors = _filter_distractors([])
        assert high == []
        assert distractors == []

    def test_custom_threshold(self):
        chunks = [_make_chunk(0.7), _make_chunk(0.5), _make_chunk(0.3)]
        high, distractors = _filter_distractors(chunks, threshold=0.6)
        assert len(high) == 1
        assert len(distractors) == 2


class TestBuildDistractorNote:
    def test_no_distractors_returns_empty_string(self):
        note = _build_distractor_note([])
        assert note == ""

    def test_single_distractor_includes_title(self):
        chunk = _make_chunk(0.3, title="Unrelated Billing Guide")
        note = _build_distractor_note([chunk])
        assert "LOW-RELEVANCE CONTEXT DETECTED" in note
        assert "Unrelated Billing Guide" in note
        assert "0.30" in note

    def test_multiple_distractors_all_listed(self):
        chunks = [
            _make_chunk(0.4, title="Article A"),
            _make_chunk(0.2, title="Article B"),
        ]
        note = _build_distractor_note(chunks)
        assert "Article A" in note
        assert "Article B" in note


class TestPrismRAGConstants:
    def test_distractor_threshold_is_float(self):
        assert isinstance(DISTRACTOR_SCORE_THRESHOLD, float)
        assert 0.0 < DISTRACTOR_SCORE_THRESHOLD < 1.0

    def test_reasoning_instructions_contain_key_steps(self):
        assert "PLAN" in PRISM_REASONING_INSTRUCTIONS
        assert "EVALUATE CONTEXT" in PRISM_REASONING_INSTRUCTIONS
        assert "SYNTHESIZE" in PRISM_REASONING_INSTRUCTIONS
        assert "RESPOND" in PRISM_REASONING_INSTRUCTIONS
        assert "DISTRACTOR" in PRISM_REASONING_INSTRUCTIONS


class TestAgentResponseDistractorField:
    def test_default_zero(self):
        resp = AgentResponse(
            response_text="Hello",
            ticket_id="t-001",
            category=TicketCategory.GENERAL,
            sentiment=Sentiment.NEUTRAL,
            retrieved_chunks=3,
            generation_model="gpt-4o",
            latency_ms=100.0,
        )
        assert resp.distractor_chunks_filtered == 0

    def test_custom_value(self):
        resp = AgentResponse(
            response_text="Hello",
            ticket_id="t-001",
            category=TicketCategory.BILLING,
            sentiment=Sentiment.FRUSTRATED,
            retrieved_chunks=5,
            generation_model="gpt-4o",
            latency_ms=200.0,
            distractor_chunks_filtered=2,
        )
        assert resp.distractor_chunks_filtered == 2
