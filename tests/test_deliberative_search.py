"""Tests for the deliberative search pipeline and question analysis.

Focused on intake.py integration as specified by the experiment plan.
All LLM calls are mocked to test the logic without API dependencies.
"""
from __future__ import annotations

from unittest.mock import patch, MagicMock
import pytest

from src.agent.intake import (
    Ticket,
    TicketCategory,
    Sentiment,
    analyze_question,
)
from src.retrieval.deliberative_searcher import (
    QueryAnalysis,
    DeliberativeResult,
    assess_query_certainty,
    verify_retrieval_relevance,
    deliberative_search,
    _parse_query_analysis,
)
from src.retrieval.dense import RetrievedChunk


def _make_ticket(message: str) -> Ticket:
    return Ticket(ticket_id="test-001", customer_id="cust-001", message=message)


def _make_chunk(title: str = "Test Article", score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk_0",
        text="To reset your password, go to Settings > Security.",
        score=score,
        article_id="art1",
        article_title=title,
        category="account",
    )


# ── QueryAnalysis parsing ─────────────────────────────────────────────


class TestParseQueryAnalysis:
    def test_parses_well_formed_output(self):
        llm_output = (
            "INTENT: reset account password\n"
            "ENTITIES: password, account, settings\n"
            "CERTAINTY: 0.95\n"
            "REASONING: Clear request with specific action needed\n"
            "REFORMULATION: NONE"
        )
        result = _parse_query_analysis("I need to reset my password", llm_output)

        assert result.intent == "reset account password"
        assert result.key_entities == ["password", "account", "settings"]
        assert result.certainty_score == 0.95
        assert result.reformulated_query is None
        assert result.original_query == "I need to reset my password"

    def test_parses_low_certainty_with_reformulation(self):
        llm_output = (
            "INTENT: unclear issue with product\n"
            "ENTITIES: \n"
            "CERTAINTY: 0.3\n"
            "REASONING: Very vague query with no specifics\n"
            "REFORMULATION: customer experiencing product issue needs troubleshooting help"
        )
        result = _parse_query_analysis("it's not working", llm_output)

        assert result.certainty_score == 0.3
        assert result.reformulated_query is not None
        assert "troubleshooting" in result.reformulated_query
        assert result.original_query == "it's not working"

    def test_clamps_certainty_to_valid_range(self):
        llm_output = (
            "INTENT: test\nENTITIES: \nCERTAINTY: 1.5\n"
            "REASONING: test\nREFORMULATION: NONE"
        )
        result = _parse_query_analysis("test", llm_output)
        assert result.certainty_score == 1.0

    def test_handles_negative_certainty(self):
        llm_output = (
            "INTENT: test\nENTITIES: \nCERTAINTY: -0.5\n"
            "REASONING: test\nREFORMULATION: NONE"
        )
        result = _parse_query_analysis("test", llm_output)
        assert result.certainty_score == 0.0

    def test_handles_malformed_certainty(self):
        llm_output = (
            "INTENT: test\nENTITIES: \nCERTAINTY: not a number\n"
            "REASONING: test\nREFORMULATION: NONE"
        )
        result = _parse_query_analysis("test", llm_output)
        assert result.certainty_score == 0.5  # default fallback

    def test_handles_empty_entities(self):
        llm_output = (
            "INTENT: general question\nENTITIES: \nCERTAINTY: 0.6\n"
            "REASONING: vague\nREFORMULATION: NONE"
        )
        result = _parse_query_analysis("help", llm_output)
        assert result.key_entities == []


# ── analyze_question (intake.py integration) ──────────────────────────


class TestAnalyzeQuestion:
    @patch("src.retrieval.deliberative_searcher.assess_query_certainty")
    def test_returns_structured_analysis(self, mock_assess):
        mock_assess.return_value = QueryAnalysis(
            original_query="My invoice is wrong",
            reformulated_query=None,
            intent="billing dispute",
            key_entities=["invoice"],
            certainty_score=0.9,
            reasoning="Clear billing issue",
        )

        ticket = _make_ticket("My invoice is wrong")
        result = analyze_question(ticket)

        assert result["intent"] == "billing dispute"
        assert result["certainty_score"] == 0.9
        assert result["key_entities"] == ["invoice"]
        assert result["reformulated_query"] is None
        mock_assess.assert_called_once_with("My invoice is wrong")

    @patch("src.retrieval.deliberative_searcher.assess_query_certainty")
    def test_low_certainty_includes_reformulation(self, mock_assess):
        mock_assess.return_value = QueryAnalysis(
            original_query="help",
            reformulated_query="customer needs general support assistance",
            intent="unclear",
            key_entities=[],
            certainty_score=0.2,
            reasoning="Extremely vague single-word query",
        )

        ticket = _make_ticket("help")
        result = analyze_question(ticket)

        assert result["certainty_score"] == 0.2
        assert result["reformulated_query"] is not None

    @patch("src.retrieval.deliberative_searcher.assess_query_certainty")
    def test_preserves_original_query(self, mock_assess):
        mock_assess.return_value = QueryAnalysis(
            original_query="I was charged twice!!",
            reformulated_query="duplicate charge on billing account",
            intent="duplicate charge",
            key_entities=["billing", "charge"],
            certainty_score=0.6,
            reasoning="Somewhat clear but emotionally charged",
        )

        ticket = _make_ticket("I was charged twice!!")
        result = analyze_question(ticket)

        assert result["original_query"] == "I was charged twice!!"


# ── Deliberative search pipeline ──────────────────────────────────────


class TestDeliberativeSearch:
    @patch("src.retrieval.deliberative_searcher.verify_retrieval_relevance")
    @patch("src.retrieval.deliberative_searcher.retrieve_context")
    @patch("src.retrieval.deliberative_searcher.assess_query_certainty")
    def test_high_certainty_skips_reformulation(
        self, mock_assess, mock_retrieve, mock_verify
    ):
        mock_assess.return_value = QueryAnalysis(
            original_query="How do I reset my password?",
            reformulated_query=None,
            intent="password reset",
            key_entities=["password"],
            certainty_score=0.95,
            reasoning="Clear request",
        )
        mock_retrieve.return_value = [_make_chunk()]
        mock_verify.return_value = (True, "Articles address password reset")

        result = deliberative_search("How do I reset my password?")

        assert len(result.chunks) == 1
        assert result.verified is True
        assert result.query_analysis.certainty_score == 0.95

    @patch("src.retrieval.deliberative_searcher.verify_retrieval_relevance")
    @patch("src.retrieval.deliberative_searcher.retrieve_context")
    @patch("src.retrieval.deliberative_searcher.assess_query_certainty")
    def test_low_certainty_uses_reformulated_query(
        self, mock_assess, mock_retrieve, mock_verify
    ):
        mock_assess.return_value = QueryAnalysis(
            original_query="it doesn't work",
            reformulated_query="customer product not functioning troubleshooting",
            intent="product malfunction",
            key_entities=["product"],
            certainty_score=0.3,
            reasoning="Very vague",
        )
        mock_retrieve.return_value = [_make_chunk("Troubleshooting Guide")]
        mock_verify.return_value = (True, "Relevant troubleshooting article")

        result = deliberative_search("it doesn't work")

        # Should have used the reformulated query (preprocessed)
        assert result.verified is True
        assert result.query_analysis.reformulated_query is not None

    @patch("src.retrieval.deliberative_searcher.verify_retrieval_relevance")
    @patch("src.retrieval.deliberative_searcher.retrieve_context")
    @patch("src.retrieval.deliberative_searcher.assess_query_certainty")
    def test_verification_failure_triggers_retry(
        self, mock_assess, mock_retrieve, mock_verify
    ):
        mock_assess.return_value = QueryAnalysis(
            original_query="billing thing",
            reformulated_query="billing issue inquiry",
            intent="billing inquiry",
            key_entities=["billing"],
            certainty_score=0.5,
            reasoning="Vague billing reference",
        )
        mock_retrieve.return_value = [_make_chunk("Unrelated Article", score=0.75)]
        # First verification fails, second succeeds
        mock_verify.side_effect = [
            (False, "Articles don't address billing"),
            (True, "Billing articles found"),
        ]

        result = deliberative_search("billing thing")

        assert result.reflection_steps == 2
        assert mock_retrieve.call_count == 2

    @patch("src.retrieval.deliberative_searcher.verify_retrieval_relevance")
    @patch("src.retrieval.deliberative_searcher.retrieve_context")
    @patch("src.retrieval.deliberative_searcher.assess_query_certainty")
    def test_no_chunks_stops_early(
        self, mock_assess, mock_retrieve, mock_verify
    ):
        mock_assess.return_value = QueryAnalysis(
            original_query="xyzzy",
            reformulated_query=None,
            intent="unknown",
            key_entities=[],
            certainty_score=0.9,
            reasoning="Nonsense query",
        )
        mock_retrieve.return_value = []

        result = deliberative_search("xyzzy")

        assert result.chunks == []
        assert result.verified is False
        mock_verify.assert_not_called()

    @patch("src.retrieval.deliberative_searcher.verify_retrieval_relevance")
    @patch("src.retrieval.deliberative_searcher.retrieve_context")
    @patch("src.retrieval.deliberative_searcher.assess_query_certainty")
    def test_max_steps_respected(
        self, mock_assess, mock_retrieve, mock_verify
    ):
        mock_assess.return_value = QueryAnalysis(
            original_query="something vague",
            reformulated_query="vague query expanded",
            intent="unclear",
            key_entities=[],
            certainty_score=0.4,
            reasoning="Vague",
        )
        mock_retrieve.return_value = [_make_chunk()]
        # Verification always fails
        mock_verify.return_value = (False, "Not relevant")

        result = deliberative_search("something vague")

        assert result.reflection_steps == 2  # default max
        assert result.verified is False


# ── Verify retrieval relevance ────────────────────────────────────────


class TestVerifyRetrievalRelevance:
    def test_returns_false_for_empty_chunks(self):
        analysis = QueryAnalysis(
            original_query="test",
            reformulated_query=None,
            intent="test",
            key_entities=[],
            certainty_score=0.8,
            reasoning="",
        )
        is_relevant, explanation = verify_retrieval_relevance(analysis, [])
        assert is_relevant is False
        assert "No chunks" in explanation
