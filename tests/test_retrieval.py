"""Tests for the retrieval pipeline."""
from __future__ import annotations

import pytest
from src.retrieval.query_processor import preprocess_query, expand_query, is_table_query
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

    def test_is_table_chunk_defaults_false(self):
        chunk = RetrievedChunk(
            chunk_id="art1_chunk_0",
            text="Some text.",
            score=0.80,
            article_id="art1",
            article_title="Guide",
            category="general",
        )
        assert chunk.is_table_chunk is False

    def test_is_table_chunk_can_be_set(self):
        chunk = RetrievedChunk(
            chunk_id="art1_table_0",
            text="Row 1: Plan = Basic, Price = $9/mo.",
            score=0.85,
            article_id="art1",
            article_title="Pricing Guide",
            category="billing",
            is_table_chunk=True,
        )
        assert chunk.is_table_chunk is True


# ── TabRAG: Table-query detection (Experiment 80c711ea) ───────────────────


class TestIsTableQuery:
    def test_comparison_query(self):
        assert is_table_query("compare the basic and pro plans") is True

    def test_pricing_query(self):
        assert is_table_query("what is the pricing for each tier") is True

    def test_plan_query(self):
        assert is_table_query("which plan includes unlimited users") is True

    def test_limit_query(self):
        assert is_table_query("what are the storage limits per plan") is True

    def test_spec_query(self):
        assert is_table_query("show me the bandwidth spec for enterprise") is True

    def test_plain_query_not_table(self):
        assert is_table_query("how do i reset my password") is False

    def test_account_query_not_table(self):
        assert is_table_query("i cannot log into my account") is False

    def test_general_complaint_not_table(self):
        assert is_table_query("the app keeps crashing") is False
