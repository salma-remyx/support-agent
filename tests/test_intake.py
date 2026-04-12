"""Tests for ticket intake and routing."""
from __future__ import annotations

import pytest
from src.agent.intake import (
    Ticket,
    TicketCategory,
    Sentiment,
    classify_ticket,
    detect_sentiment,
    ParsedTable,
    parse_markdown_table,
    detect_tables,
    table_to_structured_representation,
    parse_document_with_tables,
)


def _make_ticket(message: str) -> Ticket:
    return Ticket(ticket_id="test-001", customer_id="cust-001", message=message)


class TestClassifyTicket:
    """Tests the keyword fallback path (no model needed)."""

    def test_billing_keywords(self):
        ticket = _make_ticket("I was charged twice on my invoice this month")
        assert classify_ticket(ticket) == TicketCategory.BILLING

    def test_technical_keywords(self):
        ticket = _make_ticket("The app crashes every time I open settings")
        assert classify_ticket(ticket) == TicketCategory.TECHNICAL

    def test_account_keywords(self):
        ticket = _make_ticket("I forgot my password and can't login")
        assert classify_ticket(ticket) == TicketCategory.ACCOUNT

    def test_product_keywords(self):
        ticket = _make_ticket("How to export my data as CSV?")
        assert classify_ticket(ticket) == TicketCategory.PRODUCT

    def test_general_fallback(self):
        ticket = _make_ticket("Hello, I have a question")
        assert classify_ticket(ticket) == TicketCategory.GENERAL


class TestDetectSentiment:
    def test_frustrated(self):
        ticket = _make_ticket("This is unacceptable!! I've been waiting for days")
        assert detect_sentiment(ticket) == Sentiment.FRUSTRATED

    def test_positive(self):
        ticket = _make_ticket("Thank you so much, I really appreciate the help")
        assert detect_sentiment(ticket) == Sentiment.POSITIVE

    def test_neutral(self):
        ticket = _make_ticket("I need to update my billing address")
        assert detect_sentiment(ticket) == Sentiment.NEUTRAL


# ── TabRAG: Table-aware parsing tests (Experiment 80c711ea) ───────────────

_SAMPLE_TABLE = """\
| Plan   | Price  | Users |
|--------|--------|-------|
| Basic  | $9/mo  | 1     |
| Pro    | $29/mo | 5     |
| Enterprise | $99/mo | Unlimited |
"""

_SAMPLE_DOC = """\
Our pricing plans are shown below.

| Plan   | Price  | Users |
|--------|--------|-------|
| Basic  | $9/mo  | 1     |
| Pro    | $29/mo | 5     |

Contact us to upgrade.
"""


class TestParseMarkdownTable:
    def test_parses_headers(self):
        table = parse_markdown_table(_SAMPLE_TABLE)
        assert table is not None
        assert table.headers == ["Plan", "Price", "Users"]

    def test_parses_rows(self):
        table = parse_markdown_table(_SAMPLE_TABLE)
        assert table is not None
        assert len(table.rows) == 3

    def test_row_values(self):
        table = parse_markdown_table(_SAMPLE_TABLE)
        assert table is not None
        # First data row
        assert table.rows[0][0] == "Basic"
        assert table.rows[0][1] == "$9/mo"

    def test_returns_none_for_plain_text(self):
        assert parse_markdown_table("Just a plain sentence.") is None

    def test_returns_none_for_single_line(self):
        assert parse_markdown_table("| col |") is None

    def test_source_text_preserved(self):
        table = parse_markdown_table(_SAMPLE_TABLE)
        assert table is not None
        assert "Plan" in table.source_text


class TestDetectTables:
    def test_finds_table_in_document(self):
        spans = detect_tables(_SAMPLE_DOC)
        assert len(spans) == 1

    def test_no_table_in_plain_text(self):
        spans = detect_tables("No tables here.\nJust paragraphs.")
        assert spans == []

    def test_span_raw_text_contains_pipe(self):
        spans = detect_tables(_SAMPLE_DOC)
        _, _, raw = spans[0]
        assert "|" in raw

    def test_multiple_tables(self):
        two_tables = _SAMPLE_DOC + "\n" + _SAMPLE_TABLE
        spans = detect_tables(two_tables)
        assert len(spans) == 2


class TestTableToStructuredRepresentation:
    def test_output_contains_row_prefix(self):
        table = parse_markdown_table(_SAMPLE_TABLE)
        slr = table_to_structured_representation(table)
        assert "Row 1:" in slr
        assert "Row 2:" in slr

    def test_output_contains_column_value_pairs(self):
        table = parse_markdown_table(_SAMPLE_TABLE)
        slr = table_to_structured_representation(table)
        assert "Plan = Basic" in slr
        assert "Price = $9/mo" in slr

    def test_caption_included_when_present(self):
        table = parse_markdown_table(_SAMPLE_TABLE)
        table.caption = "Pricing Plans"
        slr = table_to_structured_representation(table)
        assert "Table: Pricing Plans" in slr

    def test_empty_table_returns_empty_string(self):
        empty = ParsedTable(headers=[], rows=[])
        assert table_to_structured_representation(empty) == ""


class TestParseDocumentWithTables:
    def test_returns_tables_list(self):
        _, tables = parse_document_with_tables(_SAMPLE_DOC)
        assert len(tables) == 1

    def test_no_tables_returns_unchanged_body(self):
        body = "No tables here at all."
        enhanced, tables = parse_document_with_tables(body)
        assert enhanced == body
        assert tables == []

    def test_enhanced_body_replaces_raw_table(self):
        enhanced, _ = parse_document_with_tables(_SAMPLE_DOC)
        # Raw pipe-table markdown should be gone
        assert "| Plan" not in enhanced
        # SLR content should be present
        assert "Row 1:" in enhanced

    def test_surrounding_text_preserved(self):
        enhanced, _ = parse_document_with_tables(_SAMPLE_DOC)
        assert "Our pricing plans are shown below." in enhanced
        assert "Contact us to upgrade." in enhanced
