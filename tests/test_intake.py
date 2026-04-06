"""Tests for ticket intake and routing."""
from __future__ import annotations

import pytest
from src.agent.intake import (
    Ticket,
    TicketCategory,
    Sentiment,
    classify_ticket,
    detect_sentiment,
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
