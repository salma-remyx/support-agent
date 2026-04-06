"""
Ticket intake and routing.

Receives incoming support tickets, classifies them by category,
and routes to the appropriate response pipeline.

History:
  - Experiment 4: Shipped fine-tuned intent classifier for routing
  - Experiment 14: Added sentiment detection for tone calibration
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class TicketCategory(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    PRODUCT = "product"
    GENERAL = "general"


class Sentiment(str, Enum):
    FRUSTRATED = "frustrated"
    NEUTRAL = "neutral"
    POSITIVE = "positive"


@dataclass
class Ticket:
    """An incoming customer support ticket."""

    ticket_id: str
    customer_id: str
    message: str
    subject: Optional[str] = None
    category: Optional[TicketCategory] = None
    sentiment: Optional[Sentiment] = None
    conversation_history: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def classify_ticket(ticket: Ticket) -> TicketCategory:
    """Classify a ticket into a support category.

    Uses a fine-tuned intent classifier (shipped in Experiment 4).
    Falls back to keyword matching if the classifier is unavailable.
    """
    # Fine-tuned classifier (primary)
    try:
        return _classify_with_model(ticket.message)
    except Exception as e:
        logger.warning("Intent classifier failed, using keyword fallback: %s", e)

    # Keyword fallback
    msg = ticket.message.lower()
    if any(w in msg for w in ["bill", "charge", "invoice", "refund", "payment"]):
        return TicketCategory.BILLING
    if any(w in msg for w in ["error", "bug", "crash", "broken", "not working"]):
        return TicketCategory.TECHNICAL
    if any(w in msg for w in ["account", "password", "login", "access"]):
        return TicketCategory.ACCOUNT
    if any(w in msg for w in ["feature", "how to", "can i", "does it"]):
        return TicketCategory.PRODUCT
    return TicketCategory.GENERAL


def detect_sentiment(ticket: Ticket) -> Sentiment:
    """Detect customer sentiment for tone calibration (Experiment 14)."""
    msg = ticket.message.lower()

    frustrated_signals = [
        "frustrated", "angry", "terrible", "worst", "unacceptable",
        "still not", "again", "how many times", "!!",
    ]

    if any(signal in msg for signal in frustrated_signals):
        return Sentiment.FRUSTRATED

    positive_signals = ["thank", "great", "love", "appreciate", "happy"]
    if any(signal in msg for signal in positive_signals):
        return Sentiment.POSITIVE

    return Sentiment.NEUTRAL


def _classify_with_model(message: str) -> TicketCategory:
    """Run the fine-tuned intent classification model."""
    import openai

    client = openai.OpenAI()
    response = client.chat.completions.create(
        model="ft:gpt-4o-mini:acme-ai:intent-v2:abc123",
        messages=[
            {
                "role": "system",
                "content": (
                    "Classify this customer support message into exactly one "
                    "category: billing, technical, account, product, general. "
                    "Respond with only the category name."
                ),
            },
            {"role": "user", "content": message},
        ],
        max_tokens=10,
        temperature=0,
    )
    category_str = response.choices[0].message.content.strip().lower()
    return TicketCategory(category_str)
