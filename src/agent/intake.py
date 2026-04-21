"""
Ticket intake and routing.

Receives incoming support tickets, classifies them by category,
and routes to the appropriate response pipeline.

History:
  - Experiment 4: Shipped fine-tuned intent classifier for routing
  - Experiment 14: Added sentiment detection for tone calibration
  - Experiment TabRAG (80c711ea): Added table-aware document parsing and
    structured language representations for tabular content retrieval.
"""
from __future__ import annotations

import logging
import re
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


# ── TabRAG: Table-aware document parsing (Experiment 80c711ea) ────────────


@dataclass
class ParsedTable:
    """A table extracted from a document body."""

    headers: list[str]
    rows: list[list[str]]
    caption: Optional[str] = None
    source_text: str = ""


def parse_markdown_table(text: str) -> Optional[ParsedTable]:
    """Parse a markdown pipe-table into a structured ParsedTable.

    Handles standard GFM tables:
        | Col A | Col B |
        |-------|-------|
        | val1  | val2  |

    Returns None if the text does not look like a valid markdown table.
    """
    lines = [line.rstrip() for line in text.strip().splitlines()]
    if len(lines) < 2:
        return None
    if not lines[0].startswith("|"):
        return None

    headers = [c.strip() for c in lines[0].split("|") if c.strip()]
    if not headers:
        return None

    data_lines = []
    for line in lines[1:]:
        # Skip separator rows (contain only dashes, colons, pipes, spaces)
        if re.match(r"^\|[\s\-\|:]+\|?\s*$", line):
            continue
        if line.startswith("|"):
            data_lines.append(line)

    rows = []
    for line in data_lines:
        cells = [c.strip() for c in line.split("|") if c.strip() or True]
        # split("|") always yields empty string before first | and after last |
        cells = [c.strip() for c in line.split("|")]
        cells = cells[1:-1] if len(cells) > 2 else cells
        cells = [c.strip() for c in cells]
        rows.append(cells)

    return ParsedTable(headers=headers, rows=rows, source_text=text)


def detect_tables(text: str) -> list[tuple[int, int, str]]:
    """Locate markdown table regions in a document body.

    Returns a list of ``(char_start, char_end, raw_table_text)`` tuples.
    Consecutive pipe-table lines are grouped into a single table span.
    """
    results: list[tuple[int, int, str]] = []
    lines = text.splitlines(keepends=True)
    i = 0
    char_pos = 0

    while i < len(lines):
        stripped = lines[i].rstrip()
        if stripped.startswith("|") and stripped.count("|") >= 2:
            # Collect all consecutive table-like lines
            j = i
            table_chars_start = char_pos + sum(len(lines[k]) for k in range(i))
            while j < len(lines) and (
                lines[j].rstrip().startswith("|")
                or re.match(r"^\s*\|[\s\-:]+\|\s*$", lines[j])
            ):
                j += 1
            if j > i + 1:  # need at least 2 lines to be a table
                raw = "".join(lines[i:j])
                start = sum(len(lines[k]) for k in range(i))
                end = sum(len(lines[k]) for k in range(j))
                results.append((start, end, raw))
            i = j
        else:
            i += 1

    return results


def table_to_structured_representation(table: ParsedTable) -> str:
    """Convert a ParsedTable to a structured language representation (SLR).

    The SLR linearises each table row as a sentence describing column→value
    relationships.  This format is semantically richer than raw markdown and
    embeds much more effectively for dense retrieval.

    Example output:
        "Row 1: Plan = Basic, Price = $9/mo, Users = 1.
         Row 2: Plan = Pro, Price = $29/mo, Users = 5."
    """
    if not table.headers:
        return ""

    parts: list[str] = []
    if table.caption:
        parts.append(f"Table: {table.caption}.")

    for row_idx, row in enumerate(table.rows, start=1):
        pairs: list[str] = []
        for col_idx, header in enumerate(table.headers):
            cell = row[col_idx] if col_idx < len(row) else "N/A"
            pairs.append(f"{header} = {cell}")
        parts.append(f"Row {row_idx}: " + ", ".join(pairs) + ".")

    return " ".join(parts)


def parse_document_with_tables(body: str) -> tuple[str, list[ParsedTable]]:
    """Parse a document body, replacing raw table markup with SLRs.

    Returns:
        enhanced_body: Body text where every detected markdown table has been
            replaced by its structured language representation.
        tables: List of ParsedTable objects in document order.
    """
    spans = detect_tables(body)
    if not spans:
        return body, []

    tables: list[ParsedTable] = []
    # Walk spans in forward order; adjust offsets as we replace text.
    enhanced = body
    offset = 0

    for start, end, raw_text in spans:
        parsed = parse_markdown_table(raw_text)
        if parsed is None:
            continue
        tables.append(parsed)
        slr = table_to_structured_representation(parsed)
        adj_start = start + offset
        adj_end = end + offset
        enhanced = enhanced[:adj_start] + slr + enhanced[adj_end:]
        offset += len(slr) - (end - start)

    return enhanced, tables


# ── Intent classification ─────────────────────────────────────────────────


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
