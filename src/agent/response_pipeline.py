"""
Response generation pipeline.

Orchestrates the full flow from ticket intake to response delivery:
  intake → retrieval → context building → generation → [guardrails] → send

History:
  - Experiment 3: Added retrieval step (RAG)
  - Experiment 4: Added intent classification routing
  - Experiment 6: TODO - Add self-critique guardrail step before send
  - Experiment 10: Added conversation memory compression
  - Experiment 14: Added sentiment-based tone calibration
  - Experiment URA-v2: Added sentence-level attribution logging (understanding-retrieval-augmentation v2)
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import yaml

from src.agent.intake import (
    Ticket,
    TicketCategory,
    Sentiment,
    classify_ticket,
    detect_sentiment,
)
from src.agent.context_builder import build_context
from src.retrieval.dense import retrieve_context, RetrievedChunk
from src.retrieval.query_processor import preprocess_query

logger = logging.getLogger(__name__)


@dataclass
class SentenceAttribution:
    """Attribution record for a single sentence in the generated response."""

    sentence: str
    sentence_index: int
    attributed: bool
    best_chunk_id: Optional[str]
    best_chunk_score: float  # Lexical overlap score 0-1
    supporting_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class AgentResponse:
    """The agent's generated response, ready for delivery."""

    response_text: str
    ticket_id: str
    category: TicketCategory
    sentiment: Sentiment
    retrieved_chunks: int
    generation_model: str
    latency_ms: float
    escalated: bool = False
    escalation_reason: Optional[str] = None
    # Sentence-level attribution log (Experiment URA-v2)
    attribution_log: list[SentenceAttribution] = field(default_factory=list)


# ── Sentence-level attribution (Experiment URA-v2) ───────────────────────

_ATTRIBUTION_OVERLAP_THRESHOLD = 0.25  # Minimum token overlap to attribute a sentence


def _tokenize(text: str) -> set[str]:
    """Lowercase word-token set, stripping punctuation."""
    return set(re.findall(r"\b[a-z]{3,}\b", text.lower()))


def _compute_overlap(sentence_tokens: set[str], chunk_text: str) -> float:
    """Compute Jaccard-like overlap between sentence tokens and a chunk."""
    chunk_tokens = _tokenize(chunk_text)
    if not sentence_tokens or not chunk_tokens:
        return 0.0
    intersection = sentence_tokens & chunk_tokens
    return len(intersection) / len(sentence_tokens)


def build_attribution_log(
    response_text: str,
    chunks: list[RetrievedChunk],
    overlap_threshold: float = _ATTRIBUTION_OVERLAP_THRESHOLD,
) -> list[SentenceAttribution]:
    """Compute sentence-level attribution against retrieved chunks.

    For each sentence in the response, determine whether it can be attributed
    to at least one retrieved evidence chunk based on token overlap.

    This implements the SALAD-style automated attribution evaluation described
    in "Understanding Retrieval Augmentation for Long-Form Question Answering"
    (arXiv:2310.12150v2).

    Args:
        response_text: The generated response string.
        chunks: Evidence chunks retrieved during generation.
        overlap_threshold: Minimum fractional token overlap to count as attributed.

    Returns:
        List of SentenceAttribution records, one per sentence.
    """
    # Split on sentence-ending punctuation while keeping the delimiter
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", response_text) if s.strip()]

    log: list[SentenceAttribution] = []
    for idx, sentence in enumerate(sentences):
        sent_tokens = _tokenize(sentence)
        best_chunk_id: Optional[str] = None
        best_score = 0.0
        supporting: list[str] = []

        for chunk in chunks:
            score = _compute_overlap(sent_tokens, chunk.text)
            if score > best_score:
                best_score = score
                best_chunk_id = chunk.chunk_id
            if score >= overlap_threshold:
                supporting.append(chunk.chunk_id)

        log.append(
            SentenceAttribution(
                sentence=sentence,
                sentence_index=idx,
                attributed=best_score >= overlap_threshold,
                best_chunk_id=best_chunk_id,
                best_chunk_score=best_score,
                supporting_chunk_ids=supporting,
            )
        )

    return log


# ── Tone templates by sentiment (Experiment 14) ──────────────────────────

TONE_TEMPLATES = {
    Sentiment.FRUSTRATED: (
        "You are a patient, empathetic customer support agent. The customer "
        "is frustrated. Acknowledge their frustration first, then help solve "
        "the issue. Use a calm, reassuring tone. Avoid corporate jargon."
    ),
    Sentiment.NEUTRAL: (
        "You are a helpful, professional customer support agent. Be clear "
        "and concise. Provide actionable next steps."
    ),
    Sentiment.POSITIVE: (
        "You are a friendly, upbeat customer support agent. Match the "
        "customer's positive energy while being helpful."
    ),
}


# ── Guardrails ────────────────────────────────────────────────────────────

def _check_hard_guardrails(ticket: Ticket, response_text: str) -> Optional[str]:
    """Check response against hard guardrail rules.

    Returns an escalation reason if a rule is triggered, else None.
    """
    with open("configs/guardrails.yaml") as f:
        guardrails = yaml.safe_load(f)["guardrails"]

    # Check escalation triggers in the customer message
    msg_lower = ticket.message.lower()
    for rule in guardrails.get("hard_rules", []):
        if rule.get("action") == "escalate":
            for trigger in rule.get("triggers", []):
                if trigger in msg_lower:
                    return f"Escalation trigger: '{trigger}' (rule: {rule['id']})"

    return None


# ── Main pipeline ─────────────────────────────────────────────────────────

def generate_response(ticket: Ticket) -> AgentResponse:
    """Run the full response generation pipeline.

    Steps:
      1. Classify ticket category (Experiment 4)
      2. Detect sentiment (Experiment 14)
      3. Preprocess query and retrieve context (Experiment 3)
      4. Build context window (includes history compression, Experiment 10)
      5. Generate response with tone calibration
      6. Check guardrails
      7. [FUTURE] Self-critique step (Experiment 6)
      8. Return response
    """
    start = time.time()
    import openai

    # Step 1: Classify
    ticket.category = classify_ticket(ticket)
    logger.info("Ticket %s classified as: %s", ticket.ticket_id, ticket.category)

    # Step 2: Detect sentiment
    ticket.sentiment = detect_sentiment(ticket)

    # Step 3: Retrieve relevant knowledge base context
    cleaned_query = preprocess_query(ticket.message)
    chunks = retrieve_context(cleaned_query, top_k=5)

    # Step 4: Build context
    context = build_context(
        ticket=ticket,
        retrieved_chunks=chunks,
        conversation_history=ticket.conversation_history,
    )

    # Step 5: Generate response
    tone_instruction = TONE_TEMPLATES.get(ticket.sentiment, TONE_TEMPLATES[Sentiment.NEUTRAL])

    system_prompt = (
        f"{tone_instruction}\n\n"
        "Use the provided knowledge base articles to answer accurately. "
        "If you're not sure about something, say so rather than guessing. "
        "If the issue requires human intervention, recommend escalation.\n\n"
        f"{context}"
    )

    client = openai.OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": ticket.message},
        ],
        max_tokens=500,
        temperature=0.3,
    )
    response_text = response.choices[0].message.content.strip()

    # Step 6: Check hard guardrails
    escalation_reason = _check_hard_guardrails(ticket, response_text)

    # Step 7: Self-critique (NOT YET IMPLEMENTED)
    # Experiment 6 will add a step here where the agent evaluates its
    # own response against policy principles before sending.
    # If the response fails the critique, it gets regenerated or escalated.
    #
    # Placeholder for the critique step:
    # response_text = _self_critique(response_text, ticket)

    # Step 8: Build sentence-level attribution log (Experiment URA-v2)
    attribution_log = build_attribution_log(response_text, chunks)
    attributed = sum(1 for a in attribution_log if a.attributed)
    total = len(attribution_log)
    logger.info(
        "Attribution: %d/%d sentences attributed (%.0f%%)",
        attributed,
        total,
        100 * attributed / total if total else 0,
    )

    latency = (time.time() - start) * 1000

    return AgentResponse(
        response_text=response_text,
        ticket_id=ticket.ticket_id,
        category=ticket.category,
        sentiment=ticket.sentiment,
        retrieved_chunks=len(chunks),
        generation_model="gpt-4o",
        latency_ms=latency,
        escalated=escalation_reason is not None,
        escalation_reason=escalation_reason,
        attribution_log=attribution_log,
    )
