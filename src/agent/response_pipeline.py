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
  - Experiment 2310.12150: Added sentence-level attribution mapping (LFQA)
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
from src.retrieval.dense import RetrievedChunk, retrieve_context
from src.retrieval.query_processor import preprocess_query

logger = logging.getLogger(__name__)


@dataclass
class SentenceAttribution:
    """Attribution record for a single sentence in the response.

    Based on SALAD methodology from "Understanding Retrieval Augmentation
    for Long-Form Question Answering" (arXiv:2310.12150).
    """

    sentence_index: int
    sentence_text: str
    # chunk_id -> overlap score (0-1)
    supporting_chunks: dict[str, float] = field(default_factory=dict)
    # True if at least one retrieved chunk supports this sentence
    is_attributed: bool = False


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
    # Sentence-level attribution map (Experiment 2310.12150)
    sentence_attributions: list[SentenceAttribution] = field(default_factory=list)
    # Fraction of sentences attributable to retrieved context (0-1)
    attribution_rate: Optional[float] = None


# ── Sentence-level attribution (Experiment 2310.12150) ───────────────────

_SENTENCE_SPLITTER = re.compile(r"(?<=[.!?])\s+")
# Minimum token overlap ratio for a sentence to be considered "attributed"
ATTRIBUTION_THRESHOLD = 0.15


def _tokenize(text: str) -> set[str]:
    """Return a set of lowercase word tokens, stripping punctuation."""
    return set(re.sub(r"[^\w\s]", "", text.lower()).split())


def compute_sentence_attributions(
    response_text: str,
    retrieved_chunks: list[RetrievedChunk],
    threshold: float = ATTRIBUTION_THRESHOLD,
) -> list[SentenceAttribution]:
    """Map each sentence in the response to supporting retrieved chunks.

    Uses token-overlap (Jaccard-inspired) similarity to decide whether a
    retrieved chunk provides evidence for a given response sentence.  This
    is a lightweight proxy for the NLI-based attribution used in the SALAD
    evaluation framework (arXiv:2310.12150).

    Args:
        response_text: The generated answer text.
        retrieved_chunks: Chunks returned by the retriever for this query.
        threshold: Minimum overlap score to mark a sentence as attributed.

    Returns:
        One ``SentenceAttribution`` per sentence in the response.
    """
    sentences = [s.strip() for s in _SENTENCE_SPLITTER.split(response_text) if s.strip()]
    attributions: list[SentenceAttribution] = []

    for idx, sentence in enumerate(sentences):
        sent_tokens = _tokenize(sentence)
        supporting: dict[str, float] = {}

        for chunk in retrieved_chunks:
            chunk_tokens = _tokenize(chunk.text)
            if not sent_tokens or not chunk_tokens:
                continue
            intersection = sent_tokens & chunk_tokens
            # Overlap coefficient: |A∩B| / min(|A|,|B|)
            overlap = len(intersection) / min(len(sent_tokens), len(chunk_tokens))
            if overlap >= threshold:
                supporting[chunk.chunk_id] = round(overlap, 4)

        attributions.append(
            SentenceAttribution(
                sentence_index=idx,
                sentence_text=sentence,
                supporting_chunks=supporting,
                is_attributed=len(supporting) > 0,
            )
        )

    return attributions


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

    latency = (time.time() - start) * 1000

    # Step 8: Compute sentence-level attribution (Experiment 2310.12150)
    sentence_attributions = compute_sentence_attributions(response_text, chunks)
    attributed = sum(1 for sa in sentence_attributions if sa.is_attributed)
    attribution_rate = attributed / len(sentence_attributions) if sentence_attributions else None

    logger.info(
        "Attribution: %d/%d sentences attributed (rate=%.2f)",
        attributed,
        len(sentence_attributions),
        attribution_rate or 0.0,
    )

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
        sentence_attributions=sentence_attributions,
        attribution_rate=attribution_rate,
    )
