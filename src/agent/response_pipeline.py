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
  - Experiment 15 (PrismRAG): Added distractor-aware filtering and
    reasoning-centric habit instillation to boost factuality when
    retrieved context is confusing or only partially relevant.
    Based on: PrismRAG: Boosting RAG Factuality with Distractor
    Resilience and Strategized Reasoning (arXiv:2507.18857v1).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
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
from src.retrieval.dense import retrieve_context
from src.retrieval.query_processor import preprocess_query

logger = logging.getLogger(__name__)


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
    # PrismRAG (Experiment 15): track how many chunks were flagged as distractors
    distractor_chunks_filtered: int = 0


# ── PrismRAG: Distractor-aware filtering (Experiment 15) ─────────────────

# Relevance score threshold below which a retrieved chunk is treated as a
# potential distractor. Dense retrieval scores are cosine-similarity-based
# (0–1); chunks scoring below this value may introduce confusing or
# semi-relevant content that degrades factuality.
DISTRACTOR_SCORE_THRESHOLD = 0.5

# Reasoning-centric instructions instilled into the system prompt so the
# model plans, evaluates context, and synthesizes before responding.
# This mirrors the "strategized reasoning" habits trained into PrismRAG
# fine-tuned checkpoints, applied here via prompt engineering.
PRISM_REASONING_INSTRUCTIONS = (
    "## Context Evaluation and Reasoning (PrismRAG)\n\n"
    "Before formulating your response, follow these steps:\n"
    "1. PLAN: Identify the core issue the customer is facing.\n"
    "2. EVALUATE CONTEXT: Review each retrieved knowledge base article. "
    "Articles marked as [DISTRACTOR] have low relevance scores—treat them "
    "with skepticism and do NOT base your answer on them if higher-relevance "
    "articles are available.\n"
    "3. SYNTHESIZE: Combine information only from high-relevance articles. "
    "If no retrieved article clearly addresses the issue, say so rather than "
    "speculating or relying on distractor content.\n"
    "4. RESPOND: Provide a clear, factual answer grounded in the verified context."
)


def _filter_distractors(
    chunks: list,
    threshold: float = DISTRACTOR_SCORE_THRESHOLD,
) -> tuple[list, list]:
    """Separate retrieved chunks into reliable context and potential distractors.

    PrismRAG distractor-aware filtering: chunks with relevance scores below
    *threshold* may contain confusing or semi-relevant content that degrades
    factuality. They are returned separately so the prompt can flag them.

    Args:
        chunks: Retrieved chunks sorted by score (descending).
        threshold: Minimum score to be considered high-relevance.

    Returns:
        Tuple of (high_relevance_chunks, distractor_chunks).
    """
    high_relevance = [c for c in chunks if c.score >= threshold]
    distractors = [c for c in chunks if c.score < threshold]

    if distractors:
        logger.info(
            "PrismRAG: %d distractor chunk(s) filtered (threshold=%.2f); "
            "%d high-relevance chunk(s) retained.",
            len(distractors),
            threshold,
            len(high_relevance),
        )

    return high_relevance, distractors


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


def _build_distractor_note(distractor_chunks: list) -> str:
    """Build a prompt annotation listing which retrieved articles are distractors.

    When low-relevance chunks exist, we add an explicit warning so the model
    knows which articles to treat skeptically—a key PrismRAG technique for
    instilling distractor resilience without changing model weights.
    """
    if not distractor_chunks:
        return ""

    titles = ", ".join(
        f'"{c.article_title}" (score={c.score:.2f})' for c in distractor_chunks
    )
    return (
        f"⚠️  LOW-RELEVANCE CONTEXT DETECTED: The following article(s) scored below "
        f"the distractor threshold and may not be relevant to this query—treat them "
        f"as potential distractors: {titles}.\n\n"
    )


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
      3b. PrismRAG distractor filtering (Experiment 15)
      4. Build context window (includes history compression, Experiment 10)
      5. Generate response with tone calibration + PrismRAG reasoning prompt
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

    # Step 3b: PrismRAG distractor-aware filtering (Experiment 15)
    # Split chunks into high-relevance and potential distractors so the
    # prompt can explicitly flag low-relevance context for the model.
    high_relevance_chunks, distractor_chunks = _filter_distractors(chunks)

    # Step 4: Build context using all chunks (distractors are labelled)
    context = build_context(
        ticket=ticket,
        retrieved_chunks=chunks,
        conversation_history=ticket.conversation_history,
    )

    # Step 5: Generate response with PrismRAG reasoning-centric prompt
    tone_instruction = TONE_TEMPLATES.get(ticket.sentiment, TONE_TEMPLATES[Sentiment.NEUTRAL])

    # Build the distractor-awareness annotation to prepend to context
    distractor_note = _build_distractor_note(distractor_chunks)

    system_prompt = (
        f"{tone_instruction}\n\n"
        "Use the provided knowledge base articles to answer accurately. "
        "If you're not sure about something, say so rather than guessing. "
        "If the issue requires human intervention, recommend escalation.\n\n"
        f"{PRISM_REASONING_INSTRUCTIONS}\n\n"
        f"{distractor_note}"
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
        distractor_chunks_filtered=len(distractor_chunks),
    )
