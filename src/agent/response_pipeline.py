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
from src.retrieval.query_processor import preprocess_query, load_graph, topology_expand_chunks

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

    # MiniRAG (mmmrag): Topology-Enhanced Retrieval via heterogeneous graph.
    # Load the graph index and expand initial dense hits by walking chunk↔entity
    # edges, surfacing related chunks that share semantic entity hubs.
    try:
        import yaml as _yaml
        with open("configs/retrieval.yaml") as _f:
            _rcfg = _yaml.safe_load(_f)["retrieval"]
        _graph_cfg = _rcfg.get("graph", {})
        if _graph_cfg.get("enabled", True):
            import json as _json
            _graph_data = load_graph(_graph_cfg.get("graph_path", "data/indices/help_center_graph.json"))
            _meta_path = _rcfg["index"]["metadata_path"]
            _chunk_meta = None
            try:
                with open(_meta_path) as _mf:
                    _chunk_meta = _json.load(_mf)
            except FileNotFoundError:
                pass
            chunks = topology_expand_chunks(
                initial_chunks=chunks,
                query=cleaned_query,
                graph_data=_graph_data,
                chunk_metadata=_chunk_meta,
                max_hops=_graph_cfg.get("max_hops", 2),
                max_expanded=_graph_cfg.get("max_expanded", 3),
            )
    except Exception as _e:
        logger.debug("Graph expansion skipped: %s", _e)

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
    )
