"""
Context builder for the response generation LLM.

Assembles the context window from retrieved knowledge base chunks,
conversation history, (future) dynamic few-shot examples, and
the LightRAG knowledge graph context.

History:
  - Experiment 3: Built initial context assembly for RAG
  - Experiment 10: Added conversation memory with summary compression
  - Experiment 12: TODO - Add retrieval-augmented dynamic few-shot examples
  - llight2: Integrate LightRAG graph context for richer retrieval
             (arXiv 2410.05779)
"""
from __future__ import annotations

import logging
from typing import Optional

from src.agent.intake import Ticket, TicketCategory
from src.retrieval.dense import RetrievedChunk

logger = logging.getLogger(__name__)

# Max tokens allocated to each context section
MAX_RETRIEVAL_TOKENS = 2000
MAX_HISTORY_TOKENS = 1500
MAX_EXAMPLES_TOKENS = 800
MAX_GRAPH_TOKENS = 600  # LightRAG graph context budget


def build_context(
    ticket: Ticket,
    retrieved_chunks: list[RetrievedChunk],
    conversation_history: Optional[list[dict]] = None,
    graph_context: Optional[list[dict]] = None,
) -> str:
    """Build the full context string for the response generation LLM.

    Sections:
      1. Retrieved knowledge base articles (from dense retrieval)
      2. Knowledge graph context (LightRAG local + global entities)
      3. Conversation history (compressed if long)
      4. Static few-shot examples by category

    Args:
        ticket: The current ticket being processed.
        retrieved_chunks: Chunks from the knowledge base retriever.
        conversation_history: Prior turns in this conversation.
        graph_context: Entity/community dicts from LightRAG graph retrieval.
            When provided, graph entities and topic clusters are surfaced
            before the conversation history to ground the LLM answer in the
            structured knowledge graph.

    Returns:
        Formatted context string to include in the LLM prompt.
    """
    sections = []

    # ── Knowledge base context ────────────────────────────────────────
    if retrieved_chunks:
        kb_lines = ["## Relevant Knowledge Base Articles\n"]
        for i, chunk in enumerate(retrieved_chunks, 1):
            kb_lines.append(
                f"### [{i}] {chunk.article_title} "
                f"(category: {chunk.category}, relevance: {chunk.score:.2f})\n"
                f"{chunk.text}\n"
            )
        sections.append("\n".join(kb_lines))

    # ── Knowledge graph context (LightRAG) ───────────────────────────
    if graph_context:
        graph_section = _format_graph_context(graph_context)
        if graph_section:
            sections.append(graph_section)

    # ── Conversation history ──────────────────────────────────────────
    if conversation_history:
        history_text = _format_conversation_history(conversation_history)
        sections.append(f"## Conversation History\n\n{history_text}")

    # ── Static few-shot examples ──────────────────────────────────────
    # NOTE: These are static examples selected by category.
    # Experiment 12 will replace this with dynamic retrieval-augmented
    # examples (retrieve the 3 most similar resolved tickets).
    examples = _get_static_examples(ticket.category)
    if examples:
        sections.append(f"## Example Resolved Tickets\n\n{examples}")

    return "\n\n---\n\n".join(sections)


def _format_graph_context(graph_context: list[dict]) -> str:
    """Format LightRAG graph context (entities and communities) for the LLM.

    Separates entity-level results (local retrieval) from community-level
    results (global retrieval) and renders each as a concise bullet list
    within the LightRAG graph context section of the prompt.

    Args:
        graph_context: List of context dicts produced by dual_level_retrieve().
            Each dict has a "type" key of "entity", "neighbor", or "community".

    Returns:
        Formatted string, or empty string if nothing useful is present.
    """
    entities = [c for c in graph_context if c.get("type") in ("entity", "neighbor")]
    communities = [c for c in graph_context if c.get("type") == "community"]

    if not entities and not communities:
        return ""

    lines = ["## Knowledge Graph Context (LightRAG)\n"]

    if entities:
        lines.append("### Related Entities")
        for ctx in entities:
            relation_note = (
                f" — via: *{ctx['relation']}*" if ctx.get("relation") else ""
            )
            etype = ctx.get("entity_type", "GENERAL")
            desc = ctx.get("description", "")
            lines.append(
                f"- **{ctx['name']}** [{etype}]: {desc}{relation_note}"
            )

    if communities:
        lines.append("\n### Topic Communities")
        for ctx in communities:
            lines.append(f"- {ctx.get('description', '')}")

    return "\n".join(lines)


def _format_conversation_history(history: list[dict]) -> str:
    """Format conversation history, compressing older turns.

    Experiment 10 shipped summary compression: if the conversation
    exceeds 8 turns, summarize everything before the last 4 turns.
    """
    if len(history) <= 8:
        # Short conversation: include everything
        lines = []
        for turn in history:
            role = turn.get("role", "unknown").capitalize()
            lines.append(f"**{role}:** {turn.get('content', '')}")
        return "\n\n".join(lines)

    # Long conversation: summarize older turns, keep recent 4 verbatim
    older = history[:-4]
    recent = history[-4:]

    summary = _summarize_turns(older)
    recent_text = "\n\n".join(
        f"**{t.get('role', 'unknown').capitalize()}:** {t.get('content', '')}"
        for t in recent
    )

    return f"*Summary of earlier conversation:* {summary}\n\n{recent_text}"


def _summarize_turns(turns: list[dict]) -> str:
    """Summarize a list of conversation turns into a brief paragraph."""
    import openai

    client = openai.OpenAI()
    messages_text = "\n".join(
        f"{t.get('role', 'unknown')}: {t.get('content', '')}" for t in turns
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Summarize this customer support conversation in 2-3 sentences. "
                    "Focus on the customer's issue and any actions taken."
                ),
            },
            {"role": "user", "content": messages_text},
        ],
        max_tokens=150,
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def _get_static_examples(category: Optional[TicketCategory]) -> str:
    """Return static few-shot examples for a ticket category.

    These are the static examples from Experiment 2. They work well
    for billing but poorly for technical issues where the examples
    can be misleading.

    Experiment 12 will replace this with dynamically retrieved examples.
    """
    # TODO: Replace with dynamic retrieval-augmented few-shot (Exp 12)
    examples_by_category = {
        TicketCategory.BILLING: (
            "Customer: I was charged twice for my subscription this month.\n"
            "Agent: I can see the duplicate charge on your account. I've initiated "
            "a refund for the second charge of $29.99. You should see it reflected "
            "in 3-5 business days. Is there anything else I can help with?"
        ),
        TicketCategory.TECHNICAL: (
            "Customer: The app keeps crashing when I try to export my data.\n"
            "Agent: I understand that's frustrating. This is a known issue with "
            "exports over 10MB that our team is actively working on. As a workaround, "
            "you can export in smaller batches using the date filter. Would you "
            "like me to walk you through that?"
        ),
        TicketCategory.ACCOUNT: (
            "Customer: I can't log in to my account, it says my password is wrong.\n"
            "Agent: I can help you regain access. I've sent a password reset link "
            "to the email address on file. Please check your inbox and spam folder. "
            "The link expires in 30 minutes."
        ),
    }

    return examples_by_category.get(category, "")
