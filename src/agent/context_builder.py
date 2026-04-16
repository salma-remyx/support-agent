"""
Context builder for the response generation LLM.

Assembles the context window from retrieved knowledge base chunks,
conversation history, and (future) dynamic few-shot examples.

History:
  - Experiment 3: Built initial context assembly for RAG
  - Experiment 10: Added conversation memory with summary compression
  - MMmmMRag: Integrated MiniRAG topology-enhanced retrieval. The retrieved
    chunks are reranked via the heterogeneous graph before context assembly,
    improving attribution for queries that mention named entities present in
    the knowledge base.
  - Experiment 12: TODO - Add retrieval-augmented dynamic few-shot examples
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


def build_context(
    ticket: Ticket,
    retrieved_chunks: list[RetrievedChunk],
    conversation_history: Optional[list[dict]] = None,
    use_graph_reranking: bool = True,
    index_dir: str = "data/indices",
) -> str:
    """Build the full context string for the response generation LLM.

    Sections:
      1. Retrieved knowledge base articles (graph-reranked via MiniRAG)
      2. Conversation history (compressed if long)
      3. Static few-shot examples by category

    When *use_graph_reranking* is True (default) the chunks are reranked
    using the topology-enhanced scoring from the MiniRAG heterogeneous
    graph before they are formatted into the context window.  If the graph
    index is not available the dense ordering is preserved unchanged.

    Args:
        ticket: The current ticket being processed.
        retrieved_chunks: Chunks from the knowledge base retriever.
        conversation_history: Prior turns in this conversation.
        use_graph_reranking: Apply MiniRAG topology-enhanced reranking.
        index_dir: Directory that contains the graph index JSON file.

    Returns:
        Formatted context string to include in the LLM prompt.
    """
    from src.retrieval.query_processor import graph_retrieve

    sections = []

    # ── MiniRAG: topology-enhanced reranking ──────────────────────────
    if use_graph_reranking and retrieved_chunks:
        try:
            query_text = ticket.message
            retrieved_chunks = graph_retrieve(
                query=query_text,
                dense_chunks=retrieved_chunks,
                index_dir=index_dir,
            )
        except Exception as exc:  # noqa: BLE001
            # Never let graph reranking break context assembly
            logger.warning("Graph reranking failed, using dense order: %s", exc)

    # ── Knowledge base context ────────────────────────────────────────
    if retrieved_chunks:
        kb_lines = ["## Relevant Knowledge Base Articles\n"]
        for i, chunk in enumerate(retrieved_chunks, 1):
            topology_tag = " [graph-reranked]" if chunk.metadata.get("topology_enhanced") else ""
            kb_lines.append(
                f"### [{i}] {chunk.article_title} "
                f"(category: {chunk.category}, relevance: {chunk.score:.2f}{topology_tag})\n"
                f"{chunk.text}\n"
            )
        sections.append("\n".join(kb_lines))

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
