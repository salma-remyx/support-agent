"""
Context builder for the response generation LLM.

Assembles the context window from retrieved knowledge base chunks,
conversation history, and (future) dynamic few-shot examples.

History:
  - Experiment 3: Built initial context assembly for RAG
  - Experiment 10: Added conversation memory with summary compression
  - Experiment 12: TODO - Add retrieval-augmented dynamic few-shot examples
  - MRAGv3: Integrated topology-enhanced graph retrieval for improved recall
    (MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation,
     arXiv:2501.06713v3)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import yaml

from src.agent.intake import Ticket, TicketCategory
from src.retrieval.dense import RetrievedChunk

logger = logging.getLogger(__name__)

# Max tokens allocated to each context section
MAX_RETRIEVAL_TOKENS = 2000
MAX_HISTORY_TOKENS = 1500
MAX_EXAMPLES_TOKENS = 800

# Singleton graph retriever (loaded lazily)
_graph_retriever = None


def _get_graph_retriever():
    """Lazily load the topology-enhanced retriever if graph indexing is enabled."""
    global _graph_retriever
    if _graph_retriever is not None:
        return _graph_retriever

    config_path = "configs/retrieval.yaml"
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError:
        return None

    graph_cfg = cfg.get("graph", {})
    if not graph_cfg.get("enabled", False):
        return None

    index_dir = graph_cfg.get("index_dir", "data/indices")
    nodes_path = Path(index_dir) / "graph_nodes.json"
    if not nodes_path.exists():
        logger.warning(
            "Graph index not found at %s. Run indexer with graph enabled to build it.",
            index_dir,
        )
        return None

    try:
        from src.retrieval.indexer import HeterogeneousGraphIndexer
        from src.retrieval.query_processor import TopologyEnhancedRetriever

        graph = HeterogeneousGraphIndexer(config_path=config_path)
        graph.load(index_dir)

        retriever_cfg = graph_cfg.get("retrieval", {})
        _graph_retriever = TopologyEnhancedRetriever(graph=graph, config=retriever_cfg)
        logger.info("Graph-based retriever loaded (MRAGv3).")
    except Exception as exc:
        logger.warning("Failed to load graph retriever: %s", exc)
        _graph_retriever = None

    return _graph_retriever


def build_context(
    ticket: Ticket,
    retrieved_chunks: list[RetrievedChunk],
    conversation_history: Optional[list[dict]] = None,
) -> str:
    """Build the full context string for the response generation LLM.

    Sections:
      1. Retrieved knowledge base articles (from dense retrieval)
      2. Conversation history (compressed if long)
      3. Static few-shot examples by category

    Args:
        ticket: The current ticket being processed.
        retrieved_chunks: Chunks from the knowledge base retriever.
        conversation_history: Prior turns in this conversation.

    Returns:
        Formatted context string to include in the LLM prompt.
    """
    sections = []

    # ── MRAGv3: Topology-enhanced retrieval ──────────────────────────
    # If the heterogeneous graph index is available and enabled, re-rank
    # and expand the dense results using graph topology before building context.
    graph_retriever = _get_graph_retriever()
    if graph_retriever is not None and retrieved_chunks:
        try:
            from src.retrieval.query_processor import preprocess_query
            query = preprocess_query(ticket.message)
            retrieved_chunks = graph_retriever.retrieve(
                query=query,
                dense_results=retrieved_chunks,
                top_k=len(retrieved_chunks),
            )
        except Exception as exc:
            logger.warning("Graph topology retrieval failed, using dense results: %s", exc)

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
