"""
Deliberative Searcher: multi-step reflection and verification for retrieval.

Implements the Deliberative Searcher approach from:
  "Deliberative Searcher: Improving LLM Reliability via RL with constraints"
  (arXiv:2507.16727v1)

The core idea: before retrieving, assess certainty about query understanding.
If uncertain, reformulate the query. After retrieval, verify that results
actually address the customer's question. This loop improves reliability
by aligning confidence with correctness.

Key methods:
  - Certainty calibration: LLM self-assesses understanding of the query
  - Query reformulation: rewrites vague/ambiguous queries for better retrieval
  - Retrieval verification: checks retrieved chunks against the original intent
  - Multi-step reflection: iterates up to max_steps if verification fails

History:
  - Experiment (Remyx): Improve Question Understanding to improve Retrieval
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import yaml

from src.retrieval.dense import RetrievedChunk, retrieve_context
from src.retrieval.query_processor import preprocess_query

logger = logging.getLogger(__name__)

# Default config values (overridden by retrieval.yaml if present)
_DEFAULT_CERTAINTY_THRESHOLD = 0.7
_DEFAULT_RELEVANCE_THRESHOLD = 0.5
_DEFAULT_MAX_REFLECTION_STEPS = 2


@dataclass
class QueryAnalysis:
    """Structured analysis of a customer's question."""

    original_query: str
    reformulated_query: Optional[str]
    intent: str
    key_entities: list[str]
    certainty_score: float
    reasoning: str


@dataclass
class DeliberativeResult:
    """Result of the deliberative search process."""

    chunks: list[RetrievedChunk]
    query_analysis: QueryAnalysis
    search_query: str
    reflection_steps: int
    verified: bool


def _load_config() -> dict:
    """Load deliberative searcher config from retrieval.yaml."""
    try:
        with open("configs/retrieval.yaml") as f:
            config = yaml.safe_load(f)
        return config.get("deliberative_search", {})
    except FileNotFoundError:
        return {}


def assess_query_certainty(message: str) -> QueryAnalysis:
    """Assess how well we understand the customer's question.

    Uses an LLM to produce a structured analysis of the query including
    the detected intent, key entities, and a certainty score (0-1)
    indicating how confident we are in our understanding.

    A low certainty score triggers query reformulation before retrieval.
    """
    import openai

    client = openai.OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a query analysis module for a customer support system. "
                    "Analyze the customer's message and respond in this exact format:\n"
                    "INTENT: <one phrase describing what the customer needs>\n"
                    "ENTITIES: <comma-separated key entities like product names, "
                    "error codes, features>\n"
                    "CERTAINTY: <float 0.0-1.0, how confident you are in understanding "
                    "the query — low if vague, ambiguous, or missing context>\n"
                    "REASONING: <one sentence explaining your certainty assessment>\n"
                    "REFORMULATION: <clearer version of the query optimized for "
                    "searching a knowledge base, or NONE if already clear>"
                ),
            },
            {"role": "user", "content": message},
        ],
        max_tokens=200,
        temperature=0,
    )

    return _parse_query_analysis(message, response.choices[0].message.content)


def _parse_query_analysis(original_query: str, llm_output: str) -> QueryAnalysis:
    """Parse the structured LLM output into a QueryAnalysis."""
    lines = llm_output.strip().split("\n")
    fields = {}
    for line in lines:
        if ":" in line:
            key, _, value = line.partition(":")
            fields[key.strip().upper()] = value.strip()

    intent = fields.get("INTENT", "unknown")
    entities_str = fields.get("ENTITIES", "")
    entities = [e.strip() for e in entities_str.split(",") if e.strip()] if entities_str else []

    try:
        certainty = float(fields.get("CERTAINTY", "0.5"))
        certainty = max(0.0, min(1.0, certainty))
    except ValueError:
        certainty = 0.5

    reasoning = fields.get("REASONING", "")
    reformulation_raw = fields.get("REFORMULATION", "NONE")
    reformulation = None if reformulation_raw.upper() == "NONE" else reformulation_raw

    return QueryAnalysis(
        original_query=original_query,
        reformulated_query=reformulation,
        intent=intent,
        key_entities=entities,
        certainty_score=certainty,
        reasoning=reasoning,
    )


def verify_retrieval_relevance(
    query_analysis: QueryAnalysis,
    chunks: list[RetrievedChunk],
) -> tuple[bool, str]:
    """Verify that retrieved chunks actually address the customer's intent.

    Returns (is_relevant, explanation). If chunks don't address the intent,
    the deliberative loop will reformulate and retry.
    """
    if not chunks:
        return False, "No chunks retrieved"

    import openai

    chunk_summaries = "\n".join(
        f"- [{c.article_title}] (score={c.score:.2f}): {c.text[:150]}..."
        for c in chunks[:3]
    )

    client = openai.OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a relevance verification module. Given the customer's "
                    "intent and retrieved knowledge base articles, determine if the "
                    "articles address the customer's actual need.\n"
                    "Respond in this exact format:\n"
                    "RELEVANT: <YES or NO>\n"
                    "EXPLANATION: <one sentence>"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Customer intent: {query_analysis.intent}\n"
                    f"Key entities: {', '.join(query_analysis.key_entities)}\n\n"
                    f"Retrieved articles:\n{chunk_summaries}"
                ),
            },
        ],
        max_tokens=100,
        temperature=0,
    )

    output = response.choices[0].message.content.strip()
    lines = output.split("\n")
    is_relevant = False
    explanation = ""
    for line in lines:
        if line.upper().startswith("RELEVANT:"):
            is_relevant = "YES" in line.upper()
        elif line.upper().startswith("EXPLANATION:"):
            explanation = line.partition(":")[2].strip()

    return is_relevant, explanation


def deliberative_search(
    message: str,
    top_k: int = 5,
) -> DeliberativeResult:
    """Run the full deliberative search pipeline.

    Steps:
      1. Assess certainty about the customer's query
      2. If certainty is low, use the reformulated query for retrieval
      3. Retrieve from knowledge base
      4. Verify retrieved results address the actual intent
      5. If verification fails and steps remain, reformulate and retry

    Args:
        message: Raw customer message.
        top_k: Number of chunks to retrieve.

    Returns:
        DeliberativeResult with chunks, analysis, and reflection metadata.
    """
    config = _load_config()
    certainty_threshold = config.get("certainty_threshold", _DEFAULT_CERTAINTY_THRESHOLD)
    max_steps = config.get("max_reflection_steps", _DEFAULT_MAX_REFLECTION_STEPS)

    # Step 1: Analyze the query
    query_analysis = assess_query_certainty(message)
    logger.info(
        "Query certainty: %.2f (threshold: %.2f) — intent: %s",
        query_analysis.certainty_score,
        certainty_threshold,
        query_analysis.intent,
    )

    # Step 2: Choose search query based on certainty
    if (
        query_analysis.certainty_score < certainty_threshold
        and query_analysis.reformulated_query
    ):
        search_query = preprocess_query(query_analysis.reformulated_query)
        logger.info(
            "Low certainty — using reformulated query: %s", search_query
        )
    else:
        search_query = preprocess_query(message)

    # Steps 3-5: Retrieve and verify with reflection loop
    steps_taken = 0
    verified = False

    for step in range(max_steps):
        steps_taken = step + 1
        chunks = retrieve_context(search_query, top_k=top_k)

        if not chunks:
            logger.warning("No chunks retrieved on step %d", steps_taken)
            break

        is_relevant, explanation = verify_retrieval_relevance(query_analysis, chunks)

        if is_relevant:
            verified = True
            logger.info("Retrieval verified on step %d: %s", steps_taken, explanation)
            break

        logger.info(
            "Retrieval verification failed on step %d: %s", steps_taken, explanation
        )

        # Reformulate for next attempt using the intent directly
        search_query = preprocess_query(
            f"{query_analysis.intent} {' '.join(query_analysis.key_entities)}"
        )

    return DeliberativeResult(
        chunks=chunks if chunks else [],
        query_analysis=query_analysis,
        search_query=search_query,
        reflection_steps=steps_taken,
        verified=verified,
    )
