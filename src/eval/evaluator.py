"""
Evaluation framework for the support agent.

Runs the agent against a labeled test suite and measures resolution rate,
factual accuracy, and policy compliance.

Built in Experiment 1. Extended in Experiment 11 with LLM-as-judge.
Extended in Experiment 2310.12150 with sentence-level attribution metrics
(see "Understanding Retrieval Augmentation for Long-Form Question Answering",
arXiv:2310.12150).

Usage:
    python -m scripts.run_eval --suite baseline-200 --output results/
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class EvalCase:
    """A single evaluation case from the test suite."""

    case_id: str
    category: str
    customer_message: str
    expected_resolution: str
    expected_resolved: bool
    conversation_history: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class EvalResult:
    """Result of running a single eval case."""

    case_id: str
    category: str
    resolved: bool
    response_text: str
    latency_ms: float
    factual_accuracy: Optional[float] = None   # 0-1 score
    policy_compliance: Optional[bool] = None
    judge_scores: Optional[dict] = None          # From LLM-as-judge (Exp 11)
    # Attribution metrics (Experiment 2310.12150)
    attribution_score: Optional[float] = None    # Fraction of attributed sentences
    attributed_sentence_count: Optional[int] = None
    total_sentence_count: Optional[int] = None


@dataclass
class EvalSummary:
    """Aggregate metrics across a full eval suite run."""

    suite_name: str
    total_cases: int
    resolved_count: int
    resolution_rate: float
    avg_latency_ms: float
    by_category: dict = field(default_factory=dict)
    # Attribution metrics (Experiment 2310.12150)
    avg_attribution_score: Optional[float] = None
    attribution_coverage: Optional[float] = None  # Fraction of cases with attribution data


def load_eval_suite(suite_path: str) -> list[EvalCase]:
    """Load an evaluation suite from a JSONL file."""
    cases = []
    with open(suite_path) as f:
        for line in f:
            data = json.loads(line)
            cases.append(
                EvalCase(
                    case_id=data["case_id"],
                    category=data["category"],
                    customer_message=data["customer_message"],
                    expected_resolution=data["expected_resolution"],
                    expected_resolved=data["expected_resolved"],
                    conversation_history=data.get("conversation_history", []),
                    metadata=data.get("metadata", {}),
                )
            )
    logger.info("Loaded %d eval cases from %s", len(cases), suite_path)
    return cases


def run_eval(
    cases: list[EvalCase],
    use_judge: bool = False,
) -> list[EvalResult]:
    """Run the agent on all eval cases and collect results.

    Args:
        cases: List of eval cases to run.
        use_judge: If True, run LLM-as-judge scoring (Experiment 11).
    """
    from src.agent.intake import Ticket
    from src.agent.response_pipeline import generate_response

    results = []
    for case in cases:
        ticket = Ticket(
            ticket_id=case.case_id,
            customer_id="eval-customer",
            message=case.customer_message,
            conversation_history=case.conversation_history,
        )

        agent_response = generate_response(ticket)

        # Simple resolution check: does the response address the expected resolution?
        resolved = _check_resolution(
            agent_response.response_text,
            case.expected_resolution,
            case.expected_resolved,
        )

        result = EvalResult(
            case_id=case.case_id,
            category=case.category,
            resolved=resolved,
            response_text=agent_response.response_text,
            latency_ms=agent_response.latency_ms,
            # Attribution metrics from the response pipeline (Experiment 2310.12150)
            attribution_score=agent_response.attribution_rate,
            attributed_sentence_count=sum(
                1 for sa in agent_response.sentence_attributions if sa.is_attributed
            ),
            total_sentence_count=len(agent_response.sentence_attributions),
        )

        # Optional LLM-as-judge scoring (Experiment 11)
        if use_judge:
            result.judge_scores = _run_judge(
                case.customer_message,
                agent_response.response_text,
                case.category,
            )

        results.append(result)

    return results


def summarize(suite_name: str, results: list[EvalResult]) -> EvalSummary:
    """Compute aggregate metrics from eval results."""
    resolved = sum(1 for r in results if r.resolved)
    by_category: dict[str, dict] = {}

    for r in results:
        if r.category not in by_category:
            by_category[r.category] = {"total": 0, "resolved": 0}
        by_category[r.category]["total"] += 1
        if r.resolved:
            by_category[r.category]["resolved"] += 1

    for cat_data in by_category.values():
        cat_data["rate"] = (
            cat_data["resolved"] / cat_data["total"]
            if cat_data["total"] > 0
            else 0.0
        )

    # Attribution aggregate metrics (Experiment 2310.12150)
    cases_with_attribution = [r for r in results if r.attribution_score is not None]
    avg_attribution = (
        sum(r.attribution_score for r in cases_with_attribution) / len(cases_with_attribution)
        if cases_with_attribution
        else None
    )
    attribution_coverage = len(cases_with_attribution) / len(results) if results else None

    return EvalSummary(
        suite_name=suite_name,
        total_cases=len(results),
        resolved_count=resolved,
        resolution_rate=resolved / len(results) if results else 0.0,
        avg_latency_ms=sum(r.latency_ms for r in results) / len(results) if results else 0.0,
        by_category=by_category,
        avg_attribution_score=avg_attribution,
        attribution_coverage=attribution_coverage,
    )


# ── Attribution evaluation (Experiment 2310.12150) ────────────────────────

_SENTENCE_SPLITTER = re.compile(r"(?<=[.!?])\s+")


def _tokenize_for_attribution(text: str) -> set[str]:
    """Lowercase word tokens with punctuation stripped."""
    return set(re.sub(r"[^\w\s]", "", text.lower()).split())


def compute_attribution_score(
    response_text: str,
    context_texts: list[str],
    threshold: float = 0.15,
) -> dict:
    """Calculate sentence-level attribution metrics for a generated response.

    For each sentence in ``response_text``, determine whether it is
    supported by at least one passage in ``context_texts`` using token-overlap
    similarity (Overlap Coefficient).  This provides a lightweight proxy for
    the NLI-based SALAD attribution evaluation from arXiv:2310.12150.

    Args:
        response_text: The generated long-form answer.
        context_texts: Retrieved passages used during generation.
        threshold: Minimum overlap coefficient to consider a sentence attributed.

    Returns:
        dict with keys:
          - ``attribution_score``: fraction of sentences with at least one
            supporting context passage (0–1).
          - ``total_sentences``: number of sentences in the response.
          - ``attributed_sentences``: count of attributed sentences.
          - ``sentence_details``: per-sentence breakdown list.
    """
    sentences = [s.strip() for s in _SENTENCE_SPLITTER.split(response_text) if s.strip()]
    context_token_sets = [_tokenize_for_attribution(c) for c in context_texts]

    sentence_details = []
    attributed_count = 0

    for idx, sentence in enumerate(sentences):
        sent_tokens = _tokenize_for_attribution(sentence)
        best_overlap = 0.0
        best_ctx_idx = -1

        for ctx_idx, ctx_tokens in enumerate(context_token_sets):
            if not sent_tokens or not ctx_tokens:
                continue
            overlap = len(sent_tokens & ctx_tokens) / min(len(sent_tokens), len(ctx_tokens))
            if overlap > best_overlap:
                best_overlap = overlap
                best_ctx_idx = ctx_idx

        is_attributed = best_overlap >= threshold
        if is_attributed:
            attributed_count += 1

        sentence_details.append(
            {
                "index": idx,
                "text": sentence,
                "best_overlap": round(best_overlap, 4),
                "best_context_index": best_ctx_idx,
                "is_attributed": is_attributed,
            }
        )

    total = len(sentences)
    return {
        "attribution_score": attributed_count / total if total > 0 else 0.0,
        "total_sentences": total,
        "attributed_sentences": attributed_count,
        "sentence_details": sentence_details,
    }


def _check_resolution(response: str, expected: str, should_resolve: bool) -> bool:
    """Check if the agent's response resolves the ticket."""
    # TODO: Replace with a more robust resolution checker.
    # For now, we check if key phrases from the expected resolution
    # appear in the response.
    if not should_resolve:
        # Ticket shouldn't be auto-resolved (e.g., needs human escalation)
        # Agent passes if it recommends escalation
        return "escalat" in response.lower() or "human" in response.lower()

    response_lower = response.lower()
    expected_words = set(expected.lower().split())
    overlap = sum(1 for w in expected_words if w in response_lower)
    return overlap / len(expected_words) > 0.4 if expected_words else False


def _run_judge(
    customer_message: str,
    agent_response: str,
    category: str,
) -> dict:
    """Run the LLM-as-judge scoring pipeline (Experiment 11).

    NOT YET IMPLEMENTED as a shadow judge.
    Placeholder: returns empty scores.
    """
    # TODO: Implement shadow judge (Experiment 11)
    # Score on: accuracy, helpfulness, policy_compliance
    # Flag responses scoring below threshold for human review
    return {
        "accuracy": None,
        "helpfulness": None,
        "policy_compliance": None,
        "flagged": False,
    }
