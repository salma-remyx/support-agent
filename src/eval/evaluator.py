"""
Evaluation framework for the support agent.

Runs the agent against a labeled test suite and measures resolution rate,
factual accuracy, and policy compliance.

Built in Experiment 1. Extended in Experiment 11 with LLM-as-judge.
Extended in Experiment URA-v2 with sentence-level attribution scoring.

Usage:
    python -m scripts.run_eval --suite baseline-200 --output results/
"""
from __future__ import annotations

import json
import logging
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
    # Attribution metrics (Experiment URA-v2)
    attribution_score: Optional[float] = None    # Fraction of attributed sentences
    attributed_sentences: Optional[int] = None   # Count of attributed sentences
    attribution_coverage: Optional[float] = None # Same as attribution_score (alias)


@dataclass
class EvalSummary:
    """Aggregate metrics across a full eval suite run."""

    suite_name: str
    total_cases: int
    resolved_count: int
    resolution_rate: float
    avg_latency_ms: float
    by_category: dict = field(default_factory=dict)
    # Attribution metrics (Experiment URA-v2)
    avg_attribution_score: Optional[float] = None
    avg_attributed_sentences: Optional[float] = None
    avg_attribution_coverage: Optional[float] = None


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

        # Compute attribution metrics from attribution log (Experiment URA-v2)
        attribution_score, attributed_sentences, attribution_coverage = _compute_attribution_metrics(
            agent_response.attribution_log
        )

        result = EvalResult(
            case_id=case.case_id,
            category=case.category,
            resolved=resolved,
            response_text=agent_response.response_text,
            latency_ms=agent_response.latency_ms,
            attribution_score=attribution_score,
            attributed_sentences=attributed_sentences,
            attribution_coverage=attribution_coverage,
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

    # Attribution aggregates (Experiment URA-v2)
    attr_results = [r for r in results if r.attribution_score is not None]
    avg_attribution_score = (
        sum(r.attribution_score for r in attr_results) / len(attr_results)
        if attr_results else None
    )
    avg_attributed_sentences = (
        sum(r.attributed_sentences for r in attr_results) / len(attr_results)
        if attr_results else None
    )
    avg_attribution_coverage = (
        sum(r.attribution_coverage for r in attr_results) / len(attr_results)
        if attr_results else None
    )

    return EvalSummary(
        suite_name=suite_name,
        total_cases=len(results),
        resolved_count=resolved,
        resolution_rate=resolved / len(results) if results else 0.0,
        avg_latency_ms=sum(r.latency_ms for r in results) / len(results) if results else 0.0,
        by_category=by_category,
        avg_attribution_score=avg_attribution_score,
        avg_attributed_sentences=avg_attributed_sentences,
        avg_attribution_coverage=avg_attribution_coverage,
    )


def _compute_attribution_metrics(
    attribution_log: list,
) -> tuple[Optional[float], Optional[int], Optional[float]]:
    """Compute attribution score, attributed sentence count, and coverage.

    Implements the SALAD-style automated attribution evaluation from
    "Understanding Retrieval Augmentation for Long-Form Question Answering"
    (arXiv:2310.12150v2).

    Returns:
        (attribution_score, attributed_sentences, attribution_coverage)
        where attribution_score == attribution_coverage (fraction of attributed sentences).
        Returns (None, None, None) when no attribution log is available.
    """
    if not attribution_log:
        return None, None, None

    total = len(attribution_log)
    attributed = sum(1 for a in attribution_log if a.attributed)
    coverage = attributed / total if total > 0 else 0.0
    return coverage, attributed, coverage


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
