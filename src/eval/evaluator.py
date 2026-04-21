"""
Evaluation framework for the support agent.

Runs the agent against a labeled test suite and measures resolution rate,
factual accuracy, and policy compliance.

Built in Experiment 1. Extended in Experiment 11 with LLM-as-judge.
Extended in Experiment TESTING with retrieval source-preference metrics
(Training-Induced Bias Toward LLM-Generated Content in Dense Retrieval,
arXiv:2602.10833v1).

Usage:
    python -m scripts.run_eval --suite baseline-200 --output results/
    python -m scripts.run_eval --suite baseline-200 --bias-experiment --output results/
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
    factual_accuracy: Optional[float] = None    # 0-1 score
    policy_compliance: Optional[bool] = None
    judge_scores: Optional[dict] = None          # From LLM-as-judge (Exp 11)
    # Retrieval source-preference fields (Experiment TESTING)
    llm_content_ratio: Optional[float] = None    # proportion of top-k from LLM content
    retrieved_chunk_sources: Optional[list[str]] = None  # ["human", "llm", ...]


@dataclass
class SourcePreferenceMetrics:
    """Aggregate source-preference metrics for bias analysis (Experiment TESTING).

    Records the proportion of top-k retrieved results sourced from
    LLM-generated content, per the methodology in arXiv:2602.10833v1.
    A neutral retriever on a balanced corpus should return ~0.5.
    Values significantly above 0.5 indicate training-induced bias.
    """

    avg_llm_ratio: float                    # Mean LLM-content ratio across all cases
    std_llm_ratio: float                    # Std dev of LLM-content ratio
    pct_cases_llm_majority: float          # % of cases where >50% of top-k is LLM content
    by_category: dict = field(default_factory=dict)  # Per-category breakdown
    fine_tuning_strategy: str = "none"      # Strategy used for this run


@dataclass
class EvalSummary:
    """Aggregate metrics across a full eval suite run."""

    suite_name: str
    total_cases: int
    resolved_count: int
    resolution_rate: float
    avg_latency_ms: float
    by_category: dict = field(default_factory=dict)
    # Source-preference metrics for bias analysis (Experiment TESTING)
    source_preference: Optional[SourcePreferenceMetrics] = None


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
    track_source_bias: bool = False,
    retriever=None,
) -> list[EvalResult]:
    """Run the agent on all eval cases and collect results.

    Args:
        cases: List of eval cases to run.
        use_judge: If True, run LLM-as-judge scoring (Experiment 11).
        track_source_bias: If True, record retrieved chunk source types per case
            for retrieval bias analysis (Experiment TESTING).
        retriever: Optional BiasAwareDenseRetriever instance. If provided and
            track_source_bias is True, source metadata is pulled from its last
            retrieve() call via a patched wrapper.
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

        # Optionally intercept retrieval to record source types
        chunk_sources: Optional[list[str]] = None
        llm_ratio: Optional[float] = None
        if track_source_bias and retriever is not None:
            chunks = retriever.retrieve(case.customer_message)
            chunk_sources = [c.source_type for c in chunks]
            from src.retrieval.dense import BiasAwareDenseRetriever
            llm_ratio = BiasAwareDenseRetriever.compute_llm_content_ratio(chunks)

        agent_response = generate_response(ticket)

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
            llm_content_ratio=llm_ratio,
            retrieved_chunk_sources=chunk_sources,
        )

        if use_judge:
            result.judge_scores = _run_judge(
                case.customer_message,
                agent_response.response_text,
                case.category,
            )

        results.append(result)

    return results


def compute_source_preference(
    results: list[EvalResult],
    fine_tuning_strategy: str = "none",
) -> SourcePreferenceMetrics:
    """Compute aggregate retrieval source-preference metrics.

    Args:
        results: Eval results that include llm_content_ratio per case.
        fine_tuning_strategy: Label for the retriever training strategy used.

    Returns:
        SourcePreferenceMetrics summarising bias across the eval suite.
    """
    import math

    ratios = [r.llm_content_ratio for r in results if r.llm_content_ratio is not None]
    if not ratios:
        return SourcePreferenceMetrics(
            avg_llm_ratio=0.0,
            std_llm_ratio=0.0,
            pct_cases_llm_majority=0.0,
            fine_tuning_strategy=fine_tuning_strategy,
        )

    avg = sum(ratios) / len(ratios)
    variance = sum((r - avg) ** 2 for r in ratios) / len(ratios)
    std = math.sqrt(variance)
    pct_majority = sum(1 for r in ratios if r > 0.5) / len(ratios)

    # Per-category breakdown
    by_category: dict[str, dict] = {}
    for result in results:
        if result.llm_content_ratio is None:
            continue
        cat = result.category
        if cat not in by_category:
            by_category[cat] = {"ratios": [], "avg_llm_ratio": 0.0}
        by_category[cat]["ratios"].append(result.llm_content_ratio)
    for cat_data in by_category.values():
        cat_ratios = cat_data.pop("ratios")
        cat_data["avg_llm_ratio"] = sum(cat_ratios) / len(cat_ratios)
        cat_data["n"] = len(cat_ratios)

    return SourcePreferenceMetrics(
        avg_llm_ratio=avg,
        std_llm_ratio=std,
        pct_cases_llm_majority=pct_majority,
        by_category=by_category,
        fine_tuning_strategy=fine_tuning_strategy,
    )


def summarize(
    suite_name: str,
    results: list[EvalResult],
    fine_tuning_strategy: str = "none",
) -> EvalSummary:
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

    # Compute source-preference metrics if any results contain bias data
    source_preference: Optional[SourcePreferenceMetrics] = None
    if any(r.llm_content_ratio is not None for r in results):
        source_preference = compute_source_preference(results, fine_tuning_strategy)

    return EvalSummary(
        suite_name=suite_name,
        total_cases=len(results),
        resolved_count=resolved,
        resolution_rate=resolved / len(results) if results else 0.0,
        avg_latency_ms=(
            sum(r.latency_ms for r in results) / len(results) if results else 0.0
        ),
        by_category=by_category,
        source_preference=source_preference,
    )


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
