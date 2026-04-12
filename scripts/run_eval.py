"""
Run the evaluation suite against the support agent.

Usage:
    python -m scripts.run_eval --suite data/eval/baseline-200.jsonl --output results/
    python -m scripts.run_eval --suite data/eval/baseline-200.jsonl --judge
    python -m scripts.run_eval --suite data/eval/baseline-200.jsonl \\
        --bias-experiment --retriever-strategy ms_marco --output results/bias/

Bias experiment flags (Experiment TESTING — arXiv:2602.10833v1):
    --bias-experiment        Enable source-preference tracking (LLM vs human ratio).
    --retriever-strategy     Fine-tuning strategy label: none|supervised|in_domain|ms_marco.
    --mixed-corpus           Use BiasAwareDenseRetriever with mixed human/LLM corpora.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.eval.evaluator import load_eval_suite, run_eval, summarize


def main():
    parser = argparse.ArgumentParser(description="Run support agent eval suite")
    parser.add_argument("--suite", required=True, help="Path to eval suite JSONL file")
    parser.add_argument("--output", default="results/", help="Output directory for results")
    parser.add_argument("--judge", action="store_true", help="Enable LLM-as-judge scoring")

    # Bias experiment flags (Experiment TESTING)
    bias_group = parser.add_argument_group(
        "Bias experiment (Experiment TESTING)",
        "Options for measuring training-induced retrieval bias toward LLM content.",
    )
    bias_group.add_argument(
        "--bias-experiment",
        action="store_true",
        help="Track retrieval source-preference metrics (LLM vs human content ratio).",
    )
    bias_group.add_argument(
        "--retriever-strategy",
        choices=["none", "supervised", "in_domain", "ms_marco"],
        default="none",
        help=(
            "Fine-tuning strategy label for this run. Used only for reporting; "
            "the actual model weights must be pre-configured in configs/retrieval.yaml."
        ),
    )
    bias_group.add_argument(
        "--mixed-corpus",
        action="store_true",
        help=(
            "Use BiasAwareDenseRetriever with separate human/LLM indices "
            "(requires corpus paths set in configs/retrieval.yaml)."
        ),
    )

    args = parser.parse_args()

    # Build retriever for bias experiment
    retriever = None
    if args.bias_experiment and args.mixed_corpus:
        from src.retrieval.dense import BiasAwareDenseRetriever
        retriever = BiasAwareDenseRetriever()
        retriever.load_index()

    cases = load_eval_suite(args.suite)
    results = run_eval(
        cases,
        use_judge=args.judge,
        track_source_bias=args.bias_experiment,
        retriever=retriever,
    )
    summary = summarize(
        Path(args.suite).stem,
        results,
        fine_tuning_strategy=args.retriever_strategy,
    )

    # Write results
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "results.jsonl", "w") as f:
        for r in results:
            f.write(
                json.dumps(
                    {
                        "case_id": r.case_id,
                        "category": r.category,
                        "resolved": r.resolved,
                        "latency_ms": r.latency_ms,
                        "judge_scores": r.judge_scores,
                        "llm_content_ratio": r.llm_content_ratio,
                        "retrieved_chunk_sources": r.retrieved_chunk_sources,
                    }
                )
                + "\n"
            )

    # ── Print summary ─────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Eval Suite: {summary.suite_name}")
    if args.bias_experiment:
        print(f"Retriever strategy: {args.retriever_strategy}")
    print(f"{'='*60}")
    print(f"Total cases:     {summary.total_cases}")
    print(f"Resolved:        {summary.resolved_count}")
    print(f"Resolution rate: {summary.resolution_rate:.1%}")
    print(f"Avg latency:     {summary.avg_latency_ms:.0f}ms")
    print(f"\nBy category:")
    for cat, data in summary.by_category.items():
        print(f"  {cat:12s}  {data['resolved']}/{data['total']}  ({data['rate']:.1%})")

    # Print source-preference metrics when bias experiment is active
    if summary.source_preference is not None:
        sp = summary.source_preference
        print(f"\n{'─'*60}")
        print("Retrieval Source-Preference Metrics (Experiment TESTING)")
        print(f"{'─'*60}")
        print(f"  Fine-tuning strategy:     {sp.fine_tuning_strategy}")
        print(f"  Avg LLM-content ratio:    {sp.avg_llm_ratio:.3f}  (neutral=0.500)")
        print(f"  Std LLM-content ratio:    {sp.std_llm_ratio:.3f}")
        print(f"  Cases w/ LLM majority:    {sp.pct_cases_llm_majority:.1%}")
        if sp.by_category:
            print(f"\n  By category:")
            for cat, data in sp.by_category.items():
                print(
                    f"    {cat:12s}  avg_llm_ratio={data['avg_llm_ratio']:.3f}"
                    f"  n={data['n']}"
                )
        # Interpretation hint
        if sp.avg_llm_ratio > 0.6:
            print(
                "\n  [!] LLM-content bias detected: avg ratio > 0.6 on a balanced corpus."
            )
        elif sp.avg_llm_ratio < 0.4:
            print(
                "\n  [!] Human-content bias detected: avg ratio < 0.4 on a balanced corpus."
            )
        else:
            print("\n  [ok] Retriever appears roughly neutral (ratio in 0.4–0.6 range).")

        # Write bias summary JSON alongside results
        with open(out_dir / "bias_summary.json", "w") as f:
            json.dump(
                {
                    "fine_tuning_strategy": sp.fine_tuning_strategy,
                    "avg_llm_ratio": sp.avg_llm_ratio,
                    "std_llm_ratio": sp.std_llm_ratio,
                    "pct_cases_llm_majority": sp.pct_cases_llm_majority,
                    "by_category": sp.by_category,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
