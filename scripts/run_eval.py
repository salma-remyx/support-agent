"""
Run the evaluation suite against the support agent.

Usage:
    python -m scripts.run_eval --suite data/eval/baseline-200.jsonl --output results/
    python -m scripts.run_eval --suite data/eval/baseline-200.jsonl --judge  # with LLM-as-judge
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
    args = parser.parse_args()

    cases = load_eval_suite(args.suite)
    results = run_eval(cases, use_judge=args.judge)
    summary = summarize(Path(args.suite).stem, results)

    # Write results
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "results.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps({
                "case_id": r.case_id,
                "category": r.category,
                "resolved": r.resolved,
                "latency_ms": r.latency_ms,
                "judge_scores": r.judge_scores,
            }) + "\n")

    print(f"\n{'='*50}")
    print(f"Eval Suite: {summary.suite_name}")
    print(f"{'='*50}")
    print(f"Total cases:     {summary.total_cases}")
    print(f"Resolved:        {summary.resolved_count}")
    print(f"Resolution rate: {summary.resolution_rate:.1%}")
    print(f"Avg latency:     {summary.avg_latency_ms:.0f}ms")
    print(f"\nBy category:")
    for cat, data in summary.by_category.items():
        print(f"  {cat:12s}  {data['resolved']}/{data['total']}  ({data['rate']:.1%})")


if __name__ == "__main__":
    main()
