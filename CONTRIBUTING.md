# Contributing to support-agent

## Architecture Overview

```
src/
├── agent/
│   ├── intake.py            # Ticket classification + sentiment detection
│   ├── context_builder.py   # Assembles LLM context from retrieval + history
│   └── response_pipeline.py # Main orchestration: intake → retrieve → generate → send
├── retrieval/
│   ├── dense.py             # Dense embedding retrieval (FAISS)
│   ├── query_processor.py   # Query preprocessing + expansion (stub)
│   └── indexer.py           # Builds FAISS index from help center articles
├── eval/
│   └── evaluator.py         # Eval framework: runs agent on test suite
└── safety/                  # Guardrail utilities (placeholder)

configs/
├── retrieval.yaml           # Retrieval pipeline settings
├── guardrails.yaml          # Hard/soft guardrail rules
└── eval_config.yaml         # Eval suite configuration

tests/
├── test_retrieval.py        # Query preprocessing + chunk dataclass tests
└── test_intake.py           # Classification fallback + sentiment tests
```

## Experiment Implementation Guide

Each experiment maps to specific files. When implementing a new experiment,
follow this pattern:

1. Read the experiment hypothesis and target metric
2. Identify which files need changes (see map below)
3. Implement the change with minimal disruption to existing code
4. Add or update tests
5. Update the relevant config YAML if applicable

### File Map by Experiment Type

| Experiment Area     | Primary Files                                      | Config                  |
|---------------------|----------------------------------------------------|-------------------------|
| Retrieval changes   | `src/retrieval/dense.py`, `src/retrieval/indexer.py`| `configs/retrieval.yaml`|
| Query processing    | `src/retrieval/query_processor.py`                 | `configs/retrieval.yaml`|
| Prompt engineering  | `src/agent/context_builder.py`                     | -                       |
| Routing / intake    | `src/agent/intake.py`                              | -                       |
| Guardrails / safety | `src/agent/response_pipeline.py`                   | `configs/guardrails.yaml`|
| Evaluation          | `src/eval/evaluator.py`                            | `configs/eval_config.yaml`|
| Tool use            | `src/agent/response_pipeline.py` (new tools)       | -                       |

### Current TODO Experiments

These experiments have stub code or TODO comments marking where they go:

**Experiment 7: Hybrid BM25 + Dense Retrieval**
- Files: `src/retrieval/dense.py`, `configs/retrieval.yaml`
- Add BM25 index alongside FAISS, combine scores, add cross-encoder re-ranking
- The `hybrid` config section in `retrieval.yaml` is already stubbed out

**Experiment 9: Query Expansion**
- Files: `src/retrieval/query_processor.py`, `configs/retrieval.yaml`
- Implement `expand_query()` with LLM-based expansion for vague queries
- The `expansion` config section is already stubbed out

**Experiment 6: Constitutional AI Self-Critique**
- Files: `src/agent/response_pipeline.py`, `configs/guardrails.yaml`
- Add a critique step between generation and send in `generate_response()`
- The `self_critique` config section in `guardrails.yaml` is ready

**Experiment 11: LLM-as-Judge**
- Files: `src/eval/evaluator.py`, `configs/eval_config.yaml`
- Implement `_run_judge()` with rubric-based scoring
- The `judge` config section in `eval_config.yaml` is ready

**Experiment 12: Dynamic Few-Shot**
- Files: `src/agent/context_builder.py`
- Replace `_get_static_examples()` with retrieval-augmented example selection

## Running Tests

```bash
pytest tests/ -v
```

Tests are designed to run without external dependencies (no OpenAI API key,
no FAISS index). They test the keyword fallback paths and data structures.
