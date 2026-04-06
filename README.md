# support-agent

Production customer support AI agent for Acme AI. Handles inbound support tickets across billing, technical, account, and product categories.

## Architecture

```
Customer Ticket
    │
    ▼
┌──────────────┐
│  Intake      │  ← sentiment detection, language routing
│  (intake.py) │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Retrieval   │  ← dense embedding search over help center docs
│  (dense.py)  │
└──────┬───────┘
       │
       ▼
┌──────────────────┐
│  Response Gen    │  ← LLM generates response with retrieved context
│  (response_      │
│   pipeline.py)   │
└──────┬───────────┘
       │
       ▼
┌──────────────┐
│  Send / Log  │
└──────────────┘
```

## Key Metrics

| Metric              | Baseline | Current | Target |
|---------------------|----------|---------|--------|
| Resolution Rate     | 34.0%    | 46.2%   | 50%+   |
| CSAT                | 3.2      | 3.4     | 3.8    |
| Avg Handle Time     | 8.5 min  | 6.2 min | < 5 min|
| Cost per Convo      | $0.12    | $0.09   | < $0.08|

## Setup

```bash
pip install -r requirements.txt
cp configs/retrieval.yaml.example configs/retrieval.yaml
python -m src.agent.server --port 8080
```

## Running Evals

```bash
python -m scripts.run_eval --suite baseline-200 --output results/
```
