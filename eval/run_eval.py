"""
Evaluation benchmark for LightRAG dual-level retrieval (liiight3).

Measures retrieval quality using a small synthetic knowledge base and
a set of labelled queries. Computes:
  - attribution_score:   fraction of test cases where ≥1 retrieved chunk
                         contains a key term from the expected answer.
  - attributed_sentences: total count of (query, chunk) attributions.
  - attribution_coverage: fraction of relevant chunks that were actually
                          retrieved (recall over the synthetic KB).
  - avg_latency_ms:      mean wall-clock time per retrieval call (ms).

The script is self-contained — it does NOT call the OpenAI API.
Graph building and retrieval run on the synthetic in-memory data.

Usage:
    python eval/run_eval.py [--variant VAR] [--ref REF] [--seed SEED]

The last line of stdout is a JSON dict of metrics, e.g.:
    {"attribution_score": 0.80, "attributed_sentences": 8,
     "attribution_coverage": 0.73, "avg_latency_ms": 12.4}
"""
from __future__ import annotations

import argparse
import json
import sys
import time

# ---------------------------------------------------------------------------
# Synthetic knowledge base
# ---------------------------------------------------------------------------

ARTICLES = [
    {
        "article_id": "art_001",
        "title": "How to Reset Your Password",
        "category": "account",
        "body": (
            "To reset your Password visit the Login page and click Forgot Password. "
            "Enter your registered Email address and we will send a Reset Link. "
            "The Reset Link expires after 24 hours. "
            "If you did not receive the Email check your spam folder. "
            "Contact Support if you still cannot access your Account."
        ),
    },
    {
        "article_id": "art_002",
        "title": "Billing and Invoices",
        "category": "billing",
        "body": (
            "Your Invoice is generated on the first of each month. "
            "You can download your Invoice from the Billing Dashboard. "
            "To request a Refund contact our Billing Team within 30 days. "
            "We accept Credit Card and Bank Transfer payments. "
            "Failed Payment notifications are sent via Email."
        ),
    },
    {
        "article_id": "art_003",
        "title": "API Integration Guide",
        "category": "technical",
        "body": (
            "Our REST API uses OAuth2 for Authentication. "
            "The API Endpoint base URL is https://api.example.com/v2. "
            "Rate limits apply: 1000 requests per minute per API Key. "
            "Use the SDK for Python or JavaScript to simplify Integration. "
            "Consult the API Reference for full Endpoint documentation."
        ),
    },
    {
        "article_id": "art_004",
        "title": "Export and Report Features",
        "category": "product",
        "body": (
            "The Dashboard supports CSV and PDF Export. "
            "Schedule automated Reports from the Report Settings page. "
            "Custom Report filters allow you to segment data by Date Range. "
            "Export jobs run in the background; you receive an Email when ready. "
            "Large Export files are available for 7 days in the Downloads section."
        ),
    },
    {
        "article_id": "art_005",
        "title": "Subscription Plans and Upgrades",
        "category": "billing",
        "body": (
            "We offer Starter, Professional, and Enterprise Subscription plans. "
            "Upgrade your Subscription from the Account Settings page. "
            "Downgrade requests take effect at the next Billing cycle. "
            "Enterprise plans include a dedicated Account Manager. "
            "Contact Sales for custom Pricing and Volume Discounts."
        ),
    },
]

# ---------------------------------------------------------------------------
# Test cases: query + key terms expected in retrieved chunks
# ---------------------------------------------------------------------------

TEST_CASES = [
    {
        "query": "how do i reset my password i forgot it",
        "key_terms": ["reset", "password", "login", "email"],
        "relevant_articles": ["art_001"],
    },
    {
        "query": "i need to download my invoice for last month",
        "key_terms": ["invoice", "billing", "download"],
        "relevant_articles": ["art_002"],
    },
    {
        "query": "api rate limit exceeded in my integration",
        "key_terms": ["api", "rate", "limit", "endpoint"],
        "relevant_articles": ["art_003"],
    },
    {
        "query": "how do i export a csv report from the dashboard",
        "key_terms": ["export", "csv", "report", "dashboard"],
        "relevant_articles": ["art_004"],
    },
    {
        "query": "i want to upgrade my subscription plan",
        "key_terms": ["upgrade", "subscription", "account"],
        "relevant_articles": ["art_005"],
    },
    {
        "query": "can i get a refund for my last payment",
        "key_terms": ["refund", "billing", "payment"],
        "relevant_articles": ["art_002"],
    },
    {
        "query": "what authentication method does the api use",
        "key_terms": ["authentication", "api", "oauth"],
        "relevant_articles": ["art_003"],
    },
    {
        "query": "how do i contact support about my account access",
        "key_terms": ["support", "account", "access"],
        "relevant_articles": ["art_001"],
    },
]

# ---------------------------------------------------------------------------
# In-memory graph + retrieval (no external dependencies)
# ---------------------------------------------------------------------------

# Inline the graph-building logic to avoid needing a real config file or index.

import re

_ENTITY_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)\b")


def _build_synthetic_index(articles: list[dict]) -> tuple[dict, list[dict]]:
    """Return (graph_data, metadata_list) from synthetic articles."""
    chunks: list[dict] = []
    for art in articles:
        chunk_id = f"{art['article_id']}_chunk_0"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "article_id": art["article_id"],
                "article_title": art["title"],
                "category": art["category"],
                "text": art["body"],
                "entities": [],
            }
        )

    # Entity extraction
    node_map: dict[str, dict] = {}
    chunk_to_entities: dict[str, list[str]] = {}

    for chunk in chunks:
        seen: set[str] = set()
        names: list[str] = []
        for m in _ENTITY_RE.finditer(chunk["text"]):
            name = m.group(1)
            if name not in seen and len(name) >= 4:
                seen.add(name)
                names.append(name)
                if name not in node_map:
                    node_map[name] = {
                        "id": name,
                        "entity_type": "concept",
                        "chunk_ids": [chunk["chunk_id"]],
                        "article_ids": [chunk["article_id"]],
                    }
                else:
                    node = node_map[name]
                    if chunk["chunk_id"] not in node["chunk_ids"]:
                        node["chunk_ids"].append(chunk["chunk_id"])
                    if chunk["article_id"] not in node["article_ids"]:
                        node["article_ids"].append(chunk["article_id"])
        chunk_to_entities[chunk["chunk_id"]] = names
        chunk["entities"] = names

    # Co-occurrence edges
    edge_weights: dict[tuple[str, str], int] = {}
    for names in chunk_to_entities.values():
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                key = (names[i], names[j])
                edge_weights[key] = edge_weights.get(key, 0) + 1

    entity_to_chunks: dict[str, list[str]] = {
        name: node["chunk_ids"] for name, node in node_map.items()
    }

    graph_data = {
        "nodes": list(node_map.values()),
        "edges": [
            {"source": s, "target": t, "weight": w, "relation_type": "co-occurrence"}
            for (s, t), w in edge_weights.items()
        ],
        "entity_to_chunks": entity_to_chunks,
        "chunk_to_entities": chunk_to_entities,
    }
    return graph_data, chunks


def _graph_retrieve_memory(
    query: str, graph_data: dict, chunk_lookup: dict[str, dict], top_k: int = 5
) -> list[dict]:
    """Pure in-memory graph retrieval (mirrors query_processor._graph_retrieve)."""
    query_words = set(query.lower().split())
    entity_to_chunks = graph_data.get("entity_to_chunks", {})

    scored: list[tuple[dict, int]] = []
    for node in graph_data.get("nodes", []):
        node_words = set(node["id"].lower().split())
        overlap = len(query_words & node_words)
        if overlap > 0:
            scored.append((node, overlap))
    scored.sort(key=lambda x: x[1], reverse=True)

    seen: set[str] = set()
    results: list[dict] = []

    # Local leg
    for node, overlap in scored[:top_k]:
        for cid in entity_to_chunks.get(node["id"], [])[:3]:
            if cid in seen:
                continue
            seen.add(cid)
            if cid in chunk_lookup:
                m = chunk_lookup[cid]
                results.append(
                    {
                        "chunk_id": cid,
                        "text": m["text"],
                        "score": 0.5 + overlap * 0.05,
                        "article_id": m["article_id"],
                        "source": "graph_local",
                    }
                )

    # Global leg (one-hop neighbours)
    top_names = {node["id"] for node, _ in scored[:3]}
    neighbours: set[str] = set()
    for edge in graph_data.get("edges", []):
        if edge["source"] in top_names:
            neighbours.add(edge["target"])
        elif edge["target"] in top_names:
            neighbours.add(edge["source"])

    for nb in list(neighbours)[:5]:
        for cid in entity_to_chunks.get(nb, [])[:2]:
            if cid in seen:
                continue
            seen.add(cid)
            if cid in chunk_lookup:
                m = chunk_lookup[cid]
                results.append(
                    {
                        "chunk_id": cid,
                        "text": m["text"],
                        "score": 0.4,
                        "article_id": m["article_id"],
                        "source": "graph_global",
                    }
                )

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------


def _is_attributed(chunk_text: str, key_terms: list[str]) -> bool:
    """Return True if chunk_text contains any key term (case-insensitive)."""
    lower = chunk_text.lower()
    return any(term.lower() in lower for term in key_terms)


def run_benchmark(test_cases: list[dict], graph_data: dict, chunk_lookup: dict) -> dict:
    attributed = 0
    attributed_sentences = 0
    total_relevant_retrieved = 0
    total_relevant = 0
    latencies_ms: list[float] = []

    for tc in test_cases:
        t0 = time.perf_counter()
        results = _graph_retrieve_memory(tc["query"], graph_data, chunk_lookup, top_k=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        # Attribution: at least one retrieved chunk contains a key term
        case_attributed = False
        for r in results:
            if _is_attributed(r["text"], tc["key_terms"]):
                attributed_sentences += 1
                case_attributed = True
        if case_attributed:
            attributed += 1

        # Coverage: how many relevant articles appear in results
        retrieved_article_ids = {r["article_id"] for r in results}
        relevant = set(tc["relevant_articles"])
        total_relevant_retrieved += len(relevant & retrieved_article_ids)
        total_relevant += len(relevant)

    n = len(test_cases)
    attribution_score = attributed / n if n else 0.0
    attribution_coverage = total_relevant_retrieved / total_relevant if total_relevant else 0.0
    avg_latency_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0

    return {
        "attribution_score": round(attribution_score, 4),
        "attributed_sentences": attributed_sentences,
        "attribution_coverage": round(attribution_coverage, 4),
        "avg_latency_ms": round(avg_latency_ms, 2),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="LightRAG dual-level retrieval eval")
    parser.add_argument("--variant", default="default")
    parser.add_argument("--ref", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    graph_data, metadata = _build_synthetic_index(ARTICLES)
    chunk_lookup = {m["chunk_id"]: m for m in metadata}

    metrics = run_benchmark(TEST_CASES, graph_data, chunk_lookup)

    # Print metrics as the LAST line of stdout
    print(json.dumps(metrics))
    sys.exit(0)


if __name__ == "__main__":
    main()
