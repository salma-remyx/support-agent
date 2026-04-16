"""
Evaluation benchmark for the retrieval pipeline.

On the feature branch: tests LightRAG dual-level retrieval (graph + dense).
On the baseline branch: falls back to plain dense retrieval.

Metrics:
  - attribution_score:    fraction of queries where ≥1 retrieved chunk
                          contains a key term from the expected answer.
  - attribution_coverage: fraction of relevant articles actually retrieved (recall).
  - attributed_sentences: total (query, relevant_chunk) matches.
  - avg_latency_ms:       mean retrieval latency per query.

Usage:
    python eval/run_eval.py [--variant lightrag] [--ref main] [--seed 42]

The last line of stdout is a JSON dict of metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Synthetic knowledge base (same articles used by the feature variant's eval
# so the metrics are comparable across variants)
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
# Retrieval using sentence-transformers (no API key) + FAISS
# ---------------------------------------------------------------------------

_LIGHTRAG_AVAILABLE = False
try:
    from src.retrieval.graph import build_lightrag_index
    _LIGHTRAG_AVAILABLE = True
except ImportError:
    pass


def _build_index(articles: list[dict]) -> tuple:
    """Build an in-memory retrieval index from articles.

    Uses LightRAG dual-level retrieval when available; falls back to plain FAISS.
    Returns (retriever_or_index, metadata, embed_fn, error).
    """
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        return None, [], None, str(e)

    model = SentenceTransformer("all-MiniLM-L6-v2")

    def batch_embed(texts: list[str]) -> np.ndarray:
        vecs = model.encode(texts, normalize_embeddings=True)
        return np.array(vecs, dtype=np.float32)

    if _LIGHTRAG_AVAILABLE:
        retriever = build_lightrag_index(
            articles,
            embed_fn=batch_embed,
            top_k=5,
            graph_weight=0.3,
            dense_weight=0.7,
        )
        return retriever, retriever.metadata, None, None

    # Baseline: plain FAISS dense retrieval
    metadata = []
    texts = []
    for art in articles:
        chunk_id = f"{art['article_id']}_chunk_0"
        metadata.append({
            "chunk_id": chunk_id,
            "article_id": art["article_id"],
            "article_title": art["title"],
            "category": art["category"],
            "text": art["body"],
        })
        texts.append(art["body"])

    embeddings = batch_embed(texts)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    def embed_fn(query: str) -> np.ndarray:
        vec = model.encode([query], normalize_embeddings=True)
        return np.array(vec, dtype=np.float32)

    return index, metadata, embed_fn, None


def _retrieve(query: str, index_or_retriever, metadata: list[dict], embed_fn, top_k: int = 5) -> list[dict]:
    """Retrieve top-k chunks — delegates to LightRAG or plain FAISS."""
    if _LIGHTRAG_AVAILABLE and hasattr(index_or_retriever, "retrieve"):
        chunks = index_or_retriever.retrieve(query, top_k=top_k)
        return [
            {
                "chunk_id": c.chunk_id,
                "text": c.text,
                "score": c.score,
                "article_id": c.article_id,
                "article_title": c.article_title,
            }
            for c in chunks
        ]

    # Plain FAISS path (baseline)
    query_vec = embed_fn(query)
    scores, indices = index_or_retriever.search(query_vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        meta = metadata[idx]
        results.append({
            "chunk_id": meta["chunk_id"],
            "text": meta["text"],
            "score": float(score),
            "article_id": meta["article_id"],
            "article_title": meta["article_title"],
        })
    return results


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _is_attributed(chunk_text: str, key_terms: list[str]) -> bool:
    lower = chunk_text.lower()
    return any(term.lower() in lower for term in key_terms)


def run_benchmark(test_cases: list[dict], index_or_retriever, metadata, embed_fn) -> dict:
    attributed = 0
    attributed_sentences = 0
    total_relevant_retrieved = 0
    total_relevant = 0
    latencies_ms = []

    for tc in test_cases:
        t0 = time.perf_counter()
        results = _retrieve(tc["query"], index_or_retriever, metadata, embed_fn, top_k=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        case_attributed = False
        for r in results:
            if _is_attributed(r["text"], tc["key_terms"]):
                attributed_sentences += 1
                case_attributed = True
        if case_attributed:
            attributed += 1

        retrieved_ids = {r["article_id"] for r in results}
        relevant = set(tc["relevant_articles"])
        total_relevant_retrieved += len(relevant & retrieved_ids)
        total_relevant += len(relevant)

    n = len(test_cases)
    return {
        "attribution_score": round(attributed / n, 4) if n else 0.0,
        "attributed_sentences": attributed_sentences,
        "attribution_coverage": round(total_relevant_retrieved / total_relevant, 4) if total_relevant else 0.0,
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline dense retrieval eval")
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--ref", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"[eval] variant={args.variant} ref={args.ref} seed={args.seed}", file=sys.stderr)

    print(
        f"[eval] LightRAG available: {_LIGHTRAG_AVAILABLE}",
        file=sys.stderr,
    )

    index_or_retriever, metadata, embed_fn, error = _build_index(ARTICLES)
    if error:
        metrics = {
            "attribution_score": 0.0,
            "attributed_sentences": 0.0,
            "attribution_coverage": 0.0,
            "avg_latency_ms": 0.0,
            "error": f"Could not build index: {error}",
        }
    else:
        metrics = run_benchmark(TEST_CASES, index_or_retriever, metadata, embed_fn)
    metrics["lightrag_enabled"] = _LIGHTRAG_AVAILABLE

    print(json.dumps(metrics))
    sys.exit(0)


if __name__ == "__main__":
    main()
