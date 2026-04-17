"""
Evaluation benchmark for the Retro-li dense retrieval pipeline.

Tests the Retro-li enhancements (non-parametric memory regularization +
semantic similarity search optimization) and falls back gracefully to the
baseline metrics when the new modules are not present (e.g., on the main
branch before this PR is merged).

Metrics:
  - attribution_score:    fraction of queries where ≥1 retrieved chunk
                          contains a key term from the expected answer.
  - attribution_coverage: fraction of relevant articles actually retrieved (recall).
  - attributed_sentences: total (query, relevant_chunk) matches.
  - avg_latency_ms:       mean retrieval latency per query.

Usage:
    python eval/run_eval.py [--variant retro_li] [--ref main] [--seed 42]

The last line of stdout is a JSON dict of metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Synthetic knowledge base (same articles as baseline for comparability)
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

# Noisy variants to test robustness (Retro-li §3.4)
NOISY_TEST_CASES = [
    {
        "query": "pasword reset lnk not working",       # typos
        "key_terms": ["reset", "password", "email"],
        "relevant_articles": ["art_001"],
    },
    {
        "query": "biling invoic downlod",               # truncated tokens
        "key_terms": ["invoice", "billing", "download"],
        "relevant_articles": ["art_002"],
    },
    {
        "query": "api ratelimit too low for my projekt",  # mixed noise
        "key_terms": ["api", "rate", "limit"],
        "relevant_articles": ["art_003"],
    },
]


# ---------------------------------------------------------------------------
# Index construction using the Retro-li regularized indexer (when available)
# ---------------------------------------------------------------------------

def _build_index_retro(articles: list[dict]) -> tuple:
    """Build FAISS index using Retro-li non-parametric memory regularization.

    Imports the actual repo modules.  On the baseline branch where these
    modules lack the regularization logic, falls back to plain indexing.
    Returns (index, metadata_list, embed_fn, error_str).
    """
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
        from src.retrieval.indexer import regularize_embeddings
    except ImportError as e:
        return None, [], None, str(e)

    model = SentenceTransformer("all-MiniLM-L6-v2")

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

    embeddings = model.encode(texts, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    # Apply Retro-li non-parametric memory regularization
    try:
        embeddings = regularize_embeddings(embeddings, noise_std=0.01, normalize=True)
        print("[eval] Retro-li regularization applied to index embeddings", file=sys.stderr)
    except Exception as exc:
        print(f"[eval] regularize_embeddings unavailable: {exc}", file=sys.stderr)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    def embed_fn(query: str) -> np.ndarray:
        vec = model.encode([query], normalize_embeddings=True)
        return np.array(vec, dtype=np.float32)

    return index, metadata, embed_fn, None


# ---------------------------------------------------------------------------
# Retrieval with Retro-li semantic similarity search optimization
# ---------------------------------------------------------------------------

def _retrieve_retro(
    query: str,
    index,
    metadata: list[dict],
    embed_fn,
    top_k: int = 5,
) -> list[dict]:
    """Retrieve top-k chunks using Retro-li optimize_semantic_search."""
    query_vec = embed_fn(query)
    scores_raw, indices_raw = index.search(query_vec, top_k)
    scores = scores_raw[0]
    indices = indices_raw[0]

    try:
        from src.retrieval.query_processor import optimize_semantic_search

        scores, indices = optimize_semantic_search(
            scores=scores,
            indices=indices,
            hard_threshold=0.0,        # use adaptive threshold only
            adaptive_threshold=True,
            adaptive_margin=0.15,
            min_threshold=0.45,
            score_normalization=True,
        )
    except ImportError:
        valid = indices != -1
        scores = scores[valid]
        indices = indices[valid]

    results = []
    for score, idx in zip(scores, indices):
        meta = metadata[int(idx)]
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


def run_benchmark(
    test_cases: list[dict],
    index,
    metadata: list[dict],
    embed_fn,
    noisy_cases: list[dict] | None = None,
) -> dict:
    attributed = 0
    attributed_sentences = 0
    total_relevant_retrieved = 0
    total_relevant = 0
    latencies_ms = []

    all_cases = test_cases + (noisy_cases or [])

    for tc in all_cases:
        t0 = time.perf_counter()
        results = _retrieve_retro(tc["query"], index, metadata, embed_fn, top_k=5)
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

    n = len(all_cases)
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
    parser = argparse.ArgumentParser(description="Retro-li retrieval eval")
    parser.add_argument("--variant", default="retro_li")
    parser.add_argument("--ref", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"[eval] variant={args.variant} ref={args.ref} seed={args.seed}", file=sys.stderr)

    index, metadata, embed_fn, error = _build_index_retro(ARTICLES)
    if error:
        metrics = {
            "attribution_score": 0.0,
            "attributed_sentences": 0.0,
            "attribution_coverage": 0.0,
            "avg_latency_ms": 0.0,
            "error": f"module not available on this variant: {error}",
        }
    else:
        metrics = run_benchmark(TEST_CASES, index, metadata, embed_fn, noisy_cases=NOISY_TEST_CASES)

    print(json.dumps(metrics))
    sys.exit(0)


if __name__ == "__main__":
    main()
