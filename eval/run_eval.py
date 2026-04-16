"""
LightRAG retrieval evaluation benchmark.

Measures attribution quality of the LightRAGRetriever (arXiv:2410.05779v3)
against a support-agent knowledge base.

Metrics (matching evaluation context):
  - attribution_score   : fraction of queries where ≥1 retrieved chunk
                          contains content supporting the expected answer.
  - attributed_sentences: avg number of attributed sentences per query.
  - attribution_coverage: fraction of queries with >0 retrieved chunks.

Usage:
  python eval/run_eval.py [--variant {main,pr}] [--ref REF] [--seed SEED]

The script handles both baseline (no LightRAG) and feature branches gracefully.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# ── CLI args ──────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="LightRAG retrieval eval")
parser.add_argument("--variant", default="pr", help="Branch variant label (ignored)")
parser.add_argument("--ref", default=None, help="Dataset ref (ignored if not HF)")
parser.add_argument("--seed", type=int, default=42, help="Random seed (unused)")
args, _ = parser.parse_known_args()

# ── Graceful import ───────────────────────────────────────────────────────

try:
    import numpy as np
    from sentence_transformers import SentenceTransformer
except ImportError as e:
    print(json.dumps({"attribution_score": 0.0, "error": f"missing dependency: {e}"}))
    sys.exit(0)

try:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.retrieval.graph_retriever import LightRAGRetriever
    from src.retrieval.graph_indexer import GraphIndexBuilder
    from src.retrieval.query_processor import preprocess_query, classify_query_scope
    LIGHTRAG_AVAILABLE = True
except ImportError as e:
    LIGHTRAG_AVAILABLE = False
    _import_error = str(e)

if not LIGHTRAG_AVAILABLE:
    print(json.dumps({
        "attribution_score": 0.0,
        "attributed_sentences": 0.0,
        "attribution_coverage": 0.0,
        "avg_latency_ms": 0.0,
        "error": f"module not available on this variant: {_import_error}",
    }))
    sys.exit(0)

# ── Synthetic support knowledge base ──────────────────────────────────────

KNOWLEDGE_BASE: list[dict] = [
    {
        "chunk_id": "kb_pass_0",
        "article_id": "kb_pass",
        "article_title": "Password Reset Guide",
        "text": (
            "To reset your password, navigate to the login page and click "
            "'Forgot Password'. Enter your registered email address and you "
            "will receive a reset link within 5 minutes. The link expires after 24 hours."
        ),
        "category": "account",
        "source_url": "/help/password-reset",
        "updated_at": "2025-01-01",
    },
    {
        "chunk_id": "kb_pass_1",
        "article_id": "kb_pass",
        "article_title": "Password Reset Guide",
        "text": (
            "If you do not receive the password reset email, check your spam folder. "
            "Ensure the email address you entered matches your account. "
            "Contact support if the issue persists after 10 minutes."
        ),
        "category": "account",
        "source_url": "/help/password-reset",
        "updated_at": "2025-01-01",
    },
    {
        "chunk_id": "kb_billing_0",
        "article_id": "kb_billing",
        "article_title": "Billing and Invoices FAQ",
        "text": (
            "Invoices are generated on the first day of each billing cycle and "
            "sent to the account owner's email. You can download past invoices "
            "from the Billing section in your account settings."
        ),
        "category": "billing",
        "source_url": "/help/billing",
        "updated_at": "2025-01-01",
    },
    {
        "chunk_id": "kb_billing_1",
        "article_id": "kb_billing",
        "article_title": "Billing and Invoices FAQ",
        "text": (
            "Refunds are processed within 5-7 business days to the original "
            "payment method. To request a refund, contact billing support with "
            "your order number and reason for the refund."
        ),
        "category": "billing",
        "source_url": "/help/billing",
        "updated_at": "2025-01-01",
    },
    {
        "chunk_id": "kb_api_0",
        "article_id": "kb_api",
        "article_title": "API Authentication",
        "text": (
            "Authenticate API requests by including your API key in the "
            "Authorization header: 'Authorization: Bearer YOUR_API_KEY'. "
            "API keys can be generated from the Developer Settings page."
        ),
        "category": "api",
        "source_url": "/help/api-auth",
        "updated_at": "2025-01-01",
    },
    {
        "chunk_id": "kb_api_1",
        "article_id": "kb_api",
        "article_title": "API Authentication",
        "text": (
            "API tokens expire after 24 hours by default. You can configure "
            "token expiry in your API settings. Use refresh tokens for "
            "long-lived sessions without re-authentication."
        ),
        "category": "api",
        "source_url": "/help/api-auth",
        "updated_at": "2025-01-01",
    },
    {
        "chunk_id": "kb_2fa_0",
        "article_id": "kb_2fa",
        "article_title": "Two-Factor Authentication Setup",
        "text": (
            "Enable two-factor authentication (2FA) under Security Settings. "
            "We support authenticator apps (TOTP) and SMS codes. "
            "2FA significantly reduces the risk of unauthorized account access."
        ),
        "category": "security",
        "source_url": "/help/2fa",
        "updated_at": "2025-01-01",
    },
    {
        "chunk_id": "kb_2fa_1",
        "article_id": "kb_2fa",
        "article_title": "Two-Factor Authentication Setup",
        "text": (
            "If you lose access to your 2FA device, use one of your backup codes "
            "to sign in. Backup codes are provided during 2FA setup. "
            "Store them in a secure location."
        ),
        "category": "security",
        "source_url": "/help/2fa",
        "updated_at": "2025-01-01",
    },
    {
        "chunk_id": "kb_account_0",
        "article_id": "kb_account",
        "article_title": "Account Management",
        "text": (
            "To update your account email, go to Account Settings and click "
            "Edit next to your email address. You will need to verify the new "
            "email before the change takes effect."
        ),
        "category": "account",
        "source_url": "/help/account",
        "updated_at": "2025-01-01",
    },
    {
        "chunk_id": "kb_account_1",
        "article_id": "kb_account",
        "article_title": "Account Management",
        "text": (
            "Deleting your account permanently removes all data associated with it. "
            "This action cannot be undone. To delete your account, contact support "
            "or use the Delete Account option in Account Settings."
        ),
        "category": "account",
        "source_url": "/help/account",
        "updated_at": "2025-01-01",
    },
]

# Queries with expected answer keywords (for attribution scoring)
TEST_QUERIES: list[dict] = [
    {
        "query": "how do i reset my password",
        "answer_keywords": ["forgot password", "reset link", "email", "24 hours"],
    },
    {
        "query": "I didn't get a password reset email",
        "answer_keywords": ["spam", "check", "email address", "contact support"],
    },
    {
        "query": "where can i download my invoice",
        "answer_keywords": ["billing", "account settings", "download"],
    },
    {
        "query": "how do i get a refund",
        "answer_keywords": ["refund", "business days", "billing support", "order number"],
    },
    {
        "query": "how to authenticate API requests",
        "answer_keywords": ["authorization", "api key", "bearer", "header"],
    },
    {
        "query": "api token expiry time",
        "answer_keywords": ["24 hours", "expire", "token"],
    },
    {
        "query": "how to set up two factor authentication",
        "answer_keywords": ["2fa", "security settings", "authenticator", "sms"],
    },
    {
        "query": "lost access to 2FA device",
        "answer_keywords": ["backup codes", "sign in", "secure"],
    },
    {
        "query": "change account email address",
        "answer_keywords": ["account settings", "verify", "email"],
    },
    {
        "query": "how to delete my account",
        "answer_keywords": ["delete", "cannot be undone", "contact support"],
    },
]


def _attribution_check(retrieved_texts: list[str], answer_keywords: list[str]) -> bool:
    """Return True if any retrieved chunk contains ≥1 answer keyword."""
    combined = " ".join(retrieved_texts).lower()
    return any(kw.lower() in combined for kw in answer_keywords)


def _attributed_sentence_count(retrieved_texts: list[str], answer_keywords: list[str]) -> int:
    """Count retrieved sentences containing answer keywords."""
    sentences = []
    for text in retrieved_texts:
        sentences.extend(text.replace("\n", ". ").split(". "))
    count = 0
    for sent in sentences:
        if any(kw.lower() in sent.lower() for kw in answer_keywords):
            count += 1
    return count


def main() -> None:
    import time

    # Load sentence-transformers model (open-source, no API key)
    model_name = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    print(f"[eval] Loading embedding model: {model_name}", file=sys.stderr)
    model = SentenceTransformer(model_name)

    def embed_fn(text: str) -> np.ndarray:
        return model.encode(text, normalize_embeddings=True)

    # Build LightRAG retriever in-memory (no file I/O needed)
    print("[eval] Building LightRAG graph index ...", file=sys.stderr)
    retriever = LightRAGRetriever(
        config_path=str(Path(__file__).parent.parent / "configs" / "retrieval.yaml"),
        embed_fn=embed_fn,
    )
    retriever.load_graph_from_metadata(KNOWLEDGE_BASE)

    # Run evaluation
    attributed = 0
    total_sentences = 0
    covered = 0
    latencies: list[float] = []

    for item in TEST_QUERIES:
        query = preprocess_query(item["query"])
        mode = classify_query_scope(query)

        t0 = time.perf_counter()
        results = retriever.retrieve(query, mode=mode, embed_fn=embed_fn)
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies.append(latency_ms)

        retrieved_texts = [r.text for r in results]

        if retrieved_texts:
            covered += 1

        if _attribution_check(retrieved_texts, item["answer_keywords"]):
            attributed += 1

        total_sentences += _attributed_sentence_count(retrieved_texts, item["answer_keywords"])

    n = len(TEST_QUERIES)
    metrics = {
        "attribution_score": round(attributed / n, 4),
        "attributed_sentences": round(total_sentences / n, 4),
        "attribution_coverage": round(covered / n, 4),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
    }

    print(f"[eval] Results: {metrics}", file=sys.stderr)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
