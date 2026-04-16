"""
Evaluation benchmark for LightRAG graph-based retrieval (Liiiiiiight5).

Measures attribution_score, attributed_sentences, attribution_coverage
using the ACTUAL repo implementation with sentence-transformers embeddings
(no OpenAI API required).

Usage:
    python eval/run_eval.py [--variant feature] [--ref main] [--seed 42]

Outputs a JSON dict of metrics as the LAST LINE of stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Ensure the repo root is on sys.path when running from eval/
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _zero_metrics(error: str = "") -> dict:
    base = {
        "attribution_score": 0.0,
        "attributed_sentences": 0.0,
        "attribution_coverage": 0.0,
        "avg_latency_ms": 0.0,
    }
    if error:
        base["error"] = error
    return base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="feature")
    parser.add_argument("--ref", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-ref", default=os.environ.get("DATASET_REF", ""))
    args = parser.parse_args()

    # ── Import guard ──────────────────────────────────────────────────────
    try:
        from src.retrieval.graph_indexer import KnowledgeGraph, extract_entities
        from src.retrieval.query_processor import DualLevelRetriever
        from src.retrieval.dense import DenseRetriever, LocalEmbedder, RetrievedChunk
        from src.retrieval.indexer import KnowledgeBaseIndexer, Article
    except ImportError as exc:
        print(json.dumps(_zero_metrics(f"module not available on this variant: {exc}")))
        sys.exit(0)

    # ── Sentence-transformers setup ───────────────────────────────────────
    try:
        import numpy as np
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        print(json.dumps(_zero_metrics(f"missing dependency: {exc}")))
        sys.exit(0)

    MODEL_NAME = os.environ.get("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    st_model = SentenceTransformer(MODEL_NAME)
    EMBED_DIM = st_model.get_sentence_embedding_dimension()

    # ── Synthetic knowledge base ──────────────────────────────────────────
    KB = [
        {
            "id": "kb_001",
            "title": "Password Reset Guide",
            "body": (
                "To reset your password, go to Settings then Security. "
                "Click Forgot Password to receive a reset email within 5 minutes. "
                "Check your spam folder if you do not see it. "
                "Passwords must be at least 8 characters and include a number."
            ),
            "category": "account",
        },
        {
            "id": "kb_002",
            "title": "Billing and Refund Policy",
            "body": (
                "Refunds are processed within 5-7 business days to your original payment method. "
                "To request a refund, contact support with your order number. "
                "Annual subscriptions can be cancelled and prorated refunds issued within 30 days. "
                "Monthly plans are not eligible for partial refunds."
            ),
            "category": "billing",
        },
        {
            "id": "kb_003",
            "title": "Account Cancellation",
            "body": (
                "To cancel your account, navigate to Account Settings and select Cancel Subscription. "
                "Your data will be retained for 30 days after cancellation. "
                "You can reactivate your account at any time during the retention period. "
                "After 30 days, all data is permanently deleted."
            ),
            "category": "account",
        },
        {
            "id": "kb_004",
            "title": "Two-Factor Authentication Setup",
            "body": (
                "Two-Factor Authentication adds an extra layer of security. "
                "Enable it in Settings under Security using an authenticator app. "
                "Backup codes are provided when you enable Two-Factor Authentication. "
                "Store backup codes securely in case you lose access to your authenticator app."
            ),
            "category": "security",
        },
        {
            "id": "kb_005",
            "title": "API Rate Limits",
            "body": (
                "API requests are limited to 1000 per hour on the free tier. "
                "Pro plans allow 10000 requests per hour. "
                "Rate limit headers are returned with every API response. "
                "Contact sales for custom enterprise rate limits."
            ),
            "category": "api",
        },
        {
            "id": "kb_006",
            "title": "Data Export",
            "body": (
                "Export your data from the Account Settings page in CSV or JSON format. "
                "Large exports are processed asynchronously and emailed as a download link. "
                "Exported data includes all records created in the last 12 months. "
                "GDPR requests for data portability are fulfilled within 30 days."
            ),
            "category": "data",
        },
        {
            "id": "kb_007",
            "title": "Integrations and Webhooks",
            "body": (
                "Webhooks can be configured in Developer Settings to receive real-time event notifications. "
                "Supported events include user signup, payment success, and subscription changes. "
                "Webhook payloads are signed with HMAC-SHA256 for verification. "
                "Failed webhooks are retried up to 5 times with exponential backoff."
            ),
            "category": "api",
        },
        {
            "id": "kb_008",
            "title": "SSO and SAML Configuration",
            "body": (
                "Single Sign-On via SAML 2.0 is available on Enterprise plans. "
                "Configure SSO in Organization Settings under Security. "
                "Provide the Identity Provider metadata URL to complete setup. "
                "SSO enforces organization-wide password policies and session timeouts."
            ),
            "category": "security",
        },
    ]

    # Test queries with known relevant documents
    QUERIES = [
        {
            "query": "how do I reset my password",
            "relevant_ids": {"kb_001"},
            "answer_keywords": ["settings", "security", "email", "reset"],
        },
        {
            "query": "I want a refund for my subscription",
            "relevant_ids": {"kb_002", "kb_003"},
            "answer_keywords": ["refund", "days", "payment", "cancel"],
        },
        {
            "query": "how to cancel my account",
            "relevant_ids": {"kb_003"},
            "answer_keywords": ["cancel", "settings", "data", "30 days"],
        },
        {
            "query": "set up two factor authentication",
            "relevant_ids": {"kb_004"},
            "answer_keywords": ["security", "authenticator", "backup"],
        },
        {
            "query": "API rate limit exceeded",
            "relevant_ids": {"kb_005"},
            "answer_keywords": ["requests", "hour", "limit"],
        },
        {
            "query": "export my account data GDPR",
            "relevant_ids": {"kb_006"},
            "answer_keywords": ["export", "csv", "json", "30 days"],
        },
        {
            "query": "configure webhook for payment events",
            "relevant_ids": {"kb_007"},
            "answer_keywords": ["webhook", "payment", "events"],
        },
        {
            "query": "set up single sign on with SAML",
            "relevant_ids": {"kb_008"},
            "answer_keywords": ["saml", "sso", "enterprise", "security"],
        },
    ]

    # ── Build in-memory FAISS index ───────────────────────────────────────
    texts = [item["body"] for item in KB]
    vectors = st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    vectors = np.array(vectors, dtype=np.float32)

    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(vectors)

    metadata = [
        {
            "chunk_id": item["id"] + "_chunk_0",
            "article_id": item["id"],
            "article_title": item["title"],
            "category": item["category"],
            "text": item["body"],
            "source_url": "",
            "updated_at": "",
        }
        for item in KB
    ]

    # ── Build knowledge graph ─────────────────────────────────────────────
    graph = KnowledgeGraph()
    for item, meta in zip(KB, metadata):
        entities = extract_entities(item["body"])
        graph.add_chunk(meta["chunk_id"], entities)

    # ── Wire up retriever ─────────────────────────────────────────────────
    local_embedder = LocalEmbedder(MODEL_NAME)

    # Patch a DenseRetriever to use the in-memory index
    dense = DenseRetriever.__new__(DenseRetriever)
    dense.config = {
        "embedding_model": MODEL_NAME,
        "top_k": 5,
        "similarity_threshold": 0.0,  # low threshold so all chunks return
        "index": {"index_path": "", "metadata_path": ""},
    }
    dense.top_k = 5
    dense.similarity_threshold = 0.0
    dense.embedding_model = MODEL_NAME
    dense.index = index
    dense.metadata = metadata
    dense._embedder = local_embedder

    dual_retriever = DualLevelRetriever(dense, graph, mode="hybrid")

    # ── Run evaluation ────────────────────────────────────────────────────
    total_precision = 0.0
    total_recall = 0.0
    total_attribution = 0.0
    total_attributed_sentences = 0.0
    total_coverage = 0.0
    latencies_ms: list[float] = []

    for item in QUERIES:
        query = item["query"]
        relevant_ids: set[str] = item["relevant_ids"]
        answer_keywords: list[str] = item["answer_keywords"]

        t0 = time.perf_counter()
        results = dual_retriever.retrieve(query, top_k=5)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        retrieved_article_ids = {r.article_id for r in results}
        retrieved_texts = " ".join(r.text.lower() for r in results)

        # Precision & recall
        tp = len(retrieved_article_ids & relevant_ids)
        precision = tp / len(retrieved_article_ids) if retrieved_article_ids else 0.0
        recall = tp / len(relevant_ids) if relevant_ids else 0.0

        # Attribution: fraction of answer keywords found in retrieved text
        matched = sum(1 for kw in answer_keywords if kw.lower() in retrieved_texts)
        attribution = matched / len(answer_keywords) if answer_keywords else 0.0

        # Attributed sentences: fraction of retrieved results containing ≥1 keyword
        att_sents = sum(
            1
            for r in results
            if any(kw.lower() in r.text.lower() for kw in answer_keywords)
        )
        attributed_sentences = att_sents / len(results) if results else 0.0

        # Coverage: were all relevant docs retrieved?
        coverage = 1.0 if relevant_ids.issubset(retrieved_article_ids) else 0.0

        total_precision += precision
        total_recall += recall
        total_attribution += attribution
        total_attributed_sentences += attributed_sentences
        total_coverage += coverage

    n = len(QUERIES)
    metrics = {
        "attribution_score": round(total_attribution / n, 4),
        "attributed_sentences": round(total_attributed_sentences / n, 4),
        "attribution_coverage": round(total_coverage / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
        "precision": round(total_precision / n, 4),
        "recall": round(total_recall / n, 4),
    }

    # Final line must be the JSON metrics dict
    print(json.dumps(metrics))
    sys.exit(0)


if __name__ == "__main__":
    main()
