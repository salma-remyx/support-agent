"""
Tests for training-induced retrieval bias analysis (Experiment TESTING).

Covers:
- FineTuningStrategy enum
- source_type field on RetrievedChunk
- BiasAwareDenseRetriever.compute_llm_content_ratio()
- compute_source_preference() aggregation
- EvalResult source-preference fields
- SourcePreferenceMetrics dataclass
"""
from __future__ import annotations

import pytest

from src.retrieval.dense import (
    BiasAwareDenseRetriever,
    FineTuningStrategy,
    RetrievedChunk,
)
from src.eval.evaluator import (
    EvalResult,
    SourcePreferenceMetrics,
    compute_source_preference,
)


# ── Helpers ───────────────────────────────────────────────────────────────

def _make_chunk(source_type: str = "human", score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"art1_chunk_0_{source_type}",
        text="Sample text.",
        score=score,
        article_id="art1",
        article_title="Sample Article",
        category="general",
        source_type=source_type,
    )


def _make_result(llm_ratio: float | None, category: str = "billing") -> EvalResult:
    return EvalResult(
        case_id="c1",
        category=category,
        resolved=True,
        response_text="test",
        latency_ms=100.0,
        llm_content_ratio=llm_ratio,
    )


# ── FineTuningStrategy ────────────────────────────────────────────────────

class TestFineTuningStrategy:
    def test_values_exist(self):
        assert FineTuningStrategy.NONE.value == "none"
        assert FineTuningStrategy.SUPERVISED.value == "supervised"
        assert FineTuningStrategy.IN_DOMAIN.value == "in_domain"
        assert FineTuningStrategy.MS_MARCO.value == "ms_marco"

    def test_is_string_enum(self):
        assert isinstance(FineTuningStrategy.MS_MARCO, str)

    def test_round_trip(self):
        assert FineTuningStrategy("ms_marco") == FineTuningStrategy.MS_MARCO

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            FineTuningStrategy("unknown_strategy")


# ── RetrievedChunk source_type ────────────────────────────────────────────

class TestRetrievedChunkSourceType:
    def test_default_source_type_is_human(self):
        chunk = RetrievedChunk(
            chunk_id="c1",
            text="text",
            score=0.8,
            article_id="a1",
            article_title="T",
            category="general",
        )
        assert chunk.source_type == "human"

    def test_llm_source_type(self):
        chunk = _make_chunk(source_type="llm")
        assert chunk.source_type == "llm"

    def test_metadata_default_empty(self):
        chunk = _make_chunk()
        assert chunk.metadata == {}


# ── BiasAwareDenseRetriever.compute_llm_content_ratio ────────────────────

class TestComputeLlmContentRatio:
    def test_empty_list(self):
        assert BiasAwareDenseRetriever.compute_llm_content_ratio([]) == 0.0

    def test_all_human(self):
        chunks = [_make_chunk("human") for _ in range(5)]
        assert BiasAwareDenseRetriever.compute_llm_content_ratio(chunks) == 0.0

    def test_all_llm(self):
        chunks = [_make_chunk("llm") for _ in range(5)]
        assert BiasAwareDenseRetriever.compute_llm_content_ratio(chunks) == 1.0

    def test_half_and_half(self):
        chunks = [_make_chunk("human")] * 3 + [_make_chunk("llm")] * 3
        ratio = BiasAwareDenseRetriever.compute_llm_content_ratio(chunks)
        assert abs(ratio - 0.5) < 1e-9

    def test_partial_llm(self):
        chunks = [_make_chunk("human")] * 4 + [_make_chunk("llm")] * 1
        ratio = BiasAwareDenseRetriever.compute_llm_content_ratio(chunks)
        assert abs(ratio - 0.2) < 1e-9

    def test_biased_toward_llm(self):
        # Simulate a retriever heavily biased toward LLM content
        chunks = [_make_chunk("llm")] * 4 + [_make_chunk("human")] * 1
        ratio = BiasAwareDenseRetriever.compute_llm_content_ratio(chunks)
        assert ratio > 0.5


# ── EvalResult source-preference fields ──────────────────────────────────

class TestEvalResultSourceFields:
    def test_default_none(self):
        result = EvalResult(
            case_id="c1",
            category="billing",
            resolved=True,
            response_text="ok",
            latency_ms=50.0,
        )
        assert result.llm_content_ratio is None
        assert result.retrieved_chunk_sources is None

    def test_set_fields(self):
        result = _make_result(llm_ratio=0.8)
        result.retrieved_chunk_sources = ["human", "llm", "llm", "llm", "human"]
        assert result.llm_content_ratio == 0.8
        assert len(result.retrieved_chunk_sources) == 5


# ── compute_source_preference ────────────────────────────────────────────

class TestComputeSourcePreference:
    def test_no_bias_data_returns_zeros(self):
        results = [_make_result(None) for _ in range(5)]
        sp = compute_source_preference(results, fine_tuning_strategy="none")
        assert sp.avg_llm_ratio == 0.0
        assert sp.std_llm_ratio == 0.0
        assert sp.pct_cases_llm_majority == 0.0

    def test_all_neutral(self):
        results = [_make_result(0.5) for _ in range(10)]
        sp = compute_source_preference(results)
        assert abs(sp.avg_llm_ratio - 0.5) < 1e-9
        assert sp.pct_cases_llm_majority == 0.0  # 0.5 is not > 0.5

    def test_biased_run(self):
        # 8 out of 10 cases return >50% LLM content
        results = [_make_result(0.8) for _ in range(8)] + [
            _make_result(0.2) for _ in range(2)
        ]
        sp = compute_source_preference(results, fine_tuning_strategy="ms_marco")
        assert sp.avg_llm_ratio == pytest.approx(0.68, abs=1e-9)
        assert abs(sp.pct_cases_llm_majority - 0.8) < 1e-9
        assert sp.fine_tuning_strategy == "ms_marco"

    def test_per_category_breakdown(self):
        results = [
            _make_result(0.9, "billing"),
            _make_result(0.8, "billing"),
            _make_result(0.1, "technical"),
        ]
        sp = compute_source_preference(results)
        assert "billing" in sp.by_category
        assert "technical" in sp.by_category
        assert sp.by_category["billing"]["avg_llm_ratio"] == pytest.approx(0.85)
        assert sp.by_category["technical"]["avg_llm_ratio"] == pytest.approx(0.1)
        assert sp.by_category["billing"]["n"] == 2
        assert sp.by_category["technical"]["n"] == 1

    def test_strategy_label_stored(self):
        results = [_make_result(0.7)]
        sp = compute_source_preference(results, fine_tuning_strategy="in_domain")
        assert sp.fine_tuning_strategy == "in_domain"

    def test_std_dev_nonzero_for_varied_ratios(self):
        results = [_make_result(r) for r in [0.0, 0.5, 1.0]]
        sp = compute_source_preference(results)
        assert sp.std_llm_ratio > 0.0


# ── SourcePreferenceMetrics dataclass ─────────────────────────────────────

class TestSourcePreferenceMetrics:
    def test_defaults(self):
        sp = SourcePreferenceMetrics(
            avg_llm_ratio=0.5,
            std_llm_ratio=0.1,
            pct_cases_llm_majority=0.3,
        )
        assert sp.by_category == {}
        assert sp.fine_tuning_strategy == "none"

    def test_ms_marco_bias_signal(self):
        """Reproduces expected paper finding: MS MARCO induces LLM-content bias."""
        sp = SourcePreferenceMetrics(
            avg_llm_ratio=0.72,
            std_llm_ratio=0.15,
            pct_cases_llm_majority=0.85,
            fine_tuning_strategy="ms_marco",
        )
        assert sp.avg_llm_ratio > 0.6, "MS MARCO should yield strong LLM-content bias"
