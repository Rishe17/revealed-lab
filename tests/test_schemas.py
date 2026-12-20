"""Tests for JSON artifact schema validation."""

from __future__ import annotations

import pytest

from revealed.schemas import (
    SchemaValidationError,
    validate_metrics_payload,
    validate_scenarios_payload,
)


def _sample_metrics() -> dict:
    return {
        "metadata": {
            "dataset": "lovoo_v3",
            "n_users": 100,
            "n_train": 80,
            "n_test": 20,
            "positive_rate": 0.3,
            "seed": 42,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "sentiment_model": "distilbert-base-uncased-finetuned-sst-2-english",
            "target_definition": "test",
            "leakage_note": "test",
            "generated_at_utc": "2026-01-01T00:00:00Z",
        },
        "telemetry_explorer": {
            "by_stated_intent": [{"intent": "date", "count": 50}],
            "sentiment_buckets": [{"bucket": "Positive", "count": 50}],
            "scatter_sample": [{"id": "u_0001", "sentiment": 0.5}],
        },
        "models": {
            "static_nlp": {
                "name": "Static NLP",
                "test": {"roc_auc": 0.6, "pr_auc": 0.5, "f1": 0.4, "brier": 0.2, "ece": 0.05, "accuracy": 0.6},
                "history": [{"epoch": 1, "train_loss": 0.7, "val_loss": 0.68, "val_roc_auc": 0.6}],
                "calibration": [{"bin": "0.0-0.2", "mean_pred": 0.1, "frac_pos": 0.1, "count": 4}],
            },
            "behavioral_fusion": {
                "name": "Fusion",
                "test": {"roc_auc": 0.8, "pr_auc": 0.7, "f1": 0.7, "brier": 0.15, "ece": 0.04, "accuracy": 0.75},
                "history": [{"epoch": 1, "train_loss": 0.5, "val_loss": 0.48, "val_roc_auc": 0.8}],
                "calibration": [{"bin": "0.0-0.2", "mean_pred": 0.1, "frac_pos": 0.1, "count": 4}],
            },
        },
        "lift": {"roc_auc_delta": 0.2, "pr_auc_delta": 0.2, "f1_delta": 0.3, "brier_delta": -0.05},
        "feature_attribution": [{"feature": "recency_score", "branch": "behavioral", "importance": 0.4}],
        "rag_summary": {
            "n_scenarios": 1,
            "avg_rank_shift": 1.2,
            "nlp_top1_target_rate": 0.2,
            "fusion_top1_target_rate": 0.6,
            "ndcg_at_5_nlp": 0.5,
            "ndcg_at_5_fusion": 0.8,
        },
    }


def test_validate_metrics_valid() -> None:
    validate_metrics_payload(_sample_metrics())


def test_validate_metrics_rejects_nan() -> None:
    bad = _sample_metrics()
    bad["lift"]["roc_auc_delta"] = float("nan")
    with pytest.raises(SchemaValidationError):
        validate_metrics_payload(bad)


def test_validate_scenarios_valid_and_count_check() -> None:
    cand = {
        "candidate_id": "u_0002",
        "age": 25,
        "bio": "hello",
        "stated_intents": ["date"],
        "sentiment": 0.5,
        "nlp_similarity": 0.8,
        "nlp_score_norm": 0.9,
        "behavior_score": 0.7,
        "stage1_rank": 1,
        "stage2_rank": 2,
        "rank_delta": -1,
        "signals": {
            "kisses_per_visit": 0.05,
            "recency_score": 0.8,
            "is_online": True,
            "is_verified": False,
            "is_mobile": True,
            "fans": 4,
            "intent_overlap": 1.0,
            "target": 1,
        },
        "rag_explanation": "grounded",
    }
    payload = {
        "metadata": {
            "index_type": "faiss.IndexFlatIP",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "pool_size": 100,
            "top_k_retrieved": 10,
            "n_scenarios": 1,
        },
        "scenarios": [
            {
                "id": "sc_001",
                "user_id": "u_0001",
                "archetype": "Date Intent Alignment",
                "profile": {
                    "age": 26,
                    "city_region": "City A",
                    "bio": "hi",
                    "has_bio": True,
                    "stated_intents": ["date"],
                    "sentiment": 0.4,
                    "kisses_per_visit": 0.04,
                    "recency_score": 0.9,
                    "is_online": True,
                    "is_verified": False,
                    "fans": 3,
                },
                "summary_insight": "summary",
                "candidates": [dict(cand, candidate_id=f"u_{i:04d}") for i in range(2, 7)],
            }
        ],
    }
    validate_scenarios_payload(payload)

    payload["metadata"]["n_scenarios"] = 99
    with pytest.raises(SchemaValidationError):
        validate_scenarios_payload(payload)
