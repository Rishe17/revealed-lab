"""Schema validation helpers for exported metrics.json and scenarios.json."""

from __future__ import annotations

import math
from typing import Any


class SchemaValidationError(ValueError):
    """Raised when an exported JSON artifact violates the Revealed Lab schema."""


def _require_keys(obj: Any, required: tuple[str, ...], ctx: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise SchemaValidationError(f"{ctx}: expected object, got {type(obj).__name__}")
    missing = [k for k in required if k not in obj]
    if missing:
        raise SchemaValidationError(f"{ctx}: missing required keys {missing}")
    return obj


def _require_finite_number(val: Any, ctx: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SchemaValidationError(f"{ctx}: expected number, got {type(val).__name__}")
    fval = float(val)
    if math.isnan(fval) or math.isinf(fval):
        raise SchemaValidationError(f"{ctx}: value must be finite, got {val}")
    return fval


def _validate_model_test_block(test: Any, ctx: str) -> None:
    d = _require_keys(test, ("roc_auc", "pr_auc", "f1", "brier", "ece", "accuracy"), ctx)
    for key in ("roc_auc", "pr_auc", "f1", "brier", "ece", "accuracy"):
        v = _require_finite_number(d[key], f"{ctx}.{key}")
        if not (0.0 <= v <= 1.0):
            raise SchemaValidationError(f"{ctx}.{key}: expected [0, 1], got {v}")


def validate_metrics_payload(payload: dict[str, Any]) -> None:
    """Validate web/public/data/metrics.json structure and numeric invariants."""
    root = _require_keys(
        payload,
        (
            "metadata",
            "telemetry_explorer",
            "models",
            "lift",
            "feature_attribution",
            "rag_summary",
        ),
        "metrics.json",
    )

    meta = _require_keys(
        root["metadata"],
        (
            "dataset",
            "n_users",
            "n_train",
            "n_test",
            "positive_rate",
            "seed",
            "embedding_model",
            "sentiment_model",
            "target_definition",
            "leakage_note",
            "generated_at_utc",
        ),
        "metrics.metadata",
    )
    if int(meta["n_users"]) <= 0:
        raise SchemaValidationError("metrics.metadata.n_users must be > 0")
    pos_rate = _require_finite_number(meta["positive_rate"], "metrics.metadata.positive_rate")
    if not (0.0 < pos_rate < 1.0):
        raise SchemaValidationError("metrics.metadata.positive_rate must be strictly in (0, 1)")

    tel = _require_keys(
        root["telemetry_explorer"],
        ("by_stated_intent", "sentiment_buckets", "scatter_sample"),
        "metrics.telemetry_explorer",
    )
    for list_key in ("by_stated_intent", "sentiment_buckets", "scatter_sample"):
        if not isinstance(tel[list_key], list) or len(tel[list_key]) == 0:
            raise SchemaValidationError(f"metrics.telemetry_explorer.{list_key} must be non-empty")

    models = _require_keys(root["models"], ("static_nlp", "behavioral_fusion"), "metrics.models")
    for m_key in ("static_nlp", "behavioral_fusion"):
        m = _require_keys(models[m_key], ("name", "test", "history", "calibration"), f"models.{m_key}")
        _validate_model_test_block(m["test"], f"models.{m_key}.test")
        if not isinstance(m["history"], list) or len(m["history"]) == 0:
            raise SchemaValidationError(f"models.{m_key}.history must be non-empty")
        for idx, pt in enumerate(m["history"]):
            hp = _require_keys(pt, ("epoch", "train_loss", "val_loss", "val_roc_auc"), f"models.{m_key}.history[{idx}]")
            _require_finite_number(hp["train_loss"], f"models.{m_key}.history[{idx}].train_loss")
            _require_finite_number(hp["val_loss"], f"models.{m_key}.history[{idx}].val_loss")
            _require_finite_number(hp["val_roc_auc"], f"models.{m_key}.history[{idx}].val_roc_auc")
        if not isinstance(m["calibration"], list) or len(m["calibration"]) == 0:
            raise SchemaValidationError(f"models.{m_key}.calibration must be non-empty")

    if "ablation_no_ratio" in models:
        ab = _require_keys(models["ablation_no_ratio"], ("name", "test"), "models.ablation_no_ratio")
        _validate_model_test_block(ab["test"], "models.ablation_no_ratio.test")

    lift = _require_keys(root["lift"], ("roc_auc_delta", "pr_auc_delta", "f1_delta", "brier_delta"), "metrics.lift")
    for k in ("roc_auc_delta", "pr_auc_delta", "f1_delta", "brier_delta"):
        _require_finite_number(lift[k], f"metrics.lift.{k}")

    attrs = root["feature_attribution"]
    if not isinstance(attrs, list) or len(attrs) == 0:
        raise SchemaValidationError("metrics.feature_attribution must be a non-empty list")
    for idx, item in enumerate(attrs):
        a = _require_keys(item, ("feature", "branch", "importance"), f"feature_attribution[{idx}]")
        if a["branch"] not in {"text", "static", "behavioral"}:
            raise SchemaValidationError(f"feature_attribution[{idx}].branch invalid: {a['branch']}")
        _require_finite_number(a["importance"], f"feature_attribution[{idx}].importance")

    rag = _require_keys(
        root["rag_summary"],
        (
            "n_scenarios",
            "avg_rank_shift",
            "nlp_top1_target_rate",
            "fusion_top1_target_rate",
            "ndcg_at_5_nlp",
            "ndcg_at_5_fusion",
        ),
        "metrics.rag_summary",
    )
    if int(rag["n_scenarios"]) <= 0:
        raise SchemaValidationError("metrics.rag_summary.n_scenarios must be > 0")
    for k in ("avg_rank_shift", "nlp_top1_target_rate", "fusion_top1_target_rate", "ndcg_at_5_nlp", "ndcg_at_5_fusion"):
        _require_finite_number(rag[k], f"metrics.rag_summary.{k}")


def validate_scenarios_payload(payload: dict[str, Any]) -> None:
    """Validate web/public/data/scenarios.json structure and numeric invariants."""
    root = _require_keys(payload, ("metadata", "scenarios"), "scenarios.json")
    meta = _require_keys(
        root["metadata"],
        ("index_type", "embedding_model", "pool_size", "top_k_retrieved", "n_scenarios"),
        "scenarios.metadata",
    )
    scenarios = root["scenarios"]
    if not isinstance(scenarios, list) or len(scenarios) == 0:
        raise SchemaValidationError("scenarios.scenarios must be a non-empty list")
    if int(meta["n_scenarios"]) != len(scenarios):
        raise SchemaValidationError(
            f"scenarios.metadata.n_scenarios ({meta['n_scenarios']}) != len(scenarios) ({len(scenarios)})"
        )

    for s_idx, sc in enumerate(scenarios):
        s_ctx = f"scenarios[{s_idx}]"
        s = _require_keys(
            sc,
            ("id", "user_id", "archetype", "profile", "summary_insight", "candidates"),
            s_ctx,
        )
        _require_keys(
            s["profile"],
            (
                "age",
                "city_region",
                "bio",
                "has_bio",
                "stated_intents",
                "sentiment",
                "kisses_per_visit",
                "recency_score",
                "is_online",
                "is_verified",
                "fans",
            ),
            f"{s_ctx}.profile",
        )
        cands = s["candidates"]
        if not isinstance(cands, list) or len(cands) < 5:
            raise SchemaValidationError(f"{s_ctx}.candidates must contain at least 5 candidates")
        for c_idx, cand in enumerate(cands):
            c_ctx = f"{s_ctx}.candidates[{c_idx}]"
            c = _require_keys(
                cand,
                (
                    "candidate_id",
                    "age",
                    "bio",
                    "stated_intents",
                    "sentiment",
                    "nlp_similarity",
                    "nlp_score_norm",
                    "behavior_score",
                    "stage1_rank",
                    "stage2_rank",
                    "rank_delta",
                    "signals",
                    "rag_explanation",
                ),
                c_ctx,
            )
            for nk in ("nlp_similarity", "nlp_score_norm", "behavior_score", "sentiment"):
                _require_finite_number(c[nk], f"{c_ctx}.{nk}")
            sig = _require_keys(
                c["signals"],
                (
                    "kisses_per_visit",
                    "recency_score",
                    "is_online",
                    "is_verified",
                    "is_mobile",
                    "fans",
                    "intent_overlap",
                    "target",
                ),
                f"{c_ctx}.signals",
            )
            for sk in ("kisses_per_visit", "recency_score", "intent_overlap"):
                _require_finite_number(sig[sk], f"{c_ctx}.signals.{sk}")
