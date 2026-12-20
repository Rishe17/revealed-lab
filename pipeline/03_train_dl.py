"""Thin CLI runner for Milestone C: train and evaluate PyTorch benchmark models."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from revealed.data import build_leakage_free_split, build_telemetry_explorer
from revealed.models import (
    compute_gradient_attribution,
    train_fusion_model,
    train_static_model,
)
from revealed.nlp import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SENTIMENT_MODEL,
    load_nlp_artifacts,
)

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
OUT_METRICS = ROOT / "web" / "public" / "data" / "metrics.json"
SEED = 42


def main() -> int:
    df = pd.read_csv(ARTIFACTS_DIR / "lovoo_prepared.csv")
    df["freetext_clean"] = df["freetext_clean"].fillna("").astype(str)
    nlp = load_nlp_artifacts(
        ARTIFACTS_DIR,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        sentiment_model=DEFAULT_SENTIMENT_MODEL,
    )

    prepared_df, split = build_leakage_free_split(df, nlp.features, test_size=0.2, seed=SEED)
    emb = np.asarray(nlp.embeddings, dtype=np.float32)

    print(
        f"[03_train_dl] Split train={len(split.train_idx)} test={len(split.test_idx)} "
        f"pos_rate={prepared_df['target'].mean():.4f}"
    )

    static_res = train_static_model(
        x_text_train=emb[split.train_idx],
        x_static_train=split.x_static_train,
        y_train=split.y_train,
        x_text_val=emb[split.test_idx],
        x_static_val=split.x_static_test,
        y_val=split.y_test,
        epochs=24,
        batch_size=64,
        lr=1e-3,
        seed=SEED,
    )
    print(f"[03_train_dl] Model A (Static NLP MLP) test: {static_res.test_metrics}")

    fusion_res = train_fusion_model(
        x_text_train=emb[split.train_idx],
        x_static_train=split.x_static_train,
        x_behav_train=split.x_behav_train,
        y_train=split.y_train,
        x_text_val=emb[split.test_idx],
        x_static_val=split.x_static_test,
        x_behav_val=split.x_behav_test,
        y_val=split.y_test,
        epochs=24,
        batch_size=64,
        lr=1e-3,
        seed=SEED,
    )
    print(f"[03_train_dl] Model B (Behavioral Fusion) test: {fusion_res.test_metrics}")

    ablation_res = train_fusion_model(
        x_text_train=emb[split.train_idx],
        x_static_train=split.x_static_train,
        x_behav_train=split.x_behav_noratio_train,
        y_train=split.y_train,
        x_text_val=emb[split.test_idx],
        x_static_val=split.x_static_test,
        x_behav_val=split.x_behav_noratio_test,
        y_val=split.y_test,
        epochs=24,
        batch_size=64,
        lr=1e-3,
        seed=SEED,
    )
    print(f"[03_train_dl] Ablation (No Ratio Features) test: {ablation_res.test_metrics}")

    # Score full pool with Model B (for Stage-2 FAISS re-ranking in Milestone D)
    static_all = pd.concat(
        [
            prepared_df[split.static_names[:6]].reset_index(drop=True),
            nlp.features.reset_index(drop=True),
        ],
        axis=1,
    )
    behav_all = prepared_df[split.behav_names].reset_index(drop=True)
    xs_all = split.scaler_static.transform(static_all.to_numpy(dtype=np.float32)).astype(np.float32)
    xb_all = split.scaler_behav.transform(behav_all.to_numpy(dtype=np.float32)).astype(np.float32)

    fusion_res.model.eval()
    with torch.inference_mode():
        all_probs = torch.sigmoid(
            fusion_res.model(
                torch.tensor(emb, dtype=torch.float32),
                torch.tensor(xs_all, dtype=torch.float32),
                torch.tensor(xb_all, dtype=torch.float32),
            )
        ).cpu().numpy()

    np.save(ARTIFACTS_DIR / "behavior_scores.npy", all_probs.astype(np.float32))
    prepared_df.to_csv(ARTIFACTS_DIR / "lovoo_scored.csv", index=False)

    attribution = compute_gradient_attribution(
        model=fusion_res.model,
        x_text=emb[split.test_idx],
        x_static=split.x_static_test,
        x_behav=split.x_behav_test,
        static_names=split.static_names,
        behav_names=split.behav_names,
    )
    telemetry = build_telemetry_explorer(
        df=prepared_df,
        sentiment_scores=nlp.features["sentiment_score"].to_numpy(),
        seed=SEED,
    )

    st = static_res.test_metrics
    fu = fusion_res.test_metrics
    metrics_payload = {
        "metadata": {
            "dataset": "lovoo_v3",
            "n_users": int(len(prepared_df)),
            "n_train": int(len(split.train_idx)),
            "n_test": int(len(split.test_idx)),
            "positive_rate": round(float(prepared_df["target"].mean()), 4),
            "seed": SEED,
            "embedding_model": nlp.embedding_model,
            "sentiment_model": nlp.sentiment_model,
            "target_definition": (
                "Top-quartile kisses_per_visit (train Q75) OR >= train median kisses_per_visit "
                "with aligned date intent and >= train median activity recency."
            ),
            "leakage_note": (
                "All scalers and quantile thresholds are fitted strictly on the 80% training split. "
                "Because Model B includes log(kisses_per_visit) and engagement velocity alongside "
                "independent activity/trust signals, we also report an ablation excluding all "
                "kisses/visits ratio features so the non-overlapping behavioral lift stays transparent."
            ),
            "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "train_thresholds": split.thresholds,
        },
        "telemetry_explorer": telemetry,
        "models": {
            "static_nlp": {
                "name": "Static NLP Baseline (MLP)",
                "test": st,
                "history": static_res.history,
                "calibration": static_res.calibration,
            },
            "behavioral_fusion": {
                "name": "Behavioral-Fusion Dual-Branch Net",
                "test": fu,
                "history": fusion_res.history,
                "calibration": fusion_res.calibration,
            },
            "ablation_no_ratio": {
                "name": "Behavioral-Fusion (No Ratio Ablation)",
                "test": ablation_res.test_metrics,
            },
        },
        "lift": {
            "roc_auc_delta": round(fu["roc_auc"] - st["roc_auc"], 4),
            "pr_auc_delta": round(fu["pr_auc"] - st["pr_auc"], 4),
            "f1_delta": round(fu["f1"] - st["f1"], 4),
            "brier_delta": round(fu["brier"] - st["brier"], 4),
        },
        "feature_attribution": attribution,
        # Updated with real FAISS results by 04_rag_engine.py
        "rag_summary": {
            "n_scenarios": 0,
            "avg_rank_shift": 0.0,
            "nlp_top1_target_rate": 0.0,
            "fusion_top1_target_rate": 0.0,
            "ndcg_at_5_nlp": 0.0,
            "ndcg_at_5_fusion": 0.0,
        },
    }

    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[03_train_dl] Exported benchmark metrics -> {OUT_METRICS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
