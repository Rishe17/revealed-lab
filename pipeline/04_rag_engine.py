"""Thin CLI runner for Milestone D: build FAISS index and export RAG scenarios."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from revealed.nlp import load_nlp_artifacts
from revealed.rag import generate_rag_scenarios
from revealed.schemas import validate_metrics_payload, validate_scenarios_payload

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
OUT_METRICS = ROOT / "web" / "public" / "data" / "metrics.json"
OUT_SCENARIOS = ROOT / "web" / "public" / "data" / "scenarios.json"
SEED = 42


def main() -> int:
    df = pd.read_csv(ARTIFACTS_DIR / "lovoo_scored.csv")
    df["freetext_clean"] = df["freetext_clean"].fillna("").astype(str)
    nlp = load_nlp_artifacts(ARTIFACTS_DIR)
    behavior_scores = np.load(ARTIFACTS_DIR / "behavior_scores.npy")

    scenarios_payload, rag_summary = generate_rag_scenarios(
        df=df,
        embeddings=nlp.embeddings,
        behavior_scores=behavior_scores,
        sentiment_scores=nlp.features["sentiment_score"].to_numpy(),
        n_scenarios=50,
        top_k=10,
        seed=SEED,
    )
    validate_scenarios_payload(scenarios_payload)

    OUT_SCENARIOS.parent.mkdir(parents=True, exist_ok=True)
    OUT_SCENARIOS.write_text(json.dumps(scenarios_payload, indent=2), encoding="utf-8")

    metrics_payload = json.loads(OUT_METRICS.read_text(encoding="utf-8"))
    metrics_payload["rag_summary"] = rag_summary
    validate_metrics_payload(metrics_payload)
    OUT_METRICS.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"[04_rag_engine] Exported {len(scenarios_payload['scenarios'])} RAG scenarios -> {OUT_SCENARIOS}")
    print(f"[04_rag_engine] RAG summary: {rag_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
