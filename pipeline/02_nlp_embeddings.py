"""Thin CLI runner for Milestone B: extract Hugging Face embeddings and sentiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from revealed.nlp import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SENTIMENT_MODEL,
    extract_nlp_artifacts,
    save_nlp_artifacts,
)

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
CACHE_DIR = ROOT / ".cache" / "huggingface"


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract HF embeddings & bio sentiment.")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--sentiment-model", default=DEFAULT_SENTIMENT_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    df_path = ARTIFACTS_DIR / "lovoo_prepared.csv"
    if not df_path.exists():
        raise FileNotFoundError(f"Missing {df_path}. Run pipeline/01_load_data.py first.")

    df = pd.read_csv(df_path)
    df["freetext_clean"] = df["freetext_clean"].fillna("").astype(str)

    print(f"[02_nlp_embeddings] Running {args.embedding_model} + {args.sentiment_model} on {len(df)} profiles...")
    artifacts = extract_nlp_artifacts(
        df=df,
        embedding_model=args.embedding_model,
        sentiment_model=args.sentiment_model,
        batch_size=args.batch_size,
        cache_dir=CACHE_DIR,
    )
    save_nlp_artifacts(artifacts, ARTIFACTS_DIR)
    print(
        f"[02_nlp_embeddings] Saved embeddings {artifacts.embeddings.shape} and "
        f"features {artifacts.features.shape} -> {ARTIFACTS_DIR}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
