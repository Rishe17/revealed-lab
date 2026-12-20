"""Thin CLI runner for Milestone A: load and prepare Lovoo v3 data."""

from __future__ import annotations

from pathlib import Path

from revealed.data import load_and_prepare_lovoo

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"


def main() -> int:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_prepare_lovoo(data_dir=DATA_DIR)
    out_path = ARTIFACTS_DIR / "lovoo_prepared.csv"
    df.to_csv(out_path, index=False)

    has_bio = int((df["freetext_clean"].fillna("").astype(str).str.strip().str.len() > 0).sum())
    print(f"[01_load_data] Prepared {len(df)} unique non-system Lovoo v3 users -> {out_path}")
    print(
        f"[01_load_data] Non-empty bio (freetext+whazzup): {has_bio}/{len(df)} "
        f"({100.0 * has_bio / len(df):.1f}%) | "
        f"median kisses/visit: {df['kisses_per_visit'].median():.4f} | "
        f"verified: {int(df['isVerified'].sum())} | online: {int(df['isOnline'].sum())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
