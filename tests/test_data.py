"""Unit tests for Lovoo v3 merging, cleaning, and train-only target/scaler fitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from revealed.data import build_leakage_free_split, merge_and_clean_lovoo


def _make_mock_frames(n: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    ids = [f"raw_{i}" for i in range(n)]
    api = pd.DataFrame(
        {
            "userId": ids + ["raw_0", "sys_bot"],
            "age": list(rng.integers(19, 40, size=n)) + [22, 99],
            "city": ["Berlin"] * (n + 2),
            "freetext": [None] * (n + 2),
            "whazzup": [f"Love coffee {i}" if i % 3 else None for i in range(n)] + ["dup", "bot"],
            "flirtInterests_chat": list(rng.choice([True, False], size=n)) + [True, False],
            "flirtInterests_friends": list(rng.choice([True, False], size=n)) + [False, False],
            "flirtInterests_date": list(rng.choice([True, False], size=n)) + [True, False],
            "lang_count": [2] * (n + 2),
            "counts_pictures": [3] * (n + 2),
            "counts_profileVisits": list(rng.integers(10, 500, size=n)) + [5, 1],
            "counts_kisses": list(rng.integers(0, 80, size=n)) + [1, 0],
            "counts_fans": list(rng.integers(0, 10, size=n)) + [0, 0],
            "counts_details": [5] * (n + 2),
            "isOnline": list(rng.integers(0, 2, size=n)) + [1, 0],
            "isMobile": [1] * (n + 2),
            "isInfluencer": [0] * (n + 2),
            "isVip": [0] * (n + 2),
            "isFlirtstar": [0] * (n + 2),
            "isHighlighted": [0] * (n + 2),
            "isNew": [0] * (n + 2),
            "verified": list(rng.integers(0, 2, size=n)) + [0, 0],
            "lastOnlineTime": list(rng.integers(1428000000, 1430000000, size=n)) + [1428000000, 1428000000],
            "isSystemProfile": [None] * (n + 1) + [1.0],
        }
    )
    inst = pd.DataFrame(
        {
            "userId": ids[:15],
            "isVerified": [1] * 15,
            "lastOnlineTs": [1429500000] * 15,
            "connectedToFacebook": [1] * 15,
            "online": [1] * 15,
            "mobile": [1] * 15,
            "whazzup": ["inst bio"] * 15,
            "countDetails": [6] * 15,
            "counts_profileVisits": [100] * 15,
        }
    )
    return api, inst


def test_merge_dedup_and_remove_system_profile() -> None:
    api, inst = _make_mock_frames(20)
    df = merge_and_clean_lovoo(api, inst)
    assert len(df) == 20
    assert df["anon_id"].nunique() == 20
    assert df["anon_id"].str.startswith("u_").all()
    assert (df["recency_score"] >= 0.0).all() and (df["recency_score"] <= 1.0).all()
    # whazzup merged properly when freetext is null
    assert (df["freetext_clean"].str.len() > 0).sum() > 0


def test_leakage_free_split_shapes_and_scalers() -> None:
    api, inst = _make_mock_frames(40)
    df = merge_and_clean_lovoo(api, inst)
    nlp_feats = pd.DataFrame(
        {
            "has_bio": np.ones(len(df), dtype=np.float32),
            "bio_char_len": np.full(len(df), 12.0, dtype=np.float32),
            "bio_word_len": np.full(len(df), 3.0, dtype=np.float32),
            "sentiment_score": np.zeros(len(df), dtype=np.float32),
            "sentiment_confidence": np.full(len(df), 0.5, dtype=np.float32),
            "intent_clarity": np.full(len(df), 0.7, dtype=np.float32),
        }
    )
    out_df, split = build_leakage_free_split(df, nlp_feats, test_size=0.2, seed=42)
    assert len(split.train_idx) == 32
    assert len(split.test_idx) == 8
    assert set(split.train_idx).isdisjoint(set(split.test_idx))
    assert split.x_static_train.shape == (32, 12)
    assert split.x_behav_train.shape[0] == 32
    assert split.x_behav_noratio_train.shape[0] == 32
    assert "kisses_per_visit_log" in split.behav_names
    assert "kisses_per_visit_log" not in split.behav_noratio_names
    assert set(out_df["target"].unique()).issubset({0, 1})
