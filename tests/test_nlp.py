"""Unit tests for NLP text assembly, intent clarity, and sentiment normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from revealed.nlp import (
    _normalize_sentiment_output,
    build_profile_text,
    compute_text_scalar_features,
)


def test_build_profile_text_and_empty_bio() -> None:
    df = pd.DataFrame(
        {
            "flirtInterests_date": [1, 0],
            "flirtInterests_friends": [0, 1],
            "flirtInterests_chat": [0, 0],
            "freetext_clean": ["Coffee lover and runner", ""],
        }
    )
    texts = build_profile_text(df)
    assert "dating" in texts[0] and "Coffee lover" in texts[0]
    assert "friends" in texts[1] and "(none provided)" in texts[1]


def test_text_scalar_features_zero_out_empty_bio_sentiment() -> None:
    df = pd.DataFrame(
        {
            "flirtInterests_date": [1, 0],
            "flirtInterests_friends": [0, 1],
            "flirtInterests_chat": [0, 1],
            "freetext_clean": ["Great energy!", "   "],
        }
    )
    feats = compute_text_scalar_features(
        df,
        sentiment_scores=np.array([0.92, -0.85], dtype=np.float32),
        sentiment_confs=np.array([0.92, 0.85], dtype=np.float32),
    )
    assert feats.loc[0, "has_bio"] == 1.0
    assert feats.loc[0, "sentiment_score"] == pytest_approx(0.92)
    assert feats.loc[1, "has_bio"] == 0.0
    assert feats.loc[1, "sentiment_score"] == 0.0
    assert feats.loc[1, "sentiment_confidence"] == 0.0


def pytest_approx(val: float) -> float:
    import pytest

    return pytest.approx(val, rel=1e-4)


def test_normalize_sentiment_labels() -> None:
    s_pos, c_pos = _normalize_sentiment_output("POSITIVE", 0.91)
    assert s_pos > 0 and c_pos == pytest_approx(0.91)
    s_neg, c_neg = _normalize_sentiment_output("NEGATIVE", 0.88)
    assert s_neg < 0 and c_neg == pytest_approx(0.88)
    s_neu, c_neu = _normalize_sentiment_output("neutral", 0.7)
    assert s_neu == 0.0 and c_neu == pytest_approx(0.7)
