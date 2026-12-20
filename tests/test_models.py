"""Unit tests for PyTorch Static NLP MLP and Behavioral-Fusion Dual-Branch Net."""

from __future__ import annotations

import numpy as np
import torch

from revealed.models import (
    BehavioralFusionNet,
    StaticNLPMLP,
    compute_gradient_attribution,
    evaluate_predictions,
    seed_everything,
)


def test_static_mlp_forward_shape() -> None:
    seed_everything(42)
    model = StaticNLPMLP(text_dim=32, static_dim=6, hidden_dim=32)
    out = model(torch.randn(8, 32), torch.randn(8, 6))
    assert out.shape == (8,)
    assert torch.isfinite(out).all()


def test_behavioral_fusion_forward_and_attribution() -> None:
    seed_everything(42)
    model = BehavioralFusionNet(text_dim=32, static_dim=6, behav_dim=5, d_model=32, num_heads=4)
    xt = torch.randn(10, 32)
    xs = torch.randn(10, 6)
    xb = torch.randn(10, 5)
    out = model(xt, xs, xb)
    assert out.shape == (10,)
    assert torch.isfinite(out).all()

    attrs = compute_gradient_attribution(
        model,
        xt.numpy(),
        xs.numpy(),
        xb.numpy(),
        static_names=["age", "has_bio", "bio_char_len", "bio_word_len", "sentiment_score", "intent_clarity"],
        behav_names=["fans", "isOnline", "isMobile", "recency_score", "isVerified"],
    )
    assert len(attrs) == 1 + 6 + 5
    total = sum(a["importance"] for a in attrs)
    assert 0.95 <= total <= 1.05


def test_evaluate_predictions_metrics() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
    metrics, cal = evaluate_predictions(y_true, y_prob)
    assert metrics["roc_auc"] == 1.0
    assert metrics["f1"] == 1.0
    assert len(cal) == 5
