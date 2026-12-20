"""PyTorch Static NLP MLP and Behavioral-Fusion Dual-Branch Net (Milestone C)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class StaticNLPMLP(nn.Module):
    """Model A: Baseline MLP trained only on HF bio embeddings + static profile scalars."""

    def __init__(self, text_dim: int, static_dim: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        in_dim = text_dim + static_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_text: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x_text, x_static], dim=-1)
        return self.net(x).squeeze(-1)


class BehavioralFusionNet(nn.Module):
    """Model B: Dual-Branch PyTorch Net with Cross-Feature Attention & Residual Gating."""

    def __init__(
        self,
        text_dim: int,
        static_dim: int,
        behav_dim: int,
        d_model: int = 128,
        num_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim + static_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.behav_branch = nn.Sequential(
            nn.Linear(behav_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.fused_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        x_text: torch.Tensor,
        x_static: torch.Tensor,
        x_behav: torch.Tensor,
    ) -> torch.Tensor:
        h_text = self.text_branch(torch.cat([x_text, x_static], dim=-1))
        h_behav = self.behav_branch(x_behav)

        # Two-token sequence: [text_token, behavioral_token]
        tokens = torch.stack([h_text, h_behav], dim=1)
        attn_out, _ = self.cross_attn(tokens, tokens, tokens, need_weights=False)
        h_cross = attn_out.mean(dim=1)

        g = self.gate(torch.cat([h_text, h_behav], dim=-1))
        h_fused = self.fused_norm(g * h_cross + (1.0 - g) * h_text + h_behav)
        return self.head(h_fused).squeeze(-1)


@dataclass
class TrainResult:
    """Artifacts produced by training one PyTorch model."""

    model: nn.Module
    history: list[dict[str, Any]]
    test_probs: np.ndarray
    test_metrics: dict[str, float]
    calibration: list[dict[str, Any]]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and binned reliability data."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    calibration: list[dict[str, Any]] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            mean_pred = float(y_prob[mask].mean())
            frac_pos = float(y_true[mask].mean())
            ece += (count / max(n, 1)) * abs(frac_pos - mean_pred)
        else:
            mean_pred = (lo + hi) / 2.0
            frac_pos = 0.0
        calibration.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "mean_pred": round(mean_pred, 4),
                "frac_pos": round(frac_pos, 4),
                "count": count,
            }
        )
    return float(ece), calibration


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Compute ROC-AUC, PR-AUC, F1, Brier, ECE, and accuracy."""
    y_true_int = np.asarray(y_true, dtype=np.int64)
    y_prob_f = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob_f >= threshold).astype(np.int64)
    ece, calibration = compute_ece(y_true_int, y_prob_f, n_bins=5)
    roc = float(roc_auc_score(y_true_int, y_prob_f)) if len(np.unique(y_true_int)) > 1 else 0.5
    pr = float(average_precision_score(y_true_int, y_prob_f)) if len(np.unique(y_true_int)) > 1 else 0.0
    metrics = {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "f1": round(float(f1_score(y_true_int, y_pred, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true_int, y_prob_f)), 4),
        "ece": round(ece, 4),
        "accuracy": round(float((y_pred == y_true_int).mean()), 4),
    }
    return metrics, calibration


def train_static_model(
    x_text_train: np.ndarray,
    x_static_train: np.ndarray,
    y_train: np.ndarray,
    x_text_val: np.ndarray,
    x_static_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> TrainResult:
    """Train Model A (Static NLP Baseline MLP) with best-val-loss checkpoint selection."""
    seed_everything(seed)
    model = StaticNLPMLP(text_dim=x_text_train.shape[1], static_dim=x_static_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - pos_count)
    pos_weight = torch.tensor([max(neg_count / max(pos_count, 1.0), 1.0)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ds = TensorDataset(
        torch.tensor(x_text_train, dtype=torch.float32),
        torch.tensor(x_static_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    xt_val = torch.tensor(x_text_val, dtype=torch.float32)
    xs_val = torch.tensor(x_static_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for bt, bs, by in loader:
            optimizer.zero_grad()
            logits = model(bt, bs)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
            n_seen += len(by)

        model.eval()
        with torch.inference_mode():
            val_logits = model(xt_val, xs_val)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
        val_auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.5
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / max(n_seen, 1), 4),
                "val_loss": round(val_loss, 4),
                "val_roc_auc": round(val_auc, 4),
            }
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        test_probs = torch.sigmoid(model(xt_val, xs_val)).cpu().numpy()
    test_metrics, calibration = evaluate_predictions(y_val, test_probs)
    return TrainResult(
        model=model,
        history=history,
        test_probs=test_probs,
        test_metrics=test_metrics,
        calibration=calibration,
    )


def train_fusion_model(
    x_text_train: np.ndarray,
    x_static_train: np.ndarray,
    x_behav_train: np.ndarray,
    y_train: np.ndarray,
    x_text_val: np.ndarray,
    x_static_val: np.ndarray,
    x_behav_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> TrainResult:
    """Train Model B (Behavioral-Fusion Dual-Branch Net) with cross-attention & gating."""
    seed_everything(seed)
    model = BehavioralFusionNet(
        text_dim=x_text_train.shape[1],
        static_dim=x_static_train.shape[1],
        behav_dim=x_behav_train.shape[1],
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - pos_count)
    pos_weight = torch.tensor([max(neg_count / max(pos_count, 1.0), 1.0)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ds = TensorDataset(
        torch.tensor(x_text_train, dtype=torch.float32),
        torch.tensor(x_static_train, dtype=torch.float32),
        torch.tensor(x_behav_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    xt_val = torch.tensor(x_text_val, dtype=torch.float32)
    xs_val = torch.tensor(x_static_val, dtype=torch.float32)
    xb_val = torch.tensor(x_behav_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for bt, bs, bb, by in loader:
            optimizer.zero_grad()
            logits = model(bt, bs, bb)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
            n_seen += len(by)

        model.eval()
        with torch.inference_mode():
            val_logits = model(xt_val, xs_val, xb_val)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
        val_auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.5
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / max(n_seen, 1), 4),
                "val_loss": round(val_loss, 4),
                "val_roc_auc": round(val_auc, 4),
            }
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        test_probs = torch.sigmoid(model(xt_val, xs_val, xb_val)).cpu().numpy()
    test_metrics, calibration = evaluate_predictions(y_val, test_probs)
    return TrainResult(
        model=model,
        history=history,
        test_probs=test_probs,
        test_metrics=test_metrics,
        calibration=calibration,
    )


def compute_gradient_attribution(
    model: BehavioralFusionNet,
    x_text: np.ndarray,
    x_static: np.ndarray,
    x_behav: np.ndarray,
    static_names: list[str],
    behav_names: list[str],
) -> list[dict[str, Any]]:
    """Compute normalized Gradient x Input saliency grouped by feature and branch.

    Uses the L2-norm across the 384-d unit-normalized embedding so the text branch
    is not artificially inflated relative to unit-variance scalar features.
    """
    model.eval()
    xt = torch.tensor(x_text, dtype=torch.float32, requires_grad=True)
    xs = torch.tensor(x_static, dtype=torch.float32, requires_grad=True)
    xb = torch.tensor(x_behav, dtype=torch.float32, requires_grad=True)

    logits = model(xt, xs, xb)
    logits.sum().backward()

    if xt.grad is not None:
        text_imp = float((xt * xt.grad).sum(dim=1).abs().mean().item())
    else:
        text_imp = 0.0
    static_imp = (
        (xs * xs.grad).abs().mean(dim=0).detach().cpu().numpy()
        if xs.grad is not None
        else np.zeros(len(static_names))
    )
    behav_imp = (
        (xb * xb.grad).abs().mean(dim=0).detach().cpu().numpy()
        if xb.grad is not None
        else np.zeros(len(behav_names))
    )

    raw_items: list[tuple[str, str, float]] = [("HF Bio Embedding (384-d)", "text", text_imp)]
    for name, val in zip(static_names, static_imp, strict=True):
        branch = (
            "text"
            if name
            in {
                "has_bio",
                "bio_char_len",
                "bio_word_len",
                "sentiment_score",
                "sentiment_confidence",
                "intent_clarity",
            }
            else "static"
        )
        raw_items.append((name, branch, float(val)))
    for name, val in zip(behav_names, behav_imp, strict=True):
        raw_items.append((name, "behavioral", float(val)))

    total = sum(v for _, _, v in raw_items) or 1.0
    normalized = [
        {"feature": name, "branch": branch, "importance": round(val / total, 4)}
        for name, branch, val in raw_items
    ]
    normalized.sort(key=lambda item: item["importance"], reverse=True)
    return normalized
