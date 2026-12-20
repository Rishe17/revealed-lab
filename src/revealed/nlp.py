"""Hugging Face bio embeddings and sentiment polarity extraction (Milestone B)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"

NLP_SCALAR_COLUMNS: tuple[str, ...] = (
    "has_bio",
    "bio_char_len",
    "bio_word_len",
    "sentiment_score",
    "sentiment_confidence",
    "intent_clarity",
)


@dataclass(frozen=True)
class NLPArtifacts:
    """Outputs of the Hugging Face NLP feature extraction stage."""

    embeddings: np.ndarray
    features: pd.DataFrame
    embedding_model: str
    sentiment_model: str


def build_profile_text(df: pd.DataFrame) -> list[str]:
    """Combine stated flirt interests and free-text bio into embedding input strings."""
    texts: list[str] = []
    for row in df.itertuples(index=False):
        intents: list[str] = []
        if getattr(row, "flirtInterests_date", 0) == 1:
            intents.append("dating")
        if getattr(row, "flirtInterests_friends", 0) == 1:
            intents.append("friends")
        if getattr(row, "flirtInterests_chat", 0) == 1:
            intents.append("chat")
        intent_str = ", ".join(intents) if intents else "unspecified"
        bio = str(getattr(row, "freetext_clean", "") or "").strip()
        if bio:
            texts.append(f"Stated intent: {intent_str}. Bio: {bio}")
        else:
            texts.append(f"Stated intent: {intent_str}. Bio: (none provided)")
    return texts


def compute_intent_clarity(df: pd.DataFrame) -> np.ndarray:
    """Score specificity of stated intent flags + bio length cue in [0, 1]."""
    n_flags = (
        df["flirtInterests_chat"].astype(np.float32)
        + df["flirtInterests_friends"].astype(np.float32)
        + df["flirtInterests_date"].astype(np.float32)
    ).to_numpy()
    # Specificity is highest when 1 clear intent is chosen, moderate for 2, lower for 0 or all 3
    flag_score = np.where(
        n_flags == 1,
        1.0,
        np.where(n_flags == 2, 0.7, np.where(n_flags == 3, 0.45, 0.2)),
    )
    bio_words = df["freetext_clean"].fillna("").astype(str).str.split().str.len().to_numpy()
    bio_cue = np.clip(bio_words / 25.0, 0.0, 1.0)
    return (0.6 * flag_score + 0.4 * bio_cue).astype(np.float32)


def _normalize_sentiment_output(label: str, score: float) -> tuple[float, float]:
    """Map HF sentiment pipeline label+probability into (signed_polarity, confidence)."""
    lbl = label.upper()
    conf = float(np.clip(score, 0.0, 1.0))
    if "NEG" in lbl or lbl == "LABEL_0":
        return -conf, conf
    if "POS" in lbl or lbl == "LABEL_2" or (lbl == "LABEL_1" and "SST" in lbl):
        return conf, conf
    if "NEU" in lbl or lbl == "LABEL_1":
        return 0.0, conf
    return 0.0, conf


def compute_text_scalar_features(
    df: pd.DataFrame,
    sentiment_scores: np.ndarray,
    sentiment_confs: np.ndarray,
) -> pd.DataFrame:
    """Assemble deterministic NLP scalar features aligned row-for-row with df."""
    bios = df["freetext_clean"].fillna("").astype(str).str.strip()
    has_bio = (bios.str.len() > 0).astype(np.float32).to_numpy()
    char_len = bios.str.len().astype(np.float32).to_numpy()
    word_len = bios.str.split().str.len().astype(np.float32).to_numpy()
    intent_clarity = compute_intent_clarity(df)

    # Empty bios carry neutral sentiment and zero expressiveness confidence
    sent_score = np.where(has_bio > 0, sentiment_scores, 0.0).astype(np.float32)
    sent_conf = np.where(has_bio > 0, sentiment_confs, 0.0).astype(np.float32)

    return pd.DataFrame(
        {
            "has_bio": has_bio,
            "bio_char_len": char_len,
            "bio_word_len": word_len,
            "sentiment_score": sent_score,
            "sentiment_confidence": sent_conf,
            "intent_clarity": intent_clarity,
        },
        index=df.index,
    )


def encode_embeddings(
    texts: list[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 64,
    cache_dir: Path | None = None,
) -> np.ndarray:
    """Encode texts with SentenceTransformers and return L2-normalized float32 matrix."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from sentence_transformers import SentenceTransformer

    kwargs = {"cache_folder": str(cache_dir)} if cache_dir is not None else {}
    model = SentenceTransformer(model_name, device="cpu", **kwargs)
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(emb, dtype=np.float32)


def score_bio_sentiment(
    bios: list[str],
    model_name: str = DEFAULT_SENTIMENT_MODEL,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CPU-friendly batched HF sentiment pipeline on non-empty bios."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import torch
    from transformers import pipeline

    n = len(bios)
    scores = np.zeros(n, dtype=np.float32)
    confs = np.zeros(n, dtype=np.float32)

    non_empty_indices = [i for i, b in enumerate(bios) if b.strip()]
    if not non_empty_indices:
        return scores, confs

    non_empty_texts = [bios[i].strip()[:512] for i in non_empty_indices]
    clf = pipeline(
        "sentiment-analysis",
        model=model_name,
        tokenizer=model_name,
        device=-1,
        truncation=True,
        max_length=128,
    )
    with torch.inference_mode():
        outputs = clf(non_empty_texts, batch_size=batch_size)

    for idx, out in zip(non_empty_indices, outputs, strict=True):
        s_val, c_val = _normalize_sentiment_output(str(out["label"]), float(out["score"]))
        scores[idx] = s_val
        confs[idx] = c_val
    return scores, confs


def extract_nlp_artifacts(
    df: pd.DataFrame,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    sentiment_model: str = DEFAULT_SENTIMENT_MODEL,
    batch_size: int = 64,
    cache_dir: Path | None = None,
) -> NLPArtifacts:
    """Run full HF embedding + sentiment extraction for a prepared Lovoo dataframe."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_dir))

    profile_texts = build_profile_text(df)
    embeddings = encode_embeddings(
        profile_texts,
        model_name=embedding_model,
        batch_size=batch_size,
        cache_dir=cache_dir,
    )
    raw_bios = df["freetext_clean"].fillna("").astype(str).tolist()
    sent_scores, sent_confs = score_bio_sentiment(
        raw_bios,
        model_name=sentiment_model,
        batch_size=batch_size,
    )
    features = compute_text_scalar_features(df, sent_scores, sent_confs)
    return NLPArtifacts(
        embeddings=embeddings,
        features=features,
        embedding_model=embedding_model,
        sentiment_model=sentiment_model,
    )


def save_nlp_artifacts(artifacts: NLPArtifacts, out_dir: Path) -> None:
    """Persist NLP embeddings and scalar features inside gitignored artifacts/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", artifacts.embeddings)
    artifacts.features.to_csv(out_dir / "nlp_features.csv", index=False)


def load_nlp_artifacts(
    out_dir: Path,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    sentiment_model: str = DEFAULT_SENTIMENT_MODEL,
) -> NLPArtifacts:
    """Load cached NLP embeddings and scalar features from disk."""
    embeddings = np.load(out_dir / "embeddings.npy")
    features = pd.read_csv(out_dir / "nlp_features.csv")
    return NLPArtifacts(
        embeddings=embeddings,
        features=features,
        embedding_model=embedding_model,
        sentiment_model=sentiment_model,
    )
