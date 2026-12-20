"""Lovoo v3 dataset loading, cleaning, and leakage-free splitting (Milestone A)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_KAGGLE_SLUG = "thedevastator/lovoo-v3-dating-app-user-profiles-and-statistics"
API_FILENAME = "lovoo_v3_users_api-results.csv"
INSTANCES_FILENAME = "lovoo_v3_users_instances.csv"

STATIC_PROFILE_COLUMNS: tuple[str, ...] = (
    "age",
    "flirtInterests_chat",
    "flirtInterests_friends",
    "flirtInterests_date",
    "lang_count",
    "counts_pictures",
)

# Full behavioral telemetry branch for Model B
BEHAVIORAL_FULL_COLUMNS: tuple[str, ...] = (
    "counts_fans_log",
    "isOnline",
    "isMobile",
    "recency_score",
    "isVerified",
    "isInfluencer",
    "isVip",
    "isFlirtstar",
    "isHighlighted",
    "isNew",
    "connectedToFacebook",
    "counts_details",
    "kisses_per_visit_log",
    "engagement_velocity_log",
)

# Strict ablation branch excluding kisses/visits ratio features used in target threshold
BEHAVIORAL_NO_RATIO_COLUMNS: tuple[str, ...] = (
    "counts_fans_log",
    "isOnline",
    "isMobile",
    "recency_score",
    "isVerified",
    "isVip",
    "isFlirtstar",
    "isHighlighted",
    "isNew",
    "connectedToFacebook",
    "counts_details",
)


@dataclass(frozen=True)
class DatasetSplit:
    """Train/test indices and train-only fitted feature matrices."""

    train_idx: np.ndarray
    test_idx: np.ndarray
    x_static_train: np.ndarray
    x_static_test: np.ndarray
    x_behav_train: np.ndarray
    x_behav_test: np.ndarray
    x_behav_noratio_train: np.ndarray
    x_behav_noratio_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    static_names: list[str]
    behav_names: list[str]
    behav_noratio_names: list[str]
    scaler_static: StandardScaler
    scaler_behav: StandardScaler
    scaler_behav_noratio: StandardScaler
    thresholds: dict[str, float]


def _to_binary_series(series: pd.Series) -> pd.Series:
    mapped = series.map(
        lambda v: 1
        if v is True or str(v).strip().lower() in {"1", "1.0", "true"}
        else 0
    )
    return mapped.astype(int)


def _clean_text_pair(freetext: pd.Series, whazzup: pd.Series) -> pd.Series:
    ft = freetext.fillna("").astype(str).str.strip()
    wz = whazzup.fillna("").astype(str).str.strip()
    combined: list[str] = []
    for a, b in zip(ft.tolist(), wz.tolist(), strict=True):
        if a and b and a.lower() != b.lower():
            combined.append(f"{a} — {b}")
        elif a:
            combined.append(a)
        else:
            combined.append(b)
    return pd.Series(combined, index=freetext.index, dtype="object")


def _bucket_city(city_series: pd.Series, top_n: int = 12) -> pd.Series:
    cleaned = city_series.fillna("Unspecified").astype(str).str.strip()
    cleaned = cleaned.replace("", "Unspecified")
    top_cities = set(cleaned.value_counts().head(top_n).index)
    return cleaned.where(cleaned.isin(top_cities), "Other Region")


def download_or_locate_lovoo(
    data_dir: Path,
    kaggle_slug: str = DEFAULT_KAGGLE_SLUG,
) -> tuple[Path, Path]:
    """Locate Lovoo v3 CSVs in data_dir, downloading via kagglehub if absent."""
    data_dir.mkdir(parents=True, exist_ok=True)
    api_path = data_dir / API_FILENAME
    inst_path = data_dir / INSTANCES_FILENAME
    if api_path.exists() and inst_path.exists():
        return api_path, inst_path

    import kagglehub

    downloaded_dir = Path(kagglehub.dataset_download(kaggle_slug))
    src_api = next(downloaded_dir.rglob(API_FILENAME), None)
    src_inst = next(downloaded_dir.rglob(INSTANCES_FILENAME), None)
    if src_api is None or src_inst is None:
        raise FileNotFoundError(
            f"Expected {API_FILENAME} and {INSTANCES_FILENAME} in {downloaded_dir}, "
            "but one or both were missing."
        )
    shutil.copy2(src_api, api_path)
    shutil.copy2(src_inst, inst_path)
    return api_path, inst_path


def merge_and_clean_lovoo(api_df: pd.DataFrame, inst_df: pd.DataFrame) -> pd.DataFrame:
    """Merge API and instances tables on userId, remove system profiles, and engineer base fields."""
    api = api_df.copy()
    inst = inst_df.copy()

    # Deduplicate on userId keeping richest observation (highest profile visits)
    if "counts_profileVisits" in api.columns:
        api = api.sort_values("counts_profileVisits", ascending=False)
    api = api.drop_duplicates(subset=["userId"], keep="first").reset_index(drop=True)

    if "counts_profileVisits" in inst.columns:
        inst = inst.sort_values("counts_profileVisits", ascending=False)
    inst = inst.drop_duplicates(subset=["userId"], keep="first").reset_index(drop=True)

    inst_keep = [
        c
        for c in (
            "userId",
            "isVerified",
            "lastOnlineTs",
            "connectedToFacebook",
            "online",
            "mobile",
            "whazzup",
            "countDetails",
        )
        if c in inst.columns
    ]
    merged = api.merge(inst[inst_keep], on="userId", how="left", suffixes=("", "_inst"))

    # Remove explicit system profiles
    if "isSystemProfile" in merged.columns:
        sys_flag = pd.to_numeric(merged["isSystemProfile"], errors="coerce").fillna(0)
        merged = merged.loc[sys_flag == 0].copy()

    merged = merged.reset_index(drop=True)

    # Anonymized identifier (never expose raw userId/name/pictureId in exported JSON)
    merged["anon_id"] = [f"u_{i + 1:04d}" for i in range(len(merged))]

    # Static profile fields
    merged["age"] = pd.to_numeric(merged["age"], errors="coerce").fillna(25).clip(18, 80)
    merged["flirtInterests_chat"] = _to_binary_series(merged["flirtInterests_chat"])
    merged["flirtInterests_friends"] = _to_binary_series(merged["flirtInterests_friends"])
    merged["flirtInterests_date"] = _to_binary_series(merged["flirtInterests_date"])
    merged["lang_count"] = pd.to_numeric(merged["lang_count"], errors="coerce").fillna(1).clip(0, 10)
    merged["counts_pictures"] = pd.to_numeric(merged["counts_pictures"], errors="coerce").fillna(0).clip(0, 100)
    merged["city_bucket"] = _bucket_city(merged["city"])

    # Combine freetext + whazzup status tagline (real Lovoo v3 has far richer coverage in whazzup)
    ft_col = merged["freetext"] if "freetext" in merged.columns else pd.Series("", index=merged.index)
    wz_api = merged["whazzup"] if "whazzup" in merged.columns else pd.Series("", index=merged.index)
    wz_inst = merged["whazzup_inst"] if "whazzup_inst" in merged.columns else pd.Series("", index=merged.index)
    wz_combined = wz_api.fillna("").astype(str).str.strip().where(
        wz_api.fillna("").astype(str).str.strip().str.len() > 0,
        wz_inst.fillna("").astype(str).str.strip(),
    )
    merged["freetext_clean"] = _clean_text_pair(ft_col, wz_combined)

    # Real behavioral telemetry
    visits = pd.to_numeric(merged["counts_profileVisits"], errors="coerce").fillna(0).clip(lower=0)
    kisses = pd.to_numeric(merged["counts_kisses"], errors="coerce").fillna(0).clip(lower=0)
    fans = pd.to_numeric(merged["counts_fans"], errors="coerce").fillna(0).clip(lower=0)
    merged["counts_profileVisits"] = visits
    merged["counts_kisses"] = kisses
    merged["counts_fans"] = fans
    merged["kisses_per_visit"] = kisses / np.maximum(visits, 1.0)
    merged["kisses_per_visit_log"] = np.log1p(merged["kisses_per_visit"] * 100.0)
    merged["counts_fans_log"] = np.log1p(fans)

    # Binary behavioral signals with instances fallback where helpful
    online_raw = merged["isOnline"].fillna(merged.get("online", 0))
    mobile_raw = merged["isMobile"].fillna(merged.get("mobile", 0))
    verified_raw = merged["verified"].fillna(merged.get("isVerified", 0))
    merged["isOnline"] = _to_binary_series(online_raw)
    merged["isMobile"] = _to_binary_series(mobile_raw)
    merged["isVerified"] = _to_binary_series(verified_raw)
    merged["isInfluencer"] = _to_binary_series(merged.get("isInfluencer", pd.Series(0, index=merged.index)))
    merged["isVip"] = _to_binary_series(merged.get("isVip", pd.Series(0, index=merged.index)))
    merged["isFlirtstar"] = _to_binary_series(merged.get("isFlirtstar", pd.Series(0, index=merged.index)))
    merged["isHighlighted"] = _to_binary_series(merged.get("isHighlighted", pd.Series(0, index=merged.index)))
    merged["isNew"] = _to_binary_series(merged.get("isNew", pd.Series(0, index=merged.index)))
    merged["connectedToFacebook"] = _to_binary_series(
        merged.get("connectedToFacebook", pd.Series(0, index=merged.index))
    )
    details_raw = merged.get("counts_details", pd.Series(0, index=merged.index))
    if "countDetails" in merged.columns:
        details_raw = details_raw.fillna(merged["countDetails"])
    merged["counts_details"] = pd.to_numeric(details_raw, errors="coerce").fillna(0).clip(0, 100)

    # Activity recency from lastOnlineTime / lastOnlineTs
    ts_api = pd.to_numeric(merged.get("lastOnlineTime", pd.Series(np.nan, index=merged.index)), errors="coerce")
    ts_inst = pd.to_numeric(merged.get("lastOnlineTs", pd.Series(np.nan, index=merged.index)), errors="coerce")
    ts = ts_api.fillna(ts_inst)
    ts_median = float(ts.median()) if ts.notna().any() else 0.0
    ts = ts.fillna(ts_median)
    ts_max = float(ts.max())
    hours_ago = np.maximum((ts_max - ts) / 3600.0, 0.0)
    # Smooth monotone decay: 0h -> 1.0, older -> closer to 0.0
    merged["hours_since_online"] = hours_ago
    merged["recency_score"] = 1.0 / (1.0 + np.log1p(hours_ago) / 4.0)

    # Engagement velocity proxy: kisses per active recency-weighted visit
    merged["engagement_velocity_log"] = np.log1p(merged["counts_kisses"] / (1.0 + np.log1p(hours_ago)))

    # Stated intent bucket for telemetry explorer
    def _intent_bucket(row: Any) -> str:
        c = int(row.flirtInterests_chat)
        f = int(row.flirtInterests_friends)
        d = int(row.flirtInterests_date)
        total = c + f + d
        if total == 0:
            return "none"
        if total >= 2:
            return "multi"
        if d == 1:
            return "date"
        if f == 1:
            return "friends"
        return "chat"

    merged["intent_bucket"] = [_intent_bucket(r) for r in merged.itertuples(index=False)]

    # Placeholder column replaced by train-split-calibrated target in build_stratified_split
    merged["target"] = 0
    return merged


def assign_target_from_train_stats(
    df: pd.DataFrame,
    train_idx: np.ndarray,
) -> tuple[pd.Series, dict[str, float]]:
    """Compute binary high-intent target calibrated strictly on training indices."""
    train_df = df.iloc[train_idx]
    kpv_q75 = float(train_df["kisses_per_visit"].quantile(0.75))
    kpv_q50 = float(train_df["kisses_per_visit"].quantile(0.50))
    rec_med = float(train_df["recency_score"].median())

    high_conv = df["kisses_per_visit"] >= kpv_q75
    aligned_active = (
        (df["kisses_per_visit"] >= kpv_q50)
        & (df["flirtInterests_date"] == 1)
        & (df["recency_score"] >= rec_med)
    )
    target = (high_conv | aligned_active).astype(int)
    thresholds = {
        "kpv_q75_train": round(kpv_q75, 6),
        "kpv_q50_train": round(kpv_q50, 6),
        "recency_median_train": round(rec_med, 6),
    }
    return target, thresholds


def load_and_prepare_lovoo(
    data_dir: Path,
    kaggle_slug: str = DEFAULT_KAGGLE_SLUG,
) -> pd.DataFrame:
    """Download/locate Lovoo v3 CSVs, merge, clean, and return prepared DataFrame."""
    api_path, inst_path = download_or_locate_lovoo(data_dir=data_dir, kaggle_slug=kaggle_slug)
    api_df = pd.read_csv(api_path)
    inst_df = pd.read_csv(inst_path)
    return merge_and_clean_lovoo(api_df, inst_df)


def build_leakage_free_split(
    df: pd.DataFrame,
    nlp_features: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, DatasetSplit]:
    """Perform stratified 80/20 split and fit all thresholds & scalers strictly on train."""
    indices = np.arange(len(df))
    # First-pass coarse quantile stratification to split before fitting exact train thresholds
    coarse_q = pd.qcut(df["kisses_per_visit"].rank(method="first"), q=4, labels=False)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=coarse_q,
    )
    target, thresholds = assign_target_from_train_stats(df, train_idx)
    out_df = df.copy()
    out_df["target"] = target

    # Static + NLP scalar features
    static_df = pd.concat(
        [out_df[list(STATIC_PROFILE_COLUMNS)].reset_index(drop=True), nlp_features.reset_index(drop=True)],
        axis=1,
    )
    behav_df = out_df[list(BEHAVIORAL_FULL_COLUMNS)].reset_index(drop=True)
    behav_nr_df = out_df[list(BEHAVIORAL_NO_RATIO_COLUMNS)].reset_index(drop=True)

    scaler_static = StandardScaler().fit(static_df.iloc[train_idx].to_numpy(dtype=np.float32))
    scaler_behav = StandardScaler().fit(behav_df.iloc[train_idx].to_numpy(dtype=np.float32))
    scaler_behav_nr = StandardScaler().fit(behav_nr_df.iloc[train_idx].to_numpy(dtype=np.float32))

    split = DatasetSplit(
        train_idx=train_idx,
        test_idx=test_idx,
        x_static_train=scaler_static.transform(static_df.iloc[train_idx].to_numpy(dtype=np.float32)).astype(np.float32),
        x_static_test=scaler_static.transform(static_df.iloc[test_idx].to_numpy(dtype=np.float32)).astype(np.float32),
        x_behav_train=scaler_behav.transform(behav_df.iloc[train_idx].to_numpy(dtype=np.float32)).astype(np.float32),
        x_behav_test=scaler_behav.transform(behav_df.iloc[test_idx].to_numpy(dtype=np.float32)).astype(np.float32),
        x_behav_noratio_train=scaler_behav_nr.transform(behav_nr_df.iloc[train_idx].to_numpy(dtype=np.float32)).astype(np.float32),
        x_behav_noratio_test=scaler_behav_nr.transform(behav_nr_df.iloc[test_idx].to_numpy(dtype=np.float32)).astype(np.float32),
        y_train=target.iloc[train_idx].to_numpy(dtype=np.float32),
        y_test=target.iloc[test_idx].to_numpy(dtype=np.float32),
        static_names=list(static_df.columns),
        behav_names=list(behav_df.columns),
        behav_noratio_names=list(behav_nr_df.columns),
        scaler_static=scaler_static,
        scaler_behav=scaler_behav,
        scaler_behav_noratio=scaler_behav_nr,
        thresholds=thresholds,
    )
    return out_df, split


def build_telemetry_explorer(df: pd.DataFrame, sentiment_scores: np.ndarray, seed: int = 42) -> dict[str, Any]:
    """Summarize stated-vs-revealed behavioral telemetry for the interactive frontend."""
    tmp = df.copy()
    tmp["sentiment"] = np.asarray(sentiment_scores, dtype=np.float32)
    tmp["bio_words"] = tmp["freetext_clean"].fillna("").astype(str).str.split().str.len()
    tmp["has_bio"] = tmp["freetext_clean"].fillna("").astype(str).str.strip().str.len() > 0

    by_intent: list[dict[str, Any]] = []
    for intent in ("date", "friends", "chat", "multi", "none"):
        sub = tmp.loc[tmp["intent_bucket"] == intent]
        if sub.empty:
            continue
        by_intent.append(
            {
                "intent": intent,
                "count": int(len(sub)),
                "avg_kisses_per_visit": round(float(sub["kisses_per_visit"].mean()), 4),
                "high_intent_rate": round(float(sub["target"].mean()), 4),
                "avg_sentiment": round(float(sub["sentiment"].mean()), 4),
                "online_rate": round(float(sub["isOnline"].mean()), 4),
            }
        )

    def _sent_bucket(row: Any) -> str:
        if not row.has_bio:
            return "Empty Bio"
        if row.sentiment >= 0.25:
            return "Positive"
        if row.sentiment <= -0.25:
            return "Negative"
        return "Neutral"

    tmp["sentiment_bucket"] = [_sent_bucket(r) for r in tmp.itertuples(index=False)]
    sent_buckets: list[dict[str, Any]] = []
    for bucket in ("Positive", "Neutral", "Negative", "Empty Bio"):
        sub = tmp.loc[tmp["sentiment_bucket"] == bucket]
        if sub.empty:
            continue
        sent_buckets.append(
            {
                "bucket": bucket,
                "count": int(len(sub)),
                "avg_kisses_per_visit": round(float(sub["kisses_per_visit"].mean()), 4),
                "high_intent_rate": round(float(sub["target"].mean()), 4),
                "avg_bio_words": round(float(sub["bio_words"].mean()), 2),
            }
        )

    rng = np.random.default_rng(seed)
    sample_n = min(len(tmp), 260)
    pick = rng.choice(len(tmp), size=sample_n, replace=False)
    scatter_sample: list[dict[str, Any]] = []
    # Winsorize display y-axis at 99th percentile so extreme outliers don't flatten the plot
    kpv_cap = float(tmp["kisses_per_visit"].quantile(0.99))
    for i in pick:
        r = tmp.iloc[int(i)]
        scatter_sample.append(
            {
                "id": str(r["anon_id"]),
                "sentiment": round(float(r["sentiment"]), 3),
                "bio_words": int(r["bio_words"]),
                "kisses_per_visit": round(float(min(r["kisses_per_visit"], kpv_cap)), 4),
                "recency_score": round(float(r["recency_score"]), 3),
                "intent": str(r["intent_bucket"]),
                "target": int(r["target"]),
            }
        )

    return {
        "by_stated_intent": by_intent,
        "sentiment_buckets": sent_buckets,
        "scatter_sample": scatter_sample,
    }
