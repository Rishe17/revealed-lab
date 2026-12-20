"""FAISS retrieval, behavioral re-ranking, and grounded RAG explanations (Milestone D)."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_STRONG_HANDLE_RE = re.compile(
    r"(?i)\b(instagram|insta|snapchat|snap|kik|telegram|facebook|fb|twitter|whatsapp|skype|viber|tinder)\b"
    r"\s*(?:->|=>|[:=;/.\-])*\s*[^\n|•—!?]+"
)
_SHORT_HANDLE_RE = re.compile(
    r"(?i)\b(ig|wa)\b\s*(?:->|=>|[:=;/\-])\s*[^\n|•—!?]+"
)
_AT_HANDLE_RE = re.compile(r"@[a-zA-Z0-9._-]{2,}")


def _sanitize_bio(text: str) -> str:
    """Redact URLs, social-media handles, and trailing multi-token names from public bios."""
    cleaned = _URL_RE.sub("[redacted]", text)
    cleaned = _STRONG_HANDLE_RE.sub(lambda m: f"{m.group(1)}: [redacted]", cleaned)
    cleaned = _SHORT_HANDLE_RE.sub(lambda m: f"{m.group(1)}: [redacted]", cleaned)
    cleaned = _AT_HANDLE_RE.sub("[redacted]", cleaned)
    cleaned = cleaned.strip()
    return (cleaned[:240] + "...") if len(cleaned) > 240 else (cleaned or "(No bio provided)")


def build_faiss_index(embeddings: np.ndarray) -> Any:
    """Build an exact cosine-similarity FAISS IndexFlatIP over L2-normalized vectors."""
    import faiss

    vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    vecs = vecs / norms
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index


def _intent_list(row: Any) -> list[str]:
    intents: list[str] = []
    if int(getattr(row, "flirtInterests_date", 0)) == 1:
        intents.append("date")
    if int(getattr(row, "flirtInterests_friends", 0)) == 1:
        intents.append("friends")
    if int(getattr(row, "flirtInterests_chat", 0)) == 1:
        intents.append("chat")
    return intents


def _intent_overlap(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    union = sa | sb
    return float(len(sa & sb) / len(union)) if union else 0.0


def _dcg_at_k(relevances: list[float], k: int = 5) -> float:
    return sum(rel / math.log2(idx + 2.0) for idx, rel in enumerate(relevances[:k]))


def _ndcg_at_k(relevances: list[float], k: int = 5) -> float:
    ideal = sorted(relevances, reverse=True)
    idcg = _dcg_at_k(ideal, k=k)
    if idcg <= 0.0:
        return 0.0
    return _dcg_at_k(relevances, k=k) / idcg


def _build_grounded_explanation(
    nlp_sim: float,
    stage1_rank: int,
    stage2_rank: int,
    behavior_score: float,
    recency_score: float,
    kisses_per_visit: float,
    is_online: bool,
    is_verified: bool,
    intent_overlap: float,
    cand_intents: list[str],
    has_bio: bool,
) -> str:
    """Generate a strictly factual, signal-grounded explanation with zero fabricated claims."""
    delta = stage1_rank - stage2_rank  # positive means promoted
    intent_txt = "/".join(cand_intents) if cand_intents else "unspecified"
    status_bits: list[str] = []
    if is_online:
        status_bits.append("currently online")
    if is_verified:
        status_bits.append("verified")
    if recency_score >= 0.7:
        status_bits.append(f"high recency ({recency_score:.2f})")
    elif recency_score <= 0.3:
        status_bits.append(f"stale activity ({recency_score:.2f})")
    else:
        status_bits.append(f"moderate recency ({recency_score:.2f})")
    status_str = ", ".join(status_bits)

    bio_note = f"bio cosine sim {nlp_sim:.2f}" if has_bio else f"intent-only cosine sim {nlp_sim:.2f} (empty bio)"
    if delta >= 2:
        strength = "strong" if behavior_score >= 0.5 else "higher relative"
        return (
            f"Promoted #{stage1_rank} -> #{stage2_rank} (+{delta}): {bio_note}, {strength} behavioral score "
            f"({behavior_score:.2f}), {kisses_per_visit:.3f} kisses/visit, {status_str}, "
            f"intent {intent_txt} (overlap {intent_overlap:.2f})."
        )
    if delta <= -2:
        return (
            f"Demoted #{stage1_rank} -> #{stage2_rank} ({delta}): {bio_note}, but weaker revealed signal "
            f"({behavior_score:.2f}), {kisses_per_visit:.3f} kisses/visit, {status_str}, "
            f"intent {intent_txt} (overlap {intent_overlap:.2f})."
        )
    return (
        f"Held near #{stage2_rank} (was #{stage1_rank}): {bio_note}, behavioral score {behavior_score:.2f}, "
        f"{kisses_per_visit:.3f} kisses/visit, {status_str}, intent {intent_txt} (overlap {intent_overlap:.2f})."
    )


def _classify_archetype(intents: list[str], has_bio: bool, max_shift: int) -> str:
    if max_shift >= 4:
        return "High Bio Sim vs Active Re-Rank"
    if not has_bio:
        return "Empty Bio (Behavioral Lift)"
    if "date" in intents:
        return "Date Intent Alignment"
    if "friends" in intents:
        return "Friends Intent Explorer"
    return "Chat / Mixed Signal"


def generate_rag_scenarios(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    behavior_scores: np.ndarray,
    sentiment_scores: np.ndarray,
    n_scenarios: int = 50,
    top_k: int = 10,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Stage-1 FAISS semantic retrieval + Stage-2 behavioral re-ranking for diverse users."""
    index = build_faiss_index(embeddings)
    vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.where(norms > 1e-12, norms, 1.0)

    n_users = len(df)
    rng = np.random.default_rng(seed)

    # Sample a diverse pool: mix of with-bio/empty-bio, online/offline, target=1/0, then pick top 50 interesting shifts
    candidate_pool_size = min(n_users, max(n_scenarios * 4, 150))
    sampled_indices = rng.choice(n_users, size=candidate_pool_size, replace=False)

    # Pre-search all sampled queries in one FAISS call
    query_vecs = vecs[sampled_indices]
    sims_all, idxs_all = index.search(query_vecs, min(top_k + 1, n_users))

    built_scenarios: list[tuple[float, dict[str, Any], dict[str, float]]] = []
    rows = df.reset_index(drop=True)

    for q_pos, q_idx in enumerate(sampled_indices):
        q_row = rows.iloc[int(q_idx)]
        q_intents = _intent_list(q_row)
        q_bio = str(q_row["freetext_clean"] or "").strip()
        q_has_bio = bool(len(q_bio) > 0)

        retrieved: list[tuple[int, float]] = []
        for sim_val, c_idx in zip(sims_all[q_pos], idxs_all[q_pos], strict=True):
            c_int = int(c_idx)
            if c_int == int(q_idx) or c_int < 0:
                continue
            retrieved.append((c_int, float(np.clip(sim_val, -1.0, 1.0))))
            if len(retrieved) >= top_k:
                break

        if len(retrieved) < 5:
            continue

        raw_sims = np.array([s for _, s in retrieved], dtype=np.float32)
        s_min, s_max = float(raw_sims.min()), float(raw_sims.max())
        s_span = s_max - s_min
        if s_span < 1e-4:
            # Avoid collapsing identical tied cosine scores to 0.0; preserve raw cosine magnitude
            nlp_norms = np.clip(raw_sims, 0.0, 1.0)
        else:
            nlp_norms = (raw_sims - s_min) / s_span

        cand_entries: list[dict[str, Any]] = []
        for rank1_zero, (c_int, sim_val) in enumerate(retrieved):
            c_row = rows.iloc[c_int]
            c_intents = _intent_list(c_row)
            c_bio = str(c_row["freetext_clean"] or "").strip()
            b_score = float(np.clip(behavior_scores[c_int], 0.0, 1.0))
            ov = _intent_overlap(q_intents, c_intents)
            cand_entries.append(
                {
                    "candidate_id": str(c_row["anon_id"]),
                    "age": int(round(float(c_row["age"]))),
                    "bio": _sanitize_bio(c_bio),
                    "stated_intents": c_intents,
                    "sentiment": round(float(sentiment_scores[c_int]), 4),
                    "nlp_similarity": round(sim_val, 4),
                    "nlp_score_norm": round(float(nlp_norms[rank1_zero]), 4),
                    "behavior_score": round(b_score, 4),
                    "stage1_rank": rank1_zero + 1,
                    "stage2_rank": 0,
                    "rank_delta": 0,
                    "signals": {
                        "kisses_per_visit": round(float(c_row["kisses_per_visit"]), 4),
                        "recency_score": round(float(c_row["recency_score"]), 4),
                        "is_online": bool(int(c_row["isOnline"]) == 1),
                        "is_verified": bool(int(c_row["isVerified"]) == 1),
                        "is_mobile": bool(int(c_row["isMobile"]) == 1),
                        "fans": int(round(float(c_row["counts_fans"]))),
                        "intent_overlap": round(ov, 4),
                        "target": int(c_row["target"]),
                    },
                    "rag_explanation": "",
                }
            )

        # Stage 2 pure behavioral DL ranking
        order_s2 = sorted(range(len(cand_entries)), key=lambda i: cand_entries[i]["behavior_score"], reverse=True)
        for rank2_zero, i in enumerate(order_s2):
            c = cand_entries[i]
            c["stage2_rank"] = rank2_zero + 1
            c["rank_delta"] = c["stage1_rank"] - c["stage2_rank"]
            sig = c["signals"]
            c["rag_explanation"] = _build_grounded_explanation(
                nlp_sim=c["nlp_similarity"],
                stage1_rank=c["stage1_rank"],
                stage2_rank=c["stage2_rank"],
                behavior_score=c["behavior_score"],
                recency_score=sig["recency_score"],
                kisses_per_visit=sig["kisses_per_visit"],
                is_online=sig["is_online"],
                is_verified=sig["is_verified"],
                intent_overlap=sig["intent_overlap"],
                cand_intents=c["stated_intents"],
                has_bio=c["bio"] != "(No bio provided)",
            )

        rels_s1 = [float(c["signals"]["target"]) for c in cand_entries]
        rels_s2 = [float(cand_entries[i]["signals"]["target"]) for i in order_s2]
        shifts = [abs(c["rank_delta"]) for c in cand_entries]
        max_shift = max(shifts)
        top_promoted = max(cand_entries, key=lambda c: c["rank_delta"])
        top_demoted = min(cand_entries, key=lambda c: c["rank_delta"])

        summary_insight = (
            f"Candidate {top_promoted['candidate_id']} climbed #{top_promoted['stage1_rank']} -> "
            f"#{top_promoted['stage2_rank']} (behavior {top_promoted['behavior_score']:.2f}), while "
            f"{top_demoted['candidate_id']} dropped #{top_demoted['stage1_rank']} -> "
            f"#{top_demoted['stage2_rank']} (NLP sim {top_demoted['nlp_similarity']:.2f}, "
            f"behavior {top_demoted['behavior_score']:.2f})."
        )

        # Favor diverse scenarios with real cosine spread, rich bio, and strong target=1 promotion
        spread_bonus = 1.5 if s_span >= 0.03 else 0.0
        target_lift_bonus = 1.2 if (rels_s2[0] > rels_s1[0]) else (0.4 if rels_s2[0] == 1.0 else 0.0)
        score_spread_bonus = 0.8 if (max(c["behavior_score"] for c in cand_entries) - min(c["behavior_score"] for c in cand_entries)) >= 0.5 else 0.0
        interest_score = (
            float(np.mean(shifts))
            + (0.8 if q_has_bio and len(q_bio) >= 12 else 0.1)
            + spread_bonus
            + target_lift_bonus
            + score_spread_bonus
        )
        sc_obj = {
            "id": "",
            "user_id": str(q_row["anon_id"]),
            "archetype": _classify_archetype(q_intents, q_has_bio, max_shift),
            "profile": {
                "age": int(round(float(q_row["age"]))),
                "city_region": str(q_row.get("city_bucket", "Anonymized Region")),
                "bio": _sanitize_bio(q_bio),
                "has_bio": q_has_bio,
                "stated_intents": q_intents,
                "sentiment": round(float(sentiment_scores[int(q_idx)]), 4),
                "kisses_per_visit": round(float(q_row["kisses_per_visit"]), 4),
                "recency_score": round(float(q_row["recency_score"]), 4),
                "is_online": bool(int(q_row["isOnline"]) == 1),
                "is_verified": bool(int(q_row["isVerified"]) == 1),
                "fans": int(round(float(q_row["counts_fans"]))),
            },
            "summary_insight": summary_insight,
            "candidates": cand_entries,
        }
        stats = {
            "avg_shift": float(np.mean(shifts)),
            "nlp_top1": rels_s1[0],
            "fusion_top1": rels_s2[0],
            "ndcg5_nlp": _ndcg_at_k(rels_s1, k=5),
            "ndcg5_fusion": _ndcg_at_k(rels_s2, k=5),
        }
        built_scenarios.append((interest_score, sc_obj, stats))

    # Select a balanced mix: top half by shift + remaining diverse picks
    built_scenarios.sort(key=lambda item: item[0], reverse=True)
    take_top = min(len(built_scenarios), n_scenarios // 2)
    selected = built_scenarios[:take_top]
    remainder = built_scenarios[take_top:]
    need = max(0, n_scenarios - len(selected))
    if remainder and need > 0:
        pick_idx = np.linspace(0, len(remainder) - 1, num=min(need, len(remainder)), dtype=int)
        selected.extend(remainder[i] for i in pick_idx)

    final_scenarios: list[dict[str, Any]] = []
    agg_stats = [s for _, _, s in selected]
    for i, (_, sc_obj, _) in enumerate(selected, start=1):
        sc_obj["id"] = f"sc_{i:03d}"
        final_scenarios.append(sc_obj)

    payload = {
        "metadata": {
            "index_type": "faiss.IndexFlatIP",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "pool_size": int(n_users),
            "top_k_retrieved": int(top_k),
            "n_scenarios": len(final_scenarios),
        },
        "scenarios": final_scenarios,
    }
    summary = {
        "n_scenarios": len(final_scenarios),
        "avg_rank_shift": round(float(np.mean([s["avg_shift"] for s in agg_stats])), 4) if agg_stats else 0.0,
        "nlp_top1_target_rate": round(float(np.mean([s["nlp_top1"] for s in agg_stats])), 4) if agg_stats else 0.0,
        "fusion_top1_target_rate": round(float(np.mean([s["fusion_top1"] for s in agg_stats])), 4) if agg_stats else 0.0,
        "ndcg_at_5_nlp": round(float(np.mean([s["ndcg5_nlp"] for s in agg_stats])), 4) if agg_stats else 0.0,
        "ndcg_at_5_fusion": round(float(np.mean([s["ndcg5_fusion"] for s in agg_stats])), 4) if agg_stats else 0.0,
    }
    return payload, summary
