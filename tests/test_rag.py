"""Unit tests for FAISS retrieval and grounded RAG re-ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from revealed.rag import _sanitize_bio, build_faiss_index, generate_rag_scenarios


def test_faiss_index_retrieval_and_rag_scenarios() -> None:
    rng = np.random.default_rng(7)
    n = 25
    dim = 16
    emb = rng.normal(size=(n, dim)).astype(np.float32)
    index = build_faiss_index(emb)
    assert index.ntotal == n

    df = pd.DataFrame(
        {
            "anon_id": [f"u_{i:04d}" for i in range(n)],
            "age": rng.integers(19, 38, size=n),
            "city_bucket": ["Region A"] * n,
            "freetext_clean": [f"Bio sample {i} likes music and hiking" if i % 4 else "" for i in range(n)],
            "flirtInterests_date": (rng.random(n) > 0.4).astype(int),
            "flirtInterests_friends": (rng.random(n) > 0.5).astype(int),
            "flirtInterests_chat": (rng.random(n) > 0.5).astype(int),
            "kisses_per_visit": rng.uniform(0.0, 0.2, size=n),
            "recency_score": rng.uniform(0.0, 1.0, size=n),
            "isOnline": (rng.random(n) > 0.5).astype(int),
            "isVerified": (rng.random(n) > 0.7).astype(int),
            "isMobile": (rng.random(n) > 0.3).astype(int),
            "counts_fans": rng.integers(0, 50, size=n),
            "target": (rng.random(n) > 0.6).astype(int),
        }
    )
    behavior_scores = rng.uniform(0.05, 0.95, size=n).astype(np.float32)
    sentiment_scores = rng.uniform(-0.9, 0.9, size=n).astype(np.float32)

    payload, summary = generate_rag_scenarios(
        df=df,
        embeddings=emb,
        behavior_scores=behavior_scores,
        sentiment_scores=sentiment_scores,
        n_scenarios=6,
        top_k=8,
        seed=42,
    )
    assert payload["metadata"]["n_scenarios"] == 6
    assert len(payload["scenarios"]) == 6
    assert summary["n_scenarios"] == 6
    for sc in payload["scenarios"]:
        assert len(sc["candidates"]) == 8
        assert all(c["candidate_id"] != sc["user_id"] for c in sc["candidates"])
        assert all("Promoted" in c["rag_explanation"] or "Demoted" in c["rag_explanation"] or "Held" in c["rag_explanation"] for c in sc["candidates"])


def test_sanitize_bio_redacts_handles_names_and_urls() -> None:
    cases = [
        ("Insta-> _25edaa", "_25edaa"),
        ("insta/itsardnaxela", "itsardnaxela"),
        ("Insta. tambam1991", "tambam1991"),
        ("Insta ; melanie.pinheiro", "melanie.pinheiro"),
        ("Insta: foo; danijelac92", "danijelac92"),
        ("insta: Regenbogenpony5:)", "Regenbogenpony5"),
        ("Facebook: Max Freitag", "Freitag"),
        ("fb: anna sanja", "sanja"),
        ("facebook: J Alessia Cuarate", "Cuarate"),
        ("Add me @cool_user123!", "cool_user123"),
        ("Visit https://instagram.com/secret_handle today", "secret_handle"),
    ]
    for raw, leaked in cases:
        cleaned = _sanitize_bio(raw)
        assert leaked not in cleaned, f"Leaked {leaked!r} in {cleaned!r} (from {raw!r})"
        assert "[redacted]" in cleaned, f"Expected [redacted] in {cleaned!r}"

    assert _sanitize_bio("") == "(No bio provided)"
    assert len(_sanitize_bio("a" * 300)) == 243


def test_rag_scenarios_preserve_cosine_on_identical_ties() -> None:
    n = 12
    dim = 8
    # All vectors identical -> cosine similarity is 1.0 across every candidate (s_span == 0)
    emb = np.tile(np.array([1.0] + [0.0] * (dim - 1), dtype=np.float32), (n, 1))
    df = pd.DataFrame(
        {
            "anon_id": [f"u_{i:04d}" for i in range(n)],
            "age": [25] * n,
            "city_bucket": ["Region A"] * n,
            "freetext_clean": [""] * n,
            "flirtInterests_date": [1] * n,
            "flirtInterests_friends": [0] * n,
            "flirtInterests_chat": [0] * n,
            "kisses_per_visit": np.linspace(0.01, 0.1, n),
            "recency_score": np.linspace(0.2, 0.9, n),
            "isOnline": [1] * n,
            "isVerified": [0] * n,
            "isMobile": [1] * n,
            "counts_fans": [1] * n,
            "target": [i % 2 for i in range(n)],
        }
    )
    behavior_scores = np.linspace(0.0, 0.9, n, dtype=np.float32)
    sentiment_scores = np.zeros(n, dtype=np.float32)

    payload, _ = generate_rag_scenarios(
        df=df,
        embeddings=emb,
        behavior_scores=behavior_scores,
        sentiment_scores=sentiment_scores,
        n_scenarios=3,
        top_k=6,
        seed=42,
    )
    for sc in payload["scenarios"]:
        for cand in sc["candidates"]:
            assert cand["nlp_score_norm"] == cand["nlp_similarity"]
            assert cand["nlp_score_norm"] > 0.99
            if cand["stage1_rank"] - cand["stage2_rank"] >= 2 and cand["behavior_score"] < 0.5:
                assert "higher relative behavioral score" in cand["rag_explanation"]
