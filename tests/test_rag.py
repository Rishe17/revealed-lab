"""Unit tests for FAISS retrieval and grounded RAG re-ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from revealed.rag import build_faiss_index, generate_rag_scenarios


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
