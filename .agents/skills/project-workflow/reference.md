# Revealed Lab — Technical Reference (Load on Demand)

## 1. Lovoo v3 Dataset Schema

Source files (stored in gitignored `data/`, loaded via `kagglehub` with clean local fallback):
- `lovoo_v3_users_api-results.csv` (~4,000 user rows, rich profile & counter telemetry)
- `lovoo_v3_users_instances.csv` (~4,000 user rows, instance-level profile/interaction views; deduplicate on `userId` and left-join complementary fields when overlapping)

### Static & NLP Features
| Column | Type | Notes |
|---|---|---|
| `userId` | str | Anonymize before any export to `web/public/data/` |
| `freetext` | str | User bio text (may be empty/missing; retain explicit `has_bio` flag) |
| `age` | float/int | Numeric static profile field |
| `city` | str | Categorical city (optional summary grouping; avoid high-cardinality leakage) |
| `flirtInterests_chat` | bool | Stated intent: chat |
| `flirtInterests_friends` | bool | Stated intent: friends |
| `flirtInterests_date` | bool | Stated intent: date |
| `lang_count` | int | Number of languages listed |
| `counts_pictures` | int | Profile picture count |

### Real Behavioral Signals
| Column | Type | Notes |
|---|---|---|
| `counts_profileVisits` | int | Total visits received (denominator for `kisses_per_visit`) |
| `counts_kisses` | int | Total kisses/likes received |
| `counts_fans` | int | Total fans/followers |
| `kisses_per_visit` | float (derived) | `counts_kisses / max(counts_profileVisits, 1)` (winsorized/log-scaled for NN) |
| `isOnline` | bool | Current online indicator |
| `isMobile` | bool | Mobile client indicator (responsiveness proxy) |
| `lastOnlineTs` | int/datetime | Parsed from `lastOnlineTs` / `lastOnlineDate` / `lastOnline` → recency hours & normalized score |
| `isVerified` | bool | Verified account status |
| `isInfluencer` | bool | High-reach/influencer status |

### Target Variable & Leakage Guardrail
Goal: predict **high-intent behavioral engagement / mutual-compatibility readiness**.
Construct the binary target strictly from a **training-split-calibrated** composite:
- High conversion tier (top-quartile `kisses_per_visit` fitted on train split **OR** composite threshold combining conversion + active responsiveness + stated flirt intent alignment).
- **Important anti-leakage note:** Document cleanly which behavioral signals are inputs to Model B vs. how the target is defined. If the label depends on `counts_kisses` / `counts_profileVisits`, report **both** the primary full Behavioral-Fusion benchmark *and* an ablation/no-ratio check (using engagement/activity telemetry without the raw target numerator/denominator) or strictly define the target using a held-out/disjoint behavioral criterion so reported ROC-AUC lift is scientifically honest and interview-defensible.

---

## 2. Hugging Face Model IDs

- **Dense bio + intent embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, L2-normalized for inner-product cosine similarity in FAISS).
- **Bio sentiment polarity & expressiveness:** `distilbert-base-uncased-finetuned-sst-2-english` (fast CPU default) or `cardiffnlp/twitter-roberta-base-sentiment-latest` (richer 3-class neutral/pos/neg for social bios). Make model ID configurable in `src/revealed/nlp.py` with CPU-friendly batching.
- **Additional NLP features:** `has_bio`, `bio_char_len`, `bio_word_len`, `sentiment_score` (signed polarity), `sentiment_confidence` (expressiveness), `intent_clarity` (specificity of `flirtInterests_*` flags + bio length cue).

---

## 3. PyTorch Model Architecture Contract (`src/revealed/models.py`)

Both models share the exact same **stratified 80/20 split**, seed `42`, optimizer family (`AdamW`), and evaluation loop.

### Model A — Static NLP Baseline MLP
- Inputs: `384-dim` HF bio embedding + static profile scalars (`age`, `flirtInterests_chat`, `flirtInterests_friends`, `flirtInterests_date`, `lang_count`, `counts_pictures`, `has_bio`, `bio_len`, `sentiment_*`, `intent_clarity`).
- Architecture: `Linear → LayerNorm → GELU → Dropout → Linear → GELU → Dropout → Linear(1)`.

### Model B — Behavioral-Fusion Dual-Branch Deep Net
- **Text Branch:** Projects HF embedding + static/NLP scalars → `d_model` (e.g. 128) with `LayerNorm`, `GELU`, `Dropout`.
- **Behavioral Branch:** Projects real behavioral telemetry features (`counts_fans`, `isOnline`, `isMobile`, `activity_recency`, `isVerified`, `isInfluencer`, engagement velocity, and ratio features per leakage contract) → `d_model` with `LayerNorm`, `GELU`, `Dropout`.
- **Cross-Feature Attention & Residual Gating:**
  - Bidirectional / multi-head cross-attention or gated bilinear token interaction across the Text token and Behavioral token (plus residual skip from each branch).
  - Learned sigmoid residual gate: `g = sigmoid(W_g([h_text, h_behav]))`, `h_fused = LayerNorm(g * h_cross + (1 - g) * h_text + h_behav)`.
  - Classification head → single logit (BCEWithLogitsLoss with optional `pos_weight` for class balance).
- **Attribution:** Compute input-gradient × input (or mean absolute input gradient) saliency on test split, grouped into human-readable feature names and branch totals (`NLP Text vs. Static vs. Behavioral`).

---

## 4. FAISS RAG & Re-Ranking Contract (`src/revealed/rag.py`)

- Build `faiss.IndexFlatIP` over L2-normalized bio + stated-intent embeddings (exact cosine similarity).
- For each sampled diverse query user (50 total across intent types, bio presence, and behavioral tiers):
  - **Stage 1 (NLP Semantic Retrieval):** Retrieve Top-10 candidates (excluding self) purely by cosine similarity.
  - **Stage 2 (Behavioral DL Re-Ranking):** Score each candidate with PyTorch Model B compatibility probability; compute normalized `nlp_score`, `behavior_score`, and combined score:
    ```
    blended(w) = (1 - w) * nlp_score_norm + w * behavior_score
    ```
    where `w ∈ [0.0, 1.0]` is controlled live by the frontend slider (`0% Pure NLP` → `100% Behavioral DL + RAG`).
  - **Grounded RAG Explanation:** Template-grounded factual explanation referencing exact numeric signals (cosine similarity, Stage 1 vs Stage 2 rank delta, activity recency, intent alignment, verification/responsiveness) with zero fabricated text.

---

## 5. JSON Artifact Schemas (`web/public/data/`)

### `metrics.json`
```json
{
  "metadata": {
    "dataset": "lovoo_v3",
    "n_users": 0,
    "n_train": 0,
    "n_test": 0,
    "positive_rate": 0.0,
    "seed": 42,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "sentiment_model": "...",
    "target_definition": "...",
    "leakage_note": "...",
    "generated_at_utc": "..."
  },
  "telemetry_explorer": {
    "by_stated_intent": [
      {
        "intent": "date|friends|chat|multi|none",
        "count": 0,
        "avg_kisses_per_visit": 0.0,
        "high_intent_rate": 0.0,
        "avg_sentiment": 0.0,
        "online_rate": 0.0
      }
    ],
    "sentiment_buckets": [
      {
        "bucket": "Negative|Neutral|Positive|Empty Bio",
        "count": 0,
        "avg_kisses_per_visit": 0.0,
        "high_intent_rate": 0.0,
        "avg_bio_words": 0.0
      }
    ],
    "scatter_sample": [
      {
        "id": "u_0001",
        "sentiment": 0.0,
        "bio_words": 0,
        "kisses_per_visit": 0.0,
        "recency_score": 0.0,
        "intent": "date",
        "target": 0
      }
    ]
  },
  "models": {
    "static_nlp": {
      "name": "Static NLP Baseline (MLP)",
      "test": {
        "roc_auc": 0.0,
        "pr_auc": 0.0,
        "f1": 0.0,
        "brier": 0.0,
        "ece": 0.0,
        "accuracy": 0.0
      },
      "history": [
        { "epoch": 1, "train_loss": 0.0, "val_loss": 0.0, "val_roc_auc": 0.0 }
      ],
      "calibration": [
        { "bin": "0.0-0.2", "mean_pred": 0.0, "frac_pos": 0.0, "count": 0 }
      ]
    },
    "behavioral_fusion": {
      "name": "Behavioral-Fusion Dual-Branch Net",
      "test": { "...": "same keys" },
      "history": [],
      "calibration": []
    },
    "ablation_no_ratio": {
      "name": "Behavioral-Fusion (No Ratio Ablation)",
      "test": { "...": "same keys" }
    }
  },
  "lift": {
    "roc_auc_delta": 0.0,
    "pr_auc_delta": 0.0,
    "f1_delta": 0.0,
    "brier_delta": 0.0
  },
  "feature_attribution": [
    { "feature": "string", "branch": "text|static|behavioral", "importance": 0.0 }
  ],
  "rag_summary": {
    "n_scenarios": 50,
    "avg_rank_shift": 0.0,
    "nlp_top1_target_rate": 0.0,
    "fusion_top1_target_rate": 0.0,
    "ndcg_at_5_nlp": 0.0,
    "ndcg_at_5_fusion": 0.0
  }
}
```

### `scenarios.json`
```json
{
  "metadata": {
    "index_type": "faiss.IndexFlatIP",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "pool_size": 0,
    "top_k_retrieved": 10,
    "n_scenarios": 50
  },
  "scenarios": [
    {
      "id": "sc_001",
      "user_id": "u_0123",
      "archetype": "High Bio Sim vs Active Intent",
      "profile": {
        "age": 26,
        "city_region": "Anonymized City",
        "bio": "...",
        "has_bio": true,
        "stated_intents": ["date"],
        "sentiment": 0.62,
        "kisses_per_visit": 0.08,
        "recency_score": 0.91,
        "is_online": true,
        "is_verified": false,
        "fans": 12
      },
      "summary_insight": "...",
      "candidates": [
        {
          "candidate_id": "u_0456",
          "age": 27,
          "bio": "...",
          "stated_intents": ["date"],
          "sentiment": 0.44,
          "nlp_similarity": 0.84,
          "nlp_score_norm": 0.92,
          "behavior_score": 0.21,
          "stage1_rank": 1,
          "stage2_rank": 6,
          "rank_delta": -5,
          "signals": {
            "kisses_per_visit": 0.008,
            "recency_score": 0.14,
            "is_online": false,
            "is_verified": false,
            "is_mobile": false,
            "fans": 2,
            "intent_overlap": 1.0,
            "target": 0
          },
          "rag_explanation": "..."
        }
      ]
    }
  ]
}
```

---

## 6. Windows, FAISS & GitHub Pages Gotchas

1. **Python version on Windows:** Use Python 3.11 (`py -3.11 -m venv .venv`). Python 3.14 lacks prebuilt wheels for several ML packages (`faiss-cpu`, `torch`).
2. **FAISS + OpenMP on Windows:** If `OMP: Error #15` occurs when importing both `torch` and `faiss`, keep imports clean (import `torch` before `faiss` or set `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` as a narrow documented guard only if triggered).
3. **PowerShell 5.1 syntax:** Never use `&&` / `||` or POSIX `head`/`tail`/`grep`.
4. **Hugging Face Windows symlinks warning:** Harmless warning when Developer Mode is off; set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` inside CLI scripts if desired.
5. **KaggleHub auth:** Some Kaggle datasets download anonymously via `kagglehub`, others need local credentials or direct public mirror fallback; `src/revealed/data.py` supports `--data-dir` / local CSV placement cleanly.
6. **GitHub Pages subpath:** `vite.config.js` MUST use `base: "/revealed-lab/"` and all JSON fetches MUST use `${import.meta.env.BASE_URL}data/...`. Always test both `vite preview` and the deployed URL.
7. **PII / public JSON hygiene:** Anonymize `userId` → `u_XXXX`, omit exact profile handles/URLs, and keep raw CSVs strictly in gitignored `data/`.
