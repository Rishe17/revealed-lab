# Revealed Lab (`revealed-lab`)

An empirical ML benchmark comparing real-world behavioral signals (*revealed preferences*) against static profile bios (*stated preferences*) for matchmaking and RAG re-ranking.

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

- **Live Lab (GitHub Pages):** https://rishe17.github.io/revealed-lab/
- **Library:** `src/revealed/` (`pip install -e .`)
- **Dataset:** Lovoo v3 dating app profiles (`n = 3,875`, loaded locally into gitignored `data/`)

---

## Problem & Approach

Profile bios and self-declared intent tags often diverge from actual user engagement. This project builds a leakage-free split over 3,875 anonymized Lovoo v3 profiles (`80/20`, `seed = 42`), encodes bios with Hugging Face models (`all-MiniLM-L6-v2` + `distilbert-base-uncased-finetuned-sst-2-english`), and benchmarks a bio-only MLP against a dual-branch PyTorch network fusing behavioral telemetry. To prevent misleading headline numbers, it also reports a strict ablation removing all `kisses`/`visits` ratio features and exports grounded explanations via a FAISS `IndexFlatIP` RAG pipeline.

---

## System Architecture

```mermaid
flowchart LR
    RAW["Lovoo v3 CSV\n(data/, gitignored)"] --> DATA["Leakage-Free Split\n(src/revealed/data.py)\n80/20 · n = 3,875"]
    DATA --> NLP["Hugging Face NLP\n(all-MiniLM-L6-v2 + SST-2)\n384-d embeddings + sentiment"]
    NLP --> DL["PyTorch Benchmark\n(StaticNLPMLP vs.\nBehavioralFusionNet)"]
    DL --> ABL["No-Ratio Ablation\n(drops kisses/visits features)"]
    NLP --> FAISS["FAISS IndexFlatIP\n+ Behavioral Re-Ranker\n(50 RAG scenarios)"]
    DL --> JSON["Validated Artifacts\n(web/public/data/*.json)"]
    ABL --> JSON
    FAISS --> JSON
    JSON --> WEB["React + Vite + Tailwind\n(GitHub Pages)"]
```

---

## Verified Benchmark Results (Lovoo v3, `n = 3,875`, `seed = 42`)

All numbers come from `web/public/data/metrics.json` produced by the committed pipeline:

| Model / Stage | ROC-AUC | PR-AUC | F1 | Brier |
| :--- | ---: | ---: | ---: | ---: |
| Model A — Static NLP Baseline (MLP) | 0.6045 | 0.4001 | 0.4331 | 0.2452 |
| Model B — Behavioral-Fusion Dual-Branch Net | 0.9954 | 0.9890 | 0.9311 | 0.0301 |
| Ablation — Behavioral-Fusion (No Ratio Features) | 0.6129 | 0.3885 | 0.4493 | 0.2407 |

- **FAISS RAG Re-Ranking (50 scenarios, Top-10 → Top-5):** NDCG@5 `0.3477` → `0.9784`, Top-1 target rate `24%` → `98%`, mean rank shift `3.408` places.
- **Leakage Disclosure:** Model B includes `kisses_per_visit_log` and `engagement_velocity_log`, which overlap closely with the composite target threshold. The No-Ratio ablation excludes all `kisses`/`visits` ratio features to isolate non-overlapping behavioral lift (`+0.0084` ROC-AUC, `+0.0162` F1, `-0.0045` Brier).

---

## Tech Stack

| Layer | Libraries / Tools |
| :--- | :--- |
| **ML / DL** | PyTorch (`>=2.2`), scikit-learn, NumPy, pandas |
| **NLP / Retrieval** | `transformers`, `sentence-transformers`, `huggingface_hub`, `faiss-cpu` |
| **Frontend & Deploy** | React, Vite, Tailwind CSS, GitHub Actions (`actions/deploy-pages@v4`) |
| **Quality** | pytest, ruff, JSON schema validation (`scripts/verify.py`) |

---

## Quickstart

```powershell
# 1. Create virtual environment and install library + dev tools
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Run the end-to-end pipeline (writes web/public/data/*.json)
python pipeline/01_load_data.py
python pipeline/02_nlp_embeddings.py
python pipeline/03_train_dl.py
python pipeline/04_rag_engine.py

# 3. Run verification gate (import, lint, tests, schema checks, web build)
python scripts/verify.py

# 4. Preview interactive frontend locally
npm --prefix web install
npm --prefix web run dev
```

---

## Project Structure

```text
revealed-lab/
├── src/revealed/          # Importable package (data, nlp, models, rag, schemas)
├── pipeline/              # 4-stage reproducible pipeline (01_load_data .. 04_rag_engine)
├── tests/                 # Unit & schema validation tests (pytest)
├── web/                   # React + Vite + Tailwind app + exported metrics/scenarios JSON
├── scripts/verify.py      # End-to-end verification gate
└── .github/workflows/     # GitHub Pages CI/CD deploy.yml
```

## License

MIT — see [LICENSE](LICENSE). Raw datasets are never committed, and exported user IDs are anonymized (`u_XXXX`).
