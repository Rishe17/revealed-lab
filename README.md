# Revealed Lab (`revealed-lab`)

An independent exploration of how real-world behavioral signals (*revealed preferences*) compare against static profile bios (*stated preferences*) in Deep Learning, NLP, and RAG matchmaking.

- **Live Lab (GitHub Pages):** https://rishe17.github.io/revealed-lab/
- **Importable Library:** `src/revealed/` (`pip install -e .`)
- **Dataset:** Lovoo v3 real-world dating app dataset (loaded locally into gitignored `data/`)
- **Stack:** Python 3.11, Hugging Face (`sentence-transformers`, `transformers`), PyTorch, FAISS, scikit-learn, React, Vite, Tailwind CSS

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install the revealed library in editable mode
pip install -e ".[dev]"

# 3. Run the end-to-end pipeline (generates real web/public/data/*.json)
python pipeline/01_load_data.py
python pipeline/02_nlp_embeddings.py
python pipeline/03_train_dl.py
python pipeline/04_rag_engine.py

# 4. Run full verification gate
python scripts/verify.py

# 5. Preview the interactive web lab locally
npm --prefix web install
npm --prefix web run dev
```

## Architecture

```text
Lovoo v3 Real Data (data/, gitignored)
  └─▶ Hugging Face NLP (all-MiniLM-L6-v2 + sentiment pipeline)
        └─▶ PyTorch Benchmark (Static NLP MLP vs. Behavioral-Fusion Dual-Branch Net)
              └─▶ FAISS IndexFlatIP + Behavioral Re-Ranker + Grounded RAG Explanations
                    └─▶ React + Vite + Tailwind Lab (https://rishe17.github.io/revealed-lab/)
```

## Library Usage

```python
import revealed
from revealed.data import load_and_prepare_lovoo, build_leakage_free_split
from revealed.nlp import extract_nlp_artifacts
from revealed.models import StaticNLPMLP, BehavioralFusionNet
from revealed.rag import build_faiss_index, generate_rag_scenarios
from revealed.schemas import validate_metrics_payload, validate_scenarios_payload
```

## Verified Benchmark Snapshot (Lovoo v3, n = 3,875, seed = 42)

All metrics below are generated directly from the real Lovoo v3 dataset (`thedevastator/lovoo-v3-dating-app-user-profiles-and-statistics`) and exported to `web/public/data/`.

| Model / Stage | ROC-AUC | PR-AUC | F1 | Brier |
|---|---:|---:|---:|---:|
| Model A — Static NLP Baseline (MLP) | 0.6045 | 0.4001 | 0.4331 | 0.2452 |
| Model B — Behavioral-Fusion Dual-Branch Net | 0.9954 | 0.9890 | 0.9311 | 0.0301 |
| Ablation — Behavioral-Fusion (No Ratio Features) | 0.6129 | 0.3885 | 0.4493 | 0.2407 |

- **FAISS RAG Re-Ranking (50 scenarios, Top-10 -> Top-5):** NDCG@5 `0.2841` -> `0.9178`, Top-1 target rate `24%` -> `92%`, avg rank shift `3.76` places.
- **Anti-Leakage Note:** Model B includes `log(kisses_per_visit)` and `engagement_velocity_log`, which strongly align with the composite target threshold. The No-Ratio ablation excludes all `kisses`/`visits` features so independent behavioral lift (`+0.0084` ROC-AUC, `+0.0162` F1, `-0.0045` Brier) remains transparent.

## Verification & Deployment

- Run `python scripts/verify.py` to check `import revealed`, lint, `pytest`, JSON artifact schemas, GitHub Pages subpath configuration (`base: "/revealed-lab/"` and `import.meta.env.BASE_URL`), and `npm --prefix web run build`.
- Pushing to `main` triggers `.github/workflows/deploy.yml`, which builds `web/` and publishes `web/dist` via `actions/deploy-pages@v4`.

## Ethics & Framing

This project is an independent, anonymized ML research exercise studying the stated-vs-revealed preference gap. Raw CSVs are never committed, user identifiers are anonymized (`u_XXXX`) before export, and all reported metrics come strictly from executed pipeline runs.
