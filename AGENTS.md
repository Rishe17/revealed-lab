# Revealed Lab (`revealed-lab`) — Agent Operating Guide

Independent AI research lab and importable Python library (`revealed`) showing how real-world behavioral signals (revealed preferences) outperform static profile bios in Deep Learning, NLP, and RAG matchmaking. Live frontend deploys to `https://rishe17.github.io/revealed-lab/`.

## Environment & Commands (Windows PowerShell)

Use Python 3.11 for wheel compatibility with PyTorch and `faiss-cpu`.

```powershell
# Create & activate virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install package in editable mode with dependencies
pip install -e ".[dev]"

# Run full verification gate (import check, lint, pytest, JSON schema check, web build)
python scripts/verify.py

# Pipeline runners (executed sequentially in Phase 3)
python pipeline/01_load_data.py
python pipeline/02_nlp_embeddings.py
python pipeline/03_train_dl.py
python pipeline/04_rag_engine.py

# Frontend development & production build
npm --prefix web install
npm --prefix web run dev
npm --prefix web run build
```

> Do not chain commands with `&&` or `||` in Windows PowerShell 5.1; use `;` and inspect `$LASTEXITCODE`.

## Hard Boundaries

- **Never modify `.env`** or print/log/commit API keys, tokens, or secrets.
- **Never commit raw datasets or caches:** `data/`, `.venv/`, `.cache/`, and `PROJECT_DEEP_DIVE.md` are gitignored.
- **Zero fabricated metrics:** every number in `web/public/data/metrics.json` and `web/public/data/scenarios.json` must be produced by real Lovoo v3 data through Hugging Face, PyTorch, and FAISS runs.
- **No train/test leakage:** fit all scalers, encoders, and imputation statistics strictly on the training split inside `src/revealed/`.
- **Subpath safety:** `web/vite.config.js` must keep `base: "/revealed-lab/"` and all frontend data fetches must use `${import.meta.env.BASE_URL}data/...`.

## Repository Map

- `src/revealed/` — Importable Python library (`data.py`, `nlp.py`, `models.py`, `rag.py`, `schemas.py`).
- `pipeline/` — Thin CLI runners (`01_load_data.py` → `04_rag_engine.py`).
- `web/` — React + Vite + Tailwind CSS interactive lab (`public/data/*.json`).
- `tests/` — Unit, forward-pass, FAISS retrieval, and JSON schema tests.
- `scripts/verify.py` — Single-command verification runner.
- `.github/workflows/deploy.yml` — GitHub Pages CI/CD (`actions/deploy-pages@v4`).
- `.agents/` — Scoped rules (`rules/`), workflow skill & technical reference (`skills/project-workflow/`), hooks note (`hooks/`), and `/schedule` template (`schedules.md`).

## Scoped Rules & Reference

- `src/revealed/**`, `pipeline/**` → `.agents/rules/ml-library.md`
- `web/**` → `.agents/rules/frontend-lab.md`
- `tests/**`, `scripts/**`, `.github/**` → `.agents/rules/testing-and-ops.md`
- Procedure & contracts → `.agents/skills/project-workflow/SKILL.md` and `reference.md` (load on demand)

## Context Hygiene

- After each major milestone (A → E), summarize completed state and verified metrics, then prompt the user to run `/compact`.
- If a multi-file edit fails `python scripts/verify.py` **twice in a row**, stop patching blindly, report the root cause, and trigger `/rewind` (or ask before rolling back).
- Prefer thin edits and targeted reads; never dump full raw CSVs or large JSON blobs into context.

## Agent skills

### Issue tracker

GitHub Issues on `Rishe17/revealed-lab` via `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` + `docs/adr/` at the repo root). See `docs/agents/domain.md`.
