# Scheduled Maintenance Tasks (`/schedule`)

Copy any block below into Antigravity's `/schedule` command to run recurring health and regression checks on `revealed-lab`.

## 1. Weekly Dependency & Verification Regression Check
- **Suggested schedule:** Every Monday at 09:00 (`0 9 * * 1`)
- **Prompt:**
  > In `revealed-lab`, activate `.venv`, run `python scripts/verify.py`, check `pip list --outdated` (without upgrading automatically), verify Hugging Face cache directory size under `.cache/` / `$env:HF_HOME`, and summarize any failing checks, vulnerable/stale packages, or drift in `web/public/data/*.json` schemas.

## 2. Monthly Model-Cache & Pipeline Freshness Check
- **Suggested schedule:** 1st of each month at 10:00 (`0 10 1 * *`)
- **Prompt:**
  > Check whether `data/` contains valid Lovoo v3 CSVs and whether `web/public/data/metrics.json` and `web/public/data/scenarios.json` match the current schema in `src/revealed/schemas.py`. Confirm `.github/workflows/deploy.yml` uses current GitHub Pages action versions and `web/vite.config.js` retains `base: "/revealed-lab/"`. Report findings only—do not commit or push automatically.
