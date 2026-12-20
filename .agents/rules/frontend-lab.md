---
trigger: glob
globs: "web/**"
description: Frontend architecture, visualization, and GitHub Pages subpath safety rules for the Revealed Lab UI.
---

# Frontend Research Lab Standards (`web/`)

## Visual & UX Quality
- Build an executive-grade, calm, high-contrast research-lab aesthetic with clear typography, balanced whitespace, and responsive layouts (desktop + mobile).
- Keep all four sections cohesive and navigable:
  1. Stated vs. Revealed Telemetry Explorer
  2. PyTorch Model Benchmark (Static NLP vs. Behavioral Fusion)
  3. Live RAG + Behavioral Re-Ranker Lab (interactive `0%`–`100%` Revealed Behavior Weight slider)
  4. Architecture, Python Library & Reproducibility (copyable `pip install -e .` and CLI commands)
- Use responsive charting components (`recharts` or clean responsive SVG wrappers) with accessible tooltips, axis labels, and clear stated-vs-revealed color semantics.

## Zero Mock Data & Honest Framing
- **Never hardcode fabricated metrics, fake training curves, or mock candidate profiles** in React components.
- Load all metrics and scenarios strictly from `public/data/metrics.json` and `public/data/scenarios.json`.
- Handle loading and fetch-error states explicitly with actionable messages (e.g., instructing how to regenerate JSON via `pipeline/`).
- Present findings with humble, scientific framing as an independent exploration on anonymized Lovoo v3 data (no PII exposure; anonymized IDs only).

## GitHub Pages Subpath Safety
- Keep `base: "/revealed-lab/"` in `web/vite.config.js` (or `vite.config.ts`).
- Fetch static JSON strictly via:
  ```js
  fetch(`${import.meta.env.BASE_URL}data/metrics.json`)
  fetch(`${import.meta.env.BASE_URL}data/scenarios.json`)
  ```
- Never use absolute root-relative paths like `/data/metrics.json`, which 404 on `https://rishe17.github.io/revealed-lab/`.
- Verify zero console errors and zero broken assets with `npm --prefix web run build` and `scripts/verify.py`.
