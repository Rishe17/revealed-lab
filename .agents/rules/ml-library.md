---
trigger: glob
globs: "src/revealed/**, pipeline/**"
description: Engineering standards for the importable revealed Python ML library and thin CLI pipeline runners.
---

# ML Library & Pipeline Standards (`src/revealed/`, `pipeline/`)

## Modularity & Packaging
- Put all reusable logic, transforms, model definitions, FAISS indexing, and JSON serialization inside `src/revealed/`.
- Keep `pipeline/01_*.py`–`04_*.py` as thin CLI entrypoints that import from `revealed`, parse minimal arguments, run the stage, and log summary stats.
- Never manipulate `sys.path` to hack imports; assume `pip install -e .` has installed `revealed`.

## Reproducibility & Leakage Prevention
- Set deterministic seeds (`random`, `numpy`, `torch`) via a shared helper with default seed `42`.
- Use stratified train/test splitting (`80/20`) on the binary target.
- Fit imputers, `StandardScaler`, quantile thresholds, and feature transformers **only on the training split**, then transform validation/test sets.
- Document any target-construction feature exclusions: features that deterministically define the target label must not leak trivially into supervised evaluation without explicitly separating raw telemetry vs. label-derived composites (see `.agents/skills/project-workflow/reference.md`).

## Hugging Face & PyTorch Discipline
- Cache Hugging Face models via default `HF_HOME` / local `.cache/` (never commit weights).
- Use CPU-friendly batched inference (`batch_size=64` or `128`, `torch.inference_mode()` / `no_grad()`) and L2-normalize sentence embeddings for cosine similarity.
- Handle missing/empty `freetext` bios explicitly (empty-string indicator + clean fallback text representation rather than silently dropping rows).

## Code Quality
- Use strict type hints (`from __future__ import annotations`, explicit return types, dataclasses/TypedDicts where appropriate).
- Use `pathlib.Path` for all filesystem operations so paths stay Windows-safe.
- Never silently swallow exceptions or substitute synthetic fallback metrics when a real dataset/model step fails—fail loudly with an actionable error message.
