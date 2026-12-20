---
trigger: glob
globs: "tests/**, scripts/**, .github/**"
description: Verification, Windows path safety, and GitHub Pages CI/CD standards.
---

# Testing, Verification & Ops Standards

## Test-First Verification
- Every `src/revealed/` module (`data`, `nlp`, `models`, `rag`, `schemas`) must have focused unit tests in `tests/`.
- Keep unit tests fast and deterministic: mock heavy Hugging Face downloads only in unit tests while testing real tensor shapes, Dual-Branch forward pass, FAISS index retrieval/re-ranking order, and JSON schema validation.
- Integration verification checks the real exported `web/public/data/metrics.json` and `web/public/data/scenarios.json` whenever present, validating schema invariants and non-empty real values (no NaN/Inf).

## Windows & Path Safety
- Always use `pathlib.Path` (never hardcoded `/` or `\\` string concatenation).
- Avoid POSIX-only shell assumptions in Python scripts (`subprocess.run([...])` with `sys.executable` and `shutil.which("npm")`).
- Handle Windows `npm.cmd` invocation cleanly in `scripts/verify.py`.

## GitHub Pages Workflow Integrity (`.github/workflows/deploy.yml`)
- Use official GitHub Pages actions (`actions/configure-pages@v5`, `actions/upload-pages-artifact@v3`, `actions/deploy-pages@v4`).
- Declare minimal permissions:
  ```yaml
  permissions:
    contents: read
    pages: write
    id-token: write
  ```
- Ensure concurrency group protects against overlapping deployments without canceling in-flight production deploys unexpectedly.
- Build `web/` cleanly and upload `web/dist`.
