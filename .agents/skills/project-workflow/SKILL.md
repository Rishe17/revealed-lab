---
name: project-workflow
description: Standard Plan -> Implement -> Verify -> Document loop for building and verifying Revealed Lab milestones.
---

# Revealed Lab Project Workflow

Follow this disciplined loop for every milestone (A → E). Load `reference.md` in this directory whenever working on dataset schemas, model architecture, FAISS retrieval, JSON contracts, or Windows/GitHub Pages gotchas.

## 1. Plan
- Confirm the active milestone scope (`data`, `nlp`, `models`, `rag`, or `web`).
- Check relevant scoped rules in `.agents/rules/`.
- List files to create/update and acceptance checks before editing.

## 2. Implement
- Put reusable Python logic in `src/revealed/`, thin CLI wrappers in `pipeline/`, and React UI in `web/`.
- Preserve deterministic seeds (`42`), stratified splits, zero leakage, and `pathlib.Path` safety.
- Write focused tests in `tests/` alongside each library module.
- Never fabricate metrics or bypass failing downloads/checks with fake numbers.

## 3. Verify
Run the single-command verification gate from the repository root:

```powershell
python scripts/verify.py
```

Checks run by `verify.py`:
1. `import revealed` editable-install smoke check
2. Python lint (`ruff` if installed, fallback `compileall` syntax check)
3. `pytest` unit and schema tests
4. Real JSON artifact schema & invariant validation (`web/public/data/metrics.json`, `scenarios.json`)
5. GitHub Pages subpath safety check (`base: "/revealed-lab/"` and `import.meta.env.BASE_URL` usage)
6. `npm --prefix web run build` (when `web/package.json` exists)

**Failure protocol:** If verification fails **twice in a row** on a multi-file edit, stop applying speculative patches, report the root cause clearly, and trigger `/rewind`.

## 4. Document
- Summarize completed work, actual command outputs, and key real metrics.
- Update `README.md` only when CLI commands, install instructions, or verified numbers change.
- Prompt the user to run `/compact` before starting the next major milestone.
- Once Milestones A → E are complete and verified, write local-only gitignored `PROJECT_DEEP_DIVE.md`.
