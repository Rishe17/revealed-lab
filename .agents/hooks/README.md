# Verification Hooks (`scripts/verify.py`)

Antigravity lifecycle hooks (`hooks.json`) can run automated checks, and in this repository **`scripts/verify.py`** serves as the single-command, cross-platform Windows verification hook invoked manually or after every milestone edit:

```powershell
python scripts/verify.py
```

Checks enforced:
1. Editable package import (`import revealed`)
2. Python lint (`ruff check` if installed, else `python -m compileall`)
3. Unit & contract tests (`pytest`)
4. Exported JSON schema & numeric sanity checks (`web/public/data/metrics.json`, `web/public/data/scenarios.json`)
5. GitHub Pages subpath safety check (`base: "/revealed-lab/"` + `import.meta.env.BASE_URL`)
6. Frontend production build (`npm --prefix web run build` once `web/package.json` exists)

> Optional: To wire `verify.py` as an automated post-edit hook in Antigravity, register a `hooks.json` command executing `python scripts/verify.py --quick` after checking that runtime matches your `.venv`.
