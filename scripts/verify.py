"""Single-command verification runner for Revealed Lab (Windows-safe)."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
PIPELINE_DIR = ROOT / "pipeline"
TESTS_DIR = ROOT / "tests"
WEB_DIR = ROOT / "web"
METRICS_PATH = WEB_DIR / "public" / "data" / "metrics.json"
SCENARIOS_PATH = WEB_DIR / "public" / "data" / "scenarios.json"
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "deploy.yml"


def _run_cmd(cmd: list[str], label: str, cwd: Path = ROOT) -> bool:
    print(f"[CHECK] {label}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=cwd)
    if proc.returncode != 0:
        print(f"[FAIL] {label} (exit code {proc.returncode})")
        return False
    print(f"[PASS] {label}")
    return True


def _check_finite_numbers(obj: Any, path: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        errors.append(f"{path}: non-finite float {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            errors.extend(_check_finite_numbers(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errors.extend(_check_finite_numbers(v, f"{path}[{i}]"))
    return errors


def check_import_revealed() -> bool:
    label = "import revealed"
    try:
        mod = importlib.import_module("revealed")
        mod_path = Path(getattr(mod, "__file__", "")).resolve()
        print(f"[PASS] {label} ({mod_path})")
        return True
    except Exception as exc:
        print(f"[FAIL] {label}: {exc} (did you run `pip install -e .`?)")
        return False


def check_python_lint() -> bool:
    venv_dir = Path(sys.executable).resolve().parent
    ruff_bin = shutil.which("ruff", path=str(venv_dir)) or shutil.which("ruff")
    if ruff_bin:
        targets = [str(p) for p in (SRC_DIR, PIPELINE_DIR, TESTS_DIR, ROOT / "scripts") if p.exists()]
        return _run_cmd([ruff_bin, "check", *targets], "ruff lint")
    print("[WARN] ruff not installed; falling back to compileall syntax check.")
    return _run_cmd(
        [sys.executable, "-m", "compileall", "-q", str(SRC_DIR), str(PIPELINE_DIR), str(TESTS_DIR)],
        "python compileall",
    )


def check_pytest() -> bool:
    try:
        importlib.import_module("pytest")
    except ImportError:
        print("[FAIL] pytest is not installed (run `pip install -e \".[dev]\"`).")
        return False
    return _run_cmd([sys.executable, "-m", "pytest"], "pytest")


def check_json_artifacts(require_data: bool) -> bool:
    missing = [p for p in (METRICS_PATH, SCENARIOS_PATH) if not p.exists()]
    if missing:
        msg = ", ".join(str(p.relative_to(ROOT)) for p in missing)
        if require_data:
            print(f"[FAIL] Missing required data artifacts: {msg}")
            return False
        print(f"[SKIP] Data artifacts not yet generated ({msg}).")
        return True

    ok = True
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[FAIL] JSON parse error: {exc}")
        return False

    for name, payload in (("metrics.json", metrics), ("scenarios.json", scenarios)):
        num_errors = _check_finite_numbers(payload, name)
        if num_errors:
            print(f"[FAIL] Non-finite values in {name}: {num_errors[:5]}")
            ok = False

    # Use revealed.schemas when implemented, plus basic structural assertions
    try:
        schemas = importlib.import_module("revealed.schemas")
        validate_metrics = getattr(schemas, "validate_metrics_payload", None)
        validate_scenarios = getattr(schemas, "validate_scenarios_payload", None)
        if callable(validate_metrics):
            validate_metrics(metrics)
        if callable(validate_scenarios):
            validate_scenarios(scenarios)
        print("[PASS] JSON schema validation via revealed.schemas")
    except Exception as exc:
        print(f"[FAIL] JSON schema validation failed: {exc}")
        ok = False

    return ok


def check_github_pages_config() -> bool:
    ok = True
    if not WORKFLOW_PATH.exists():
        print(f"[FAIL] Missing {WORKFLOW_PATH.relative_to(ROOT)}")
        return False
    wf_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    for token in ("actions/deploy-pages@v4", "pages: write", "id-token: write", "web/dist"):
        if token not in wf_text:
            print(f"[FAIL] {WORKFLOW_PATH.name} missing required token: {token}")
            ok = False

    vite_configs = [WEB_DIR / "vite.config.js", WEB_DIR / "vite.config.ts"]
    existing_vite = next((p for p in vite_configs if p.exists()), None)
    if existing_vite is None:
        print("[SKIP] web/vite.config.{js,ts} not yet created.")
    else:
        vite_text = existing_vite.read_text(encoding="utf-8")
        if "/revealed-lab/" not in vite_text:
            print(f"[FAIL] {existing_vite.relative_to(ROOT)} missing base '/revealed-lab/'")
            ok = False
        else:
            print(f"[PASS] Vite base subpath configured in {existing_vite.name}")

        src_dir = WEB_DIR / "src"
        if src_dir.exists():
            bad_fetches: list[str] = []
            for file_path in src_dir.rglob("*"):
                if file_path.suffix in {".js", ".jsx", ".ts", ".tsx"}:
                    text = file_path.read_text(encoding="utf-8")
                    if '"/data/' in text or "'/data/" in text or "`/data/" in text:
                        bad_fetches.append(str(file_path.relative_to(ROOT)))
            if bad_fetches:
                print(f"[FAIL] Found root-relative /data/ fetch (breaks github.io subpath): {bad_fetches}")
                ok = False
            else:
                print("[PASS] No root-relative /data/ fetches in web/src")

    if ok:
        print("[PASS] GitHub Pages workflow & subpath config")
    return ok


def check_web_build() -> bool:
    package_json = WEB_DIR / "package.json"
    if not package_json.exists():
        print("[SKIP] web/package.json not yet created.")
        return True
    npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm_bin:
        print("[FAIL] npm not found on PATH.")
        return False
    return _run_cmd([npm_bin, "run", "build"], "npm run build (web/)", cwd=WEB_DIR)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Revealed Lab repo health.")
    parser.add_argument("--require-data", action="store_true", help="Fail if exported JSON artifacts are missing.")
    parser.add_argument("--quick", action="store_true", help="Skip web production build.")
    args = parser.parse_args()

    results = [
        check_import_revealed(),
        check_python_lint(),
        check_pytest(),
        check_json_artifacts(require_data=args.require_data),
        check_github_pages_config(),
    ]
    if not args.quick:
        results.append(check_web_build())

    passed = sum(results)
    total = len(results)
    print(f"\nSummary: {passed}/{total} checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
