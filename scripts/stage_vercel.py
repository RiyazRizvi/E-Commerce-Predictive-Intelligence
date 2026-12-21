"""Stage a clean, self-contained directory for `vercel deploy`. Run: python scripts/stage_vercel.py backend | frontend --backend-host <host>

Why stage? A deploy directory outside the git work-tree has no .gitignore, so the models and runtime snapshot (kept out of git) are uploaded
deterministically, and everything that must NOT be public (raw CSVs, processed tables, notebooks, docs, MLflow stores, credentials) simply is not
copied. Vercel then installs the Python dependencies on ITS Linux builders; nothing built on this Mac is uploaded.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC_PACKAGES = ("data", "features", "inference", "monitoring", "preprocessing", "deploy")      # what the API imports; no training / tracking
FORBIDDEN_SUFFIXES = (".csv", ".parquet", ".db", ".ipynb", ".env", ".pem", ".key")
FORBIDDEN_NAMES = ("raw", "processed", "mlartifacts", "mlruns", "notebooks", "docs", "node_modules", ".git", ".venv")
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")


def _clean(dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)


def audit(dest: Path) -> dict:
    files = [p for p in dest.rglob("*") if p.is_file()]
    bad = [str(p.relative_to(dest)) for p in files if p.suffix in FORBIDDEN_SUFFIXES or any(part in FORBIDDEN_NAMES for part in p.relative_to(dest).parts)]
    if bad:
        raise SystemExit(f"refusing to stage: forbidden files present: {bad[:10]}")
    return {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def stage_backend(dest: Path) -> dict:
    from src.deploy.snapshot import verify_snapshot, manifest_sha256
    runtime = ROOT / "runtime"
    verify_snapshot(runtime)                                      # hashes must match before anything is staged
    _clean(dest)
    shutil.copytree(ROOT / "api", dest / "api", ignore=IGNORE)
    (dest / "src").mkdir()
    shutil.copy(ROOT / "src" / "__init__.py", dest / "src" / "__init__.py")
    for pkg in BACKEND_SRC_PACKAGES:
        shutil.copytree(ROOT / "src" / pkg, dest / "src" / pkg, ignore=IGNORE)
    (dest / "models").mkdir()
    for p in (ROOT / "models").iterdir():
        if p.suffix in (".joblib", ".json"):
            shutil.copy(p, dest / "models" / p.name)
    shutil.copytree(runtime, dest / "runtime")
    for p in (ROOT / "deploy" / "vercel" / "backend").iterdir():
        shutil.copy(p, dest / p.name)
    shutil.copy(ROOT / "NOTICE", dest / "NOTICE")
    info = audit(dest)
    info["manifest_sha256"] = manifest_sha256(dest / "runtime")
    return info


def stage_frontend(dest: Path, backend_host: str) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*\.[a-z]{2,}", backend_host):
        raise SystemExit("--backend-host must be a bare host name such as ecommerce-pi-api.vercel.app (no scheme, no path)")
    _clean(dest)
    src = ROOT / "frontend"
    for name in ("package.json", "package-lock.json", "index.html", "tsconfig.json", "vite.config.ts"):
        shutil.copy(src / name, dest / name)
    shutil.copytree(src / "src", dest / "src", ignore=IGNORE)
    tpl = (ROOT / "deploy" / "vercel" / "frontend" / "vercel.json.template").read_text()
    (dest / "vercel.json").write_text(tpl.replace("__BACKEND_HOST__", backend_host))
    shutil.copy(ROOT / "NOTICE", dest / "NOTICE")
    return audit(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", choices=["backend", "frontend"])
    ap.add_argument("--backend-host")
    ap.add_argument("--out")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    if a.target == "backend":
        out = Path(a.out or ROOT / "build" / "vercel-backend")
        info = stage_backend(out)
    else:
        if not a.backend_host:
            raise SystemExit("--backend-host is required for the frontend")
        out = Path(a.out or ROOT / "build" / "vercel-frontend")
        info = stage_frontend(out, a.backend_host)
    print(f"staged {a.target} in {out}: {info['files']} files, {info['bytes'] / 1e6:.1f} MB" + (f"\nmanifest sha256 (pin as RUNTIME_MANIFEST_SHA256): {info['manifest_sha256']}" if "manifest_sha256" in info else ""))


if __name__ == "__main__":
    main()
