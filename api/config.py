"""Application settings from environment variables (see .env.example). Defaults run the app from a project checkout."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _list(name: str, default: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


def _default_runtime_dir() -> Path | None:
    """RUNTIME_DIR if set; on Vercel (VERCEL=1) the bundled ./runtime snapshot is used automatically. Never auto-enabled locally, so local runs and tests keep the raw-tables mode."""
    if os.getenv("RUNTIME_DIR"):
        return Path(os.environ["RUNTIME_DIR"])
    bundled = PROJECT_ROOT / "runtime"
    return bundled if os.getenv("VERCEL") and (bundled / "manifest.json").exists() else None


@dataclass(frozen=True)
class Settings:
    models_dir: Path = field(default_factory=lambda: Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models")))
    raw_dir: Path = field(default_factory=lambda: Path(os.getenv("RAW_DATA_DIR", PROJECT_ROOT / "data" / "raw")))
    processed_dir: Path = field(default_factory=lambda: Path(os.getenv("PROCESSED_DATA_DIR", PROJECT_ROOT / "data" / "processed")))
    reports_dir: Path = field(default_factory=lambda: Path(os.getenv("REPORTS_DIR", PROJECT_ROOT / "reports")))
    cors_origins: list[str] = field(default_factory=lambda: _list("CORS_ORIGINS", "http://127.0.0.1:5273,http://localhost:5273,http://127.0.0.1:8766,http://localhost:8766"))
    max_batch_orders: int = field(default_factory=lambda: int(os.getenv("MAX_BATCH_ORDERS", "200")))
    max_batch_sellers: int = field(default_factory=lambda: int(os.getenv("MAX_BATCH_SELLERS", "1000")))
    example_page_limit: int = 100
    # Serverless / public serving. RUNTIME_DIR switches the API to the hash-verified runtime snapshot (no raw CSVs needed).
    runtime_dir: Path | None = field(default_factory=lambda: _default_runtime_dir())
    runtime_manifest_sha256: str | None = field(default_factory=lambda: os.getenv("RUNTIME_MANIFEST_SHA256") or None)
    rate_limit_per_minute: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MINUTE", "0")))     # 0 = off (local / Docker)
    public_cache_seconds: int = field(default_factory=lambda: int(os.getenv("PUBLIC_CACHE_SECONDS", "0")))      # 0 = no CDN caching headers
    explicit_env: frozenset = field(default_factory=lambda: frozenset(k for k in ("MAX_BATCH_ORDERS", "RATE_LIMIT_PER_MINUTE", "PUBLIC_CACHE_SECONDS") if os.getenv(k) is not None))

