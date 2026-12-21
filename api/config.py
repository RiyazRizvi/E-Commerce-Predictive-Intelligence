"""Application settings from environment variables (see .env.example). Defaults run the app from a project checkout."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _list(name: str, default: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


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
