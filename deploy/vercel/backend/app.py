"""Vercel entrypoint (FastAPI). The API runs from the hash-verified runtime snapshot in ./runtime and the verified model artifacts in ./models;
it never reads the raw CSVs and never imports MLflow, training or registration code."""
import os
from pathlib import Path

os.environ.setdefault("RUNTIME_DIR", str(Path(__file__).resolve().parent / "runtime"))

from api.main import app  # noqa: E402,F401  (Vercel looks for the `app` variable)
