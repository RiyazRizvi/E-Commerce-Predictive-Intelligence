"""Explicit registration of a trained CANDIDATE in MLflow. Never automatic, never a promotion.

Requires `confirm=True` (CLI: `--confirm`). Adds a NEW registry version of the model name with tags run_type=training_candidate,
production_ready=false; sets no alias and no stage. The existing versions and the verified artifacts in models/ are untouched.
Idempotent by artifact hash (the same candidate is never registered twice).
"""
from __future__ import annotations

from pathlib import Path

from src.tracking.mlflow_registry import ImportResult, import_historical_model


class ConfirmationRequired(Exception):
    pass


def register_candidate(candidate_dir: Path | str, model_id: str, *, tracking_uri: str, confirm: bool = False, artifact_root: str | None = None) -> ImportResult:
    if not confirm:
        raise ConfirmationRequired("registering a candidate changes the registry; pass confirm=True (CLI: --confirm). Nothing was registered.")
    d = Path(candidate_dir)
    if not (d / "manifest.json").exists():
        raise FileNotFoundError(f"{d} is not a candidate directory (no manifest.json)")
    return import_historical_model(model_id, tracking_uri=tracking_uri, models_dir=d, kind="training_candidate", artifact_root=artifact_root)
