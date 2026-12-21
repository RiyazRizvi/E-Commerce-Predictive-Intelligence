"""Train a CANDIDATE model (never an overwrite of models/) and write it with a sidecar + candidate manifest.

Outputs go to `candidates/<model_id>/<run_name>/` (git-ignored). The directory is refused if it is inside `models/`, or already exists.
A candidate is experimental by construction: `production_ready=false`, `approved_for_operational_decisions=false`, no promotion.
Its evaluation section holds DEVELOPMENT cross-validation results only; nothing is evaluated on the reserved test window.
"""
from __future__ import annotations

import copy
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data.loading import PROCESSED_DIR, PROJECT_ROOT
from src.inference.loader import DEFAULT_MODELS_DIR
from src.training import data as tdata
from src.training import evaluate as ev
from src.training.factories import build_pipeline
from src.training.specs import ALERT_BUDGET, SPECS, TrainingSpec

CANDIDATES_DIR = PROJECT_ROOT / "candidates"
MANIFEST_NAME = "manifest.json"


class UnsafeOutputError(Exception):
    pass


def check_output_dir(out_dir: Path, models_dir: Path = DEFAULT_MODELS_DIR) -> Path:
    out, models = Path(out_dir).resolve(), Path(models_dir).resolve()
    if out == models or models in out.parents:
        raise UnsafeOutputError(f"refusing to write inside {models}: existing verified artifacts are never overwritten and candidates are not promoted")
    if out.exists() and any(out.iterdir()):
        raise UnsafeOutputError(f"{out} already exists and is not empty; choose a new run name")
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_final(spec: TrainingSpec, processed_dir=PROCESSED_DIR) -> dict:
    """Fit the final model on its final training rows (development window, label-mature, rolling window where specified)."""
    if spec.task == "clustering":
        p, features = tdata.load_segmentation_frame(processed_dir)
        pipe = build_pipeline(spec, features=features)
        pipe.fit(p[features])
        return {"model": pipe, "features": features, "n_records": len(p), "X_example": p[features].head(5), "profiles": p}
    d = tdata.load_supervised(spec, processed_dir)
    pipe = build_pipeline(spec, d.cols)
    pipe.fit(d.X.loc[d.final_ids], d.y.loc[d.final_ids])
    return {"model": pipe, "features": list(d.X.columns), "n_records": len(d.final_ids), "data": d}


def train_candidate(model_id: str, run_name: str, *, out_root: Path = CANDIDATES_DIR, processed_dir=PROCESSED_DIR, models_dir: Path = DEFAULT_MODELS_DIR,
                    run_cv: bool = True) -> Path:
    spec = SPECS[model_id]
    out = check_output_dir(Path(out_root) / model_id / run_name, models_dir)
    fitted = fit_final(spec, processed_dir)
    evaluation: dict = {"note": "development-window chronological cross-validation only; the reserved test window was not read"}
    threshold = spec.threshold
    if run_cv and spec.task != "clustering":
        d = fitted["data"]
        cv = ev.cross_validate(spec, d)
        evaluation["cross_validation_development"] = {"mean": cv["mean"], "per_fold": cv["per_fold"].to_dict("records")}
        if spec.task == "classification":
            sel = ev.select_threshold(cv["oof"]["actual"], cv["oof"]["probability"], ALERT_BUDGET, spec.threshold_grid)
            evaluation["threshold_selection"] = {"rule": f"highest recall within a {ALERT_BUDGET:.0%} alert budget on pooled out-of-fold predictions", "selected": sel,
                                                 "recorded_threshold_of_the_existing_model": spec.threshold}
            threshold = spec.threshold            # the recorded threshold is kept; a different selected value is reported, never swapped in silently
    out.mkdir(parents=True, exist_ok=True)
    stem = SPECS[model_id].sidecar_stem
    artifact_path = out / f"{stem}.joblib"
    meta_src = json.loads((Path(models_dir) / f"{stem}.metadata.json").read_text())
    if spec.task == "regression":
        artifact = fitted["model"]
    elif spec.task == "classification":
        artifact = {"model": fitted["model"], "use_case": spec.use_case, "threshold": threshold, "feature_names": fitted["features"], "best_params": spec.params,
                    "training_records": fitted["n_records"], "calibration_enabled": False, "prediction_time": "order_placement", "production_ready": False,
                    "status": "experimental", "limitations": meta_src.get("limitations", []), "sklearn_version": sklearn.__version__, "python_version": sys.version}
    else:
        old = joblib.load(Path(models_dir) / f"{stem}.joblib")
        artifact = {"pipeline": fitted["model"], "features": fitted["features"], "cluster_names": old["cluster_names"], "algorithm": "KMeans", "n_clusters": 3,
                    "min_delivered_orders": old["min_delivered_orders"], "training_snapshot": "2018-03-01", "training_records": fitted["n_records"], "metrics": {}}
    joblib.dump(artifact, artifact_path)
    sha = _sha(artifact_path)
    md = copy.deepcopy(meta_src)
    md.update({"model_version": f"candidate-{run_name}", "generated_on": datetime.now(timezone.utc).date().isoformat(), "status": "experimental",
               "production_ready": False, "approved_for_operational_decisions": False, "evaluation": evaluation})
    md["artifact"].update({"sha256": sha, "size_bytes": artifact_path.stat().st_size, "modified": False, "tracked_in_git": False,
                           "file_modified_utc": datetime.fromtimestamp(artifact_path.stat().st_mtime, timezone.utc).isoformat()})
    md["training"] = {**md.get("training", {}), "n_records": fitted["n_records"], "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "run_type": "training_candidate", "spec": model_id}
    if spec.task == "clustering":
        md["output_contract"]["cluster_mapping_stability"] = ("CANDIDATE: cluster names are copied from the existing model and tied to ITS labels; refitting may permute "
                                                                "labels, so a human must re-assign names before any use")
    md["provenance"] = {**md.get("provenance", {}), "training_candidate": True, "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__}}
    (out / f"{stem}.metadata.json").write_text(json.dumps(_clean(md), indent=2, allow_nan=False))
    man_src = json.loads((Path(models_dir) / MANIFEST_NAME).read_text())
    entry = copy.deepcopy(next(e for e in man_src["models"] if e["model_id"] == model_id))
    entry.update({"artifact": artifact_path.name, "sha256": sha, "size_bytes": artifact_path.stat().st_size, "model_version": md["model_version"], "status": "experimental", "production_ready": False})
    manifest = {**{k: v for k, v in man_src.items() if k != "models"}, "models": [entry], "candidate": True}
    (out / MANIFEST_NAME).write_text(json.dumps(_clean(manifest), indent=2, allow_nan=False))
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o)
    return o
