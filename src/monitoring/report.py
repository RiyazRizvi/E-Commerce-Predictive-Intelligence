"""Structured monitoring report (a plain dict, JSON-serialisable) for a future dashboard. Historical replay only."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference import Predictor
from src.inference.batch import SUPERVISED_MODEL_IDS
from src.monitoring.config import MonitoringConfig, worst
from src.monitoring.drift import feature_drift
from src.monitoring.scores import monitor_predictions

SCHEMA_VERSION = "monitoring_report/1.1"  # 1.1: additive `bins` (numeric) and `levels` (categorical) plotting data


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o)
    return o


def build_monitoring_report(reference: pd.DataFrame, current: pd.DataFrame, *, kinds: dict[str, str], predictor: Predictor | None = None,
                            model_ids=SUPERVISED_MODEL_IDS, cfg: MonitoringConfig = MonitoringConfig(), windows: dict | None = None,
                            top_n: int = 5) -> dict:
    """Compare two frames of model inputs. `reference` / `current`: one row per order, columns = feature names in `kinds`."""
    feats = feature_drift(reference, current, kinds, cfg)
    counts = {s: sum(1 for f in feats if f["status"] == s) for s in ("ok", "warn", "alert", "insufficient_data")}
    ranked = sorted((f for f in feats if f.get("psi") is not None), key=lambda f: -f["psi"])
    preds = []
    if predictor is not None:
        X_ref, X_cur = reference[list(kinds)], current[list(kinds)]
        preds = [monitor_predictions(predictor, m, X_ref, X_cur, cfg) for m in model_ids]
    statuses = [f["status"] for f in feats if f["status"] != "insufficient_data"] + [p["status"] for p in preds if p["status"] != "insufficient_data"]
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "historical_replay",
        "windows": windows or {"reference_rows": len(reference), "current_rows": len(current)},
        "config": cfg.as_dict(),
        "summary": {"overall_status": worst(*statuses), "feature_status_counts": counts, "n_features": len(feats),
                    "top_psi": [{"feature": f["feature"], "psi": f["psi"], "ks_statistic": f.get("ks_statistic"), "status": f["status"]} for f in ranked[:top_n]],
                    "prediction_status": {p["model_id"]: p["status"] for p in preds}},
        "features": feats,
        "predictions": preds,
        "performance": {"status": "no_ground_truth",
                        "reason": "historical replay: no live outcomes. Replay windows are inside the training window (in-sample) and the only later window is "
                                  "the reserved test window, which is not re-evaluated. See src.monitoring.performance.evaluate_delayed for the delayed-label mechanism."},
        "model_limitations": {p["model_id"]: {"production_ready": p["production_ready"], "model_version": p["model_version"]} for p in preds},
        "interpretation": ["Drift describes how inputs or outputs differ between windows; it does not measure model quality.",
                           "Thresholds are heuristics (see config).",
                           "Models are experimental and not approved for operational decisions; no retraining or promotion is triggered by this report."],
    }
    if predictor is not None:
        for p in preds:
            md = predictor.loader.load(p["model_id"]).metadata
            report["model_limitations"][p["model_id"]]["limitations"] = md.get("limitations", [])
    return _clean(report)


def write_report(report: dict, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return path
