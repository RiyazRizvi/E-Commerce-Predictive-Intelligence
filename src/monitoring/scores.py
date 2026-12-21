"""Prediction monitoring: how the model's OUTPUTS differ between two windows, using the existing `src.inference.Predictor`.

No ground truth is needed. Regression: distribution of predicted days (PSI, KS, mean shift, negative predictions). Classification:
distribution of probabilities plus the ALERT RATE (share with probability >= the stored threshold). A change in outputs says the
inputs moved; it does not say the model got better or worse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.inference.predictor import Predictor
from src.monitoring.config import MonitoringConfig, grade, worst
from src.monitoring.drift import numeric_drift

SCORE_COLUMN = {"regression": "predicted_days", "binary_classification": "probability"}


def _quantiles(s: pd.Series) -> dict:
    return {f"p{int(q * 100):02d}": float(s.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}


def monitor_predictions(predictor: Predictor, model_id: str, X_reference: pd.DataFrame, X_current: pd.DataFrame,
                        cfg: MonitoringConfig = MonitoringConfig()) -> dict:
    bundle = predictor.loader.load(model_id)
    col = SCORE_COLUMN[bundle.task_type]
    ref, cur = predictor.predict(model_id, X_reference), predictor.predict(model_id, X_current)
    s_ref, s_cur = ref[col], cur[col]
    dist = numeric_drift(s_ref, s_cur, cfg)
    rec = {"model_id": model_id, "task_type": bundle.task_type, "model_version": bundle.version, "production_ready": bundle.production_ready,
           "score_column": col, "score_distribution": dist,
           "reference_summary": {"mean": float(s_ref.mean()), **_quantiles(s_ref)}, "current_summary": {"mean": float(s_cur.mean()), **_quantiles(s_cur)},
           "validation_reference": ref.attrs.get("validation"), "validation_current": cur.attrs.get("validation")}
    statuses = [dist["status"]] if dist["status"] != "insufficient_data" else []
    if bundle.task_type == "binary_classification":
        a_ref, a_cur = float(ref["predicted_class"].mean()), float(cur["predicted_class"].mean())
        s = grade(abs(a_cur - a_ref), cfg.alert_rate_change_warn, cfg.alert_rate_change_alert)
        rec["alert_rate"] = {"threshold": bundle.threshold, "reference": a_ref, "current": a_cur, "absolute_change": a_cur - a_ref,
                             "relative_change": (a_cur / a_ref - 1) if a_ref > 0 else None, "status": s}
        statuses.append(s)
    else:
        shift = float(s_cur.mean() - s_ref.mean())
        s = grade(abs(shift), cfg.mean_shift_days_warn, cfg.mean_shift_days_alert)
        rec["mean_shift_days"] = {"shift": shift, "status": s}
        rec["negative_predictions"] = {"reference": int((s_ref < 0).sum()), "current": int((s_cur < 0).sum()), "handling": "returned unchanged, not clipped (D-62)"}
        statuses.append(s)
    rec["status"] = dist["status"] if dist["status"] == "insufficient_data" else worst(*statuses)
    return rec
