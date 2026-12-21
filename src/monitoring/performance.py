"""Delayed ground-truth performance monitoring (the MECHANISM; this project has no live outcomes).

In production a label arrives late (delivery after days, a review after weeks). Performance can be judged only on predictions whose
label has ALREADY BEEN OBSERVED at the evaluation time `as_of`, and only on rows the model did not train on. This module enforces
both, and reports label coverage so a number is never presented without how many rows stand behind it.

Historical replay does NOT call it on the project data: every replay window is inside the training window (in-sample), and the only
later window is the reserved test window, which must not be re-evaluated. Without labels the status is `no_ground_truth`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loading import TEST_START


def evaluate_delayed(kind: str, predictions: pd.DataFrame, outcomes: pd.DataFrame | None, *, as_of: pd.Timestamp,
                     purchase_ts: pd.Series, train_end: pd.Timestamp = TEST_START, min_labels: int = 200) -> dict:
    """kind: 'regression' (predictions['predicted_days'], outcomes columns value, observed_at) or
    'classification' (predictions['probability', 'predicted_class'], outcomes value in {0,1}, observed_at).

    Only rows with purchase time >= `train_end` (out of sample) and label observed strictly before `as_of` are scored.
    """
    n_pred = int(len(predictions))
    base = {"status": None, "as_of": str(pd.Timestamp(as_of)), "n_predictions": n_pred, "n_labelled": 0, "label_coverage": 0.0, "metrics": None}
    if outcomes is None or len(outcomes) == 0:
        return {**base, "status": "no_ground_truth", "reason": "no outcomes supplied: labels have not been observed"}
    o = outcomes.reindex(predictions.index)
    seen = o["observed_at"].notna() & (o["observed_at"] < pd.Timestamp(as_of))
    oos = purchase_ts.reindex(predictions.index) >= pd.Timestamp(train_end)
    use = seen & oos
    base["n_in_sample_excluded"] = int((~oos).sum())
    base["n_labelled"] = int(use.sum())
    base["label_coverage"] = float(use.sum() / n_pred) if n_pred else 0.0
    if use.sum() < min_labels:
        return {**base, "status": "insufficient_labels" if oos.any() else "in_sample_only",
                "reason": f"{int(use.sum())} out-of-sample matured labels (< {min_labels}); not enough to judge"}
    p, y = predictions[use], o.loc[use, "value"].astype(float)
    if kind == "regression":
        err = p["predicted_days"].astype(float) - y
        m = {"mae": float(err.abs().mean()), "rmse": float(np.sqrt((err ** 2).mean())), "bias": float(err.mean())}
    elif kind == "classification":
        from sklearn.metrics import average_precision_score, roc_auc_score
        pred = p["predicted_class"].astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        m = {"base_rate": float(y.mean()), "alert_rate": float(pred.mean()), "precision": tp / max(int(pred.sum()), 1), "recall": tp / max(int(y.sum()), 1)}
        if y.nunique() == 2:
            m["roc_auc"], m["average_precision"] = float(roc_auc_score(y, p["probability"])), float(average_precision_score(y, p["probability"]))
    else:
        raise ValueError("kind must be 'regression' or 'classification'")
    return {**base, "status": "evaluated", "metrics": m,
            "caution": "labels that arrive late are biased toward fast outcomes (slow deliveries are still missing); read with label_coverage"}
