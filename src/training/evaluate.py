"""Evaluation on DEVELOPMENT folds only: chronological expanding-window cross-validation, out-of-fold predictions, alert-budget threshold
selection and (optionally) the original hyper-parameter searches. There is deliberately no function here that scores the reserved test
window: a number computed there could only be used for selection, which D-52 forbids."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, fbeta_score, log_loss, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)

from src.preprocessing.splits import make_folds
from src.training.data import SupervisedData
from src.training.factories import build_pipeline
from src.training.specs import ALERT_BUDGET, ROLLING_MONTHS, THRESHOLD_GRID_LATE as THRESHOLD_GRID, TrainingSpec


def evaluate_regression(y_true, y_pred) -> dict:
    """notebook 04's metric set (MAE, MSE, RMSE, R2) plus mean bias and the count of negative predictions."""
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred),
            "mean_bias": float(np.mean(np.asarray(y_pred) - np.asarray(y_true))), "negative_predictions": int((np.asarray(y_pred) < 0).sum())}


def evaluate_probabilities(y_true, p) -> dict:
    return {"ROC_AUC": roc_auc_score(y_true, p), "AP": average_precision_score(y_true, p), "Brier": brier_score_loss(y_true, p),
            "Log_Loss": log_loss(y_true, p), "base_rate": float(np.mean(y_true))}


def fold_train_ids(spec: TrainingSpec, data: SupervisedData, fold_name: str, train_ids: pd.Index) -> pd.Index:
    """Expanding window, or the rolling 3-month window ending at the fold's validation start (notebook 06 cell 21)."""
    if spec.training_strategy != "rolling_3_months":
        return train_ids
    start = {f.name: f.val_start for f in make_folds()}[fold_name] - pd.DateOffset(months=ROLLING_MONTHS)
    ts = pd.to_datetime(data.meta.loc[train_ids, "purchase_ts"])
    return train_ids[(ts >= start).to_numpy()]


def cross_validate(spec: TrainingSpec, data: SupervisedData, *, folds=None) -> dict:
    """Fit on each chronological training fold, score its validation fold. Returns per-fold metrics and pooled out-of-fold predictions."""
    rows, oof = [], []
    for name, train_ids, val_ids in (folds or data.folds):
        use = fold_train_ids(spec, data, name, train_ids)
        model = build_pipeline(spec, data.cols)
        model.fit(data.X.loc[use], data.y.loc[use])
        if spec.task == "regression":
            pred = model.predict(data.X.loc[val_ids])
            rows.append({"fold": name, "train_records": len(use), "validation_records": len(val_ids), **evaluate_regression(data.y.loc[val_ids], pred)})
            oof.append(pd.DataFrame({"order_id": val_ids, "fold": name, "actual": data.y.loc[val_ids].to_numpy(), "prediction": pred}))
        else:
            p = model.predict_proba(data.X.loc[val_ids])[:, 1]
            rows.append({"fold": name, "train_records": len(use), "validation_records": len(val_ids), **evaluate_probabilities(data.y.loc[val_ids], p)})
            oof.append(pd.DataFrame({"order_id": val_ids, "fold": name, "actual": data.y.loc[val_ids].to_numpy(), "probability": p}))
    per_fold = pd.DataFrame(rows)
    oof_df = pd.concat(oof, ignore_index=True)
    mean = per_fold.drop(columns=["fold"]).mean(numeric_only=True).to_dict()
    return {"per_fold": per_fold, "mean": mean, "oof": oof_df}


def threshold_table(actual, prob, grid=THRESHOLD_GRID) -> pd.DataFrame:
    """Metrics at each candidate threshold on pooled out-of-fold predictions (notebook 05 cell 60)."""
    actual, prob = np.asarray(actual), np.asarray(prob)
    out = []
    for t in grid:
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(actual, pred, labels=[0, 1]).ravel()
        out.append({"threshold": t, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "F2": fbeta_score(actual, pred, beta=2, zero_division=0),
                    "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn), "alert_rate": float(pred.mean())})
    return pd.DataFrame(out)


def select_threshold(actual, prob, budget: float = ALERT_BUDGET, grid=THRESHOLD_GRID) -> dict:
    """Highest recall (ties: highest precision) among thresholds whose alert rate is within `budget` (notebook 05 cell 61, notebook 06 cell 35)."""
    t = threshold_table(actual, prob, grid)
    eligible = t[t["alert_rate"] <= budget]
    if eligible.empty:
        raise ValueError("no threshold satisfies the alert budget")
    best = eligible.sort_values(["recall", "precision"], ascending=False).iloc[0].to_dict()
    best["alert_budget"] = budget
    return best


def run_search(spec: TrainingSpec, data: SupervisedData, *, n_iter: int = 20, folds=None):
    """The original search design on chronological folds: GridSearchCV for the logistic models (scoring average precision), RandomizedSearchCV
    for the XGBoost regressor (20 iterations, random_state 42, MAE, log-target wrapper as in notebook 04 cell 63). Returns the fitted search
    (refit=False). Selecting from it is a manual decision; it is never run by the training entry point's default path."""
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from src.preprocessing.pipelines import log_target_regressor
    splits = [(data.X.index.get_indexer(tr), data.X.index.get_indexer(va)) for _, tr, va in (folds or data.folds)]
    est = build_pipeline(spec, data.cols)
    if spec.search_kind == "grid":
        return GridSearchCV(est, spec.search_space, cv=splits, scoring=spec.search_scoring, refit=False, error_score="raise").fit(data.X, data.y)
    if spec.search_kind == "random":
        wrapped = log_target_regressor(est)
        space = {f"regressor__model__{k}": v for k, v in spec.search_space.items()}
        return RandomizedSearchCV(wrapped, space, n_iter=n_iter, cv=splits, scoring=spec.search_scoring, random_state=42, refit=False).fit(data.X, data.y)
    raise ValueError(f"{spec.model_id} has no search definition")
