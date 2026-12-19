"""Chronological splitting: reserved test window, expanding-window validation folds, label maturity.

Rules
  * The reserved test window (purchases 2018-06-01..2018-08-31) and the immature tail are never used for fitting,
    selection or tuning; here they only receive the role 'reserved_test' / 'immature_tail'.
  * Folds are ordered by PURCHASE time (the prediction time proxy).
  * A row may train a fold only if its label was OBSERVED before the validation window starts (label maturity): sorting
    by purchase date alone would let late-observed outcomes (long deliveries) leak across the boundary.
  * Training and validation order sets are disjoint by construction (asserted).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.loading import TEST_START

# Proposed validation windows: two months each, covering the Nov-2017 peak, the Feb-Mar 2018 spike and the May-2018
# promise change. Earlier months are too thin (2016 has a few hundred orders) to serve as validation.
DEFAULT_VAL_STARTS = ("2017-08-01", "2017-10-01", "2017-12-01", "2018-02-01", "2018-04-01")
DEFAULT_VAL_MONTHS = 2


@dataclass(frozen=True)
class Fold:
    name: str
    val_start: pd.Timestamp
    val_end: pd.Timestamp          # exclusive


def make_folds(val_starts=DEFAULT_VAL_STARTS, val_months: int = DEFAULT_VAL_MONTHS) -> list[Fold]:
    folds = []
    for i, s in enumerate(val_starts, 1):
        start = pd.Timestamp(s)
        end = min(start + pd.DateOffset(months=val_months), TEST_START)      # the last fold may not enter the test window
        folds.append(Fold(f"fold{i}", start, end))
    return folds


def fold_membership(meta: pd.DataFrame, population_col: str, obs_col: str, fold: Fold) -> pd.Series:
    """'train' / 'validation' / '' for each row of `meta` (index-aligned).

    train       in the population, split == development, purchased before the validation start AND label observed before it
    validation  in the population, split == development, purchased inside [val_start, val_end)
    """
    dev = (meta["split"] == "development") & meta[population_col]
    train = dev & (meta["purchase_ts"] < fold.val_start) & (meta[obs_col] < fold.val_start)
    val = dev & (meta["purchase_ts"] >= fold.val_start) & (meta["purchase_ts"] < fold.val_end)
    assert not (train & val).any(), "an order appears in both training and validation"
    role = pd.Series("", index=meta.index, dtype=object)
    role[train] = "train"
    role[val] = "validation"
    return role


FINAL_TRAIN_NAME = "final_train"


def final_train_fold() -> Fold:
    """Pseudo-fold for the last fit before the reserved test window: validation window is empty, the training rule is the
    fold rule with the reserved-window start as the cut-off (purchase AND label observation both before it)."""
    return Fold(FINAL_TRAIN_NAME, TEST_START, TEST_START)


def final_train_membership(meta: pd.DataFrame, population_col: str, obs_col: str) -> pd.Series:
    """'train' / '' per row: development rows whose purchase AND label observation precede the reserved window (D-37).

    Consequence (documented, not corrected): a row purchased shortly before the cut-off whose delivery completes after it is
    left out, so slow deliveries are under-represented among the latest purchases of the final training set.
    """
    role = fold_membership(meta, population_col, obs_col, final_train_fold())
    assert not (role == "validation").any()
    return role


def add_fold_columns(meta: pd.DataFrame, population_col: str, obs_col: str, folds: list[Fold]) -> pd.DataFrame:
    """Wide membership table: one column per fold for one use case."""
    return pd.DataFrame({f"{population_col}__{f.name}": fold_membership(meta, population_col, obs_col, f) for f in folds})


def split_counts(meta: pd.DataFrame, population_col: str, obs_col: str, folds: list[Fold]) -> pd.DataFrame:
    """Actual row counts per fold, plus the training rows that are dropped only because their label was not yet observed."""
    rows = []
    dev = (meta["split"] == "development") & meta[population_col]
    for f in folds:
        role = fold_membership(meta, population_col, obs_col, f)
        before = dev & (meta["purchase_ts"] < f.val_start)
        rows.append({"fold": f.name, "val_window": f"{f.val_start.date()} .. {(f.val_end - pd.Timedelta(days=1)).date()}",
                     "train_rows": int((role == "train").sum()), "validation_rows": int((role == "validation").sum()),
                     "purchased_before_val_but_label_not_yet_observed": int((before & ~(role == "train")).sum())})
    return pd.DataFrame(rows)


def window_counts(meta: pd.DataFrame, population_col: str) -> dict:
    """Row counts per top-level window for one use-case population."""
    p = meta[meta[population_col]]
    return {s: int((p["split"] == s).sum()) for s in ["development", "reserved_test", "immature_tail"]}


def final_train_counts(meta: pd.DataFrame, population_col: str, obs_col: str) -> dict:
    """Development rows kept / left out of the final training set because their label is observed on or after the cut-off."""
    dev = (meta["split"] == "development") & meta[population_col]
    kept = final_train_membership(meta, population_col, obs_col) == "train"
    return {"development_rows": int(dev.sum()), "final_train_rows": int(kept.sum()), "left_out_label_not_yet_observed": int((dev & ~kept).sum())}


def split_definition(folds: list[Fold]) -> dict:
    """Reusable, JSON-serialisable description of the split rules."""
    return {
        "development": "purchase < 2018-06-01", "reserved_test": "2018-06-01 <= purchase <= 2018-08-31",
        "immature_tail": "purchase > 2018-08-31",
        "folds": [{"name": f.name, "val_start": str(f.val_start.date()), "val_end_exclusive": str(f.val_end.date())} for f in folds],
        "train_rule": "purchase < val_start AND label observed < val_start (label maturity)",
        "validation_rule": "val_start <= purchase < val_end",
        "final_train_rule": "development AND purchase < 2018-06-01 AND label observed < 2018-06-01 (same rule, cut-off = reserved-window start)",
        "observation_time": {"delivery_duration": "order_delivered_customer_date", "late_delivery": "order_delivered_customer_date",
                             "dissatisfaction_early": "review_answer_timestamp", "dissatisfaction_post_delivery": "review_answer_timestamp"},
        "prediction_time": "order placement (purchase timestamp)",
        "test_policy": "never used for fitting, feature selection, tuning or evaluation in Phase 3",
    }
