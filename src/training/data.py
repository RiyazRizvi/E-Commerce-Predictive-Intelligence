"""Training data selection for each model, using the existing project functions. DEVELOPMENT rows only: the reserved test window is
never loaded (`include_reserved_test` is not exposed)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data.loading import PROCESSED_DIR, TEST_START
from src.features.dataset import load_modelling_data
from src.training.specs import FINAL_CUTOFF, ROLLING_MONTHS, SEGMENTATION_REMOVED_FEATURES, SEGMENTATION_SNAPSHOT, SPECS, TrainingSpec


@dataclass
class SupervisedData:
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    cols: dict
    folds: list            # (name, train_ids, validation_ids), chronological, label-mature
    final_ids: pd.Index    # final training rows (label maturity applied at 2018-06-01; rolling window applied for dissatisfaction)


def load_supervised(spec: TrainingSpec | str, processed_dir=PROCESSED_DIR) -> SupervisedData:
    spec = SPECS[spec] if isinstance(spec, str) else spec
    d = load_modelling_data(spec.use_case, config=spec.feature_config, include_reserved_test=False, in_dir=processed_dir)
    assert (d["meta"]["split"] == "development").all()
    final = d["final_train"]
    if spec.training_strategy == "rolling_3_months":
        start = pd.Timestamp(FINAL_CUTOFF) - pd.DateOffset(months=ROLLING_MONTHS)
        ts = pd.to_datetime(d["meta"].loc[final, "purchase_ts"])
        final = final[(ts >= start).to_numpy()]
    assert d["meta"].loc[final, "purchase_ts"].max() < TEST_START
    return SupervisedData(d["X"], d["y"].astype(float if spec.task == "regression" else int), d["meta"], d["cols"], d["folds"], final)


def load_segmentation_frame(processed_dir=PROCESSED_DIR) -> tuple[pd.DataFrame, list[str]]:
    from src.features.seller_profile import PROFILE_FEATURES
    p = pd.read_parquet(f"{processed_dir}/seller_profiles_snapshot_{SEGMENTATION_SNAPSHOT}.parquet")
    p = p[p["eligible_for_segmentation"]].reset_index(drop=True)
    features = [c for c in PROFILE_FEATURES if c not in SEGMENTATION_REMOVED_FEATURES]
    return p, features
