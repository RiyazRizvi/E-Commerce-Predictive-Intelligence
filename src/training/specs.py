"""Frozen experiment definitions of the four existing models, written down from the notebooks and the recorded sidecars.

A spec is DATA: it does not train anything. `tests/test_training.py` proves each spec builds the same estimator configuration as the
stored artifact, so extracting the code did not change the experiment. Nothing here may be edited to chase a better number on the
reserved test window (consumed, D-52): the training package has no reserved-window evaluation path at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CANDIDATE_ROOT_NAME = "candidates"
ALERT_BUDGET = 0.30                                              # D-40 / notebooks 05 and 06: highest recall within a 30% alert budget
THRESHOLD_GRID_LATE = tuple(round(float(t), 3) for t in np.arange(0.005, 0.505, 0.005))        # notebook 05 cell 60
THRESHOLD_GRID_DISSATISFACTION = tuple(round(float(t), 3) for t in np.arange(0.01, 1.01, 0.01))   # notebook 06 cell 33


@dataclass(frozen=True)
class TrainingSpec:
    model_id: str
    task: str                                  # regression | classification | clustering
    use_case: str | None                       # load_modelling_data use case
    feature_config: str | None                 # "full" | "reduced" (supervised) / None
    preprocessor: str | None                   # make_preprocessor kind
    estimator: str                             # key understood by factories.build_estimator
    params: dict = field(default_factory=dict)
    target_transform: str = "none"
    training_strategy: str = "expanding"       # expanding | rolling_3_months (final fit window)
    threshold: float | None = None             # recorded decision threshold (never re-chosen silently)
    threshold_grid: tuple = ()                 # candidate thresholds of the original experiment
    sidecar_stem: str = ""
    search_space: dict = field(default_factory=dict)
    search_kind: str = ""                      # grid | random
    search_scoring: str = ""
    notebook: str = ""
    expected_final_records: int | None = None


SPECS: dict[str, TrainingSpec] = {
    "delivery_duration": TrainingSpec(
        "delivery_duration", "regression", "delivery_duration", "full", "tree", "xgb_regressor",
        params=dict(objective="reg:squarederror", colsample_bytree=0.5, learning_rate=0.1, max_depth=3, n_estimators=300, n_jobs=-1,
                    random_state=42, reg_lambda=10, subsample=1.0, tree_method="hist"),
        target_transform="none (raw days; hyperparameters were tuned under a log-target wrapper, a recorded inconsistency)",
        sidecar_stem="delivery_duration_pipeline", notebook="04_delivery_regression.ipynb (cells 60-89)", expected_final_records=75429,
        search_kind="random", search_scoring="neg_mean_absolute_error",
        search_space={"n_estimators": [100, 200, 300, 500], "max_depth": [2, 3, 5, 7], "learning_rate": [0.01, 0.03, 0.05, 0.1],
                      "subsample": [0.7, 0.8, 1.0], "colsample_bytree": [0.5, 0.8, 1.0], "reg_lambda": [1, 5, 10]}),
    "late_delivery": TrainingSpec(
        "late_delivery", "classification", "late_delivery", "full", "linear", "logistic",
        params=dict(C=0.1, max_iter=2000), threshold=0.04, threshold_grid=THRESHOLD_GRID_LATE, sidecar_stem="late_delivery_classifier", notebook="05_late_delivery_classification.ipynb (cells 48-89)",
        expected_final_records=75429, search_kind="grid", search_scoring="average_precision",
        search_space={"model__C": [0.1, 1, 10], "model__class_weight": [None, "balanced"]}),
    "customer_dissatisfaction": TrainingSpec(
        "customer_dissatisfaction", "classification", "dissatisfaction_early", "full", "linear", "logistic",
        params=dict(C=0.01, max_iter=1000, random_state=42), threshold=0.13, threshold_grid=THRESHOLD_GRID_DISSATISFACTION, training_strategy="rolling_3_months",
        sidecar_stem="customer_dissatisfaction_classifier", notebook="06_customer_dissatisfaction_classification.ipynb (cells 17-59)",
        expected_final_records=18122, search_kind="grid", search_scoring="average_precision",
        search_space={"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]}),
    "seller_segmentation": TrainingSpec(
        "seller_segmentation", "clustering", None, None, None, "kmeans",
        params=dict(n_clusters=3, n_init=20, random_state=42), sidecar_stem="seller_segmentation", notebook="06_seller_segmentation.ipynb (cells 14-66)",
        expected_final_records=375),
}

# Segmentation: the 12 'reduced' features (notebook 06 cell 14) from the full 17 profile features, snapshot 2018-03-01, eligibility >= 30.
SEGMENTATION_SNAPSHOT = "2018-03-01"
SEGMENTATION_REMOVED_FEATURES = ["mean_score", "freight_share", "n_categories", "cross_state_share", "n_customer_states"]
ROLLING_MONTHS = 3
FINAL_CUTOFF = "2018-06-01"                                        # the reserved-window start: rolling windows END here, nothing after it is read
