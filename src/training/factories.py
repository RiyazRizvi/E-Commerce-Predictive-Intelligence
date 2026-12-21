"""Build UNFITTED estimators / pipelines from a TrainingSpec (the same objects the notebooks built)."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from xgboost import XGBRegressor

from src.models.clustering.preprocessing import make_segmentation_pipeline
from src.preprocessing.pipelines import log_target_regressor, make_preprocessor, with_estimator
from src.training.specs import SPECS, TrainingSpec


def build_estimator(spec: TrainingSpec):
    if spec.estimator == "xgb_regressor":
        return XGBRegressor(**spec.params)
    if spec.estimator == "logistic":
        return LogisticRegression(**spec.params)
    raise ValueError(f"no estimator factory for {spec.estimator!r}")


def build_pipeline(spec: TrainingSpec | str, cols: dict | None = None, features: list[str] | None = None):
    """Supervised: preprocessing(cols) + estimator, exactly `with_estimator(make_preprocessor(kind, cols), estimator)`. Clustering: pass `features`."""
    spec = SPECS[spec] if isinstance(spec, str) else spec
    if spec.task == "clustering":
        return make_segmentation_pipeline(features, **spec.params)
    return with_estimator(make_preprocessor(spec.preprocessor, cols), build_estimator(spec))
