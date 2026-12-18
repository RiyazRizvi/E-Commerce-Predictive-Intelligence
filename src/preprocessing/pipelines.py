"""Reusable preprocessing factories built from scikit-learn parts (Task 8).

Three factories share one interface and return an UNFITTED ColumnTransformer:
    make_linear_preprocessor    impute -> (log1p) -> scale; one-hot categoricals     (Ridge/Lasso/Logistic/OLS)
    make_tree_preprocessor      impute only (no scaling, no log); one-hot categoricals (trees, forests, boosting)
    make_distance_preprocessor  scaled numerics + one-hot categoricals for distance-based models (KNN, K-Means, SVM)

Everything that is learned (medians, most-frequent values, scaler mean/scale, one-hot categories, rare-category grouping)
is learned by .fit() on the training rows given to it. Inside cross-validation call fit() on each training fold only; the
factory never sees validation or test rows. Explicit missing-value flags already exist as columns of the feature table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

from src.features.schema import PROHIBITED_INPUTS

MIN_CATEGORY_FREQUENCY = 0.002      # categories below this training share are grouped as 'infrequent' (fit on training only)


def clip_log1p(x):
    """log(1 + x) with negatives clipped to 0 so unseen data can never produce NaN (all candidate columns are >= 0)."""
    return np.log1p(np.clip(x, 0, None))


def _scaler(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    if name in (None, "none"):
        return "passthrough"
    raise ValueError(f"unknown scaler {name!r}")


def _numeric(scaler: str | None, log: bool) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if log:
        steps.append(("log1p", FunctionTransformer(clip_log1p, feature_names_out="one-to-one")))
    if scaler not in (None, "none"):
        steps.append(("scale", _scaler(scaler)))
    return Pipeline(steps)


def _binary() -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True))])


def _categorical(min_frequency: float) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),      # explicit 'unknown' level (D-13)
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency, sparse_output=False)),
    ])


def _build(cols: dict[str, list[str]], *, scaler: str | None, log_mode: str, min_frequency: float) -> ColumnTransformer:
    """log_mode: 'replace' (log-candidates enter as log1p), 'both' (original AND log copy), 'none' (originals only)."""
    if log_mode not in ("replace", "both", "none"):
        raise ValueError("log_mode must be 'replace', 'both' or 'none'")
    log_cols = [c for c in cols.get("log", []) if c in cols["numeric"]] if log_mode != "none" else []
    plain = [c for c in cols["numeric"] if c not in log_cols] if log_mode == "replace" else list(cols["numeric"])
    parts = []
    if plain:
        parts.append(("num", _numeric(scaler, log=False), plain))
    if log_cols:
        parts.append(("numlog", _numeric(scaler, log=True), log_cols))
    if cols.get("binary"):
        parts.append(("bin", _binary(), cols["binary"]))
    if cols.get("categorical"):
        parts.append(("cat", _categorical(min_frequency), cols["categorical"]))
    ct = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=True)
    ct.set_output(transform="pandas")
    return ct


def make_linear_preprocessor(cols, *, scaler="standard", log_mode="replace", min_frequency=MIN_CATEGORY_FREQUENCY):
    return _build(cols, scaler=scaler, log_mode=log_mode, min_frequency=min_frequency)


def make_tree_preprocessor(cols, *, min_frequency=MIN_CATEGORY_FREQUENCY):
    """Trees are invariant to monotone transforms of a feature: no scaling and no log (log_mode='none')."""
    return _build(cols, scaler=None, log_mode="none", min_frequency=min_frequency)


def make_distance_preprocessor(cols, *, scaler="standard", log_mode="replace", min_frequency=MIN_CATEGORY_FREQUENCY):
    """Distance-based models (KNN, K-Means, SVM): numeric columns are scaled so no unit (grams vs km) dominates.

    Same steps as the linear factory. How strongly the many one-hot columns should weigh in a Euclidean distance is a
    modelling choice that is deliberately left to the clustering / KNN phase.
    """
    return _build(cols, scaler=scaler, log_mode=log_mode, min_frequency=min_frequency)


PREPROCESSOR_FACTORIES = {"linear": make_linear_preprocessor, "tree": make_tree_preprocessor, "distance": make_distance_preprocessor}


def make_preprocessor(kind: str, cols: dict[str, list[str]], **kw) -> ColumnTransformer:
    if kind not in PREPROCESSOR_FACTORIES:
        raise KeyError(f"kind must be one of {sorted(PREPROCESSOR_FACTORIES)}")
    return PREPROCESSOR_FACTORIES[kind](cols, **kw)


def with_estimator(preprocessor: ColumnTransformer, estimator) -> Pipeline:
    """Future training interface: Pipeline([preprocess, model]); fit it inside each fold so nothing leaks."""
    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


def log_target_regressor(regressor) -> TransformedTargetRegressor:
    """Optional mechanism to compare raw vs log(1 + days) targets: fit on log1p(y), predictions come back in days."""
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)


# --------------------------------------------------------------------------------------------- schema guards
def check_schema(X: pd.DataFrame, cols: dict[str, list[str]]) -> pd.DataFrame:
    """Return X restricted to the expected input columns, in a fixed order; fail loudly on a schema mismatch."""
    expected = cols["numeric"] + cols["binary"] + cols["categorical"]
    bad = sorted(set(expected) & PROHIBITED_INPUTS)
    if bad:
        raise ValueError(f"prohibited columns requested as inputs: {bad}")
    missing = [c for c in expected if c not in X.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")
    non_numeric = [c for c in cols["numeric"] + cols["binary"] if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise ValueError(f"numeric/binary inputs with non-numeric dtype: {non_numeric}")
    return X[expected]


def describe_fitted(preprocessor: ColumnTransformer) -> dict:
    """JSON-friendly description of a fitted preprocessor: input schema and output feature names (no data)."""
    return {"input_columns": list(preprocessor.feature_names_in_), "output_features": list(preprocessor.get_feature_names_out()),
            "n_outputs": int(len(preprocessor.get_feature_names_out()))}
