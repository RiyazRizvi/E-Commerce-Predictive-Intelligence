"""Seller-segmentation preprocessing and pipeline, extracted unchanged from notebooks/06_seller_segmentation.ipynb (cells 16 and 59)."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

LOG_CANDIDATES = ["orders", "revenue", "avg_price", "avg_freight", "n_products", "n_categories", "median_distance_km", "mean_days"]


def make_clustering_preprocessor(features: list[str]) -> ColumnTransformer:
    log_cols = [c for c in features if c in LOG_CANDIDATES]
    other_cols = [c for c in features if c not in log_cols]
    log_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("log", FunctionTransformer(np.log1p)), ("scaler", StandardScaler())])
    regular_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    return ColumnTransformer([("log", log_pipeline, log_cols), ("regular", regular_pipeline, other_cols)])


def make_segmentation_pipeline(features: list[str], *, n_clusters: int = 3, n_init: int = 20, random_state: int = 42) -> Pipeline:
    """The 'reduced' deployable pipeline of the notebook: preprocessor -> KMeans(k=3, n_init=20, random_state=42)."""
    return Pipeline([("preprocessor", make_clustering_preprocessor(features)),
                     ("model", KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state))])
