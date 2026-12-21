"""Raw order -> 29 features -> predictions from the three supervised models (the serving path).

`OrderScorer` is glue only: `FeatureBuilder` (src/features/serving.py) makes the features, `score_batch` (existing inference
layer) validates them against each model's contract and predicts. Nothing is imputed, clipped or retried here. A raw order
that violates the contract raises `RawOrderError` before any model is touched; features that violate a model contract
raise `SchemaValidationError`, exactly as for precomputed features.
"""
from __future__ import annotations

import pandas as pd

from src.features.serving import FeatureBuilder
from src.inference.batch import SUPERVISED_MODEL_IDS, score_batch
from src.inference.predictor import Predictor


class OrderScorer:
    def __init__(self, builder: FeatureBuilder, predictor: Predictor | None = None, model_ids=SUPERVISED_MODEL_IDS):
        self.builder, self.predictor, self.model_ids = builder, predictor or Predictor(), tuple(model_ids)

    def score(self, orders) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (features, predictions), both indexed by order_id in the input order. `orders`: RawOrder / dict / iterable / (header, items)."""
        features = self.builder.build(orders)
        predictions = score_batch(self.predictor, features, self.model_ids)
        predictions.attrs["history_horizon"] = features.attrs.get("history_horizon")
        return features, predictions
