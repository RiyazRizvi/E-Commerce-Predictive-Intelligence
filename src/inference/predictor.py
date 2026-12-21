"""One predictor for all four models. It validates the input contract, runs the FITTED pipeline unchanged and shapes the output.

Output columns (identical to the notebook prototype) and the index of the input (record ids) is always preserved:
  regression      predicted_days | model_version | production_ready
  classification  probability | predicted_class | threshold | model_version | production_ready
  clustering      cluster_id | segment | model_version | production_ready

Invalid-output handling (nothing is silently repaired):
  * regression values are returned exactly as the model produced them. Non-finite values raise InvalidPredictionError.
    NEGATIVE predictions are NOT clipped: they are kept, counted and listed in `result.attrs["negative_predictions"]` so the
    caller decides (a negative delivery time is not physically meaningful, but changing it is a modelling decision, D-59).
  * probabilities must be finite and inside [0, 1], otherwise InvalidPredictionError.
  * a cluster label without a name raises InvalidPredictionError.
All models are experimental: `production_ready` is carried through from the model metadata (False for every current model).
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from src.inference.contracts import SELLER_ELIGIBILITY_COLUMN, check_frame_structure, validate_features, validate_seller_eligibility
from src.inference.errors import EligibilityError, InvalidPredictionError, SchemaValidationError
from src.inference.loader import TASK_CLASSIFICATION, TASK_CLUSTERING, TASK_REGRESSION, ModelBundle, ModelLoader

INELIGIBLE_SEGMENT = None       # segment value for excluded sellers when on_ineligible="exclude"


class Predictor:
    """Stateless apart from the loader's cache; safe to reuse for many calls."""

    def __init__(self, loader: ModelLoader | None = None):
        self.loader = loader if loader is not None else ModelLoader()

    # ------------------------------------------------------------------ public API
    def predict(self, model_id: str, X: pd.DataFrame, *, allow_extra_columns: bool = True,
                on_ineligible: Literal["raise", "exclude"] = "raise") -> pd.DataFrame:
        """Score `X` with one model. `on_ineligible` only matters for seller segmentation (see `_predict_clustering`)."""
        bundle = self.loader.load(model_id)
        if bundle.task_type == TASK_CLUSTERING:
            return self._predict_clustering(bundle, X, allow_extra_columns, on_ineligible)
        check_frame_structure(X)
        Xv, report = validate_features(X, bundle.contract, allow_extra_columns=allow_extra_columns, categorical_levels=bundle.categorical_levels)
        if bundle.task_type == TASK_REGRESSION:
            result = self._predict_regression(bundle, Xv)
        elif bundle.task_type == TASK_CLASSIFICATION:
            result = self._predict_classification(bundle, Xv)
        else:                                               # unreachable: the loader rejects unknown task types
            raise InvalidPredictionError(f"unsupported task {bundle.task_type}")
        return self._finish(result, bundle, report.as_dict())

    # ------------------------------------------------------------------ per task
    @staticmethod
    def _predict_regression(bundle: ModelBundle, Xv: pd.DataFrame) -> pd.DataFrame:
        values = np.asarray(bundle.pipeline.predict(Xv), dtype=float)
        bad = ~np.isfinite(values)
        if bad.any():
            raise InvalidPredictionError(f"{bundle.model_id}: {int(bad.sum())} non-finite predictions (e.g. record {Xv.index[bad][0]!r})")
        result = pd.DataFrame({"predicted_days": values}, index=Xv.index)
        neg = values < 0
        result.attrs["negative_predictions"] = {"count": int(neg.sum()), "record_ids": Xv.index[neg][:100].tolist(),
                                                "handling": "returned unchanged (not clipped)"}
        return result

    @staticmethod
    def _predict_classification(bundle: ModelBundle, Xv: pd.DataFrame) -> pd.DataFrame:
        classes = list(bundle.pipeline.classes_)
        if 1 not in classes:
            raise InvalidPredictionError(f"{bundle.model_id}: positive class 1 not in {classes}")
        proba = np.asarray(bundle.pipeline.predict_proba(Xv)[:, classes.index(1)], dtype=float)
        if not np.isfinite(proba).all() or (proba < 0).any() or (proba > 1).any():
            raise InvalidPredictionError(f"{bundle.model_id}: probabilities outside [0, 1] or non-finite")
        return pd.DataFrame({"probability": proba, "predicted_class": (proba >= bundle.threshold).astype(int),
                             "threshold": bundle.threshold}, index=Xv.index)

    def _predict_clustering(self, bundle: ModelBundle, X: pd.DataFrame, allow_extra_columns: bool, on_ineligible: str) -> pd.DataFrame:
        """Eligibility is enforced BEFORE any feature is used: sellers with fewer than `min_delivered_orders` delivered
        single-seller orders never reach the clustering pipeline.

        on_ineligible="raise" (default): any ineligible seller raises EligibilityError and nothing is scored.
        on_ineligible="exclude": ineligible sellers stay in the output (ids preserved) with cluster_id <NA> (Int64) and
        segment None; only eligible sellers are validated and scored. Ids of excluded sellers: `result.attrs["ineligible_ids"]`.
        """
        if on_ineligible not in ("raise", "exclude"):
            raise ValueError("on_ineligible must be 'raise' or 'exclude'")
        check_frame_structure(X)
        eligible = validate_seller_eligibility(X, bundle.contract.eligibility_column or SELLER_ELIGIBILITY_COLUMN, bundle.min_delivered_orders)
        n_bad = int((~eligible).sum())
        if n_bad and on_ineligible == "raise":
            raise EligibilityError(f"{n_bad} of {len(X)} sellers have fewer than {bundle.min_delivered_orders} delivered single-seller orders "
                                   f"(e.g. {X.index[~eligible][:5].tolist()}); segmentation is only defined for eligible sellers")
        sub = X[eligible]
        if len(sub) == 0:
            raise EligibilityError("no eligible seller in the input; nothing to score")
        Xv, report = validate_features(sub, bundle.contract, allow_extra_columns=allow_extra_columns)
        labels = np.asarray(bundle.pipeline.predict(Xv))
        unknown = [int(l) for l in np.unique(labels) if int(l) not in bundle.cluster_names]
        if unknown:
            raise InvalidPredictionError(f"{bundle.model_id}: cluster labels without a name: {unknown}")
        if n_bad == 0:
            result = pd.DataFrame({"cluster_id": labels, "segment": [bundle.cluster_names[int(l)] for l in labels]}, index=Xv.index)
        else:
            cid = pd.Series(pd.array([pd.NA] * len(X), dtype="Int64"), index=X.index)
            seg = pd.Series([INELIGIBLE_SEGMENT] * len(X), index=X.index, dtype=object)
            cid.loc[Xv.index] = labels
            seg.loc[Xv.index] = [bundle.cluster_names[int(l)] for l in labels]
            result = pd.DataFrame({"cluster_id": cid, "segment": seg}, index=X.index)
            result.attrs["ineligible_ids"] = X.index[~eligible].tolist()
        return self._finish(result, bundle, report.as_dict())

    # ------------------------------------------------------------------ output
    @staticmethod
    def _finish(result: pd.DataFrame, bundle: ModelBundle, validation: dict) -> pd.DataFrame:
        result["model_version"] = bundle.version
        result["production_ready"] = bundle.production_ready
        result.attrs.update({"model_id": bundle.model_id, "model_version": bundle.version, "validation": validation,
                             "status": bundle.metadata["status"]})
        return result
