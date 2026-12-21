"""Reusable batch scoring: many models over one frame, record ids preserved.

`score_batch` calls the Predictor once per model (optionally in row chunks to bound memory) and joins the results on the
record id. Output columns are `<model_id>__<column>`. The input index IS the record id (for example `order_id`); pass
`id_column` to use a column instead. Row order and ids are verified to be unchanged. Nothing is imputed, clipped or dropped
here: a validation failure raises and no partial output is returned.
"""
from __future__ import annotations

from typing import Sequence

import pandas as pd

from src.inference.contracts import check_frame_structure
from src.inference.errors import InferenceError, SchemaValidationError
from src.inference.predictor import Predictor

SUPERVISED_MODEL_IDS = ("delivery_duration", "late_delivery", "customer_dissatisfaction")


def score_batch(predictor: Predictor, X: pd.DataFrame, model_ids: Sequence[str] = SUPERVISED_MODEL_IDS, *,
                chunk_size: int | None = None, id_column: str | None = None, allow_extra_columns: bool = True) -> pd.DataFrame:
    """Score every row of `X` with each model in `model_ids` (supervised order models); return one combined frame.

    chunk_size: score `chunk_size` rows at a time (results are identical to unchunked scoring; only peak memory changes).
    id_column: use this column as the record id instead of the index (it is not treated as a feature).
    """
    if chunk_size is not None and chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not model_ids:
        raise ValueError("model_ids is empty")
    if id_column is not None:
        if id_column not in X.columns:
            raise SchemaValidationError(f"id_column {id_column!r} not in the input", [{"problem": "missing column", "column": id_column}])
        if X[id_column].isna().any():
            raise SchemaValidationError(f"id_column {id_column!r} has missing values", [{"problem": "missing record ids", "column": id_column}])
        X = X.set_index(id_column)
    check_frame_structure(X)
    n = len(X)
    pieces = []
    for model_id in model_ids:
        if chunk_size is None or chunk_size >= n:
            res = predictor.predict(model_id, X, allow_extra_columns=allow_extra_columns)
        else:
            parts = [predictor.predict(model_id, X.iloc[i:i + chunk_size], allow_extra_columns=allow_extra_columns) for i in range(0, n, chunk_size)]
            res = pd.concat(parts)
        if not res.index.equals(X.index):
            raise InferenceError(f"{model_id}: output record ids differ from the input (order or ids changed)")
        pieces.append(res.add_prefix(f"{model_id}__"))
    out = pd.concat(pieces, axis=1)
    out.index.name = X.index.name
    out.attrs["models"] = {m: p.attrs.get("model_version") for m, p in zip(model_ids, pieces)}
    return out
