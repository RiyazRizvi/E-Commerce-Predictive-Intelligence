"""JSON-safe conversion: NaN / inf -> null, numpy and pandas scalars -> Python, Timestamps -> ISO strings."""
from __future__ import annotations

import functools
import json
import math
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response


def to_jsonable(o: Any) -> Any:
    if o is None or isinstance(o, (str, bool)):
        return o
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return None if pd.isna(o) else str(pd.Timestamp(o))
    if o is pd.NA or o is pd.NaT:
        return None
    if isinstance(o, pd.Series):
        return to_jsonable(o.to_dict())
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    return str(o)


class SafeJSONResponse(JSONResponse):
    """Never emits NaN/Infinity (invalid JSON): they become null."""

    def render(self, content: Any) -> bytes:
        return json.dumps(to_jsonable(content), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def safe(fn):
    """Convert an endpoint's return value with `to_jsonable` BEFORE FastAPI's own encoder runs (it cannot handle numpy scalars)."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        out = fn(*a, **kw)
        return out if isinstance(out, Response) else to_jsonable(out)
    return wrapper


class SafeRouter(APIRouter):
    def add_api_route(self, path, endpoint, **kw):
        return super().add_api_route(path, safe(endpoint), **kw)
