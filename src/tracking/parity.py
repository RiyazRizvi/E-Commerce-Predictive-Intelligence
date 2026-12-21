"""Prediction parity between the ORIGINAL verified artifact path and a REGISTERED MLflow model version.

The registered model is loaded in a SEPARATE interpreter (`python -I`: no PYTHON* variables, no user site, no project directory on
sys.path, working directory outside the project), so a pickle that secretly needs project code (for example
`src.preprocessing.pipelines.clip_log1p`) can only load if the model carries that code itself. The subprocess also reports
where `src` was imported from, which must NOT be the project tree for models logged with code.
Expected values come from `src.inference.Predictor` (verified loader, thresholds, eligibility) on the same rows.
Development rows / historical eligible sellers only; the reserved test window is never used.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loading import PROCESSED_DIR, PROJECT_ROOT
from src.inference import Predictor
from src.inference.loader import DEFAULT_MODELS_DIR, ModelLoader
from src.tracking.mlflow_registry import USE_CASE, _signature_sample

_CHILD = r"""
import json, sys, warnings
warnings.filterwarnings("ignore")
import mlflow, numpy as np, pandas as pd
mlflow.set_tracking_uri(sys.argv[1]); mlflow.set_registry_uri(sys.argv[1])
X = pd.read_pickle(sys.argv[3])
m = mlflow.pyfunc.load_model(sys.argv[2])
out = np.asarray(m.predict(X))
np.save(sys.argv[4], out)
try:
    import src
    where = getattr(src, "__file__", None) or str(list(src.__path__))
except ImportError:
    where = None
print(json.dumps({"src_from": where, "shape": list(out.shape)}))
"""


@dataclass
class ParityResult:
    model_id: str
    uri: str
    rows: int
    identical: bool
    max_abs_diff: float
    decisions_identical: bool | None      # threshold decisions / cluster names agree with Predictor
    src_from: str | None
    project_code_used: bool


def _rows(model_id: str, bundle, processed_dir: Path, snapshot: str) -> pd.DataFrame:
    if model_id == "seller_segmentation":
        from src.inference.contracts import validate_features
        p = pd.read_parquet(Path(processed_dir) / f"seller_profiles_snapshot_{snapshot}.parquet")
        p = p[p["eligible_for_segmentation"]].set_index("seller_id")
        _rows.sellers = p                      # the Predictor also needs the eligibility column
        return validate_features(p, bundle.contract)[0]
    from src.features.dataset import load_modelling_data
    from src.inference.contracts import validate_features
    d = load_modelling_data(USE_CASE[model_id], "full", in_dir=processed_dir)
    assert set(d["meta"]["split"]) == {"development"}
    return validate_features(d["X"].iloc[::8], bundle.contract, categorical_levels=bundle.categorical_levels)[0]


def verify_registered_parity(model_id: str, *, tracking_uri: str, version: str | int | None = None, models_dir: Path = DEFAULT_MODELS_DIR,
                             processed_dir: Path = PROCESSED_DIR, snapshot: str = "2018-06-01") -> ParityResult:
    loader = ModelLoader(models_dir)
    bundle = loader.load(model_id)
    uri = f"models:/{model_id}/{version}" if version is not None else f"models:/{model_id}/latest"
    X = _rows(model_id, bundle, processed_dir, snapshot)
    ref = Predictor(loader).predict(model_id, _rows.sellers if model_id == "seller_segmentation" else X)                     # the existing inference path
    with tempfile.TemporaryDirectory() as td:
        xp, op = str(Path(td) / "x.pkl"), str(Path(td) / "out.npy")
        X.to_pickle(xp)
        proc = subprocess.run([sys.executable, "-I", "-c", _CHILD, tracking_uri, uri, xp, op], cwd=td, capture_output=True, text=True,
                              env={"PATH": "/usr/bin:/bin", "MLFLOW_DISABLE_AGENT_HINT": "1"}, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"registered model could not be loaded/used in an isolated interpreter:\n{proc.stderr[-1500:]}")
        out = np.load(op)
        info = json.loads(proc.stdout.strip().splitlines()[-1])
    if bundle.task_type == "binary_classification":
        expected = np.asarray(bundle.pipeline.predict_proba(X))
        decisions = bool(np.array_equal((out[:, 1] >= bundle.threshold).astype(int), ref["predicted_class"].to_numpy()))
    elif bundle.task_type == "regression":
        expected, decisions = np.asarray(bundle.pipeline.predict(X)), None
        if not np.array_equal(out, ref["predicted_days"].to_numpy()):
            decisions = False
    else:
        expected = np.asarray(bundle.pipeline.predict(X))
        decisions = bool([bundle.cluster_names[int(c)] for c in out] == list(ref["segment"]))
    diff = float(np.max(np.abs(out.astype(float) - expected.astype(float)))) if out.size else 0.0
    src_from = info["src_from"]
    used_project = bool(src_from and str(PROJECT_ROOT) in str(src_from))
    return ParityResult(model_id, uri, len(X), bool(np.array_equal(out, expected)), diff, decisions, src_from, used_project)
