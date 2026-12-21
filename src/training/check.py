"""Spec fidelity check WITHOUT training: does the frozen spec build the same pipeline configuration as the stored artifact, and select the
same number of training rows as the sidecar records?"""
from __future__ import annotations

from sklearn.base import BaseEstimator

from src.inference import ModelLoader
from src.training import data as tdata
from src.training.factories import build_pipeline
from src.training.specs import SPECS


def _leaves(est, prefix="") -> dict:
    """Flat {path: repr} of every non-estimator parameter in a (nested) estimator, so two pipelines can be compared exactly."""
    out = {}
    for k, v in est.get_params(deep=False).items():
        key = f"{prefix}{k}"
        if isinstance(v, BaseEstimator):
            out[key] = type(v).__name__
            out.update(_leaves(v, key + "."))
        elif isinstance(v, (list, tuple)) and v and all(isinstance(x, tuple) and len(x) >= 2 and isinstance(x[1], (BaseEstimator, str)) for x in v):
            for item in v:
                name, sub = item[0], item[1]
                out[f"{key}.{name}"] = type(sub).__name__ if isinstance(sub, BaseEstimator) else str(sub)
                if isinstance(sub, BaseEstimator):
                    out.update(_leaves(sub, f"{key}.{name}."))
                if len(item) > 2:
                    out[f"{key}.{name}.columns"] = repr(item[2])
        else:
            out[key] = repr(v)
    return out


def stored_pipeline(loader: ModelLoader, model_id: str):
    return loader.load(model_id).pipeline


def check_spec(model_id: str, loader: ModelLoader | None = None) -> dict:
    spec, loader = SPECS[model_id], loader or ModelLoader()
    bundle = loader.load(model_id)
    stored = bundle.pipeline
    if spec.task == "clustering":
        p, features = tdata.load_segmentation_frame()
        built, n = build_pipeline(spec, features=features), len(p)
    else:
        d = tdata.load_supervised(spec)
        built, n = build_pipeline(spec, d.cols), len(d.final_ids)
    a, b = _leaves(built), _leaves(stored)
    # fitted-only attributes are not part of get_params; the construction parameters are
    diffs = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    rec = bundle.metadata["training"].get("n_records")
    return {"model_id": model_id, "same_configuration": not diffs, "differences": diffs, "n_parameters_compared": len(a),
            "training_records_selected": n, "training_records_recorded": rec, "same_training_records": n == rec == spec.expected_final_records,
            "threshold_in_spec": spec.threshold, "threshold_in_artifact": bundle.threshold, "same_threshold": spec.threshold == bundle.threshold}
