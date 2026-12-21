"""Idempotent MLflow logging and registration of the project's EXISTING, hash-verified model artifacts.

Everything here is a HISTORICAL IMPORT: nothing is trained, tuned or evaluated. Parameters, metrics and metadata are the values
already recorded in `models/<artifact>.metadata.json`; the logged model is the pipeline inside the verified joblib artifact
(loaded through `src.inference.ModelLoader`, which checks SHA-256 before deserializing). The joblib files are only read.

Idempotency key: (registered model name, artifact SHA-256), stored as the tag `artifact_sha256` on the run and on the model version.
Running the import again finds the run / version by that key and creates nothing. A version that was registered before this
utility existed (the owner's notebook 09 `delivery_duration` v1) is recognised by downloading its logged joblib and comparing the
SHA-256 with the manifest; it is left untouched (no tags are added to the owner's run or version).

Registry version numbers (1, 2, ...) are assigned by MLflow and are NOT project model versions (`model_version` 0.1.0 in the sidecar).
No aliases or stages are set: registering is not promoting. All models stay experimental (`production_ready=false`).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.data.loading import PROCESSED_DIR, PROJECT_ROOT
from src.inference.loader import DEFAULT_MODELS_DIR, ModelLoader
from src.inference.contracts import validate_features

EXPERIMENTS = {
    "delivery_duration": "Delivery Duration Prediction",
    "late_delivery": "Late Delivery Prediction",
    "customer_dissatisfaction": "Customer Dissatisfaction Prediction",
    "seller_segmentation": "Seller Segmentation",
}
RUN_NAMES = {
    "delivery_duration": "XGBoost Raw - Historical Import",
    "late_delivery": "Logistic Regression - Historical Import",
    "customer_dissatisfaction": "Logistic Regression - Historical Import",
    "seller_segmentation": "K-Means k=3 - Historical Import",
}
USE_CASE = {"delivery_duration": "delivery_duration", "late_delivery": "late_delivery", "customer_dissatisfaction": "dissatisfaction_early"}
MODEL_ARTIFACT_PATH = "model"
# project modules a pickled pipeline refers to by name (src.preprocessing.pipelines.clip_log1p -> src.features.schema)
CODE_FILES = ("src/__init__.py", "src/preprocessing/__init__.py", "src/preprocessing/pipelines.py", "src/features/__init__.py", "src/features/schema.py")
PINNED_PACKAGES = ("scikit-learn", "numpy", "pandas", "scipy", "cloudpickle")

DESCRIPTIONS = {
    "delivery_duration": "EXPERIMENTAL. XGBoost raw-days regressor, 29 order-placement features. Returns predicted days UNCLIPPED (a rare negative value is possible, D-62).",
    "late_delivery": ("EXPERIMENTAL. Logistic Regression; the registered model returns PROBABILITIES (predict_proba), not decisions. The project decision "
                      "threshold 0.04 (flag when probability >= 0.04) must be applied by the consumer; src.inference.Predictor does. Scored below baseline on the reserved window."),
    "customer_dissatisfaction": ("EXPERIMENTAL. Logistic Regression; the registered model returns PROBABILITIES, not decisions. Decision threshold 0.13 "
                                 "(probability >= 0.13) must be applied by the consumer. Training features carry the documented D-65 look-ahead "
                                 "(seller review history counts a review only if its order is later delivered)."),
    "seller_segmentation": ("EXPERIMENTAL. K-Means k=3 on 12 seller-profile features. The registered model assigns a cluster to ANY seller; the "
                            "eligibility rule (>= 30 delivered single-seller orders) is enforced only by src.inference.Predictor. Names are tied to the integer labels of this fitted model."),
}


@dataclass
class ImportResult:
    model_id: str
    registered_name: str
    experiment: str
    run_id: str | None
    registry_version: str | None
    sha256: str
    created_run: bool = False
    created_version: bool = False
    pre_existing: bool = False          # recognised version registered outside this utility (left untouched)
    has_signature: bool | None = None
    has_code: bool | None = None
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------------------------------------ helpers
def _flatten_numeric(d, prefix="") -> dict[str, float]:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}.{k}" if prefix else str(k)
        key = "".join(ch if (ch.isalnum() or ch in "_-. /") else "_" for ch in key)
        if isinstance(v, dict):
            out.update(_flatten_numeric(v, key))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out[key] = float(v)
    return out


def _params(md: dict) -> dict[str, str]:
    p = {"algorithm": str(md["algorithm"].get("estimator", ""))[:500], "model_id": md["model_id"], "project_model_version": str(md["model_version"]),
         "task_type": md["task_type"]}
    for k, v in (md["algorithm"].get("hyperparameters") or {}).items():
        p[f"hp.{k}"] = str(v)[:500]
    for k, v in md.get("training", {}).items():
        if isinstance(v, (str, int, float)) and not isinstance(v, bool):
            p[f"train.{k}"] = str(v)[:500]
    oc = md.get("output_contract", {})
    if oc.get("decision_threshold") is not None:
        p["decision_threshold"] = str(oc["decision_threshold"])
    if oc.get("target_transformation") is not None:
        p["target_transformation"] = str(oc["target_transformation"])[:500]
    n = md.get("input_contract", {}).get("n_features")
    if n is not None:
        p["input_features"] = str(n)
    return p


def _pinned_requirements(md: dict) -> list[str]:
    pk = list(PINNED_PACKAGES) + (["xgboost"] if "xgboost" in str(md["algorithm"].get("estimator", "")).lower() else [])
    return [f"{p}=={importlib_metadata.version(p)}" for p in pk]


def _stage_code(project_root: Path, dest: Path) -> tuple[Path, str]:
    """Copy only the project modules the pickle needs into `<dest>/src` (no caches) and return (dir, sha256 of the files)."""
    h = hashlib.sha256()
    for rel in CODE_FILES:
        src, dst = project_root / rel, dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        h.update(rel.encode()); h.update(dst.read_bytes())
    return dest / "src", h.hexdigest()


def _signature_sample(model_id: str, bundle, processed_dir: Path) -> pd.DataFrame:
    """~190 normalised DEVELOPMENT rows (or eligible 2018-06-01 sellers) used only to infer the signature."""
    if model_id == "seller_segmentation":
        p = pd.read_parquet(processed_dir / "seller_profiles_snapshot_2018-06-01.parquet")
        p = p[p["eligible_for_segmentation"]].set_index("seller_id")
        Xv, _ = validate_features(p, bundle.contract)
        return Xv
    from src.features.dataset import load_modelling_data
    d = load_modelling_data(USE_CASE[model_id], "full", in_dir=processed_dir)
    assert set(d["meta"]["split"]) == {"development"}            # the reserved window is never loaded
    Xv, _ = validate_features(d["X"].iloc[::400], bundle.contract, categorical_levels=bundle.categorical_levels)
    return Xv


def _predict_fn(bundle) -> str:
    return "predict_proba" if bundle.task_type == "binary_classification" else "predict"


def _sha_of_logged_joblib(client: MlflowClient, run_id: str, filename: str) -> str | None:
    try:
        with tempfile.TemporaryDirectory() as td:
            p = client.download_artifacts(run_id, filename, td)
            return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except Exception:                                          # artifact absent / unreadable -> not a match
        return None


def _find_version(client: MlflowClient, name: str, sha: str, filename: str):
    """Existing registry version of this artifact: by tag, or (owner's pre-existing import) by the logged joblib's hash."""
    try:
        versions = client.search_model_versions(f"name='{name}'")
    except Exception:
        return None, False
    for v in sorted(versions, key=lambda v: int(v.version)):
        if v.tags.get("artifact_sha256") == sha:
            return v, False
    for v in sorted(versions, key=lambda v: int(v.version)):
        if v.run_id and "artifact_sha256" not in v.tags and _sha_of_logged_joblib(client, v.run_id, filename) == sha:
            return v, True
    return None, False


def _has_signature(model_uri: str) -> tuple[bool, bool]:
    info = mlflow.models.get_model_info(model_uri)
    flavors = info.flavors.get("python_function", {})
    return info.signature is not None, "code" in flavors


# ------------------------------------------------------------------------------------------------ main entry points
@contextmanager
def _use_uri(uri: str):
    """Point MLflow's global tracking AND registry URI at `uri` for the block, then restore (the library default would be ./mlflow.db)."""
    prev_t, prev_r = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    mlflow.set_tracking_uri(uri); mlflow.set_registry_uri(uri)
    try:
        yield
    finally:
        mlflow.set_tracking_uri(prev_t); mlflow.set_registry_uri(prev_r)


def import_historical_model(model_id: str, *, tracking_uri: str, models_dir: Path = DEFAULT_MODELS_DIR, project_root: Path = PROJECT_ROOT,
                            processed_dir: Path = PROCESSED_DIR, dry_run: bool = False, artifact_root: str | None = None,
                            kind: str = "historical_import") -> ImportResult:
    """Log (once) and register (once) one existing model. Safe to call repeatedly: a second call changes nothing."""
    with _use_uri(tracking_uri):
        return _import(model_id, tracking_uri, models_dir, project_root, processed_dir, dry_run, artifact_root, kind)


def _import(model_id, tracking_uri, models_dir, project_root, processed_dir, dry_run, artifact_root, kind) -> ImportResult:
    if kind not in ("historical_import", "training_candidate"):
        raise ValueError("kind must be 'historical_import' or 'training_candidate'")
    candidate = kind == "training_candidate"
    loader = ModelLoader(models_dir)
    bundle = loader.load(model_id)                       # SHA-256 verified before deserialization
    md = bundle.metadata
    sha, filename = md["artifact"]["sha256"], md["artifact"]["filename"]
    name, exp_name = model_id, EXPERIMENTS[model_id]
    res = ImportResult(model_id, name, exp_name, None, None, sha)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    version, legacy = _find_version(client, name, sha, filename)
    if version is not None:
        res.run_id, res.registry_version, res.pre_existing = version.run_id, str(version.version), legacy
        res.has_signature, res.has_code = _has_signature(f"models:/{name}/{version.version}")
        if legacy:
            res.notes.append("registered before this utility existed; left untouched")
        if not res.has_signature:
            res.notes.append("registered model has no signature (not changed: a new version would be needed)")
        return res
    if dry_run:
        res.notes.append("dry run: would log a historical-import run and register a new version")
        return res

    if True:
        exp = client.get_experiment_by_name(exp_name)
        exp_id = exp.experiment_id if exp else client.create_experiment(exp_name, artifact_location=None if artifact_root is None else f"{artifact_root}/{model_id}")
        runs = client.search_runs([exp_id], f"tags.artifact_sha256 = '{sha}' and tags.run_type = '{kind}'")
        run = runs[0] if runs else None
        if run is not None and not run.data.tags.get("logged_model_uri"):
            client.delete_run(run.info.run_id)           # a partial import by this utility: start over rather than duplicate
            res.notes.append(f"removed incomplete import run {run.info.run_id}")
            run = None
        if run is None:
            sample = _signature_sample(model_id, bundle, processed_dir)
            fn = _predict_fn(bundle)
            out = bundle.pipeline.predict_proba(sample) if fn == "predict_proba" else bundle.pipeline.predict(sample)
            signature = infer_signature(sample, np.asarray(out))
            with tempfile.TemporaryDirectory() as td:
                code_dir, code_sha = _stage_code(project_root, Path(td))
                with mlflow.start_run(experiment_id=exp_id, run_name=(RUN_NAMES[model_id].replace("Historical Import", f"Candidate {md['model_version']}") if candidate else RUN_NAMES[model_id])) as r:
                    mlflow.log_params(_params(md))
                    mlflow.log_metrics(_flatten_numeric(md.get("evaluation")))
                    mlflow.set_tags({
                        "run_type": kind, "not_new_training": "false" if candidate else "true",
                        "metric_source": "development_cv_of_candidate" if candidate else "recorded_sidecar",
                        "artifact_sha256": sha, "project_model_id": model_id, "project_model_version": str(md["model_version"]),
                        "production_ready": "false", "approved_for_operational_decisions": "false", "mlflow_code_sha256": code_sha})
                    mlflow.log_artifact(str(Path(models_dir) / filename))
                    mlflow.log_artifact(str(Path(models_dir) / f"{Path(filename).stem}.metadata.json"))
                    mlflow.log_dict(_contract_summary(bundle), "contract_summary.json")
                    info = mlflow.sklearn.log_model(bundle.pipeline, name=MODEL_ARTIFACT_PATH, serialization_format="cloudpickle", signature=signature,
                                                    pip_requirements=_pinned_requirements(md), code_paths=[str(code_dir)],
                                                    pyfunc_predict_fn=fn)
                    mlflow.set_tag("logged_model_uri", info.model_uri)
                    run_id, model_uri = r.info.run_id, info.model_uri
            res.created_run = True
        else:
            run_id, model_uri = run.info.run_id, run.data.tags["logged_model_uri"]
            res.notes.append("reused the existing import run; registration was missing")
        res.run_id = run_id
        try:
            client.get_registered_model(name)
        except Exception:
            client.create_registered_model(name, tags={"project_model_id": model_id, "production_ready": "false",
                                                       "approved_for_operational_decisions": "false"}, description=DESCRIPTIONS[model_id])
        mv = mlflow.register_model(model_uri, name, tags=_version_tags(bundle, sha, kind))
        client.update_model_version(name, mv.version, description=f"{'Training CANDIDATE (not promoted)' if candidate else 'Historical import of the existing joblib artifact'} (sha256 {sha[:12]}...). "
                                                                  f"Project model version {md['model_version']}; registry version {mv.version} is a different number.")
        res.registry_version, res.created_version = str(mv.version), True
        res.has_signature, res.has_code = _has_signature(f"models:/{name}/{mv.version}")
        return res


def _version_tags(bundle, sha: str, kind: str = "historical_import") -> dict[str, str]:
    md = bundle.metadata
    tags = {"artifact_sha256": sha, "project_model_id": bundle.model_id, "project_model_version": str(md["model_version"]),
            "run_type": kind, "production_ready": "false", "approved_for_operational_decisions": "false"}
    if bundle.threshold is not None:
        tags["decision_threshold"] = str(bundle.threshold)
        tags["registered_output"] = "probability (apply decision_threshold in the consumer)"
    if bundle.cluster_names:
        tags["cluster_mapping"] = json.dumps({str(k): v for k, v in bundle.cluster_names.items()}, sort_keys=True)
        tags["min_delivered_orders"] = str(bundle.min_delivered_orders)
        tags["eligibility_enforced_by"] = "src.inference.Predictor only (the registered KMeans scores any seller)"
    if bundle.model_id == "customer_dissatisfaction":
        tags["known_limitation"] = "D-65: seller review history carries a look-ahead (review counts only if its order is later delivered)"
    return tags


def _contract_summary(bundle) -> dict:
    md = bundle.metadata
    return {"model_id": bundle.model_id, "project_model_version": md["model_version"], "task_type": md["task_type"],
            "decision_threshold": bundle.threshold, "cluster_mapping": {str(k): v for k, v in (bundle.cluster_names or {}).items()},
            "min_delivered_orders": bundle.min_delivered_orders, "output_contract": md.get("output_contract"),
            "feature_names": [f["name"] for f in md["input_contract"]["features"]], "status": md["status"], "production_ready": False,
            "note": "historical import of an existing artifact; no retraining; not approved for operational decisions"}


def import_all(*, tracking_uri: str, model_ids=tuple(EXPERIMENTS), **kw) -> list[ImportResult]:
    return [import_historical_model(m, tracking_uri=tracking_uri, **kw) for m in model_ids]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Idempotently log and register the existing models in MLflow (historical import).")
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5050")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("models", nargs="*", default=list(EXPERIMENTS))
    a = ap.parse_args()
    for r in import_all(tracking_uri=a.tracking_uri, model_ids=a.models, dry_run=a.dry_run):
        print(f"{r.model_id:26s} v{r.registry_version} run={r.run_id} new_run={r.created_run} new_version={r.created_version} "
              f"pre_existing={r.pre_existing} signature={r.has_signature} code={r.has_code} {'; '.join(r.notes)}")


if __name__ == "__main__":
    main()
