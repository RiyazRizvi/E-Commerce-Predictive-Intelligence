"""Read-only export of the MLflow registry state to a JSON file, so the application can show registry information WITHOUT MLflow at runtime.

The API serves this file; it never imports MLflow. The snapshot says when it was taken and from which store, because MLflow run IDs and
registry versions exist only in the local tracking database (git-ignored). Nothing here writes to MLflow.
Run: python -m src.tracking.snapshot [--tracking-uri http://127.0.0.1:5050] [--out reports/registry/registry_snapshot.json]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.data.loading import PROJECT_ROOT

SNAPSHOT_SCHEMA = "registry_snapshot/1.0"
DEFAULT_OUT = PROJECT_ROOT / "reports" / "registry" / "registry_snapshot.json"


def export_registry_snapshot(tracking_uri: str, out: Path | str = DEFAULT_OUT) -> dict:
    import mlflow
    from mlflow import MlflowClient
    c = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    models = []
    for rm in sorted(c.search_registered_models(), key=lambda r: r.name):
        versions = []
        for v in sorted(c.search_model_versions(f"name='{rm.name}'"), key=lambda v: int(v.version)):
            run = c.get_run(v.run_id) if v.run_id else None
            sig = code = None
            try:
                prev = mlflow.get_tracking_uri(); mlflow.set_tracking_uri(tracking_uri); mlflow.set_registry_uri(tracking_uri)
                info = mlflow.models.get_model_info(f"models:/{rm.name}/{v.version}")
                sig = info.signature is not None
                code = "code" in info.flavors.get("python_function", {})
                mlflow.set_tracking_uri(prev)
            except Exception:
                pass
            versions.append({
                "registry_version": str(v.version), "status": v.status, "run_id": v.run_id, "run_name": run.data.tags.get("mlflow.runName") if run else None,
                "run_status": run.info.status if run else None, "experiment_id": run.info.experiment_id if run else None,
                "tags": dict(v.tags), "aliases": list(getattr(v, "aliases", []) or []), "has_signature": sig, "carries_project_code": code,
                "project_model_version": v.tags.get("project_model_version", run.data.tags.get("model_version") if run else None),
                "artifact_sha256": v.tags.get("artifact_sha256"),
                "run_type": (run.data.tags.get("run_type") if run else None), "created": datetime.fromtimestamp(v.creation_timestamp / 1000, timezone.utc).isoformat(),
                "metric_count": len(run.data.metrics) if run else None, "param_count": len(run.data.params) if run else None})
        models.append({"name": rm.name, "description": rm.description, "tags": dict(rm.tags), "aliases": dict(rm.aliases or {}), "versions": versions})
    snap = {"schema_version": SNAPSHOT_SCHEMA, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "local MLflow tracking server (read-only export)", "mlflow_version": mlflow.__version__,
            "note": "Run IDs and registry versions exist only in the local mlflow.db. Registry version numbers are NOT project model versions. "
                    "No aliases or stages are set: registering is not promoting.", "models": models}
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, indent=2, allow_nan=False))
    return snap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5050")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    s = export_registry_snapshot(a.tracking_uri, a.out)
    print("models:", [(m["name"], [v["registry_version"] for v in m["versions"]]) for m in s["models"]], "->", a.out)


if __name__ == "__main__":
    main()
