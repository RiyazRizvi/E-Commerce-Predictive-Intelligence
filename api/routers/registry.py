from __future__ import annotations

from fastapi import Depends

from api.deps import get_state
from api.serialize import SafeRouter
from api.state import AppState

router = SafeRouter(prefix="/api/v1/registry", tags=["registry"])


@router.get("", summary="MLflow registry information from an exported snapshot (the API does not use MLflow at runtime)")
def registry(st: AppState = Depends(get_state)):
    if st.registry_snapshot is None:
        return {"available": False, "reason": "no snapshot found. Create one with: python -m src.tracking.snapshot (reads the local MLflow server)", "models": []}
    projects = {m: st.loader.load(m).version for m in st.loader.model_ids}
    snap = dict(st.registry_snapshot)
    snap["available"] = True
    snap["project_versions"] = projects
    snap["explanation"] = ("Registry version = integer assigned by MLflow when a model is registered; project version = the project's own label (sidecar metadata). "
                           "They are different numbers. Serving uses the verified local joblib artifacts, not the registry.")
    return snap
