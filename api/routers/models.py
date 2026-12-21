from __future__ import annotations

from fastapi import Depends

from api.deps import get_state
from api.serialize import SafeRouter
from api.errors import ApiNotFound
from api.state import AppState

router = SafeRouter(prefix="/api/v1/models", tags=["models"])


def _bundle(st: AppState, model_id: str):
    if model_id not in st.loader.model_ids:
        raise ApiNotFound(f"unknown model {model_id!r}; available: {st.loader.model_ids}")
    return st.loader.load(model_id)


def _summary(st: AppState, model_id: str) -> dict:
    b = st.loader.load(model_id)
    md = b.metadata
    return {"model_id": model_id, "name": md.get("model_name"), "task_type": md["task_type"], "project_version": b.version, "status": md["status"], "production_ready": b.production_ready,
            "approved_for_operational_decisions": md.get("approved_for_operational_decisions", False), "algorithm": md["algorithm"].get("estimator"),
            "threshold": b.threshold, "n_features": md["input_contract"].get("n_features"), "artifact_sha256": md["artifact"]["sha256"],
            "artifact_verified": st.verified.get(model_id, False), "trained_on_records": md.get("training", {}).get("n_records"), "unknowns": md.get("unknowns")}


@router.get("", summary="The four models: status, version, threshold, artifact integrity")
def list_models(st: AppState = Depends(get_state)):
    return [_summary(st, m) for m in st.loader.model_ids]


@router.get("/{model_id}", summary="Full sidecar metadata of one model (as recorded)")
def model_detail(model_id: str, st: AppState = Depends(get_state)):
    b = _bundle(st, model_id)
    return {"summary": _summary(st, model_id), "metadata": b.metadata}


@router.get("/{model_id}/performance", summary="RECORDED evaluation results and limitations (nothing is recomputed)")
def model_performance(model_id: str, st: AppState = Depends(get_state)):
    b = _bundle(st, model_id)
    md = b.metadata
    return {"model_id": model_id, "source": f"models/{b.metadata['artifact']['filename'].rsplit('.', 1)[0]}.metadata.json (values recorded when the model was trained; no re-evaluation)",
            "evaluation": md["evaluation"], "limitations": md.get("limitations", []), "output_contract": md.get("output_contract"),
            "training": md.get("training"), "status": md["status"], "production_ready": b.production_ready,
            "reserved_test_window": "consumed (D-52): the reserved-test figures were recorded once and are not recomputed or used for selection"}
