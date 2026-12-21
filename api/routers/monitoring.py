from __future__ import annotations

from fastapi import Depends, Query

from api.deps import get_state
from api.serialize import SafeRouter
from api.errors import ApiNotFound
from api.state import AppState
from src.monitoring.config import MonitoringConfig
from src.monitoring.regrade import regrade_report
from src.monitoring.replay import run_replay

router = SafeRouter(prefix="/api/v1/monitoring", tags=["monitoring"])


def _report(st: AppState, cfg: MonitoringConfig) -> dict:
    key = tuple(sorted(cfg.as_dict().items()))
    if key not in st.monitoring_cache:
        if len(st.monitoring_cache) > 16:
            st.monitoring_cache.clear()
        if st.monitoring_base is not None:          # snapshot mode: re-grade the precomputed statistics (thresholds change labels only)
            r = regrade_report(st.monitoring_base, cfg)
        else:
            r = run_replay(frame=st.replay_frame, predictor=st.predictor, cfg=cfg)
            r["source"] = "computed from the development window by src.monitoring (historical replay, in-sample for the models; not real-time)"
        st.monitoring_cache[key] = r
    return st.monitoring_cache[key]


@router.get("/report", summary="Historical-replay monitoring report (Jan-Feb vs Apr-May 2018), thresholds configurable",
            description="Thresholds are experimental heuristics. Changing them changes status labels, never the statistics.")
def report(st: AppState = Depends(get_state), psi_warn: float = Query(0.10, gt=0, le=5), psi_alert: float = Query(0.25, gt=0, le=10),
           ks_warn: float = Query(0.10, gt=0, lt=1), ks_alert: float = Query(0.20, gt=0, lt=1)):
    if psi_warn >= psi_alert or ks_warn >= ks_alert:
        from src.features.serving import RawOrderError  # reuse the 422 mapping for parameter problems
        raise RawOrderError("invalid thresholds", [{"problem": "warn threshold must be below the alert threshold"}])
    return _report(st, MonitoringConfig(psi_warn=psi_warn, psi_alert=psi_alert, ks_warn=ks_warn, ks_alert=ks_alert))


@router.get("/features/{feature}", summary="One feature's drift record with reference-vs-current bins / levels")
def feature(feature: str, st: AppState = Depends(get_state)):
    for f in _report(st, MonitoringConfig())["features"]:
        if f["feature"] == feature:
            return f
    raise ApiNotFound(f"unknown feature {feature!r}")


@router.get("/models/{model_id}", summary="Score distribution, alert-rate change and status of one model")
def model(model_id: str, st: AppState = Depends(get_state)):
    for p in _report(st, MonitoringConfig())["predictions"]:
        if p["model_id"] == model_id:
            return p
    raise ApiNotFound(f"no monitoring record for {model_id!r}")
