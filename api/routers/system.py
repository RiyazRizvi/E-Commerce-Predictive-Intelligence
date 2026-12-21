from __future__ import annotations

from fastapi import Depends, Request
from fastapi.responses import JSONResponse

from api.deps import ensure_state, get_state
from api.serialize import SafeRouter
from api.catalog import catalogue
from api.limitations import DISCLAIMER, build_limitations
from api.state import SNAPSHOTS, AppState
from src.features.serving import SERVING_FEATURES

router = SafeRouter()


@router.get("/health", tags=["system"], summary="Liveness: the process is up")
def health():
    return {"status": "ok"}


@router.get("/ready", tags=["system"], summary="Readiness: models verified, feature builder and data loaded")
def ready(request: Request):
    st = ensure_state(request.app)
    if st is None or not st.ready:
        return JSONResponse(status_code=503, content={"status": "loading", "checks": {}})
    checks = {"models_verified": all(st.verified.values()), "feature_builder": st.builder is not None, "examples_indexed": len(st.examples) > 0,
              "seller_snapshots": sorted(st.sellers), "registry_snapshot": st.registry_snapshot is not None, "mode": "snapshot" if st.snapshot else "raw_tables"}
    return {"status": "ready", "checks": checks, "startup_seconds": st.load_seconds}


@router.get("/api/v1/meta", tags=["system"], summary="Project status, scientific limitations and data scope")
def meta(st: AppState = Depends(get_state)):
    models = {m: st.loader.load(m) for m in st.loader.model_ids}
    return {"project": "E-Commerce Predictive Intelligence", "dataset": "Olist Brazilian e-commerce (public)", "mode": "historical_replay",
            "statement": DISCLAIMER, "limitations": build_limitations(st.loader, (st.facets["months"] or [None])[-1]), **catalogue(SERVING_FEATURES),
            "models": [{"model_id": k, "production_ready": b.production_ready, "status": b.metadata["status"], "version": b.version} for k, b in models.items()],
            "all_experimental": not any(b.production_ready for b in models.values()),
            "artifact_integrity": st.verified,
            "scope": {"development_orders_with_items": st.facets["total"], "example_window": "purchases before 2018-06-01", "reserved_test_window": "2018-06-01 to 2018-08-31 (consumed, not used)",
                      "seller_snapshots": SNAPSHOTS, "history_horizon": "2018-06-01", "seller_min_delivered_orders": st.loader.load("seller_segmentation").min_delivered_orders},
            "data_snapshot": None if st.snapshot is None else {k: st.snapshot[k] for k in ("snapshot_version", "created_utc", "historical_cutoff", "latest_example_order", "example_orders", "licence", "known_limitations")}}
