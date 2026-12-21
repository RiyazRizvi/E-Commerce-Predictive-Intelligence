from __future__ import annotations

from typing import Optional

import pandas as pd
from fastapi import Depends, Query

from api.deps import get_state
from api.serialize import SafeRouter
from api.errors import ApiNotFound, PayloadTooLarge
from api.schemas import SellerSegmentIn
from api.state import SNAPSHOTS, AppState
from src.inference.errors import EligibilityError

router = SafeRouter(prefix="/api/v1/sellers", tags=["sellers"])
LIST_COLUMNS = ["seller_id", "seller_state", "orders", "delivered_orders", "revenue", "avg_price", "late_rate", "mean_days", "low_score_rate",
                "eligible_for_segmentation", "cluster_id", "segment"]
SORTABLE = {"orders", "delivered_orders", "revenue", "avg_price", "late_rate", "mean_days", "low_score_rate", "seller_id"}


def _frame(st: AppState, snapshot: str) -> pd.DataFrame:
    if snapshot not in st.sellers:
        raise ApiNotFound(f"unknown snapshot {snapshot!r}; available: {sorted(st.sellers)}")
    return st.sellers[snapshot]


def _model_quality(st: AppState) -> dict:
    b = st.loader.load("seller_segmentation")
    return {"production_ready": b.production_ready, "stored_metrics": b.metadata["evaluation"]["stored_metrics"], "note": b.metadata["evaluation"].get("note"),
            "cluster_mapping_stability": b.metadata["output_contract"].get("cluster_mapping_stability"), "min_delivered_orders": b.min_delivered_orders}


@router.get("/snapshots", summary="Seller snapshots available")
def snapshots(st: AppState = Depends(get_state)):
    return [{"snapshot": s, "description": d, "sellers": int(len(st.sellers[s])), "eligible": int(st.sellers[s]["eligible_for_segmentation"].sum()),
             "in_sample_for_model": s == "2018-03-01"} for s, d in SNAPSHOTS.items()]


@router.get("/segments", summary="Cluster profiles and sizes (eligible sellers only)")
def segments(snapshot: str = "2018-06-01", st: AppState = Depends(get_state)):
    f = _frame(st, snapshot)
    return {"snapshot": snapshot, "in_sample": snapshot == "2018-03-01", "eligible_sellers": int(f["eligible_for_segmentation"].sum()),
            "ineligible_sellers": int((~f["eligible_for_segmentation"]).sum()), "clusters": st.segment_profiles[snapshot],
            "feature_names": [x["name"] for x in st.loader.load("seller_segmentation").metadata["input_contract"]["features"]],
            "model": _model_quality(st), "status": "experimental", "production_ready": False,
            "caution": "Weak separation (silhouette 0.163) and imperfect temporal stability (ARI 0.58): segment names label this fitted model only."}


@router.get("", summary="Sellers with eligibility and segment (filters, sorting, paging)")
def list_sellers(snapshot: str = "2018-06-01", eligible: Optional[bool] = None, cluster_id: Optional[int] = Query(None, ge=0), state: Optional[str] = Query(None, min_length=2, max_length=2),
                 q: Optional[str] = Query(None, min_length=2, max_length=64, description="seller id prefix"), sort: str = "delivered_orders", descending: bool = True,
                 limit: int = Query(25, ge=1, le=200), offset: int = Query(0, ge=0), st: AppState = Depends(get_state)):
    if sort not in SORTABLE:
        raise ApiNotFound(f"sort must be one of {sorted(SORTABLE)}")
    f = _frame(st, snapshot)
    if eligible is not None: f = f[f["eligible_for_segmentation"] == eligible]
    if cluster_id is not None: f = f[f["cluster_id"] == cluster_id]
    if state: f = f[f["seller_state"] == state.upper()]
    if q: f = f[f["seller_id"].str.startswith(q)]
    f = f.sort_values(sort, ascending=not descending, kind="stable")
    page = f.iloc[offset:offset + limit]
    return {"snapshot": snapshot, "total": int(len(f)), "limit": limit, "offset": offset, "items": page[LIST_COLUMNS].to_dict("records")}


@router.get("/{seller_id}", summary="One seller profile with eligibility and segment")
def seller_detail(seller_id: str, snapshot: str = "2018-06-01", st: AppState = Depends(get_state)):
    f = _frame(st, snapshot)
    if seller_id not in f.index:
        raise ApiNotFound(f"seller {seller_id!r} not in snapshot {snapshot}")
    r = f.loc[seller_id]
    min_orders = st.loader.load("seller_segmentation").min_delivered_orders
    return {"snapshot": snapshot, "profile": r.drop(["cluster_id", "segment"]).to_dict(), "eligible": bool(r["eligible_for_segmentation"]), "min_delivered_orders": min_orders,
            "cluster_id": r["cluster_id"], "segment": r["segment"],
            "eligibility_reason": None if r["eligible_for_segmentation"] else f"{int(r['delivered_orders'])} delivered single-seller orders (< {min_orders}): segmentation is not defined",
            "status": "experimental", "production_ready": False}


@router.post("/segment", summary="Segment submitted seller profiles (eligibility is enforced BEFORE scoring)")
def segment(body: SellerSegmentIn, st: AppState = Depends(get_state)):
    if len(body.sellers) > st.settings.max_batch_sellers:
        raise PayloadTooLarge(f"{len(body.sellers)} sellers exceeds the limit of {st.settings.max_batch_sellers}")
    df = pd.DataFrame(body.sellers)
    if "seller_id" not in df.columns or df["seller_id"].isna().any():
        raise EligibilityError("every seller needs a seller_id")
    df = df.set_index("seller_id", drop=False)
    res = st.predictor.predict("seller_segmentation", df, on_ineligible="exclude" if body.on_ineligible == "exclude" else "raise")
    out = [{"seller_id": sid, "cluster_id": r["cluster_id"], "segment": r["segment"]} for sid, r in res.iterrows()]
    return {"count": len(out), "ineligible_ids": res.attrs.get("ineligible_ids", []), "results": out, "status": "experimental", "production_ready": False}
