from __future__ import annotations

from typing import Optional

from fastapi import Depends, Query

from api import services
from api.deps import get_state
from api.serialize import SafeRouter
from api.errors import PayloadTooLarge
from api.schemas import BatchOrdersIn, OrderIn
from api.state import AppState

router = SafeRouter(prefix="/api/v1/orders", tags=["orders"])


@router.get("/examples", summary="List historical development-window example orders (filters + paging)")
def list_examples(st: AppState = Depends(get_state), limit: int = Query(25, ge=1, le=100), offset: int = Query(0, ge=0),
                  state: Optional[str] = Query(None, min_length=2, max_length=2, description="customer state"), category: Optional[str] = None,
                  month: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}$"), multi_seller: Optional[bool] = None, cold_start_seller: Optional[bool] = None,
                  distance_missing: Optional[bool] = None, newest_first: bool = True):
    ex = st.examples
    mask = None
    def both(m):
        nonlocal mask
        mask = m if mask is None else mask & m
    if state: both(ex["customer_state"] == state.upper())
    if category: both(ex["category_primary"] == category)
    if month: both(ex["month"] == month)
    if multi_seller is not None: both(ex["multi_seller"] == multi_seller)
    if cold_start_seller is not None: both(ex["cold_start_seller"] == cold_start_seller)
    if distance_missing is not None: both((ex["distance_missing"] == 1) == distance_missing)
    sel = ex if mask is None else ex[mask]
    sel = sel.iloc[::-1] if newest_first else sel
    page = sel.iloc[offset:offset + limit]
    cols = ["purchase_ts", "customer_state", "seller_state_primary", "category_primary", "price_total", "freight_total", "n_items", "n_sellers", "multi_seller", "cold_start_seller", "distance_missing"]
    rows = [{"order_id": oid, **r} for oid, r in zip(page.index, page[cols].to_dict("records"))]
    return {"total": int(len(sel)), "limit": limit, "offset": offset, "items": rows, "scope": "development window, orders with item records (D-77)"}


@router.get("/examples/facets", summary="Filter options for the example orders")
def facets(st: AppState = Depends(get_state)):
    return st.facets


@router.get("/examples/{order_id}", summary="One example order as a RAW order, plus its recorded historical outcome")
def example_detail(order_id: str, st: AppState = Depends(get_state)):
    raw = services.raw_example(st, order_id)
    t = st.targets.loc[order_id]
    return {"raw_order": raw, "recorded_outcome": {"delivery_days": t["target_days"], "late": t["target_late"], "poor_review": t["target_poor_review"],
            "caution": "recorded historical outcome of an order inside the training period (in-sample); not a measure of model accuracy"}}


@router.post("/predict", summary="Predict one raw order with the three supervised models",
             description="raw order -> 29 point-in-time features (FeatureBuilder) -> Predictor. Outcome-stage fields are rejected (422). All predictions are EXPERIMENTAL.")
def predict_one(order: OrderIn, st: AppState = Depends(get_state)):
    return services.score_orders(st, [order.model_dump(exclude_none=False)])[0]


@router.post("/predict/batch", summary="Predict many raw orders (atomic: any invalid order rejects the request)")
def predict_batch(body: BatchOrdersIn, st: AppState = Depends(get_state)):
    n = len(body.orders)
    if n > st.settings.max_batch_orders:
        raise PayloadTooLarge(f"batch of {n} exceeds the limit of {st.settings.max_batch_orders}")
    results = services.score_orders(st, [o.model_dump() for o in body.orders])
    return {"count": len(results), "results": results}
