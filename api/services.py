"""Request-level logic that glues the existing components together. No modelling or feature logic lives here."""
from __future__ import annotations

import pandas as pd

from api.errors import ApiNotFound
from api.limitations import DISCLAIMER
from api.state import AppState
from src.features.serving import SERVING_FEATURES
from src.inference.batch import SUPERVISED_MODEL_IDS

MODEL_LABELS = {"delivery_duration": "Delivery duration (days)", "late_delivery": "Late-delivery risk", "customer_dissatisfaction": "Customer dissatisfaction risk"}


def raw_example(state: AppState, order_id: str) -> dict:
    """The raw order (placement-time fields only) of a development-window example, rebuilt from the raw tables."""
    if order_id not in state.examples.index:
        raise ApiNotFound(f"order {order_id!r} is not a development-window example order with items")
    o = state.raw_orders.loc[order_id]
    c = state.raw_customers.loc[o["customer_id"]]
    it = state.raw_items[state.raw_items["order_id"] == order_id].sort_values("order_item_id")
    return {"order_id": order_id, "order_purchase_timestamp": pd.Timestamp(o["order_purchase_timestamp"]).isoformat(),
            "customer_zip_code_prefix": str(c["customer_zip_code_prefix"]), "customer_state": str(c["customer_state"]),
            "items": [{"product_id": r.product_id, "seller_id": r.seller_id, "price": float(r.price), "freight_value": float(r.freight_value),
                       "order_item_id": int(r.order_item_id)} for r in it.itertuples()]}


def _unseen(state: AppState, model_id: str, features: pd.DataFrame) -> dict[str, list[dict]]:
    levels = state.loader.load(model_id).categorical_levels or {}
    out: dict[str, list[dict]] = {oid: [] for oid in features.index}
    for col, known in levels.items():
        if col not in features.columns:
            continue
        bad = features[col].notna() & ~features[col].isin(list(known))
        for oid, v in features.loc[bad, col].items():
            out[oid].append({"feature": col, "value": str(v)})
    return out


def score_orders(state: AppState, orders: list[dict]) -> list[dict]:
    """raw orders -> 29 features (FeatureBuilder) -> three models (Predictor). One result per order, input order preserved."""
    features = state.builder.build(orders)
    per_model = {m: state.predictor.predict(m, features) for m in SUPERVISED_MODEL_IDS}
    unseen = {m: _unseen(state, m, features) for m in SUPERVISED_MODEL_IDS}
    horizon = features.attrs.get("history_horizon")
    results = []
    for oid in features.index:
        preds, flags = {}, {"negative_prediction": False, "unseen_categories": {}, "cold_start_seller_history": bool(features.at[oid, "hist_seller_delivery_missing"] == 1),
                            "distance_missing": bool(features.at[oid, "distance_missing"] == 1)}
        for m in SUPERVISED_MODEL_IDS:
            r = per_model[m].loc[oid]
            base = {"model_id": m, "label": MODEL_LABELS[m], "model_version": r["model_version"], "production_ready": bool(r["production_ready"])}
            if m == "delivery_duration":
                v = float(r["predicted_days"])
                preds[m] = {**base, "predicted_days": v, "negative_prediction": v < 0, "unit": "days"}
                flags["negative_prediction"] = v < 0
            else:
                preds[m] = {**base, "probability": float(r["probability"]), "threshold": float(r["threshold"]), "alert": bool(r["predicted_class"] == 1),
                            "calibrated": False}
            if unseen[m][oid]:
                flags["unseen_categories"][m] = unseen[m][oid]
        results.append({"order_id": oid, "features": {c: features.at[oid, c] for c in SERVING_FEATURES}, "predictions": preds, "flags": flags,
                        "history_horizon": horizon, "status": "experimental", "production_ready": False, "disclaimer": DISCLAIMER})
    return results
