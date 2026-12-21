"""Display catalogue: plain-language names and descriptions served to the frontend, so the interface hard-codes none of them.

Technical identifiers (model ids, feature names) stay the keys; the labels below are only how they are presented to business users.
"""
from __future__ import annotations

TOOLS = {
    "delivery_duration": {"title": "Delivery time estimate", "description": "Estimates how many days an order will take to reach the customer, from the moment it is placed.", "icon": "clock", "kind": "estimate"},
    "late_delivery": {"title": "Late delivery risk", "description": "Flags orders that may arrive after the date promised to the customer.", "icon": "truck", "kind": "risk"},
    "customer_dissatisfaction": {"title": "Unhappy customer risk", "description": "Flags orders whose customer is more likely to leave a poor review.", "icon": "smile", "kind": "risk"},
    "seller_segmentation": {"title": "Seller groups", "description": "Groups established sellers by size, speed and service quality.", "icon": "users", "kind": "groups"},
}

FEATURE_LABELS = {
    "price_total": "Order value", "freight_total": "Shipping cost", "freight_to_price": "Shipping cost relative to order value", "n_items": "Number of items",
    "n_products": "Number of different products", "weight_total_g": "Total weight (g)", "volume_total_cm3": "Total volume (cm³)", "longest_side_max_cm": "Longest item side (cm)",
    "weight_incomplete": "Some item weights unknown", "category_primary": "Main product category", "customer_state": "Customer state", "seller_state_primary": "Seller state",
    "same_state": "Seller and customer in same state", "distance_primary_km": "Distance seller → customer (km)", "distance_missing": "Distance unknown",
    "purchase_weekday": "Day of week", "purchase_hour": "Hour of day", "hist_seller_mean_days": "Seller's recent average delivery time (days)",
    "hist_seller_late_rate": "Seller's recent late-delivery rate", "hist_seller_low_rate": "Seller's recent share of poor reviews", "hist_seller_n_prior": "Seller's past deliveries on record",
    "hist_seller_orders_placed": "Seller's past orders on record", "hist_seller_delivery_missing": "Seller has little delivery history", "hist_seller_review_missing": "Seller has little review history",
    "sys_trailing_late_rate": "Recent late-delivery rate, all orders (last 14 days)", "sys_trailing_log_days": "Recent delivery time, all orders (last 14 days)",
    "sys_missing": "Too few recent deliveries to measure", "state_trailing_late_rate": "Recent late-delivery rate in the customer's state (last 28 days)",
    "state_missing": "Too few recent deliveries in the state",
}
FEATURE_GROUPS = {"history": "Seller and delivery track record", "where": "Where and when", "order": "The order itself"}

SELLER_LABELS = {
    "orders": "Orders received", "active_days": "Days active", "revenue": "Revenue", "avg_price": "Average item price", "avg_freight": "Average shipping cost",
    "n_products": "Different products sold", "top_category_share": "Share of sales from top category", "median_distance_km": "Typical distance to customers (km)",
    "mean_days": "Average delivery time (days)", "late_rate": "Late deliveries", "low_score_rate": "Poor reviews", "late_handoff_share": "Slow handover to the carrier",
    "delivered_orders": "Delivered orders", "mean_score": "Average review score",
}
CHANGE_LABELS = {"ok": "Stable", "warn": "Some change", "alert": "Large change", "insufficient_data": "Not enough data"}


def feature_group(name: str) -> str:
    if name.startswith(("hist_", "sys_", "state_")):
        return FEATURE_GROUPS["history"]
    if any(k in name for k in ("state", "distance", "same_state", "weekday", "hour")):
        return FEATURE_GROUPS["where"]
    return FEATURE_GROUPS["order"]


def catalogue(feature_names: list[str]) -> dict:
    return {"tools": [{"model_id": k, **v} for k, v in TOOLS.items()], "feature_labels": FEATURE_LABELS, "seller_labels": SELLER_LABELS, "change_labels": CHANGE_LABELS,
            "feature_groups": {n: feature_group(n) for n in feature_names}}
