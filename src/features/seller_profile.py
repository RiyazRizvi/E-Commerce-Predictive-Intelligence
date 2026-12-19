"""Seller behavioural profiles: one row per seller at a historical snapshot (no clustering here).

A profile uses only what was observable before the snapshot date:
  * orders purchased in [window_start, snapshot);
  * delivery outcomes of single-seller orders delivered before the snapshot;
  * review outcomes answered before the snapshot.
Outcome censoring (late-window orders not yet delivered at the snapshot are missing) biases the most recent weeks
toward fast deliveries; it is documented rather than corrected.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PROFILE_FEATURES = ["orders", "active_days", "revenue", "avg_price", "avg_freight", "freight_share", "n_products",
                    "n_categories", "top_category_share", "n_customer_states", "cross_state_share", "median_distance_km",
                    "mean_days", "late_rate", "mean_score", "low_score_rate", "late_handoff_share"]
THRESHOLDS = (5, 10, 20, 30, 50, 100)
SEGMENTATION_MIN_DELIVERED = 30      # D-47 (initial threshold): historical delivered SINGLE-SELLER orders needed to segment a seller
FIT_SNAPSHOT = pd.Timestamp("2018-03-01")        # profiles used for a later clustering fit
LATER_SNAPSHOT = pd.Timestamp("2018-06-01")      # end of development; later window for stability assessment


def wilson_half_width(p: np.ndarray, n: np.ndarray, z: float = 1.96) -> np.ndarray:
    p, n = np.asarray(p, float), np.asarray(n, float)
    return z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def build_seller_profiles(o: pd.DataFrame, items: pd.DataFrame, outcomes: pd.DataFrame, *,
                          window_start: pd.Timestamp, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Seller profile table for purchases in [window_start, snapshot), using outcomes observed before `snapshot`."""
    ocols = ["order_id", "order_purchase_timestamp", "order_delivered_customer_date", "order_delivered_carrier_date",
             "review_answer_timestamp", "n_sellers", "score_latest"]
    base = o[ocols].reset_index(drop=True).join(outcomes[["delivered_ok", "days_purchase_to_delivery", "days_late"]].reset_index(drop=True))
    in_win = (base["order_purchase_timestamp"] >= window_start) & (base["order_purchase_timestamp"] < snapshot)
    it = items.merge(base.loc[in_win, ["order_id"]], on="order_id", how="inner")
    it = it.merge(o[["order_id", "order_purchase_timestamp"]], on="order_id", how="left")

    g = it.groupby("seller_id")
    vol = g.agg(orders=("order_id", "nunique"), items=("order_id", "size"), revenue=("price", "sum"),
                avg_price=("price", "mean"), avg_freight=("freight_value", "mean"), n_products=("product_id", "nunique"),
                n_categories=("category", "nunique"), n_customer_states=("customer_state", "nunique"),
                median_distance_km=("distance_km", "median"),
                first_order=("order_purchase_timestamp", "min"), last_order=("order_purchase_timestamp", "max"),
                seller_state=("seller_state", "first"))
    vol["freight_share"] = g["freight_value"].sum() / (g["freight_value"].sum() + g["price"].sum())
    vol["active_days"] = (vol["last_order"] - vol["first_order"]).dt.days
    vol["top_category_share"] = it.groupby(["seller_id", "category"]).size().groupby("seller_id").max() / g.size()
    vol["cross_state_share"] = it.assign(x=it["customer_state"] != it["seller_state"]).groupby("seller_id")["x"].mean()

    # single-seller delivered orders whose delivery was observed before the snapshot
    sd = base[in_win & (base["n_sellers"] == 1) & base["delivered_ok"] & (base["order_delivered_customer_date"] < snapshot)]
    seller_of = items.drop_duplicates("order_id").set_index("order_id")["seller_id"]
    ship_limit = items.drop_duplicates("order_id").set_index("order_id")["shipping_limit_date"]
    sd = sd.assign(seller_id=sd["order_id"].map(seller_of), late=(sd["days_late"] > 0).astype(float))
    sd["handoff_after_limit"] = (sd["order_delivered_carrier_date"] > sd["order_id"].map(ship_limit)).astype(float).where(
        sd["order_delivered_carrier_date"].notna())
    reviewed = sd["score_latest"].notna() & (sd["review_answer_timestamp"] < snapshot)
    sd["score"] = sd["score_latest"].where(reviewed)
    sd["low"] = (sd["score"] <= 2).astype(float).where(reviewed)
    perf = sd.groupby("seller_id").agg(delivered_orders=("order_id", "size"), mean_days=("days_purchase_to_delivery", "mean"),
                                       median_days=("days_purchase_to_delivery", "median"), late_rate=("late", "mean"),
                                       mean_score=("score", "mean"), low_score_rate=("low", "mean"),
                                       reviewed_orders=("score", "count"), late_handoff_share=("handoff_after_limit", "mean"))
    prof = vol.join(perf, how="left")
    prof["delivered_orders"] = prof["delivered_orders"].fillna(0).astype(int)
    prof["eligible_for_segmentation"] = prof["delivered_orders"] >= SEGMENTATION_MIN_DELIVERED
    prof["window_start"], prof["snapshot"] = window_start, snapshot
    return prof.reset_index()


def threshold_table(profiles: pd.DataFrame, thresholds=THRESHOLDS) -> pd.DataFrame:
    """How many sellers survive each minimum-history threshold, how much volume they cover, how noisy their late rate is."""
    total = profiles["delivered_orders"].sum()
    rows = []
    for th in thresholds:
        k = profiles[profiles["delivered_orders"] >= th]
        hw = wilson_half_width(k["late_rate"].clip(0.0, 1.0).fillna(0).values, k["delivered_orders"].values) if len(k) else np.array([np.nan])
        rows.append({"min_delivered_single_seller_orders": th, "sellers": int(len(k)),
                     "share_of_delivered_orders_%": round(100 * k["delivered_orders"].sum() / total, 1),
                     "median_late_rate_halfwidth_pts": round(100 * float(np.median(hw)), 1) if len(k) else np.nan})
    return pd.DataFrame(rows)


def profile_stability(fit_profiles: pd.DataFrame, later_profiles: pd.DataFrame, *, fit_min: int = SEGMENTATION_MIN_DELIVERED, later_min: int = 10,
                      features=("mean_days", "late_rate", "low_score_rate", "avg_price", "avg_freight", "median_distance_km",
                                "cross_state_share", "freight_share", "top_category_share")) -> pd.DataFrame:
    """Spearman correlation of each profile feature between the fit snapshot and the later window (descriptive only)."""
    a = fit_profiles[fit_profiles["delivered_orders"] >= fit_min].set_index("seller_id")
    b = later_profiles[later_profiles["delivered_orders"] >= later_min].set_index("seller_id")
    common = a.index.intersection(b.index)
    rows = []
    for f in features:
        x, y = a.loc[common, f], b.loc[common, f]
        ok = x.notna() & y.notna()
        rows.append({"feature": f, "n_sellers": int(ok.sum()),
                     "spearman_fit_vs_later": round(float(x[ok].corr(y[ok], method="spearman")), 3) if ok.sum() > 2 else np.nan})
    return pd.DataFrame(rows).set_index("feature")
