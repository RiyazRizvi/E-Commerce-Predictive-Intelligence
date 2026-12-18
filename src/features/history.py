"""Point-in-time (as-of) historical features.

The one rule: a feature for an order uses only outcomes OBSERVED STRICTLY BEFORE that order's purchase timestamp.
  * a delivery outcome is observed when the order is delivered (order_delivered_customer_date);
  * a review outcome is observed when the review is answered (review_answer_timestamp);
  * the cut-off is the PURCHASE time, which is valid whichever prediction time (purchase or approval) is approved later;
  * ties are excluded (np.searchsorted side="left" counts events strictly earlier than the query time).
No learned statistic lives here: below the minimum history a value is NaN and a missing-history flag is set; the
fallback value is imputed later from the TRAINING fold only (see src/preprocessing/pipelines.py).

Seller attribution (D-18): outcome pools use single-seller orders only (an outcome is never attributed to one seller
of a multi-seller order); an order with several sellers looks up each seller and the values are aggregated per order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HistoryConfig:
    min_seller_history: int = 5          # prior observed outcomes needed before a seller value is used (D-22)
    sys_window_days: int = 14            # trailing system-wide window (D-22); tune on validation folds only
    sys_min_count: int = 50
    state_window_days: int = 28          # trailing customer-state window
    state_min_count: int = 30
    # None = as-of features for EVERY row use all outcomes observed before its purchase (production-like; PROPOSED).
    # A Timestamp (e.g. 2018-06-01) freezes history: no outcome observed on/after it is ever used (stricter alternative).
    freeze_history_at: pd.Timestamp | None = None


# --------------------------------------------------------------------------------------------- generic engines
def _to_ns(s) -> np.ndarray:
    return pd.to_datetime(pd.Series(s)).to_numpy("datetime64[ns]")


def asof_prior_mean(events: pd.DataFrame, queries: pd.DataFrame, *, key: str, event_time: str, query_time: str,
                    values: list[str], min_history: int) -> pd.DataFrame:
    """Cumulative mean of `values` over events of the same key observed strictly before each query time.

    Returns a frame aligned to `queries`: `n_prior` (always) and one column per value (NaN when n_prior < min_history).
    """
    if min_history < 1:
        raise ValueError("min_history must be >= 1")
    out_n = np.zeros(len(queries), dtype=np.int64)
    out_v = np.full((len(queries), len(values)), np.nan)
    ev = events[[key, event_time] + values].sort_values([key, event_time], kind="stable")
    ev_groups = {k: g for k, g in ev.groupby(key, sort=False)}
    q_times = _to_ns(queries[query_time])
    for k, pos in queries.groupby(key, sort=False).indices.items():
        g = ev_groups.get(k)
        if g is None:
            continue
        ts = _to_ns(g[event_time])
        cum = np.cumsum(g[values].to_numpy(float), axis=0)
        kk = np.searchsorted(ts, q_times[pos], side="left")          # events strictly before the query time
        out_n[pos] = kk
        ok = kk >= min_history
        if ok.any():
            out_v[pos[ok]] = cum[kk[ok] - 1] / kk[ok][:, None]
    res = pd.DataFrame(out_v, columns=values, index=queries.index)
    res.insert(0, "n_prior", out_n)
    return res


def asof_window_mean(events: pd.DataFrame, queries: pd.DataFrame, *, key: str | None, event_time: str, query_time: str,
                     values: list[str], window: pd.Timedelta, min_count: int) -> pd.DataFrame:
    """Mean of `values` over events observed in [query_time - window, query_time), per key (key=None = whole system)."""
    ev, q = events.copy(), queries.copy()
    if key is None:
        key = "_all"
        ev[key], q[key] = 0, 0
    out_n = np.zeros(len(q), dtype=np.int64)
    out_v = np.full((len(q), len(values)), np.nan)
    ev = ev[[key, event_time] + values].sort_values([key, event_time], kind="stable")
    ev_groups = {k: g for k, g in ev.groupby(key, sort=False)}
    q_times = _to_ns(q[query_time])
    q_lo = q_times - window.to_timedelta64()
    for k, pos in q.groupby(key, sort=False).indices.items():
        g = ev_groups.get(k)
        if g is None:
            continue
        ts = _to_ns(g[event_time])
        cum = np.vstack([np.zeros((1, len(values))), np.cumsum(g[values].to_numpy(float), axis=0)])
        hi = np.searchsorted(ts, q_times[pos], side="left")
        lo = np.searchsorted(ts, q_lo[pos], side="left")
        cnt = hi - lo
        out_n[pos] = cnt
        ok = cnt >= min_count
        if ok.any():
            out_v[pos[ok]] = (cum[hi[ok]] - cum[lo[ok]]) / cnt[ok][:, None]
    res = pd.DataFrame(out_v, columns=values, index=queries.index)
    res.insert(0, "n_window", out_n)
    return res


# --------------------------------------------------------------------------------------------- order-level assembly
def _delivery_events(o: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """Delivered orders whose outcome is a valid observation (delivery strictly after purchase)."""
    ok = out["delivered_ok"].values & (o["order_delivered_customer_date"] > o["order_purchase_timestamp"]).values
    e = pd.DataFrame({
        "order_id": o["order_id"].values[ok],
        "customer_state": o["customer_state"].values[ok],
        "primary_seller_id": o["primary_seller_id"].values[ok],
        "n_sellers": o["n_sellers"].values[ok],
        "t_obs": o["order_delivered_customer_date"].values[ok],
        "days": out["days_purchase_to_delivery"].values[ok],
        "late": (out["days_late"].values[ok] > 0).astype(float),
    })
    e["log_days"] = np.log1p(e["days"])
    return e


def build_history_features(o: pd.DataFrame, items: pd.DataFrame, outcomes: pd.DataFrame,
                           cfg: HistoryConfig = HistoryConfig()) -> pd.DataFrame:
    """One row per order (index = o.index) with the as-of historical features registered in the schema."""
    ev = _delivery_events(o, outcomes)
    if cfg.freeze_history_at is not None:
        ev = ev[ev["t_obs"] < cfg.freeze_history_at]
    single = ev[(ev["n_sellers"] == 1) & ev["primary_seller_id"].notna()]

    # review events: single-seller delivered orders with a review; observed when the review is answered
    rmask = o["order_id"].isin(single["order_id"]) & o["score_latest"].notna() & (o["n_sellers"] == 1)
    rv = pd.DataFrame({
        "primary_seller_id": o.loc[rmask, "primary_seller_id"].values,
        "t_obs": o.loc[rmask, "review_answer_timestamp"].values,
        "t_purchase": o.loc[rmask, "order_purchase_timestamp"].values,
        "low": (o.loc[rmask, "score_latest"].values <= 2).astype(float),
    })
    rv = rv[rv["t_obs"] > rv["t_purchase"]]          # a review cannot be observed before its own order was placed
    if cfg.freeze_history_at is not None:
        rv = rv[rv["t_obs"] < cfg.freeze_history_at]

    # (order, seller) pairs: every seller of every order is looked up separately
    pairs = (items[["order_id", "seller_id"]].drop_duplicates()
             .merge(o[["order_id", "order_purchase_timestamp"]], on="order_id", how="left"))
    d = asof_prior_mean(single.rename(columns={"primary_seller_id": "seller_id"}), pairs, key="seller_id", event_time="t_obs",
                        query_time="order_purchase_timestamp", values=["days", "late"], min_history=cfg.min_seller_history)
    r = asof_prior_mean(rv.rename(columns={"primary_seller_id": "seller_id"}), pairs, key="seller_id", event_time="t_obs",
                        query_time="order_purchase_timestamp", values=["low"], min_history=cfg.min_seller_history)
    # orders already PLACED with the seller (any status): known at purchase, so no outcome-maturity rule is needed
    placed = asof_prior_mean(pairs.assign(_one=1.0).rename(columns={"order_purchase_timestamp": "t_placed"}), pairs, key="seller_id",
                             event_time="t_placed", query_time="order_purchase_timestamp", values=["_one"], min_history=1)
    pairs = pairs.assign(h_days=d["days"].values, h_late=d["late"].values, h_n=d["n_prior"].values, h_low=r["low"].values,
                         h_placed=placed["n_prior"].values)

    g = pairs.groupby("order_id")
    n_pairs = g.size()
    agg = pd.DataFrame({
        "hist_seller_mean_days": g["h_days"].mean(), "hist_seller_mean_days_max": g["h_days"].max(),
        "hist_seller_late_rate": g["h_late"].mean(), "hist_seller_late_rate_max": g["h_late"].max(),
        "hist_seller_low_rate": g["h_low"].mean(), "hist_seller_n_prior": g["h_n"].min(),
        "hist_seller_orders_placed": g["h_placed"].min(),
    })
    # an order uses its sellers' history only when EVERY seller has the minimum history (otherwise NaN + flag)
    full_delivery = g["h_days"].count() == n_pairs
    full_review = g["h_low"].count() == n_pairs
    for c in ["hist_seller_mean_days", "hist_seller_mean_days_max", "hist_seller_late_rate", "hist_seller_late_rate_max"]:
        agg[c] = agg[c].where(full_delivery)
    agg["hist_seller_low_rate"] = agg["hist_seller_low_rate"].where(full_review)
    agg["hist_seller_delivery_missing"] = (~full_delivery).astype(int)
    agg["hist_seller_review_missing"] = (~full_review).astype(int)

    # trailing system-wide and customer-state performance (all delivered orders, any number of sellers)
    q = o[["order_id", "customer_state", "order_purchase_timestamp"]].copy()
    sysw = asof_window_mean(ev, q, key=None, event_time="t_obs", query_time="order_purchase_timestamp",
                            values=["late", "log_days"], window=pd.Timedelta(days=cfg.sys_window_days), min_count=cfg.sys_min_count)
    stw = asof_window_mean(ev, q, key="customer_state", event_time="t_obs", query_time="order_purchase_timestamp",
                           values=["late"], window=pd.Timedelta(days=cfg.state_window_days), min_count=cfg.state_min_count)

    out = pd.DataFrame(index=o.index)
    out["order_id"] = o["order_id"].values
    out = out.merge(agg, left_on="order_id", right_index=True, how="left")
    out.index = o.index
    for c in ["hist_seller_delivery_missing", "hist_seller_review_missing"]:
        out[c] = out[c].fillna(1).astype(int)          # orders without items have no seller history at all
    out["hist_seller_n_prior"] = out["hist_seller_n_prior"].fillna(0)
    out["hist_seller_orders_placed"] = out["hist_seller_orders_placed"].fillna(0)
    out["sys_trailing_late_rate"] = sysw["late"].values
    out["sys_trailing_log_days"] = sysw["log_days"].values
    out["sys_missing"] = sysw["late"].isna().astype(int).values
    out["state_trailing_late_rate"] = stw["late"].values
    out["state_missing"] = stw["late"].isna().astype(int).values
    return out.drop(columns="order_id")
