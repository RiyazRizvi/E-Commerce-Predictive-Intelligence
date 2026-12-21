"""Feature serving: turn NEW raw orders into the exact 29 model inputs, without rebuilding the historical dataset.

What this module is
  * a RAW-ORDER CONTRACT (what a caller must supply at order placement; anything outcome-like is rejected);
  * REFERENCE DATA built once (product catalogue, sellers, postal-prefix centroids);
  * a HISTORY STORE built once (observed outcomes, indexed per seller / state / system) that answers "what was known
    strictly before this purchase time?";
  * a FEATURE BUILDER that applies the SAME code as training: build_item_table / aggregate_items (order composition,
    geography) and asof_prior_mean / asof_window_mean with the project HistoryConfig (history). Only the glue is new.

What it is not
  * not a live event-ingestion system: the store is a snapshot built from historical tables ("historical replay").
    A store has a knowledge HORIZON; a query after the horizon is rejected because the history would be stale.
  * not a feature-store product: everything is in memory in one process.

Pre-existing training quirk reproduced on purpose (parity requires it, see D-65): the review-history events and the
single-seller pool are defined from FINAL order status, so a review answered before its order's delivery counts only if
the order is delivered later. A strictly causal store could not know that at query time. The quirk is documented, measured
(`HistoryStore.describe()`), and NOT changed here (training definitions are frozen).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.data.loading import RAW_DIR, TEST_START, load_raw
from src.data.order_table import aggregate_items, build_item_table, build_order_table, geo_centroids
from src.features.history import HistoryConfig, _delivery_events, asof_prior_mean, asof_window_mean
from src.features.schema import PROHIBITED_INPUTS, feature_config
from src.features.targets import derive_outcomes

# The 29 model inputs, in the order the sidecar metadata lists them (numeric, binary, categorical).
_COLS = feature_config("delivery_duration", "full")
SERVING_FEATURES: list[str] = _COLS["numeric"] + _COLS["binary"] + _COLS["categorical"]
CATEGORICAL_FEATURES: list[str] = list(_COLS["categorical"])


# ============================================================================================ errors
class ServingError(Exception):
    """Base class for feature-serving errors."""


class RawOrderError(ServingError):
    """The raw order(s) violate the input contract. `issues` lists every problem found (nothing is repaired)."""

    def __init__(self, message: str, issues: list[dict]):
        super().__init__(message + "\n" + "\n".join(f"  - {i['problem']}" + (f" [{i['field']}]" if i.get("field") else "") +
                                                     (f" (orders: {i['order_ids']})" if i.get("order_ids") else "") for i in issues[:25]))
        self.issues = issues


class UnknownReferenceError(ServingError):
    """A product or seller is not in the reference data and the request did not supply what is needed."""


class HistoryHorizonError(ServingError):
    """An order is purchased after the history store's knowledge horizon: its history would be silently stale."""


# ============================================================================================ raw-order contract
HEADER_FIELDS = ("order_id", "order_purchase_timestamp", "customer_zip_code_prefix", "customer_state")
ITEM_REQUIRED = ("product_id", "seller_id", "price", "freight_value")
ITEM_OPTIONAL = ("order_item_id", "seller_zip_code_prefix", "seller_state")     # seller_* used only for sellers missing from the reference
_ZIP = re.compile(r"^\d{5}$")
_STATE = re.compile(r"^[A-Z]{2}$")

# Fields that exist only after the order is placed. Naming them in a request is an error, not something to ignore:
# a caller who sends them is about to leak the outcome.
NOT_AVAILABLE_AT_PLACEMENT = (set(PROHIBITED_INPUTS) | {
    "order_approved_at", "order_estimated_delivery_date", "payment_type", "payment_value", "payment_installments",
    "payment_sequential", "review_score", "review_id", "review_comment_message", "shipping_limit_date",
    "promised_days", "approval_lag_h"}) - {"order_id", "customer_zip_code_prefix", "seller_zip_code_prefix", "primary_seller_id"}


@dataclass(frozen=True)
class RawItem:
    """One order line, as the customer placed it."""
    product_id: str
    seller_id: str
    price: float
    freight_value: float
    order_item_id: int | None = None          # position in the order (1-based); decides the primary-item tie-break; default = list position
    seller_zip_code_prefix: str | None = None  # only for a seller that is NOT in the reference table (new seller)
    seller_state: str | None = None


@dataclass(frozen=True)
class RawOrder:
    """A new order at placement time. No status, approval, payment, delivery, promise or review field exists here by design."""
    order_id: str
    order_purchase_timestamp: pd.Timestamp | str      # timezone-naive, same clock as the historical data
    customer_zip_code_prefix: str                      # 5-digit STRING (leading zeros matter)
    customer_state: str                                # 2-letter UF, upper case
    items: Sequence[RawItem | dict] = field(default_factory=list)


def _as_order_dict(o) -> dict:
    if isinstance(o, RawOrder):
        d = {k: getattr(o, k) for k in HEADER_FIELDS}
        d["items"] = [it if isinstance(it, dict) else {k: v for k, v in vars(it).items() if v is not None} for it in o.items]
        return d
    if isinstance(o, dict):
        return o
    raise RawOrderError("an order must be a RawOrder or a dict", [{"problem": f"unsupported type {type(o).__name__}"}])


def orders_to_frames(orders) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flatten RawOrder / dict (single or iterable) into (header frame, item frame). Types are NOT yet validated."""
    if isinstance(orders, (RawOrder, dict)):
        orders = [orders]
    heads, its = [], []
    for o in orders:
        d = _as_order_dict(o)
        extra = set(d) - set(HEADER_FIELDS) - {"items"}
        if extra:
            raise RawOrderError("unexpected order fields", [{"problem": _forbidden_message(c), "field": c, "order_ids": [str(d.get("order_id"))]} for c in sorted(extra)])
        heads.append({k: d.get(k) for k in HEADER_FIELDS})
        for pos, it in enumerate(d.get("items") or [], start=1):
            extra = set(it) - set(ITEM_REQUIRED) - set(ITEM_OPTIONAL)
            if extra:
                raise RawOrderError("unexpected item fields", [{"problem": _forbidden_message(c), "field": c, "order_ids": [str(d.get("order_id"))]} for c in sorted(extra)])
            row = {"order_id": d.get("order_id"), **it}
            row.setdefault("order_item_id", pos)
            its.append(row)
    h = pd.DataFrame(heads, columns=list(HEADER_FIELDS))
    i = pd.DataFrame(its, columns=["order_id", *ITEM_REQUIRED, *ITEM_OPTIONAL])
    return h, i


def _forbidden_message(col: str) -> str:
    if col in NOT_AVAILABLE_AT_PLACEMENT:
        return "outcome / approval-stage / retrospective field: not available at order placement and never accepted"
    return "field is not part of the raw-order contract"


def validate_raw_frames(h: pd.DataFrame, it: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check the contract on (header, items) frames; return normalised copies or raise RawOrderError listing EVERY problem."""
    issues: list[dict] = []

    def bad(problem, field_=None, ids=None):
        issues.append({"problem": problem, "field": field_, "order_ids": [str(x) for x in list(ids)[:5]] if ids is not None else None})

    for c in sorted((set(h.columns) | set(it.columns)) - set(HEADER_FIELDS) - set(ITEM_REQUIRED) - set(ITEM_OPTIONAL) - {"order_id"}):
        bad(_forbidden_message(c), c)
    for c in HEADER_FIELDS:
        if c not in h.columns:
            bad("required header column missing", c)
    for c in ("order_id", *ITEM_REQUIRED):
        if c not in it.columns:
            bad("required item column missing", c)
    if issues:
        raise RawOrderError("raw order does not match the contract", issues)
    if len(h) == 0:
        raise RawOrderError("raw order does not match the contract", [{"problem": "no orders supplied"}])

    h, it = h[list(HEADER_FIELDS)].copy(), it.copy()
    if "order_item_id" not in it.columns:
        it["order_item_id"] = it.groupby("order_id").cumcount() + 1
    it["order_item_id"] = it["order_item_id"].where(it["order_item_id"].notna(), it.groupby("order_id").cumcount() + 1)
    for c in ITEM_OPTIONAL[1:]:
        if c not in it.columns:
            it[c] = None

    def is_str(s): return s.map(lambda v: isinstance(v, str))

    ok = is_str(h["order_id"]) & (h["order_id"].astype(str).str.len() > 0)
    if not ok.all():
        bad("order_id must be a non-empty string", "order_id")
    if h["order_id"].duplicated().any():
        bad("duplicate order_id", "order_id", h.loc[h["order_id"].duplicated(), "order_id"])
    ts = pd.Series(pd.NaT, index=h.index, dtype="datetime64[ns]")
    for k, v in h["order_purchase_timestamp"].items():
        if isinstance(v, (pd.Timestamp, str)) or hasattr(v, "year"):
            try:
                t = pd.Timestamp(v)
            except (ValueError, TypeError):
                bad("order_purchase_timestamp is not a valid timestamp", "order_purchase_timestamp", [h.at[k, "order_id"]])
                continue
            if t is pd.NaT:
                bad("order_purchase_timestamp is missing", "order_purchase_timestamp", [h.at[k, "order_id"]])
            elif t.tzinfo is not None:
                bad("order_purchase_timestamp must be timezone-naive (same clock as the history)", "order_purchase_timestamp", [h.at[k, "order_id"]])
            else:
                ts[k] = t.as_unit("ns")
        else:
            bad("order_purchase_timestamp must be a timestamp or ISO string (numbers are not accepted)", "order_purchase_timestamp", [h.at[k, "order_id"]])
    h["order_purchase_timestamp"] = ts
    bz = ~(is_str(h["customer_zip_code_prefix"]) & h["customer_zip_code_prefix"].map(lambda v: bool(isinstance(v, str) and _ZIP.match(v))))
    if bz.any():
        bad("customer_zip_code_prefix must be a 5-digit STRING (an integer loses leading zeros and silently misses the centroid)", "customer_zip_code_prefix", h.loc[bz, "order_id"])
    bs = ~h["customer_state"].map(lambda v: bool(isinstance(v, str) and _STATE.match(v)))
    if bs.any():
        bad("customer_state must be a 2-letter upper-case code", "customer_state", h.loc[bs, "order_id"])

    if len(it) == 0 or not h["order_id"].isin(it["order_id"]).all():
        missing = h.loc[~h["order_id"].isin(it["order_id"]), "order_id"] if len(it) else h["order_id"]
        bad("an order needs at least one item", "items", missing)
    if (~it["order_id"].isin(h["order_id"])).any():
        bad("item row references an order that has no header", "order_id", it.loc[~it["order_id"].isin(h["order_id"]), "order_id"])
    for c in ("product_id", "seller_id"):
        bb = ~is_str(it[c]) | (it[c].astype(str).str.len() == 0)
        if bb.any():
            bad(f"{c} must be a non-empty string", c, it.loc[bb, "order_id"])
    for c, strict_positive in (("price", True), ("freight_value", False)):
        s = it[c]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            bad(f"{c} must be numeric (strings are not converted)", c)
            continue
        s = s.astype(float)
        if not np.isfinite(s).all():
            bad(f"{c} must be finite", c, it.loc[~np.isfinite(s), "order_id"])
        low = (s <= 0) if strict_positive else (s < 0)
        if low.any():
            bad(f"{c} must be {'> 0 (freight_to_price is undefined at 0)' if strict_positive else '>= 0'}", c, it.loc[low, "order_id"])
    oi = it["order_item_id"]
    if not pd.api.types.is_numeric_dtype(oi) or (oi.astype(float) < 1).any() or (oi.astype(float) % 1 != 0).any():
        bad("order_item_id must be a positive integer", "order_item_id")
    elif it.duplicated(["order_id", "order_item_id"]).any():
        bad("duplicate order_item_id inside an order (it decides the primary item)", "order_item_id", it.loc[it.duplicated(["order_id", "order_item_id"]), "order_id"])
    for c, pat in (("seller_zip_code_prefix", _ZIP), ("seller_state", _STATE)):
        given = it[c].notna()
        bb = given & ~it[c].map(lambda v: bool(isinstance(v, str) and pat.match(v)))
        if bb.any():
            bad(f"{c} has an invalid format", c, it.loc[bb, "order_id"])
    if issues:
        raise RawOrderError("raw order does not match the contract", issues)
    it["order_item_id"] = it["order_item_id"].astype("int64")
    it["price"], it["freight_value"] = it["price"].astype(float), it["freight_value"].astype(float)
    return h.reset_index(drop=True), it.reset_index(drop=True)


# ============================================================================================ reference data
@dataclass
class ReferenceData:
    """Product catalogue, sellers and postal-prefix centroids, loaded once (raw tables are never modified)."""
    products: pd.DataFrame     # indexed by product_id, raw columns
    sellers: pd.DataFrame      # indexed by seller_id: seller_zip_code_prefix, seller_state
    translation: pd.DataFrame
    centroids: pd.DataFrame    # indexed by zip prefix: lat, lng, n_points

    @classmethod
    def from_raw(cls, raw: dict[str, pd.DataFrame], centroids: pd.DataFrame | None = None) -> "ReferenceData":
        cen = geo_centroids(raw["geo"]) if centroids is None else centroids
        return cls(products=raw["products"].drop_duplicates("product_id").set_index("product_id", drop=False),
                   sellers=raw["sellers"].drop_duplicates("seller_id").set_index("seller_id", drop=False),
                   translation=raw["translation"].copy(), centroids=cen)

    def mini_raw(self, h: pd.DataFrame, it: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """A raw-table-shaped dict holding only the rows this request needs, so build_item_table can be reused unchanged."""
        unknown_p = sorted(set(it["product_id"]) - set(self.products.index))
        if unknown_p:
            raise UnknownReferenceError(f"{len(unknown_p)} product_id(s) not in the catalogue (e.g. {unknown_p[:3]}). Training never saw "
                                        "such an item and there is no defined feature value for it, so the request is rejected (D-65).")
        known_s = self.sellers.loc[self.sellers.index.intersection(it["seller_id"].unique())]
        new = it[~it["seller_id"].isin(self.sellers.index)].drop_duplicates("seller_id")
        if len(new):
            lack = new[new["seller_zip_code_prefix"].isna() | new["seller_state"].isna()]
            if len(lack):
                raise UnknownReferenceError(f"seller_id(s) not in the reference data and no seller_zip_code_prefix + seller_state supplied: "
                                            f"{sorted(lack['seller_id'])[:3]}")
            synth = new[["seller_id", "seller_zip_code_prefix", "seller_state"]]
            known_s = pd.concat([known_s[["seller_id", "seller_zip_code_prefix", "seller_state"]], synth], ignore_index=True)
        sellers = known_s[["seller_id", "seller_zip_code_prefix", "seller_state"]].reset_index(drop=True)
        items = pd.DataFrame({"order_id": it["order_id"], "order_item_id": it["order_item_id"], "product_id": it["product_id"],
                              "seller_id": it["seller_id"], "shipping_limit_date": pd.Series(pd.NaT, index=it.index, dtype="datetime64[ns]"),
                              "price": it["price"], "freight_value": it["freight_value"]})
        cust = pd.DataFrame({"customer_id": h["order_id"], "customer_unique_id": h["order_id"],
                             "customer_zip_code_prefix": h["customer_zip_code_prefix"], "customer_state": h["customer_state"]})
        orders = pd.DataFrame({"order_id": h["order_id"], "customer_id": h["order_id"]})
        return {"items": items, "products": self.products.loc[it["product_id"].unique()].reset_index(drop=True),
                "translation": self.translation, "sellers": sellers, "customers": cust, "orders": orders}


# ============================================================================================ history store
_EMPTY = {
    "delivery": pd.DataFrame({"seller_id": pd.Series(dtype=object), "t_obs": pd.Series(dtype="datetime64[ns]"), "days": pd.Series(dtype=float), "late": pd.Series(dtype=float)}),
    "review": pd.DataFrame({"seller_id": pd.Series(dtype=object), "t_obs": pd.Series(dtype="datetime64[ns]"), "low": pd.Series(dtype=float)}),
    "placed": pd.DataFrame({"seller_id": pd.Series(dtype=object), "t_placed": pd.Series(dtype="datetime64[ns]"), "_one": pd.Series(dtype=float)}),
    "state": pd.DataFrame({"customer_state": pd.Series(dtype=object), "t_obs": pd.Series(dtype="datetime64[ns]"), "late": pd.Series(dtype=float)}),
}


def _group(df: pd.DataFrame, key: str) -> dict:
    """key -> its rows, row ORDER PRESERVED (tied timestamps keep the training cumulative-sum order, so floats match exactly)."""
    return {k: g for k, g in df.groupby(key, sort=False)}


class HistoryStore:
    """Observed outcomes, indexed for point-in-time lookups. Built once; queries touch only the sellers/state asked about.

    Required event tables (all rows in training row order):
      deliveries  order_id, customer_state, primary_seller_id, n_sellers, t_obs, days, late, log_days   (as src.features.history._delivery_events)
      reviews     seller_id, t_obs, low                                    (single-seller delivered orders with a review, t_obs = answer time)
      placed      seller_id, t_placed                                      (every order-seller pair, any status; known at purchase)
    `horizon`: only outcomes observed strictly before it are stored; orders purchased after it are rejected at query time.
    """

    def __init__(self, deliveries: pd.DataFrame, reviews: pd.DataFrame, placed: pd.DataFrame, *, horizon: pd.Timestamp | None,
                 config: HistoryConfig = HistoryConfig()):
        if config.freeze_history_at is not None:
            raise ValueError("use `horizon` (knowledge cut-off) instead of HistoryConfig.freeze_history_at")
        self.config, self.horizon = config, (None if horizon is None else pd.Timestamp(horizon))
        h = self.horizon
        cut = (lambda df, c: df if h is None else df[df[c] < h])
        self._deliveries = cut(deliveries, "t_obs").reset_index(drop=True)
        self._reviews = cut(reviews, "t_obs").reset_index(drop=True)
        self._placed = cut(placed, "t_placed").reset_index(drop=True)
        d = self._deliveries
        single = d[(d["n_sellers"] == 1) & d["primary_seller_id"].notna()]
        self._seller_delivery = _group(single.rename(columns={"primary_seller_id": "seller_id"})[["seller_id", "t_obs", "days", "late"]], "seller_id")
        self._seller_review = _group(self._reviews[["seller_id", "t_obs", "low"]], "seller_id")
        p = self._placed[["seller_id", "t_placed"]].assign(_one=1.0)
        self._seller_placed = _group(p, "seller_id")
        self._sys = d[["t_obs", "late", "log_days"]]
        self._state = _group(d[["customer_state", "t_obs", "late"]], "customer_state")

    # ---- construction -------------------------------------------------------------------------------------
    @classmethod
    def from_tables(cls, o: pd.DataFrame, items: pd.DataFrame, outcomes: pd.DataFrame, *, horizon: pd.Timestamp | None = TEST_START,
                    config: HistoryConfig = HistoryConfig()) -> "HistoryStore":
        """Same event definitions as build_history_features (training), then cut at `horizon`. Default horizon = the reserved-window start."""
        ev = _delivery_events(o, outcomes)
        single = ev[(ev["n_sellers"] == 1) & ev["primary_seller_id"].notna()]
        rmask = o["order_id"].isin(single["order_id"]) & o["score_latest"].notna() & (o["n_sellers"] == 1)
        rv = pd.DataFrame({
            "seller_id": o.loc[rmask, "primary_seller_id"].values,
            "t_obs": o.loc[rmask, "review_answer_timestamp"].values,
            "t_purchase": o.loc[rmask, "order_purchase_timestamp"].values,
            "low": (o.loc[rmask, "score_latest"].values <= 2).astype(float),
        })
        rv["t_deliv"] = o.loc[rmask, "order_delivered_customer_date"].values
        rv = rv[rv["t_obs"] > rv["t_purchase"]].drop(columns="t_purchase")
        pairs = (items[["order_id", "seller_id"]].drop_duplicates().merge(o[["order_id", "order_purchase_timestamp"]], on="order_id", how="left")
                 .rename(columns={"order_purchase_timestamp": "t_placed"})[["seller_id", "t_placed"]])
        store = cls(ev, rv.drop(columns="t_deliv"), pairs, horizon=horizon, config=config)
        # How often does the training definition count a review answered BEFORE its order's delivery? (module docstring, D-65)
        # Counted on the events the store actually KEEPS (observed before the horizon), not on the whole dataset.
        kept = rv if horizon is None else rv[rv["t_obs"] < pd.Timestamp(horizon)]
        store._quirk = {"review_events_in_store": int(len(kept)),
                        "review_events_in_store_answered_before_delivery": int((kept["t_obs"] < kept["t_deliv"]).sum()),
                        "review_events_in_store_delivered_after_horizon": 0 if horizon is None else int((kept["t_deliv"] >= pd.Timestamp(horizon)).sum())}
        return store

    def truncated(self, before: pd.Timestamp) -> "HistoryStore":
        """A copy that knows only outcomes observed strictly before `before` (and rejects later queries)."""
        before = pd.Timestamp(before)
        if self.horizon is not None:
            before = min(before, self.horizon)
        return HistoryStore(self._deliveries, self._reviews, self._placed, horizon=before, config=self.config)

    # ---- introspection --------------------------------------------------------------------------------------
    def describe(self) -> dict:
        d = {"horizon": None if self.horizon is None else str(self.horizon), "delivery_events": int(len(self._deliveries)),
             "single_seller_delivery_events": int(sum(len(g) for g in self._seller_delivery.values())),
             "review_events": int(len(self._reviews)), "placed_pairs": int(len(self._placed)),
             "sellers_with_delivery_history": len(self._seller_delivery), "states": len(self._state),
             "config": {"min_seller_history": self.config.min_seller_history, "sys_window_days": self.config.sys_window_days,
                        "sys_min_count": self.config.sys_min_count, "state_window_days": self.config.state_window_days,
                        "state_min_count": self.config.state_min_count}}
        d.update(getattr(self, "_quirk", {}))
        return d

    def check_horizon(self, purchase_ts: pd.Series, order_ids: pd.Series) -> None:
        if self.horizon is None:
            return
        late = purchase_ts > self.horizon
        if late.any():
            raise HistoryHorizonError(f"{int(late.sum())} order(s) purchased after the store horizon {self.horizon} "
                                      f"(e.g. {list(order_ids[late][:3])}): their history would be incomplete. Rebuild the store with a later horizon.")

    # ---- point-in-time features -----------------------------------------------------------------------------------
    @staticmethod
    def _take(groups: dict, keys, empty: pd.DataFrame) -> pd.DataFrame:
        frames = [groups[k] for k in keys if k in groups]
        return pd.concat(frames, ignore_index=True) if frames else empty

    def features(self, pairs: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
        """History features for orders `q` (order_id, customer_state, order_purchase_timestamp), index = q.index.

        `pairs` = unique (order_id, seller_id) rows with order_purchase_timestamp. Same arithmetic as build_history_features,
        run over only the sellers / states asked about.
        """
        cfg = self.config
        sellers = pairs["seller_id"].unique()
        pairs = pairs.reset_index(drop=True)
        d = asof_prior_mean(self._take(self._seller_delivery, sellers, _EMPTY["delivery"]), pairs, key="seller_id", event_time="t_obs",
                            query_time="order_purchase_timestamp", values=["days", "late"], min_history=cfg.min_seller_history)
        r = asof_prior_mean(self._take(self._seller_review, sellers, _EMPTY["review"]), pairs, key="seller_id", event_time="t_obs",
                            query_time="order_purchase_timestamp", values=["low"], min_history=cfg.min_seller_history)
        placed = asof_prior_mean(self._take(self._seller_placed, sellers, _EMPTY["placed"]), pairs, key="seller_id", event_time="t_placed",
                                 query_time="order_purchase_timestamp", values=["_one"], min_history=1)
        pairs = pairs.assign(h_days=d["days"].values, h_late=d["late"].values, h_n=d["n_prior"].values, h_low=r["low"].values,
                             h_placed=placed["n_prior"].values)
        g = pairs.groupby("order_id")
        n_pairs = g.size()
        agg = pd.DataFrame({
            "hist_seller_mean_days": g["h_days"].mean(), "hist_seller_late_rate": g["h_late"].mean(),
            "hist_seller_low_rate": g["h_low"].mean(), "hist_seller_n_prior": g["h_n"].min(),
            "hist_seller_orders_placed": g["h_placed"].min(),
        })
        full_delivery = g["h_days"].count() == n_pairs
        full_review = g["h_low"].count() == n_pairs
        for c in ["hist_seller_mean_days", "hist_seller_late_rate"]:
            agg[c] = agg[c].where(full_delivery)
        agg["hist_seller_low_rate"] = agg["hist_seller_low_rate"].where(full_review)
        agg["hist_seller_delivery_missing"] = (~full_delivery).astype(int)
        agg["hist_seller_review_missing"] = (~full_review).astype(int)

        qq = q[["order_id", "customer_state", "order_purchase_timestamp"]].reset_index(drop=True)
        sysw = asof_window_mean(self._sys, qq, key=None, event_time="t_obs", query_time="order_purchase_timestamp",
                                values=["late", "log_days"], window=pd.Timedelta(days=cfg.sys_window_days), min_count=cfg.sys_min_count)
        stw = asof_window_mean(self._take(self._state, qq["customer_state"].unique(), _EMPTY["state"]), qq, key="customer_state",
                               event_time="t_obs", query_time="order_purchase_timestamp", values=["late"],
                               window=pd.Timedelta(days=cfg.state_window_days), min_count=cfg.state_min_count)
        out = agg.reindex(qq["order_id"].values)
        for c in ["hist_seller_delivery_missing", "hist_seller_review_missing"]:
            out[c] = out[c].fillna(1).astype(int)
        out["hist_seller_n_prior"] = out["hist_seller_n_prior"].fillna(0)
        out["hist_seller_orders_placed"] = out["hist_seller_orders_placed"].fillna(0)
        out["sys_trailing_late_rate"] = sysw["late"].values
        out["sys_trailing_log_days"] = sysw["log_days"].values
        out["sys_missing"] = sysw["late"].isna().astype(int).values
        out["state_trailing_late_rate"] = stw["late"].values
        out["state_missing"] = stw["late"].isna().astype(int).values
        out.index = q.index
        return out


# ============================================================================================ builder
class FeatureBuilder:
    """Raw order(s) -> DataFrame of the 29 model inputs (index = order_id), ready for `src.inference.Predictor`."""

    def __init__(self, reference: ReferenceData, store: HistoryStore):
        self.reference, self.store = reference, store

    @classmethod
    def from_raw(cls, raw: dict[str, pd.DataFrame] | None = None, *, horizon: pd.Timestamp | None = TEST_START,
                 config: HistoryConfig = HistoryConfig()) -> "FeatureBuilder":
        """Build reference data and the history store ONCE from the raw tables (historical replay). Default horizon: reserved-window start."""
        raw = load_raw(RAW_DIR) if raw is None else raw
        o, items = build_order_table(raw)
        outcomes = derive_outcomes(o)
        ref = ReferenceData.from_raw(raw, centroids=geo_centroids(raw["geo"]))
        return cls(ref, HistoryStore.from_tables(o, items, outcomes, horizon=horizon, config=config))

    def build(self, orders) -> pd.DataFrame:
        """Validate, then build features for one order, many orders (RawOrder / dict / iterable) or a (header, items) frame pair."""
        h, it = orders if isinstance(orders, tuple) else orders_to_frames(orders)
        return self.build_from_frames(h, it)

    def build_from_frames(self, header: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
        h, it = validate_raw_frames(header, items)
        self.store.check_horizon(h["order_purchase_timestamp"], h["order_id"])
        item_tbl = build_item_table(self.reference.mini_raw(h, it), self.reference.centroids)
        agg = aggregate_items(item_tbl).reindex(h["order_id"].values)
        o = pd.DataFrame(index=h.index)
        agg = agg.reset_index(drop=True)
        ts = h["order_purchase_timestamp"]
        o["order_id"] = h["order_id"].values
        o["customer_state"] = h["customer_state"].astype(object).values
        o["purchase_weekday"] = ts.dt.day_name().str[:3].astype(object).values
        o["purchase_hour"] = ts.dt.hour.values
        for c in ["price_total", "freight_total", "freight_to_price", "n_items", "n_products", "weight_total_g", "volume_total_cm3",
                  "longest_side_max_cm", "distance_primary_km"]:
            o[c] = agg[c].values
        o["category_primary"] = agg["category_primary"].astype(object).values
        o["seller_state_primary"] = agg["seller_state_primary"].astype(object).values
        o["weight_incomplete"] = (agg["n_missing_weight"].fillna(0) > 0).astype(int).values
        o["same_state"] = np.where(agg["seller_state_primary"].notna(), (o["customer_state"].values == agg["seller_state_primary"].values).astype(float), np.nan)
        o["distance_missing"] = agg["distance_primary_km"].isna().astype(int).values

        pairs = (it[["order_id", "seller_id"]].drop_duplicates().merge(
            pd.DataFrame({"order_id": h["order_id"], "order_purchase_timestamp": ts}), on="order_id", how="left"))
        q = pd.DataFrame({"order_id": h["order_id"], "customer_state": h["customer_state"], "order_purchase_timestamp": ts}).reset_index(drop=True)
        hist = self.store.features(pairs, q)
        out = pd.concat([o.reset_index(drop=True), hist.reset_index(drop=True)], axis=1)
        out = out[["order_id", *SERVING_FEATURES]]
        for c in SERVING_FEATURES:
            out[c] = out[c].astype(object) if c in CATEGORICAL_FEATURES else (out[c].astype("int64") if c in _COLS["binary"] else out[c].astype("float64"))
        out = out.set_index("order_id")
        out.attrs["history_horizon"] = None if self.store.horizon is None else str(self.store.horizon)
        return out
