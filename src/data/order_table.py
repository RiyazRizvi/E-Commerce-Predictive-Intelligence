"""Order-level table: one row per order, built from the raw tables (Phase 2 logic made reusable).

Rules enforced here (and checked by validate_order_table / the tests):
  * every child table (items, payments, reviews) is aggregated to ONE row per order BEFORE it is joined;
  * geolocation is reduced to one centroid per postal prefix BEFORE it is joined (naive join = 15 million rows);
  * all joins are LEFT joins from the orders table, so the row count and order_id uniqueness never change;
  * the table mixes inputs and retrospective outcome fields; src/features/schema.py says which is which.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loading import PROMISE_SHIFT_DATE, assign_split

DAY = 86400.0
EARTH_RADIUS_KM = 6371.0


# --------------------------------------------------------------------------------------------- geography
def geo_centroids(geo: pd.DataFrame) -> pd.DataFrame:
    """One representative point per postal prefix: the median latitude/longitude of its geolocation rows (D-06, D-17).

    Points outside a mainland-Brazil bounding box are ignored, except prefix 53990 (Fernando de Noronha, a real island).
    """
    in_box = geo["geolocation_lat"].between(-34, 5.3) & geo["geolocation_lng"].between(-74, -34)
    noronha = geo["geolocation_zip_code_prefix"] == "53990"
    valid = geo[in_box | noronha]
    return valid.groupby("geolocation_zip_code_prefix").agg(
        lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median"), n_points=("geolocation_lat", "size"))


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance in km. The clip guards arcsin against rounding just above 1 (reliability fix vs Phase 2)."""
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


# --------------------------------------------------------------------------------------------- item level
def build_item_table(raw: dict[str, pd.DataFrame], centroids: pd.DataFrame) -> pd.DataFrame:
    """Item rows with product attributes, seller and customer location and the seller-to-customer distance."""
    items, products, translation = raw["items"], raw["products"], raw["translation"]
    sellers, customers, orders = raw["sellers"], raw["customers"], raw["orders"]

    cat_map = translation.set_index("product_category_name")["product_category_name_english"]
    prod = products.copy()
    prod["category"] = prod["product_category_name"].map(cat_map)
    prod.loc[prod["category"].isna(), "category"] = "unknown"            # 610 products without category + 2 untranslated (D-13)
    # A weight of 0 g is physically impossible: treat it as missing (reliability fix vs Phase 2, which summed zeros)
    prod["product_weight_g"] = prod["product_weight_g"].where(prod["product_weight_g"] > 0)
    dims = prod[["product_length_cm", "product_height_cm", "product_width_cm"]]
    prod["volume_cm3"] = dims.prod(axis=1, skipna=False)
    prod["longest_side_cm"] = dims.max(axis=1, skipna=False)

    cust_xy = customers.merge(centroids, left_on="customer_zip_code_prefix", right_index=True, how="left")
    sell_xy = sellers.merge(centroids, left_on="seller_zip_code_prefix", right_index=True, how="left")
    assert len(cust_xy) == len(customers) and len(sell_xy) == len(sellers)   # centroid join must not multiply rows

    it = (items
          .merge(prod[["product_id", "category", "product_weight_g", "volume_cm3", "longest_side_cm",
                       "product_photos_qty", "product_description_lenght"]], on="product_id", how="left")
          .merge(sell_xy[["seller_id", "seller_state", "lat", "lng"]].rename(columns={"lat": "s_lat", "lng": "s_lng"}),
                 on="seller_id", how="left")
          .merge(orders[["order_id", "customer_id"]], on="order_id", how="left")
          .merge(cust_xy[["customer_id", "customer_state", "lat", "lng"]].rename(columns={"lat": "c_lat", "lng": "c_lng"}),
                 on="customer_id", how="left"))
    assert len(it) == len(items)
    it["distance_km"] = haversine_km(it["s_lat"], it["s_lng"], it["c_lat"], it["c_lng"])
    return it


def aggregate_items(it: pd.DataFrame) -> pd.DataFrame:
    """One row per order. Primary item = highest price (ties: lowest order_item_id), see D-18."""
    ordered = it.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
    primary = (ordered.drop_duplicates("order_id")
               [["order_id", "seller_id", "seller_state", "category", "distance_km", "s_lat", "s_lng", "c_lat", "c_lng"]]
               .rename(columns={"seller_id": "primary_seller_id", "seller_state": "seller_state_primary",
                                "category": "category_primary", "distance_km": "distance_primary_km",
                                "s_lat": "seller_lat_primary", "s_lng": "seller_lng_primary",
                                "c_lat": "customer_lat", "c_lng": "customer_lng"})
               .set_index("order_id"))
    g = it.groupby("order_id")
    agg = g.agg(
        n_items=("order_item_id", "size"),
        n_sellers=("seller_id", "nunique"),
        n_products=("product_id", "nunique"),
        n_categories=("category", "nunique"),
        price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
        weight_max_g=("product_weight_g", "max"),
        longest_side_max_cm=("longest_side_cm", "max"),
        photos_mean=("product_photos_qty", "mean"),
        desc_len_mean=("product_description_lenght", "mean"),
        distance_max_km=("distance_km", "max"),
        distance_mean_km=("distance_km", "mean"),
        n_states_sellers=("seller_state", "nunique"),
        shipping_limit_min=("shipping_limit_date", "min"),
    )
    # sums that must stay NaN when EVERY value is missing (a plain sum would silently return 0)
    agg["weight_total_g"] = g["product_weight_g"].sum(min_count=1)
    agg["volume_total_cm3"] = g["volume_cm3"].sum(min_count=1)
    agg["n_missing_weight"] = g["product_weight_g"].apply(lambda s: int(s.isna().sum()))
    agg["freight_to_price"] = agg["freight_total"] / agg["price_total"]
    return agg.join(primary)


# --------------------------------------------------------------------------------------------- payments, reviews
def aggregate_payments(payments: pd.DataFrame) -> pd.DataFrame:
    first = (payments.sort_values(["order_id", "payment_sequential"], kind="stable")
             .drop_duplicates("order_id").set_index("order_id")["payment_type"])
    agg = payments.groupby("order_id").agg(
        n_payments=("payment_sequential", "size"),
        n_payment_types=("payment_type", "nunique"),
        payment_total=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
        uses_voucher=("payment_type", lambda s: bool((s == "voucher").any())),
    )
    return agg.join(first.rename("payment_type_first"))


def aggregate_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """One review per order, deterministically (D-05): the LATEST by answer timestamp; ties broken by review_id.

    The sort is stable and has a total order (order_id, answer timestamp, review_id), so the same file always gives the
    same row. Count, first and minimum score are kept for alternative target definitions (sensitivity checks).
    """
    r = reviews.sort_values(["order_id", "review_answer_timestamp", "review_id"], kind="stable")
    latest = r.drop_duplicates("order_id", keep="last").set_index("order_id")
    first = r.drop_duplicates("order_id", keep="first").set_index("order_id")
    g = r.groupby("order_id")
    out = pd.DataFrame({
        "n_reviews": g.size(),
        "score_latest": latest["review_score"],
        "score_first": first["review_score"],
        "score_min": g["review_score"].min(),
        "review_creation_date": latest["review_creation_date"],
        "review_answer_timestamp": latest["review_answer_timestamp"],
        "has_comment": latest["review_comment_message"].notna(),
    })
    tied = r.groupby("order_id")["review_answer_timestamp"].apply(lambda s: int((s == s.max()).sum()) > 1)
    out["review_time_tied"] = tied
    return out


# --------------------------------------------------------------------------------------------- assembly
def build_order_table(raw: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (orders, items): `orders` has one row per order (99,441); `items` is the item-level table with distances."""
    orders, customers = raw["orders"], raw["customers"]
    centroids = geo_centroids(raw["geo"])
    it = build_item_table(raw, centroids)

    o = (orders
         .merge(customers[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id", how="left")
         .merge(aggregate_items(it), left_on="order_id", right_index=True, how="left")
         .merge(aggregate_payments(raw["payments"]), left_on="order_id", right_index=True, how="left")
         .merge(aggregate_reviews(raw["reviews"]), left_on="order_id", right_index=True, how="left"))

    # --- features known from the order itself ---------------------------------------------------------------
    o["split"] = assign_split(o["order_purchase_timestamp"])
    o["purchase_weekday"] = o["order_purchase_timestamp"].dt.day_name().str[:3]            # Mon..Sun (categorical)
    o["purchase_hour"] = o["order_purchase_timestamp"].dt.hour
    o["approval_lag_h"] = (o["order_approved_at"] - o["order_purchase_timestamp"]).dt.total_seconds() / 3600
    o["promised_days"] = (o["order_estimated_delivery_date"] - o["order_purchase_timestamp"]).dt.total_seconds() / DAY
    o["shipping_limit_days"] = (o["shipping_limit_min"] - o["order_purchase_timestamp"]).dt.total_seconds() / DAY
    o["promise_regime"] = np.where(o["order_purchase_timestamp"] >= PROMISE_SHIFT_DATE, "long_promise", "short_promise")
    has_items = o["n_items"].notna()
    o["multi_seller"] = (o["n_sellers"] > 1).fillna(False).astype(int)
    o["uses_voucher"] = o["uses_voucher"].fillna(False).astype(int)
    o["weight_incomplete"] = (o["n_missing_weight"].fillna(0) > 0).astype(int)
    o["same_state"] = np.where(o["seller_state_primary"].notna(),
                               (o["customer_state"] == o["seller_state_primary"]).astype(float), np.nan)
    o["distance_missing"] = o["distance_primary_km"].isna().astype(int)
    o["customer_coord_missing"] = (o["customer_lat"].isna() & has_items).astype(int)      # orders without items are outside every population
    o["seller_coord_missing_primary"] = (o["seller_lat_primary"].isna() & has_items).astype(int)
    o["has_items"] = has_items
    for col in ["payment_type_first", "category_primary", "seller_state_primary", "customer_state"]:
        o[col] = o[col].astype(object)
    return o, it


def validate_order_table(o: pd.DataFrame, raw: dict[str, pd.DataFrame]) -> dict:
    """Raise AssertionError if granularity or any aggregate fails to reconcile with the raw tables."""
    orders, items, payments, reviews = raw["orders"], raw["items"], raw["payments"], raw["reviews"]
    assert len(o) == len(orders) and o["order_id"].is_unique, "order-level granularity broken"
    assert set(o["order_id"]) == set(orders["order_id"])
    assert o["n_items"].sum() == len(items)
    assert np.isclose(o["price_total"].sum(), items["price"].sum())
    assert np.isclose(o["freight_total"].sum(), items["freight_value"].sum())
    assert o["n_payments"].sum() == len(payments)
    assert np.isclose(o["payment_total"].sum(), payments["payment_value"].sum())
    assert o["n_reviews"].sum() == len(reviews)
    assert (o["n_sellers"].dropna() <= o["n_items"].dropna()).all()
    assert o["distance_primary_km"].dropna().between(0, 6000).all(), "distance outside a plausible range for Brazil"
    return {"orders": len(o), "item_rows": int(o["n_items"].sum()), "payment_rows": int(o["n_payments"].sum()),
            "review_rows": int(o["n_reviews"].sum()), "price_total": float(o["price_total"].sum()),
            "freight_total": float(o["freight_total"].sum())}
