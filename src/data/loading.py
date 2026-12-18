"""Raw-data loading and fixed project constants (read-only: raw CSVs are never modified)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Chronological windows (decision D-16, set by the Phase 2/3 briefs; do not move because a distribution differs)
TEST_START = pd.Timestamp("2018-06-01")            # reserved test window starts (purchase timestamp)
TEST_END = pd.Timestamp("2018-08-31 23:59:59")     # after this: immature tail (no mature outcomes)
PROMISE_SHIFT_DATE = pd.Timestamp("2018-05-23")    # promised-window policy change seen in Phase 2 (D-26)

RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "translation": "product_category_name_translation.csv",
    "sellers": "olist_sellers_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "geo": "olist_geolocation_dataset.csv",
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_fingerprint(data_dir: Path = RAW_DIR) -> dict[str, str]:
    """SHA-256 of every raw CSV, used to prove the files were not changed."""
    return {p.name: sha256_of(p) for p in sorted(Path(data_dir).glob("*.csv"))}


def load_raw(data_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load the nine CSVs. Identifiers and postal prefixes stay strings (leading zeros preserved, D-11)."""
    d = Path(data_dir)
    out = {}
    out["orders"] = pd.read_csv(d / RAW_FILES["orders"], parse_dates=[
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date"])
    out["customers"] = pd.read_csv(d / RAW_FILES["customers"], dtype={"customer_zip_code_prefix": str})
    out["items"] = pd.read_csv(d / RAW_FILES["items"], parse_dates=["shipping_limit_date"])
    out["products"] = pd.read_csv(d / RAW_FILES["products"])
    out["translation"] = pd.read_csv(d / RAW_FILES["translation"], encoding="utf-8-sig")
    out["sellers"] = pd.read_csv(d / RAW_FILES["sellers"], dtype={"seller_zip_code_prefix": str})
    out["payments"] = pd.read_csv(d / RAW_FILES["payments"])
    out["reviews"] = pd.read_csv(d / RAW_FILES["reviews"], parse_dates=["review_creation_date", "review_answer_timestamp"])
    out["geo"] = pd.read_csv(d / RAW_FILES["geo"], dtype={"geolocation_zip_code_prefix": str})
    return out


def assign_split(purchase_ts: pd.Series) -> pd.Series:
    """development (< 2018-06-01) / reserved_test (2018-06-01..2018-08-31) / immature_tail (> 2018-08-31)."""
    s = pd.Series("development", index=purchase_ts.index, dtype=object)
    s[purchase_ts >= TEST_START] = "reserved_test"
    s[purchase_ts > TEST_END] = "immature_tail"
    return s
