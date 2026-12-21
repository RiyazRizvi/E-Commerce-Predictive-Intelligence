"""Granularity, join cardinality, reconciliation and identifier handling."""
import numpy as np
import pandas as pd

from src.data.loading import RAW_DIR, load_raw, raw_fingerprint
from src.data.order_table import (aggregate_reviews, geo_centroids, haversine_km, validate_order_table)


def test_one_row_per_order(tables):
    o, f = tables["orders"], tables["features"]
    assert len(o) == 99441 and o["order_id"].is_unique
    assert len(f) == 99441 and f["order_id"].is_unique
    assert list(f["order_id"]) == list(o["order_id"])


def test_aggregates_reconcile_with_raw_tables(tables):
    r = validate_order_table(tables["orders"], tables["raw"])
    assert r["item_rows"] == 112650 and r["payment_rows"] == 103886 and r["review_rows"] == 99224


def test_phase2_facts_reproduced(tables):
    o = tables["orders"]
    assert o["split"].value_counts().to_dict() == {"development": 80450, "reserved_test": 18971, "immature_tail": 20}
    assert int(o["multi_seller"].sum()) == 1278
    assert int(((o["distance_missing"] == 1) & o["has_items"]).sum()) == 490


def test_postal_prefixes_are_strings_with_leading_zeros(tables):
    raw = tables["raw"]
    assert raw["customers"]["customer_zip_code_prefix"].dtype != np.int64
    zeros = raw["customers"]["customer_zip_code_prefix"].str.startswith("0")
    assert zeros.sum() > 20000                       # Phase 1: 23,995 customer prefixes start with 0
    assert raw["customers"]["customer_zip_code_prefix"].str.len().eq(5).all()


def test_geolocation_reduced_to_one_row_per_prefix(tables):
    c = geo_centroids(tables["raw"]["geo"])
    assert c.index.is_unique and len(c) < 20000      # raw table has about 1,000,163 rows
    assert "53990" in c.index                        # Fernando de Noronha is kept


def test_haversine_sao_paulo_rio():
    assert 340 < float(haversine_km(-23.55, -46.63, -22.91, -43.17)) < 380
    assert float(haversine_km(-10, -50, -10, -50)) == 0.0


def test_review_selection_is_deterministic_with_ties():
    t = pd.Timestamp("2018-01-01 10:00:00")
    base = pd.DataFrame({"review_id": ["b", "a", "c"], "order_id": ["o1", "o1", "o1"], "review_score": [1, 5, 3],
                         "review_creation_date": [t] * 3, "review_answer_timestamp": [t, t, t - pd.Timedelta(days=1)],
                         "review_comment_message": [None, "x", None]})
    r1 = aggregate_reviews(base)
    r2 = aggregate_reviews(base.sample(frac=1, random_state=3))          # row order must not change the answer
    assert r1.loc["o1", "score_latest"] == r2.loc["o1", "score_latest"] == 1   # latest time tie -> larger review_id "b"
    assert r1.loc["o1", "score_min"] == 1 and r1.loc["o1", "n_reviews"] == 3 and bool(r1.loc["o1", "review_time_tied"])


def test_raw_files_unchanged_by_loading():
    if not (RAW_DIR / "olist_orders_dataset.csv").exists():
        import pytest
        pytest.skip("data/raw is not available (kept outside git)")
    before = raw_fingerprint(RAW_DIR)
    load_raw()
    assert raw_fingerprint(RAW_DIR) == before


def test_coordinate_flags_are_scoped_to_orders_with_items(tables):
    o = tables["orders"]
    assert not (o.loc[~o["has_items"], ["customer_coord_missing", "seller_coord_missing_primary"]] == 1).any().any()
    assert int(o["customer_coord_missing"].sum()) < 1050            # the old flag also fired for every order without items
