"""Feature serving: raw order -> 29 features -> predictions.

Parity: every development order is rebuilt from RAW tables (never from order_features.parquet, which is used only as the answer
key) and all 29 features are compared with the training table. Development data only; the reserved window is never scored
(an order from it is used once, to prove the store REJECTS it). Needs data/raw and data/processed (outside git); model tests
also need the binaries. Skipped when absent.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loading import TEST_START, load_raw
from src.features.history import HistoryConfig
from src.features.serving import (CATEGORICAL_FEATURES, SERVING_FEATURES, FeatureBuilder, HistoryHorizonError, HistoryStore, RawItem,
                                  RawOrder, RawOrderError, ReferenceData, UnknownReferenceError)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
NEED = [ROOT / "data/raw/olist_orders_dataset.csv", ROOT / "data/processed/order_features.parquet"]
BINARIES = ["delivery_duration_pipeline.joblib", "late_delivery_classifier.joblib", "customer_dissatisfaction_classifier.joblib", "seller_segmentation.joblib"]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEED), reason="data/raw and data/processed are kept outside git")
needs_models = pytest.mark.skipif(not all((MODELS / b).exists() for b in BINARIES), reason="model binaries are kept outside git")


# ----------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def builder(raw):
    return FeatureBuilder.from_raw(raw)          # horizon = reserved-window start


@pytest.fixture(scope="module")
def answer_key():
    f = pd.read_parquet(ROOT / "data/processed/order_features.parquet").set_index("order_id")
    m = pd.read_parquet(ROOT / "data/processed/order_meta.parquet").set_index("order_id")
    return f, m


@pytest.fixture(scope="module")
def dev_frames(raw, answer_key):
    """Raw (header, items) for every development order with items, taken from the RAW tables only."""
    _, meta = answer_key
    dev = meta.index[(meta["split"] == "development") & meta.index.isin(raw["items"]["order_id"])]
    o = raw["orders"].set_index("order_id").loc[dev]
    c = raw["customers"].set_index("customer_id").loc[o["customer_id"].values]
    h = pd.DataFrame({"order_id": dev, "order_purchase_timestamp": o["order_purchase_timestamp"].values,
                      "customer_zip_code_prefix": c["customer_zip_code_prefix"].values, "customer_state": c["customer_state"].values})
    it = raw["items"][raw["items"]["order_id"].isin(dev)][["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"]]
    assert (h["order_purchase_timestamp"] < TEST_START).all()
    return h, it


@pytest.fixture(scope="module")
def built(builder, dev_frames):
    return builder.build(dev_frames)


def _same(a: pd.Series, b: pd.Series, categorical: bool) -> bool:
    if categorical:
        return bool((a.astype(object).values == b.astype(object).values).all())
    a, b = a.astype(float), b.astype(float)
    return bool(((a.isna() & b.isna()) | (a == b)).all())


def _order(dev_frames, oid, **override):
    h, it = dev_frames
    r = h[h["order_id"] == oid].iloc[0]
    items = [RawItem(**{k: (int(v) if k == "order_item_id" else v) for k, v in row.items() if k != "order_id"}) for row in it[it["order_id"] == oid].to_dict("records")]
    d = dict(order_id=oid, order_purchase_timestamp=r["order_purchase_timestamp"], customer_zip_code_prefix=r["customer_zip_code_prefix"],
             customer_state=r["customer_state"], items=items)
    d.update(override)
    return RawOrder(**d)


# ----------------------------------------------------------------------------------------------- configuration is the training one
def test_feature_list_and_history_rules_are_the_training_ones(builder):
    assert len(SERVING_FEATURES) == 29 and len(set(SERVING_FEATURES)) == 29
    assert builder.store.config == HistoryConfig()                      # 5 / 14 d / 50 / 28 d / 30, unchanged
    assert builder.store.horizon == TEST_START
    meta = json.loads((MODELS / "delivery_duration_pipeline.metadata.json").read_text()) if (MODELS / "delivery_duration_pipeline.metadata.json").exists() else None
    if meta:
        assert SERVING_FEATURES == [f["name"] for f in meta["input_contract"]["features"]]


# ----------------------------------------------------------------------------------------------- parity with the training table
def test_all_development_orders_match_all_29_features_exactly(built, answer_key):
    ref = answer_key[0].loc[built.index, SERVING_FEATURES]
    assert len(built) == 79780 and list(built.columns) == SERVING_FEATURES
    assert built.index.is_unique and built.index.name == "order_id"
    bad = [c for c in SERVING_FEATURES if not _same(built[c], ref[c], c in CATEGORICAL_FEATURES)]
    assert bad == [], f"features differing from the training table: {bad}"


def test_categorical_binary_dtypes(built):
    assert all(built[c].dtype == object for c in CATEGORICAL_FEATURES)
    assert set(np.unique(built["distance_missing"])) <= {0, 1}


def _targeted(built, n=3):
    b = built
    multi = b.index[(b["hist_seller_delivery_missing"] == 0)]                      # placeholder, replaced below
    sel = {
        "cold_history": b.index[b["hist_seller_delivery_missing"] == 1][:n],
        "no_history_at_all": b.index[b["hist_seller_n_prior"] == 0][:n],
        "missing_geography": b.index[b["distance_missing"] == 1][:n],
        "weight_incomplete": b.index[b["weight_incomplete"] == 1][:n],
        "unknown_category": b.index[b["category_primary"] == "unknown"][:n],
        "sys_missing": b.index[b["sys_missing"] == 1][:n],
        "state_missing": b.index[b["state_missing"] == 1][:n],
        "normal": multi[::20000][:n],
    }
    return sel


def test_single_order_path_matches_training_for_targeted_cases(builder, built, dev_frames, answer_key, raw):
    sel = _targeted(built)
    n_items = raw["items"].groupby("order_id").agg(n=("order_item_id", "size"), s=("seller_id", "nunique"))
    multi = n_items.index[(n_items["s"] > 1) & n_items.index.isin(built.index)][:5]
    ids = [i for v in sel.values() for i in v] + list(multi)
    assert len(sel["missing_geography"]) and len(sel["cold_history"]) and len(sel["unknown_category"]) and len(multi) == 5
    for oid in dict.fromkeys(ids):
        one = builder.build(_order(dev_frames, oid))
        assert len(one) == 1 and one.index[0] == oid
        ref = answer_key[0].loc[[oid], SERVING_FEATURES]
        diff = [c for c in SERVING_FEATURES if not _same(one[c], ref[c], c in CATEGORICAL_FEATURES)]
        assert diff == [], (oid, diff)


def test_multi_seller_orders_follow_the_every_seller_rule(built, raw, answer_key):
    n = raw["items"].groupby("order_id")["seller_id"].nunique()
    multi = [i for i in n.index[n > 1] if i in built.index]
    assert len(multi) > 100
    sub = built.loc[multi]
    # delivery history is used only when every seller has it: otherwise NaN + flag
    assert (sub.loc[sub["hist_seller_delivery_missing"] == 1, "hist_seller_mean_days"].isna()).all()
    assert (sub.loc[sub["hist_seller_delivery_missing"] == 0, "hist_seller_mean_days"].notna()).all()


# ----------------------------------------------------------------------------------------------- cold start, geography
def _one_item_order(builder, raw, oid="X1", ts="2018-03-10 12:00:00", zip_="01046", state="SP", seller=None, product=None, **item_kw):
    seller = seller or raw["sellers"]["seller_id"].iloc[0]
    product = product or raw["products"]["product_id"].iloc[0]
    return RawOrder(oid, ts, zip_, state, [RawItem(product, seller, 100.0, 10.0, **item_kw)])


def test_brand_new_seller_is_cold_start_with_supplied_location(builder, raw):
    o = _one_item_order(builder, raw, seller="f" * 32, seller_zip_code_prefix="13023", seller_state="SP")
    x = builder.build(o).iloc[0]
    assert x["hist_seller_delivery_missing"] == 1 and x["hist_seller_review_missing"] == 1
    assert np.isnan(x["hist_seller_mean_days"]) and np.isnan(x["hist_seller_late_rate"]) and np.isnan(x["hist_seller_low_rate"])
    assert x["hist_seller_n_prior"] == 0 and x["hist_seller_orders_placed"] == 0
    assert x["seller_state_primary"] == "SP" and x["same_state"] == 1.0


def test_new_seller_without_location_is_rejected_not_guessed(builder, raw):
    with pytest.raises(UnknownReferenceError, match="seller"):
        builder.build(_one_item_order(builder, raw, seller="f" * 32))


def test_unknown_product_is_rejected(builder, raw):
    with pytest.raises(UnknownReferenceError, match="product"):
        builder.build(_one_item_order(builder, raw, product="0" * 32))


def test_customer_prefix_without_centroid_gives_missing_distance_flag_and_keeps_same_state(builder, raw):
    cen = builder.reference.centroids
    zip_missing = next(z for z in [f"{i:05d}" for i in range(100000)] if z not in cen.index)
    x = builder.build(_one_item_order(builder, raw, zip_=zip_missing, state="SP")).iloc[0]
    assert np.isnan(x["distance_primary_km"]) and x["distance_missing"] == 1
    assert x["same_state"] in (0.0, 1.0)                                  # state comparison does not need coordinates


def test_integer_zip_prefix_is_rejected_not_silently_missing(builder, raw):
    with pytest.raises(RawOrderError, match="STRING"):
        builder.build(_one_item_order(builder, raw, zip_=1046))


def test_known_young_seller_has_partial_history(builder, built, dev_frames):
    young = built.index[(built["hist_seller_n_prior"] > 0) & (built["hist_seller_n_prior"] < 5)][:3]
    assert len(young) == 3
    for oid in young:
        x = builder.build(_order(dev_frames, oid)).iloc[0]
        assert x["hist_seller_delivery_missing"] == 1 and np.isnan(x["hist_seller_mean_days"]) and 0 < x["hist_seller_n_prior"] < 5


# ----------------------------------------------------------------------------------------------- leakage
def _perturbed_store(store, cutoff, which):
    """A store whose events observed on/after (which='future') or before (which='past') `cutoff` are corrupted."""
    d, r, p = store._deliveries.copy(), store._reviews.copy(), store._placed.copy()
    m_d = d["t_obs"] >= cutoff if which == "future" else d["t_obs"] < cutoff
    d.loc[m_d, "days"] = d.loc[m_d, "days"] * 7 + 100
    d.loc[m_d, "late"] = 1 - d.loc[m_d, "late"]
    d.loc[m_d, "log_days"] = d.loc[m_d, "log_days"] + 3
    m_r = r["t_obs"] >= cutoff if which == "future" else r["t_obs"] < cutoff
    r.loc[m_r, "low"] = 1 - r.loc[m_r, "low"]
    if which == "future":
        p = p[p["t_placed"] < cutoff]                       # orders placed later do not exist yet either
    return HistoryStore(d, r, p, horizon=None, config=store.config)


def test_corrupting_every_outcome_observed_after_the_cutoff_changes_nothing_before_it(builder, dev_frames, built):
    cutoff = pd.Timestamp("2018-03-01")
    h, it = dev_frames
    early = h[h["order_purchase_timestamp"] < cutoff]
    assert len(early) > 5000
    it_e = it[it["order_id"].isin(early["order_id"])]
    alt = FeatureBuilder(builder.reference, _perturbed_store(builder.store, cutoff, "future"))
    X = alt.build((early, it_e))
    ref = built.loc[X.index]
    bad = [c for c in SERVING_FEATURES if not _same(X[c], ref[c], c in CATEGORICAL_FEATURES)]
    assert bad == []


def test_the_leakage_test_is_not_vacuous_corrupting_the_past_does_change_later_orders(builder, dev_frames, built):
    cutoff = pd.Timestamp("2018-03-01")
    h, it = dev_frames
    late = h[h["order_purchase_timestamp"] >= cutoff].iloc[:3000]
    X = FeatureBuilder(builder.reference, _perturbed_store(builder.store, cutoff, "past")).build((late, it[it["order_id"].isin(late["order_id"])]))
    ref = built.loc[X.index]
    changed = [c for c in ["hist_seller_mean_days", "hist_seller_late_rate", "hist_seller_low_rate", "sys_trailing_late_rate", "state_trailing_late_rate"]
               if not _same(X[c], ref[c], False)]
    assert len(changed) == 5


def test_a_store_truncated_at_the_purchase_time_gives_the_same_features(builder, dev_frames, answer_key):
    h, it = dev_frames
    for oid in h["order_id"].iloc[[5000, 30000, 60000]]:
        o = _order(dev_frames, oid)
        cut = builder.store.truncated(pd.Timestamp(o.order_purchase_timestamp))
        a, b = FeatureBuilder(builder.reference, cut).build(o), builder.build(o)
        assert all(_same(a[c], b[c], c in CATEGORICAL_FEATURES) for c in SERVING_FEATURES)


def test_the_orders_own_outcome_is_not_used(builder, dev_frames):
    oid = dev_frames[0]["order_id"].iloc[40000]
    o = _order(dev_frames, oid)
    s = builder.store
    d = s._deliveries[s._deliveries["order_id"] != oid]
    alt = FeatureBuilder(builder.reference, HistoryStore(d, s._reviews, s._placed, horizon=s.horizon, config=s.config))
    a, b = alt.build(o), builder.build(o)
    assert all(_same(a[c], b[c], c in CATEGORICAL_FEATURES) for c in SERVING_FEATURES)


def _synthetic_store(seller, state, ts, offsets_s, horizon=None):
    """Seller deliveries observed at ts + offset (seconds), days = 1..n, plus matching placed orders."""
    t = [ts + pd.Timedelta(seconds=s) for s in offsets_s]
    n = len(t)
    d = pd.DataFrame({"order_id": [f"o{i}" for i in range(n)], "customer_state": state, "primary_seller_id": seller, "n_sellers": 1, "t_obs": t,
                      "days": np.arange(1.0, n + 1), "late": 0.0, "log_days": np.log1p(np.arange(1.0, n + 1))})
    r = pd.DataFrame({"seller_id": [seller] * n, "t_obs": t, "low": 0.0})
    p = pd.DataFrame({"seller_id": [seller] * n, "t_placed": t})
    return HistoryStore(d, r, p, horizon=horizon)


def test_events_at_or_after_the_purchase_instant_are_excluded_and_earlier_ones_included(builder, raw):
    ts = pd.Timestamp("2018-03-10 12:00:00")
    seller = raw["sellers"]["seller_id"].iloc[0]
    # five events strictly before, one exactly AT the purchase instant, one just after
    store = _synthetic_store(seller, "SP", ts, [-5000, -4000, -3000, -2000, -1, 0, 1])
    fb = FeatureBuilder(builder.reference, store)
    x = fb.build(_one_item_order(builder, raw, ts=str(ts), seller=seller)).iloc[0]
    assert x["hist_seller_n_prior"] == 5 and x["hist_seller_orders_placed"] == 5
    assert x["hist_seller_mean_days"] == pytest.approx(3.0)              # mean of days 1..5; the tie (day 6) and the later event (day 7) excluded
    # drop the last strictly-earlier event: only four remain, below the 5-outcome minimum -> NaN + flag
    x4 = FeatureBuilder(builder.reference, _synthetic_store(seller, "SP", ts, [-4000, -3000, -2000, -1, 0, 1])).build(
        _one_item_order(builder, raw, ts=str(ts), seller=seller)).iloc[0]
    assert x4["hist_seller_n_prior"] == 4 and np.isnan(x4["hist_seller_mean_days"]) and x4["hist_seller_delivery_missing"] == 1


def test_orders_after_the_store_horizon_are_rejected(builder, raw, answer_key):
    _, meta = answer_key
    oid = meta.index[meta["split"] == "reserved_test"][0]                 # only its raw header/items are read, never its outcome
    o = raw["orders"].set_index("order_id").loc[oid]
    c = raw["customers"].set_index("customer_id").loc[o["customer_id"]]
    it = raw["items"][raw["items"]["order_id"] == oid]
    items = [RawItem(r.product_id, r.seller_id, r.price, r.freight_value, int(r.order_item_id)) for r in it.itertuples()]
    order = RawOrder(oid, o["order_purchase_timestamp"], c["customer_zip_code_prefix"], c["customer_state"], items)
    with pytest.raises(HistoryHorizonError, match="horizon"):
        builder.build(order)


@pytest.mark.parametrize("field", ["order_status", "order_delivered_customer_date", "order_approved_at", "order_estimated_delivery_date",
                                   "payment_type", "review_score", "target_days"])
def test_outcome_and_approval_stage_fields_are_rejected_not_ignored(builder, raw, field):
    d = dict(order_id="X", order_purchase_timestamp="2018-03-10 12:00:00", customer_zip_code_prefix="01046", customer_state="SP",
             items=[dict(product_id=raw["products"]["product_id"].iloc[0], seller_id=raw["sellers"]["seller_id"].iloc[0], price=10.0, freight_value=1.0)])
    with pytest.raises(RawOrderError, match="not available at order placement"):
        builder.build({**d, field: "x"})
    d["items"][0][field] = "x"
    with pytest.raises(RawOrderError, match="not available at order placement"):
        builder.build(d)


# ----------------------------------------------------------------------------------------------- input contract
def test_contract_reports_every_problem_at_once(builder, raw):
    s, p = raw["sellers"]["seller_id"].iloc[0], raw["products"]["product_id"].iloc[0]
    bad = [dict(order_id="A", order_purchase_timestamp="not a date", customer_zip_code_prefix="1046", customer_state="sp",
                items=[dict(product_id=p, seller_id=s, price=-1.0, freight_value=float("inf")),
                       dict(product_id=p, seller_id=s, price="10", freight_value=1.0, order_item_id=1)]),
           dict(order_id="B", order_purchase_timestamp=pd.Timestamp("2018-03-01", tz="UTC"), customer_zip_code_prefix="01046", customer_state="SP", items=[])]
    with pytest.raises(RawOrderError) as e:
        builder.build(bad)
    text = " | ".join(i["problem"] for i in e.value.issues)
    for needle in ["not a valid timestamp", "5-digit STRING", "2-letter", "must be numeric", "at least one item", "timezone-naive"]:
        assert needle in text, needle
    assert len(e.value.issues) >= 6


def test_contract_rejects_duplicates_and_bad_values(builder, raw):
    s, p = raw["sellers"]["seller_id"].iloc[0], raw["products"]["product_id"].iloc[0]
    base = dict(order_purchase_timestamp="2018-03-10 12:00:00", customer_zip_code_prefix="01046", customer_state="SP")
    it = dict(product_id=p, seller_id=s, price=10.0, freight_value=1.0)
    with pytest.raises(RawOrderError, match="duplicate order_id"):
        builder.build([dict(order_id="A", items=[it], **base), dict(order_id="A", items=[it], **base)])
    with pytest.raises(RawOrderError, match="duplicate order_item_id"):
        builder.build(dict(order_id="A", items=[{**it, "order_item_id": 1}, {**it, "order_item_id": 1}], **base))
    with pytest.raises(RawOrderError, match="price must be > 0"):
        builder.build(dict(order_id="A", items=[{**it, "price": 0.0}], **base))
    with pytest.raises(RawOrderError, match="unexpected order fields"):
        builder.build(dict(order_id="A", items=[it], favourite_colour="red", **base))
    with pytest.raises(RawOrderError, match="no orders"):
        builder.build([])


def test_primary_item_tie_break_uses_order_item_id(builder, raw):
    s = raw["sellers"]["seller_id"].iloc[:2].tolist()
    prods = raw["products"].drop_duplicates("product_category_name")["product_id"].iloc[:2].tolist()
    base = dict(order_id="T", order_purchase_timestamp="2018-03-10 12:00:00", customer_zip_code_prefix="01046", customer_state="SP")
    a = builder.build(dict(items=[dict(product_id=prods[0], seller_id=s[0], price=50.0, freight_value=5.0, order_item_id=1),
                                  dict(product_id=prods[1], seller_id=s[1], price=50.0, freight_value=5.0, order_item_id=2)], **base)).iloc[0]
    b = builder.build(dict(items=[dict(product_id=prods[0], seller_id=s[0], price=50.0, freight_value=5.0, order_item_id=2),
                                  dict(product_id=prods[1], seller_id=s[1], price=50.0, freight_value=5.0, order_item_id=1)], **base)).iloc[0]
    assert a["seller_state_primary"] == builder.reference.sellers.loc[s[0], "seller_state"]
    assert b["seller_state_primary"] == builder.reference.sellers.loc[s[1], "seller_state"]


def test_building_is_fast_without_rebuilding_history(builder, dev_frames):
    import time
    o = _order(dev_frames, dev_frames[0]["order_id"].iloc[1234])
    builder.build(o)
    t = time.perf_counter()
    for _ in range(5):
        builder.build(o)
    assert (time.perf_counter() - t) / 5 < 1.0                      # about 0.06 s measured; the 79,780-order table is NOT rebuilt per request


def test_store_describe_reports_the_review_membership_quirk(builder):
    d = builder.store.describe()
    assert d["horizon"] == str(TEST_START) and d["review_events_in_store_answered_before_delivery"] == 4040 and d["review_events_in_store"] == 73732


# ----------------------------------------------------------------------------------------------- connection to the Predictor
@needs_models
def test_features_satisfy_every_model_contract_and_match_sidecar_order(built):
    from src.inference import ModelLoader, Predictor
    loader = ModelLoader(MODELS)
    for mid in ["delivery_duration", "late_delivery", "customer_dissatisfaction"]:
        b = loader.load(mid)
        assert [f["name"] for f in b.metadata["input_contract"]["features"]] == SERVING_FEATURES
    from src.inference.contracts import validate_features
    for mid in ["delivery_duration", "late_delivery", "customer_dissatisfaction"]:
        _, rep = validate_features(built, loader.load(mid).contract, categorical_levels=loader.load(mid).categorical_levels)
        assert rep is not None


@needs_models
def test_predictions_from_serving_features_equal_predictions_from_training_features(built, answer_key):
    from src.inference import ModelLoader, Predictor, score_batch
    predictor = Predictor(ModelLoader(MODELS))
    ids = built.index[::40]
    a = score_batch(predictor, built.loc[ids])
    ref = answer_key[0].loc[ids, SERVING_FEATURES]
    ref = ref.astype({c: object for c in CATEGORICAL_FEATURES})
    b = score_batch(predictor, ref)
    assert a.shape == b.shape == (len(ids), 13) and a.index.equals(b.index)
    for c in a.columns:
        if c.endswith(("model_version", "production_ready")):
            continue
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy()), c


@needs_models
def test_order_scorer_end_to_end_from_raw_orders(builder, dev_frames, answer_key):
    from src.inference import Predictor, score_batch
    from src.inference.order_scoring import OrderScorer
    scorer = OrderScorer(builder)
    ids = list(dev_frames[0]["order_id"].iloc[[10, 20000, 70000]])
    orders = [_order(dev_frames, i) for i in ids]
    feats, preds = scorer.score(orders)
    assert list(feats.index) == list(preds.index) == ids and feats.shape == (3, 29) and preds.shape == (3, 13)
    ref = score_batch(scorer.predictor, answer_key[0].loc[ids, SERVING_FEATURES].astype({c: object for c in CATEGORICAL_FEATURES}))
    assert np.array_equal(preds["delivery_duration__predicted_days"].to_numpy(), ref["delivery_duration__predicted_days"].to_numpy())
    assert np.array_equal(preds["late_delivery__probability"].to_numpy(), ref["late_delivery__probability"].to_numpy())
    assert preds.attrs["history_horizon"] == str(TEST_START)
    with pytest.raises(RawOrderError):                                   # a bad raw order never reaches a model
        scorer.score({"order_id": "x"})


@needs_models
def test_model_binaries_are_untouched_by_serving():
    from src.inference import ModelLoader
    assert all(ModelLoader(MODELS).verify_all().values())
