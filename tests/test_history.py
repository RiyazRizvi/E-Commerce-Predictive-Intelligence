"""Point-in-time features: nothing observed at or after the query time may influence a feature."""
import numpy as np
import pandas as pd

from src.features.history import (HistoryConfig, asof_prior_mean, asof_window_mean, build_history_features)
from src.features.targets import derive_outcomes


def _events():
    return pd.DataFrame({"seller": ["s"] * 5,
                         "t_obs": pd.to_datetime(["2018-01-02", "2018-01-05", "2018-01-08", "2018-01-15", "2018-01-20"]),
                         "late": [0.0, 1.0, 0.0, 1.0, 1.0]})


def _queries(times):
    return pd.DataFrame({"seller": ["s"] * len(times), "t": pd.to_datetime(times)})


def test_worked_example_from_phase3_notes():
    # Jan 2 on time, Jan 5 late, Jan 8 on time -> 1/3 on Jan 10; the Jan 15 and Jan 20 outcomes are not yet known
    r = asof_prior_mean(_events(), _queries(["2018-01-10"]), key="seller", event_time="t_obs", query_time="t", values=["late"], min_history=3)
    assert r["n_prior"].iloc[0] == 3 and np.isclose(r["late"].iloc[0], 1 / 3)


def test_changing_future_outcomes_cannot_change_earlier_features():
    q = _queries(["2018-01-03", "2018-01-06", "2018-01-10", "2018-01-16"])
    base = asof_prior_mean(_events(), q, key="seller", event_time="t_obs", query_time="t", values=["late"], min_history=1)
    changed = _events()
    changed.loc[changed["t_obs"] >= "2018-01-10", "late"] = 1 - changed.loc[changed["t_obs"] >= "2018-01-10", "late"]
    after = asof_prior_mean(changed, q, key="seller", event_time="t_obs", query_time="t", values=["late"], min_history=1)
    unaffected = q["t"] <= pd.Timestamp("2018-01-10")                 # queries up to the change time never see the change
    pd.testing.assert_frame_equal(base[unaffected], after[unaffected])
    assert not base.loc[~unaffected, "late"].equals(after.loc[~unaffected, "late"])    # later queries do see it


def test_event_exactly_at_query_time_is_excluded():
    r = asof_prior_mean(_events(), _queries(["2018-01-05"]), key="seller", event_time="t_obs", query_time="t", values=["late"], min_history=1)
    assert r["n_prior"].iloc[0] == 1 and r["late"].iloc[0] == 0.0     # only Jan 2; the Jan 5 event is not yet observed


def test_minimum_history_gives_nan_and_unseen_seller_has_zero_prior():
    q = pd.DataFrame({"seller": ["s", "new"], "t": pd.to_datetime(["2018-01-06", "2018-01-06"])})
    r = asof_prior_mean(_events(), q, key="seller", event_time="t_obs", query_time="t", values=["late"], min_history=3)
    assert r["late"].isna().all() and list(r["n_prior"]) == [2, 0]


def test_window_feature_uses_only_the_trailing_window():
    ev = _events()
    r = asof_window_mean(ev, _queries(["2018-01-16"]), key=None, event_time="t_obs", query_time="t", values=["late"],
                         window=pd.Timedelta(days=10), min_count=1)
    # events in [Jan 6, Jan 16): Jan 8 (0) and Jan 15 (1) -> 0.5; the Jan 20 event is in the future
    assert r["n_window"].iloc[0] == 2 and np.isclose(r["late"].iloc[0], 0.5)
    ev2 = ev.copy(); ev2.loc[ev2["t_obs"] == "2018-01-20", "late"] = 0.0
    r2 = asof_window_mean(ev2, _queries(["2018-01-16"]), key=None, event_time="t_obs", query_time="t", values=["late"],
                          window=pd.Timedelta(days=10), min_count=1)
    assert r2["late"].iloc[0] == r["late"].iloc[0]


def test_real_data_features_ignore_every_outcome_observed_from_june_2018(tables):
    o, items, out = tables["orders"], tables["items"], tables["outcomes"]
    base = build_history_features(o, items, out, tables["history_cfg"])
    cut = pd.Timestamp("2018-06-01")
    o2, out2 = o.copy(), out.copy()
    late_obs = (o2["order_delivered_customer_date"] >= cut).to_numpy()
    out2.loc[late_obs, "days_purchase_to_delivery"] *= 3
    out2.loc[late_obs, "days_late"] = 99
    o2.loc[o2["review_answer_timestamp"] >= cut, "score_latest"] = 1
    changed = build_history_features(o2, items, out2, tables["history_cfg"])
    dev = (o["order_purchase_timestamp"] < cut).to_numpy()
    pd.testing.assert_frame_equal(base[dev].fillna(-9), changed[dev].fillna(-9))
    assert not base[~dev].fillna(-9).equals(changed[~dev].fillna(-9))     # the later rows DO see the perturbed history


def test_one_orders_outcome_never_changes_its_own_or_any_earlier_features(tables):
    o, items, out = tables["orders"], tables["items"], tables["outcomes"]
    base = build_history_features(o, items, out, tables["history_cfg"])
    # a delivered single-seller development order from a busy seller
    cand = o[(o["split"] == "development") & out["delivered_ok"].to_numpy() & (o["n_sellers"] == 1)]
    seller = cand["primary_seller_id"].value_counts().index[0]
    i = cand[cand["primary_seller_id"] == seller].index[200]
    out2 = out.copy()
    out2.loc[i, "days_purchase_to_delivery"], out2.loc[i, "days_late"] = 999.0, 50
    changed = build_history_features(o, items, out2, tables["history_cfg"])
    obs = o.loc[i, "order_delivered_customer_date"]
    before_or_at = (o["order_purchase_timestamp"] <= obs).to_numpy()               # cannot have observed it yet
    pd.testing.assert_frame_equal(base[before_or_at].fillna(-9), changed[before_or_at].fillna(-9))
    assert before_or_at[o.index.get_loc(i)]                                         # the order itself is inside the unchanged block
    later_same_seller = o.index[(o["primary_seller_id"] == seller) & (o["order_purchase_timestamp"] > obs) & (o["n_sellers"] == 1)]
    assert not base.loc[later_same_seller].fillna(-9).equals(changed.loc[later_same_seller].fillna(-9))   # later orders DO see it


def test_every_outcome_in_the_pool_is_observed_after_its_own_purchase(tables):
    from src.features.history import _delivery_events
    o, out = tables["orders"], tables["outcomes"]
    ev = _delivery_events(o, out)
    purchase = o.set_index("order_id").loc[ev["order_id"], "order_purchase_timestamp"].to_numpy()
    assert (ev["t_obs"].to_numpy() > purchase).all()


def test_multi_seller_outcomes_are_not_attributed_to_one_seller(tables):
    o = tables["orders"]
    ms = o.loc[o["n_sellers"] > 1, ["order_id", "primary_seller_id"]]
    assert len(ms) == 1278
    items, out = tables["items"], tables["outcomes"]
    out2 = out.copy()
    out2.loc[o.index[o["n_sellers"] > 1], "days_late"] = 99          # only multi-seller outcomes change
    out2.loc[o.index[o["n_sellers"] > 1], "days_purchase_to_delivery"] = 500.0
    a = build_history_features(o, items, out, tables["history_cfg"])
    b = build_history_features(o, items, out2, tables["history_cfg"])
    seller_cols = [c for c in a.columns if c.startswith("hist_seller")]
    pd.testing.assert_frame_equal(a[seller_cols].fillna(-9), b[seller_cols].fillna(-9))


def test_orders_placed_counts_earlier_purchases_only(tables):
    o, f, items = tables["orders"], tables["features"], tables["items"]
    single = o[(o["n_sellers"] == 1)]
    seller = single["primary_seller_id"].value_counts().index[5]
    placed = o.set_index("order_id").loc[items.loc[items["seller_id"] == seller, "order_id"].unique(), "order_purchase_timestamp"]   # ALL orders the seller took part in
    s = single[single["primary_seller_id"] == seller]
    manual = [(placed < ts).sum() for ts in s["order_purchase_timestamp"]]
    assert list(f.loc[s.index, "hist_seller_orders_placed"].astype(int)) == manual        # strictly earlier; never counts itself


def test_frozen_history_ignores_all_outcomes_from_the_freeze_date_even_for_later_rows(tables):
    o, items, out = tables["orders"], tables["items"], tables["outcomes"]
    cut = pd.Timestamp("2018-06-01")
    cfg = HistoryConfig(freeze_history_at=cut)
    base = build_history_features(o, items, out, cfg)
    o2, out2 = o.copy(), out.copy()
    late_obs = (o2["order_delivered_customer_date"] >= cut).to_numpy()
    out2.loc[late_obs, "days_purchase_to_delivery"] *= 3
    out2.loc[late_obs, "days_late"] = 99
    o2.loc[o2["review_answer_timestamp"] >= cut, "score_latest"] = 1
    changed = build_history_features(o2, items, out2, cfg)
    pd.testing.assert_frame_equal(base.fillna(-9), changed.fillna(-9))                   # ALL rows, test window included


def test_test_window_replay_uses_only_outcomes_observed_before_each_prediction(tables):
    """Reserved-window rows (replayed with the same deterministic lookup, nothing refitted) see no outcome that is
    observed on/after their own purchase: corrupting every outcome observed from 2018-07-15 leaves earlier rows unchanged."""
    o, items, out = tables["orders"], tables["items"], tables["outcomes"]
    base = build_history_features(o, items, out, tables["history_cfg"])
    cut = pd.Timestamp("2018-07-15")
    o2, out2 = o.copy(), out.copy()
    late_obs = (o2["order_delivered_customer_date"] >= cut).to_numpy()
    out2.loc[late_obs, "days_purchase_to_delivery"] *= 3
    out2.loc[late_obs, "days_late"] = 99
    o2.loc[o2["review_answer_timestamp"] >= cut, "score_latest"] = 1
    changed = build_history_features(o2, items, out2, tables["history_cfg"])
    reserved_before = ((o["split"] == "reserved_test") & (o["order_purchase_timestamp"] < cut)).to_numpy()
    assert reserved_before.sum() > 5000
    pd.testing.assert_frame_equal(base[reserved_before].fillna(-9), changed[reserved_before].fillna(-9))
    reserved_after = ((o["split"] == "reserved_test") & (o["order_purchase_timestamp"] >= cut)).to_numpy()
    assert not base[reserved_after].fillna(-9).equals(changed[reserved_after].fillna(-9))
