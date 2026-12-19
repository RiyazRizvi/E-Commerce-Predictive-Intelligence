"""Target construction, populations and exclusion of prohibited columns."""
import numpy as np
import pandas as pd
import pytest

from src.features.schema import (FEATURES, PROHIBITED_INPUTS, TARGET_COLUMN, USE_CASES, all_input_names, input_columns,
                                 input_features, linear_subset, POPULATION_COLUMN)
from src.features.dataset import assemble_model_frame
from src.features.targets import derive_outcomes


def _mini(purchase, estimated, delivered, status="delivered", approved=None):
    p = pd.Timestamp(purchase)
    return pd.DataFrame({
        "order_id": ["x"], "order_status": [status], "order_purchase_timestamp": [p],
        "order_approved_at": [pd.Timestamp(approved) if approved else p + pd.Timedelta(hours=1)],
        "order_delivered_carrier_date": [pd.NaT], "order_estimated_delivery_date": [pd.Timestamp(estimated)],
        "order_delivered_customer_date": [pd.Timestamp(delivered) if delivered else pd.NaT],
        "review_answer_timestamp": [pd.NaT], "score_latest": [np.nan], "n_reviews": [np.nan]})


def test_late_uses_calendar_dates_not_timestamps():
    # delivered 15:00 on the promised day: raw timestamp comparison says late, calendar rule says on time
    same_day = derive_outcomes(_mini("2018-01-01", "2018-01-20 00:00:00", "2018-01-20 15:00:00"))
    next_day = derive_outcomes(_mini("2018-01-01", "2018-01-20 00:00:00", "2018-01-21 00:10:00"))
    assert same_day["days_late"].iloc[0] == 0 and next_day["days_late"].iloc[0] == 1


def test_undelivered_orders_have_no_label_not_zero(tables):
    t, m = tables["targets"], tables["meta"]
    nd = ~m["pop_late_delivery"]
    assert t.loc[nd, ["target_days", "target_late"]].isna().all().all()
    assert t.loc[m["pop_late_delivery"], ["target_days", "target_late"]].notna().all().all()
    assert m.loc[nd, "exclusion_reason_delivery"].ne("").all()        # every exclusion has a documented reason
    assert m.loc[~m["pop_dissat_early"], "exclusion_reason_dissat"].ne("").all()


def test_development_late_rate_matches_phase2(tables):
    t, m = tables["targets"], tables["meta"]
    dev = (m["split"] == "development") & m["pop_late_delivery"]
    assert round(float(t.loc[dev, "target_late"].mean()) * 100, 2) == 7.53


def test_duration_targets_are_positive_fractional_days(tables):
    t, m = tables["targets"], tables["meta"]
    d = t.loc[m["pop_delivery_duration"], "target_days"]
    assert (d > 0).all() and (d % 1 != 0).any()
    assert d.max() > 100                                              # valid extreme durations were preserved


def test_populations_exclude_inconsistent_timestamps(tables):
    o, m, out = tables["orders"], tables["meta"], tables["outcomes"]
    p = m["pop_delivery_duration"]
    # prediction time is the purchase: delivery must follow it, the approval step plays no role (flags only)
    assert (o.loc[p, "order_delivered_customer_date"] > o.loc[p, "order_purchase_timestamp"]).all() and o.loc[p, "has_items"].all()
    assert m.loc[p, "exclusion_reason_delivery"].eq("").all()
    assert not m["exclusion_reason_delivery"].isin(["no_approval_timestamp", "delivery_before_approval"]).any()
    assert (m["pop_dissat_post_delivery"] <= m["pop_dissat_delivered_only"]).all()        # nested populations
    assert (m["pop_dissat_delivered_only"] <= m["pop_dissat_early"]).all()


def test_orders_without_or_with_inconsistent_approval_stay_in_the_delivery_population(tables):
    o, m, out = tables["orders"], tables["meta"], tables["outcomes"]
    ok = out["delivered_ok"] & o["has_items"].to_numpy()
    assert (m["pop_delivery_duration"][ok & out["flag_no_approval"]]).all() and (ok & out["flag_no_approval"]).sum() > 0
    assert (m["pop_delivery_duration"][ok & out["flag_delivery_before_approval"].fillna(False)]).all()


def test_poor_review_target_definition(tables):
    o, t, m = tables["orders"], tables["targets"], tables["meta"]
    p = m["pop_dissat_early"]
    assert np.array_equal(t.loc[p, "target_poor_review"].to_numpy(), (o.loc[p, "score_latest"] <= 2).astype(float).to_numpy())
    assert t.loc[~p, "target_poor_review"].isna().all()
    assert (t.loc[p, "alt_score_eq1"] <= t.loc[p, "target_poor_review"]).all()      # score==1 is a subset of score<=2


def test_no_target_or_retrospective_column_is_a_model_input():
    names = {f.name for f in FEATURES}
    assert not names & PROHIBITED_INPUTS
    for uc in USE_CASES:
        for statuses in [("default",), ("default", "optional", "regime", "caution")]:
            assert not set(all_input_names(uc, statuses)) & PROHIBITED_INPUTS


def test_prediction_time_is_order_placement_by_default():
    from src.features.schema import FEATURE_INDEX
    for uc in USE_CASES:
        for statuses in [("default",), ("default", "optional", "caution")]:
            assert all(FEATURE_INDEX[n].stage != "approval" for n in all_input_names(uc, statuses) if n in FEATURE_INDEX)
            assert not {"approval_lag_h", "payment_type_first", "max_installments", "uses_voucher"} & set(all_input_names(uc, statuses))


def test_promised_days_is_in_no_default_or_reduced_configuration():
    from src.features.schema import feature_config
    for uc in USE_CASES:
        for config in ("full", "reduced"):
            assert "promised_days" not in sum(feature_config(uc, config).values(), [])
            assert "promised_days" not in sum(feature_config(uc, config, ("default", "optional", "caution")).values(), [])
    assert "promised_days" in all_input_names("late_delivery", ("default", "regime"))     # only an explicit opt-in adds it


def test_reduced_config_is_a_strict_subset_of_full_and_matches_linear_subset():
    from src.features.schema import feature_config
    for uc in USE_CASES:
        full, red = feature_config(uc, "full"), feature_config(uc, "reduced")
        assert set(sum(red.values(), [])) < set(sum(full.values(), []))
        assert red == linear_subset(full, uc)
    with pytest.raises(ValueError):
        feature_config("delivery_duration", "tiny")


def test_dissatisfaction_includes_undelivered_orders_with_a_review_after_purchase(tables):
    o, m, t = tables["orders"], tables["meta"], tables["targets"]
    p = m["pop_dissat_early"]
    nd = (o["order_status"] != "delivered").to_numpy()
    assert (p & nd).sum() > 2000 and {"canceled", "unavailable"} <= set(o.loc[p & nd, "order_status"])
    assert (o.loc[p, "review_answer_timestamp"] > o.loc[p, "order_purchase_timestamp"]).all() and o.loc[p, "has_items"].all()
    assert t.loc[p, "target_poor_review"].notna().all()


def test_reviews_not_after_purchase_are_excluded_and_missing_reviews_are_not_satisfied(tables):
    o, m, t = tables["orders"], tables["meta"], tables["targets"]
    bad = o["score_latest"].notna() & (o["review_answer_timestamp"] <= o["order_purchase_timestamp"]) & o["has_items"]
    assert bad.sum() == 5 and not m.loc[bad, "pop_dissat_early"].any() and m.loc[bad, "exclusion_reason_dissat"].eq("review_not_after_purchase").all()
    none = o["score_latest"].isna()
    assert t.loc[none, "target_poor_review"].isna().all() and m.loc[none, "exclusion_reason_dissat"].eq("no_review").all()


def test_model_frames_separate_inputs_from_targets(frames):
    for uc in USE_CASES:
        X, y, m = assemble_model_frame(uc, frames)
        assert not set(X.columns) & (PROHIBITED_INPUTS | set(TARGET_COLUMN.values()))
        assert X.index.is_unique and list(X.index) == list(y.index) == list(m.index)
        assert y.notna().all() and len(X) == int(m[POPULATION_COLUMN[uc]].sum())


def test_delivery_stage_fields_only_in_post_delivery_formulation():
    early = {f.name for f in input_features("dissatisfaction_early")}
    post = {f.name for f in input_features("dissatisfaction_post_delivery")}
    assert not any(n.startswith("delivered_") for n in early)
    assert {"delivered_days", "delivered_late"} <= post


def test_promise_and_multiseller_features_off_by_default():
    d = set(all_input_names("late_delivery"))
    assert "promised_days" not in d and "n_sellers" not in d and "multi_seller" not in d
    assert "promised_days" in all_input_names("late_delivery", ("default", "regime"))


def test_linear_subset_only_removes_declared_columns():
    cols = input_columns("delivery_duration")
    sub = linear_subset(cols)
    removed = set(sum(cols.values(), [])) - set(sum(sub.values(), []))
    assert removed == {"freight_to_price", "longest_side_max_cm", "hist_seller_review_missing", "hist_seller_orders_placed"}
    post = linear_subset(input_columns("dissatisfaction_post_delivery"), "dissatisfaction_post_delivery")
    assert "delivered_transit_days" not in sum(post.values(), []) and "hist_seller_delivery_missing" not in sum(post.values(), [])
    assert "hist_seller_review_missing" in sum(post.values(), [])


def test_approval_time_alternative_adds_the_four_approval_stage_inputs():
    from src.features.schema import FEATURE_INDEX
    for uc in USE_CASES:
        at_approval = set(all_input_names(uc, prediction_time="approval"))
        at_purchase = set(all_input_names(uc))
        assert at_purchase < at_approval
        assert {"approval_lag_h", "payment_type_first", "max_installments", "uses_voucher"} == at_approval - at_purchase
        assert all(FEATURE_INDEX[n].stage != "approval" for n in at_purchase if n in FEATURE_INDEX)
    with pytest.raises(ValueError):
        all_input_names("late_delivery", prediction_time="delivery")


def test_delivered_only_dissatisfaction_is_a_sensitivity_population_with_its_own_target(tables):
    m, t = tables["meta"], tables["targets"]
    assert t.loc[m["pop_dissat_delivered_only"], "target_poor_review_delivered_only"].notna().all()
    assert t.loc[~m["pop_dissat_delivered_only"], "target_poor_review_delivered_only"].isna().all()
    assert "target_poor_review_delivered_only" not in all_input_names("dissatisfaction_early", ("default", "optional", "regime", "caution"))
