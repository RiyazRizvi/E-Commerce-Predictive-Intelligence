"""Target definitions and modelling populations for the four core use cases (Task 1).

Working prediction boundary: order approval (D-03, PROPOSED). Targets are measured from PURCHASE (D-01) so that the
approval-time population does not change the target definition.

Nothing here imputes a target: an order without an observed outcome gets NaN and a documented exclusion reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86400.0
POOR_SCORE_MAX = 2          # working dissatisfaction target: score <= 2 (D-04, D-23), alternatives are stored too


def derive_outcomes(o: pd.DataFrame) -> pd.DataFrame:
    """Retrospective, outcome-derived columns (delivery timing, lateness, review labels, data-quality flags).

    These are NEVER model inputs for approval-time prediction; they feed targets, populations and evaluation only.
    """
    r = pd.DataFrame({"order_id": o["order_id"].values})
    deliv, purch, appr = o["order_delivered_customer_date"], o["order_purchase_timestamp"], o["order_approved_at"]
    carrier = o["order_delivered_carrier_date"]
    r["delivered_ok"] = ((o["order_status"] == "delivered") & deliv.notna()).values
    r["days_purchase_to_delivery"] = ((deliv - purch).dt.total_seconds() / DAY).values
    r["days_approval_to_delivery"] = ((deliv - appr).dt.total_seconds() / DAY).values
    # calendar-date rule (D-02): the promised date is stored at 00:00:00, so compare dates, not timestamps
    r["days_late"] = ((deliv.dt.normalize() - o["order_estimated_delivery_date"].dt.normalize()).dt.days).values
    r["handoff_h"] = ((carrier - appr).dt.total_seconds() / 3600).values          # seller phase
    r["transit_days"] = ((deliv - carrier).dt.total_seconds() / DAY).values        # carrier phase
    # data-quality flags: flagged and kept, never silently removed (D-09)
    r["flag_no_approval"] = appr.isna().values
    r["flag_carrier_before_approval"] = (carrier < appr).values
    r["flag_delivery_before_carrier"] = (deliv < carrier).values
    r["flag_delivery_before_approval"] = (deliv < appr).values
    r["flag_delivery_not_after_purchase"] = (deliv <= purch).values
    r["flag_review_before_delivery"] = (o["review_answer_timestamp"] < deliv).values
    r["score_latest"] = o["score_latest"].values
    r["n_reviews"] = o["n_reviews"].values
    return r


def build_targets_and_populations(o: pd.DataFrame, outcomes: pd.DataFrame | None = None):
    """Return (targets, population_meta, attrition).

    targets          one row per order: every target / alternative target (NaN where unlabeled)
    population_meta  one row per order: population flags, exclusion reasons and outcome-observation timestamps
    attrition        sequential inclusion rules with counts per split (documents every exclusion)
    """
    r = derive_outcomes(o) if outcomes is None else outcomes
    r = r.set_index(o.index)
    split = o["split"]

    # ------------------------------------------------------------------ eligibility rules for delivery use cases
    steps = [
        ("all orders", pd.Series(True, index=o.index)),
        ("status delivered with a customer delivery timestamp", r["delivered_ok"]),
        ("... with an approval timestamp (prediction boundary exists)", ~r["flag_no_approval"]),
        ("... delivery not before approval (outcome unobserved at the boundary)", ~r["flag_delivery_before_approval"]),
        ("... with at least one item (features can be built)", o["has_items"]),
        ("... delivery after purchase (positive duration)", ~r["flag_delivery_not_after_purchase"]),
    ]
    keep = pd.Series(True, index=o.index)
    rows = []
    for name, cond in steps:
        keep = keep & cond.fillna(False)
        rows.append({"rule": name, **{s: int(keep[split == s].sum()) for s in ["development", "reserved_test", "immature_tail"]},
                     "total": int(keep.sum())})
    pop_delivery = keep.copy()

    # reasons, in rule order, for orders outside the delivery population (never relabelled as on-time / zero)
    reason = pd.Series("", index=o.index, dtype=object)
    status = o["order_status"]
    reason[~r["delivered_ok"] & (status != "delivered")] = "not_delivered:" + status[~r["delivered_ok"] & (status != "delivered")]
    reason[~r["delivered_ok"] & (status == "delivered")] = "delivered_status_without_timestamp"
    reason[(reason == "") & r["flag_no_approval"]] = "no_approval_timestamp"
    reason[(reason == "") & r["flag_delivery_before_approval"].fillna(False)] = "delivery_before_approval"
    reason[(reason == "") & ~o["has_items"]] = "no_items"
    reason[(reason == "") & r["flag_delivery_not_after_purchase"].fillna(False)] = "non_positive_duration"
    reason[pop_delivery] = ""

    # ------------------------------------------------------------------ dissatisfaction populations
    has_review = o["score_latest"].notna()
    pop_diss_early = pop_delivery & has_review
    answered_after_delivery = o["review_answer_timestamp"] >= o["order_delivered_customer_date"]
    pop_diss_post = pop_diss_early & answered_after_delivery.fillna(False)
    # ALTERNATIVE (off by default, D-23 sub-question): at approval time delivery is not yet known, so a deployed early-stage
    # model would also score orders that are later canceled / unavailable / stuck. This population keeps them.
    pop_diss_any = (~r["flag_no_approval"]) & o["has_items"] & has_review
    diss_reason = pd.Series("", index=o.index, dtype=object)
    diss_reason[~pop_delivery] = "outside_delivery_population"
    diss_reason[pop_delivery & ~has_review] = "no_review"
    diss_reason[pop_diss_early & ~pop_diss_post] = "early_stage_only:review_answered_before_delivery"
    for name, cond in [("... delivery population with a review (dissatisfaction, early stage)", pop_diss_early),
                       ("... review answered at/after delivery (dissatisfaction, post-delivery stage)", pop_diss_post),
                       ("ALTERNATIVE: approved, with items and a review, any delivery status (not a use case yet)", pop_diss_any)]:
        rows.append({"rule": name, **{s: int(cond[split == s].sum()) for s in ["development", "reserved_test", "immature_tail"]},
                     "total": int(cond.sum())})
    attrition = pd.DataFrame(rows)

    # ------------------------------------------------------------------ targets (NaN outside their population)
    t = pd.DataFrame({"order_id": o["order_id"].values}, index=o.index)
    t["target_days"] = r["days_purchase_to_delivery"].where(pop_delivery)
    t["target_days_from_approval"] = r["days_approval_to_delivery"].where(pop_delivery)       # comparison target (D-01)
    t["target_late"] = (r["days_late"] > 0).astype(float).where(pop_delivery)
    score = o["score_latest"]
    t["target_poor_review"] = (score <= POOR_SCORE_MAX).astype(float).where(pop_diss_early)
    # alternative definitions, kept for sensitivity analysis only (not the working target)
    t["target_poor_review_any"] = (score <= POOR_SCORE_MAX).astype(float).where(pop_diss_any)       # alternative population
    t["alt_score_eq1"] = (score == 1).astype(float).where(pop_diss_early)
    t["alt_score_le3"] = (score <= 3).astype(float).where(pop_diss_early)
    t["alt_first_review_le2"] = (o["score_first"] <= POOR_SCORE_MAX).astype(float).where(pop_diss_early)
    t["alt_min_score_le2"] = (o["score_min"] <= POOR_SCORE_MAX).astype(float).where(pop_diss_early)

    m = pd.DataFrame({"order_id": o["order_id"].values}, index=o.index)
    m["split"] = split
    m["purchase_ts"] = o["order_purchase_timestamp"]
    m["approved_at"] = o["order_approved_at"]
    m["order_status"] = status
    m["promise_regime"] = o["promise_regime"]
    m["pop_delivery_duration"] = pop_delivery
    m["pop_late_delivery"] = pop_delivery
    m["pop_dissat_early"] = pop_diss_early
    m["pop_dissat_post_delivery"] = pop_diss_post
    m["pop_dissat_any_status"] = pop_diss_any
    m["exclusion_reason_delivery"] = reason
    m["exclusion_reason_dissat"] = diss_reason
    # when each label becomes observable (used for label maturity in the chronological folds)
    m["obs_time_delivery"] = o["order_delivered_customer_date"].where(pop_delivery)
    m["obs_time_review"] = o["review_answer_timestamp"].where(pop_diss_early)
    return t, m, attrition


def label_maturity(meta: pd.DataFrame, use_case_pop: str, obs_col: str, cutoff: pd.Timestamp) -> dict:
    """Of the development rows in a population, how many have their label observed before `cutoff`?"""
    dev = meta[(meta["split"] == "development") & meta[use_case_pop]]
    seen = dev[obs_col] < cutoff
    return {"development_rows": int(len(dev)), "label_observed_before_cutoff": int(seen.sum()),
            "label_observed_after_cutoff": int((~seen).sum())}
