"""Target definitions and modelling populations for the four core use cases (Task 1).

Prediction time = order placement (the purchase timestamp; D-43). Targets are measured from PURCHASE (D-01), so every
population is defined by what is known and later observed relative to the purchase, never by the approval step.
The approval timestamp survives only as data-quality flags and the comparison target `target_days_from_approval`.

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
    # memo rows: what the superseded approval-boundary rule (D-27, replaced by D-43) would have additionally removed
    for name, cond in [("MEMO: of these, without an approval timestamp (kept; flagged)", r["flag_no_approval"]),
                       ("MEMO: of these, delivered before the recorded approval (kept; flagged)", r["flag_delivery_before_approval"].fillna(False))]:
        rows.append({"rule": name, **{s: int((pop_delivery & cond)[split == s].sum()) for s in ["development", "reserved_test", "immature_tail"]},
                     "total": int((pop_delivery & cond).sum())})

    # reasons, in rule order, for orders outside the delivery population (never relabelled as on-time / zero)
    reason = pd.Series("", index=o.index, dtype=object)
    status = o["order_status"]
    reason[~r["delivered_ok"] & (status != "delivered")] = "not_delivered:" + status[~r["delivered_ok"] & (status != "delivered")]
    reason[~r["delivered_ok"] & (status == "delivered")] = "delivered_status_without_timestamp"
    reason[(reason == "") & ~o["has_items"]] = "no_items"
    reason[(reason == "") & r["flag_delivery_not_after_purchase"].fillna(False)] = "non_positive_duration"
    reason[pop_delivery] = ""

    # ------------------------------------------------------------------ dissatisfaction populations
    # PRIMARY (dissatisfaction_early, D-43/D-46): every order, whatever its status, that has items (features exist) and a review
    # whose latest answer was recorded AFTER the prediction time (the purchase). Missing reviews are unlabeled, never satisfied.
    has_review = o["score_latest"].notna()
    recorded_after = o["review_answer_timestamp"] > o["order_purchase_timestamp"]
    pop_diss_early = has_review & o["has_items"] & recorded_after.fillna(False)
    # DELIVERED-ONLY sensitivity population (the pre-D-43 definition) and the non-default POST-DELIVERY formulation
    pop_diss_delivered_only = pop_diss_early & pop_delivery
    answered_after_delivery = o["review_answer_timestamp"] >= o["order_delivered_customer_date"]
    pop_diss_post = pop_diss_delivered_only & answered_after_delivery.fillna(False)
    diss_reason = pd.Series("", index=o.index, dtype=object)
    diss_reason[~has_review] = "no_review"
    diss_reason[has_review & ~o["has_items"]] = "no_items"
    diss_reason[has_review & o["has_items"] & ~recorded_after.fillna(False)] = "review_not_after_purchase"
    diss_reason[pop_diss_early] = ""
    for name, cond in [("dissatisfaction (primary): has items, has a review, latest review answered after purchase, ANY status", pop_diss_early),
                       ("... of which delivered (sensitivity: pre-D-43 delivered-only population)", pop_diss_delivered_only),
                       ("... of which review answered at/after delivery (NON-DEFAULT post-delivery formulation)", pop_diss_post)]:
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
    t["target_poor_review_delivered_only"] = (score <= POOR_SCORE_MAX).astype(float).where(pop_diss_delivered_only)   # sensitivity population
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
    m["pop_dissat_delivered_only"] = pop_diss_delivered_only
    m["exclusion_reason_delivery"] = reason
    m["exclusion_reason_dissat"] = diss_reason
    m["flag_review_not_after_purchase"] = (has_review & ~recorded_after.fillna(False)).values
    # when each label becomes observable (used for label maturity in the chronological folds)
    m["obs_time_delivery"] = o["order_delivered_customer_date"].where(pop_delivery)
    m["obs_time_review"] = o["review_answer_timestamp"].where(pop_diss_early)       # covers the post-delivery formulation too (nested)
    return t, m, attrition


def label_maturity(meta: pd.DataFrame, use_case_pop: str, obs_col: str, cutoff: pd.Timestamp) -> dict:
    """Of the development rows in a population, how many have their label observed before `cutoff`?"""
    dev = meta[(meta["split"] == "development") & meta[use_case_pop]]
    seen = dev[obs_col] < cutoff
    return {"development_rows": int(len(dev)), "label_observed_before_cutoff": int(seen.sum()),
            "label_observed_after_cutoff": int((~seen).sum())}
