"""Scientific caveats in plain language for the Model Limitations section, BUILT FROM THE RECORDED RESULTS (no number is typed in here).

Each statement keeps an internal `source` (decision / record id) for the project documentation; the interface does not display it.
`hint` is a one-line contextual version shown next to a prediction or chart that could otherwise mislead.
"""
from __future__ import annotations

import pandas as pd

from src.data.loading import TEST_END, TEST_START
from src.inference.loader import ModelLoader

DISCLAIMER = "Illustrative prediction on a historical order."


def _month_span(a: pd.Timestamp, b: pd.Timestamp) -> str:
    return f"{a.strftime('%B')} to {b.strftime('%B %Y')}" if a.year == b.year else f"{a.strftime('%B %Y')} to {b.strftime('%B %Y')}"


def _f(v, d=2):
    return f"{float(v):.{d}f}"


def build_limitations(loader: ModelLoader, last_month: str | None) -> list[dict]:
    """last_month: 'YYYY-MM' of the newest example order (from the order index)."""
    late = loader.load("late_delivery").metadata["evaluation"]["reserved_test_existing"]
    diss = loader.load("customer_dissatisfaction").metadata["evaluation"]["reserved_test_existing"]
    seg = loader.load("seller_segmentation")
    sm = seg.metadata["evaluation"]["stored_metrics"]
    window = _month_span(TEST_START, TEST_END)
    upto = pd.Timestamp(last_month + "-01").strftime("%B %Y") if last_month else "the end of the data"
    below = float(late["ROC_AUC"]) < float(late["baseline"]["ROC_AUC"]) or float(late["AP"]) < float(late["baseline"]["AP"])
    items = [
        {"id": "experimental", "scope": "general", "severity": "critical", "title": "Experimental models",
         "text": "These models are experiments built to demonstrate the approach. They are not approved for running a real business and should not drive operational decisions.", "source": "D-51"},
        {"id": "replay_only", "scope": "general", "severity": "info", "title": "Historical data only",
         "text": f"Everything you see is a replay of historical orders from the public Olist dataset (up to {upto}). Nothing is connected to live orders, and nothing updates in real time.", "source": "D-67, D-74"},
        {"id": "in_sample", "scope": "general", "severity": "info", "title": "Example orders were used to build the models",
         "text": "The historical orders you can pick were part of the period the models learned from, so a prediction on them illustrates how the tool works; it does not show how accurate it would be on new orders.", "source": "D-76"},
        {"id": "test_consumed", "scope": "general", "severity": "info", "title": "No fresh test data left",
         "text": f"The final test period ({window}) has already been used once to check the models. It was not used to tune them and is not re-used, so there is no untouched data left for a new accuracy check.", "source": "D-52"},
        {"id": "scores_not_probabilities", "scope": "general", "severity": "warning", "title": "Risk scores are relative, not exact chances",
         "text": "The late-delivery and unhappy-customer scores rank orders from lower to higher risk. They are not calibrated probabilities: a score of 0.26 does not mean a 26% chance. The 'higher risk' flag simply marks orders above a chosen cut-off.", "source": "D-51"},
        {"id": "negative_predictions", "scope": "delivery_duration", "severity": "info", "title": "Occasional estimates below zero days",
         "text": "Very rarely the delivery-time estimate comes out slightly below zero. The value is shown as produced and flagged; it should be read as 'very fast', not as a precise number.",
         "hint": "Estimates below zero days are shown as produced and mean 'very quick'.", "source": "D-62"},
        {"id": "late_below_baseline", "scope": "late_delivery", "severity": "critical" if below else "warning",
         "title": "Late-delivery risk is not reliable" if below else "Late-delivery risk is only a rough guide",
         "text": (f"On the final test period this model did {'worse than' if below else 'only slightly better than'} a simple guess (ranking quality {_f(late['ROC_AUC'])}, where {_f(late['baseline']['ROC_AUC'], 1)} is a coin flip; "
                  f"average precision {_f(late['AP'], 3)} against a {_f(late['baseline']['AP'], 3)} base rate). Treat its risk flags as illustration only."),
         "hint": "A rough guide only: in its final check this tool did no better than chance." if below else "A rough guide only.", "source": "models/late_delivery_classifier.metadata.json; D-51"},
        {"id": "dissatisfaction_modest", "scope": "customer_dissatisfaction", "severity": "warning", "title": "Unhappy-customer risk is only modestly informative",
         "text": (f"Its ability to rank unhappy customers is modest (ranking quality {_f(diss['ROC_AUC'])} on the final test period). One of its inputs, a seller's recent review history, was built in a way that lets "
                  "a little future information in, which can make the tool look slightly better on history than it would be on new orders. This has not been resolved."),
         "hint": "Only modestly informative.", "source": "D-65"},
        {"id": "segmentation_weak", "scope": "seller_segmentation", "severity": "warning", "title": "Seller groups are approximate",
         "text": (f"The seller groups overlap (separation score {_f(sm['silhouette'], 3)}, where clearly separated groups score well above 0.5) and shift when recomputed on a later date "
                  f"(stability {_f(sm['temporal_ARI'])} out of 1). The group names are labels for this model, not proven business categories. Sellers with fewer than {seg.min_delivered_orders} delivered orders are not grouped."),
         "hint": "The groups are approximate and can shift over time.", "source": "models/seller_segmentation.metadata.json; D-47"},
        {"id": "monitoring_heuristics", "scope": "monitoring", "severity": "info", "title": "Change thresholds are rules of thumb",
         "text": "Labels such as 'large change' use adjustable rules of thumb, not validated limits. A change in the data describes what moved; it does not say whether the models became better or worse.", "source": "D-75"},
    ]
    return items
