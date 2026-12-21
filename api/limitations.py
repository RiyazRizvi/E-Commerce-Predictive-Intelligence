"""Scientific caveats, written in plain language for the Model Limitations section of the application.

Each statement keeps an internal `source` reference (decision / record id) for the project documentation; the user interface does not
display `source`. Model-specific recorded limitations remain in the sidecar metadata. Nothing here is a metric except figures quoted from
the recorded evaluation.
"""
PROJECT_STATEMENTS = [
    {"id": "experimental", "scope": "general", "severity": "critical", "title": "Experimental models",
     "text": "These models are experiments built to demonstrate the approach. They are not approved for running a real business and should not drive operational decisions.", "source": "D-51"},
    {"id": "replay_only", "scope": "general", "severity": "info", "title": "Historical data only",
     "text": "Everything you see is a replay of historical orders from the public Olist dataset (up to May 2018). Nothing is connected to live orders, and nothing updates in real time.", "source": "D-67, D-74"},
    {"id": "in_sample", "scope": "general", "severity": "info", "title": "Example orders were used to build the models",
     "text": "The historical orders you can pick were part of the period the models learned from, so a prediction on them illustrates how the tool works; it does not show how accurate it would be on new orders.", "source": "D-76"},
    {"id": "test_consumed", "scope": "general", "severity": "info", "title": "No fresh test data left",
     "text": "The final test period (June to August 2018) has already been used once to check the models. It was not used to tune them and is not re-used, so there is no untouched data left for a new accuracy check.", "source": "D-52"},
    {"id": "scores_not_probabilities", "scope": "general", "severity": "warning", "title": "Risk scores are relative, not exact chances",
     "text": "The late-delivery and unhappy-customer scores rank orders from lower to higher risk. They are not calibrated probabilities: a score of 0.26 does not mean a 26% chance. The 'higher risk' flag simply marks orders above a chosen cut-off.", "source": "D-51"},
    {"id": "negative_predictions", "scope": "delivery_duration", "severity": "info", "title": "Occasional estimates below zero days",
     "text": "Very rarely the delivery-time estimate comes out slightly below zero. The value is shown as produced and flagged; it should be read as 'very fast', not as a precise number.", "source": "D-62"},
    {"id": "late_below_baseline", "scope": "late_delivery", "severity": "critical", "title": "Late-delivery risk is not reliable",
     "text": "On the final test period this model did worse than a simple guess (ranking quality 0.42, where 0.5 is a coin flip; average precision 0.031 against a 0.036 base rate). Treat its risk flags as illustration only.", "source": "models/late_delivery_classifier.metadata.json; D-51"},
    {"id": "dissatisfaction_modest", "scope": "customer_dissatisfaction", "severity": "warning", "title": "Unhappy-customer risk is only modestly informative",
     "text": "Its ability to rank unhappy customers is modest (ranking quality 0.57 on the final test period). One of its inputs, a seller's recent review history, was built in a way that lets a little future information in, which can make the tool look slightly better on history than it would be on new orders. This has not been resolved.", "source": "D-65"},
    {"id": "segmentation_weak", "scope": "seller_segmentation", "severity": "warning", "title": "Seller groups are approximate",
     "text": "The three seller groups overlap (separation score 0.163, where clearly separated groups score well above 0.5) and shift when recomputed on a later date (stability 0.58 out of 1). The group names are labels for this model, not proven business categories. Sellers with fewer than 30 delivered orders are not grouped.", "source": "models/seller_segmentation.metadata.json; D-47"},
    {"id": "monitoring_heuristics", "scope": "monitoring", "severity": "info", "title": "Change thresholds are rules of thumb",
     "text": "Labels such as 'large change' use adjustable rules of thumb, not validated limits. A change in the data describes what moved; it does not say whether the models became better or worse.", "source": "D-75"},
]
DISCLAIMER = "Illustrative prediction on a historical order."
