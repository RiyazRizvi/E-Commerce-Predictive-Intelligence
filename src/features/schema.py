"""Feature schema: the single place that says what is an input, what is a target and what is retrospective.

Every column of the feature table is registered here with its kind, the stage at which it becomes known and a status:
  default   in the default candidate set
  regime    EXCLUDED until its availability at prediction time is established (promised window, D-26/D-38): never in any
            default or reduced configuration; only an explicit statuses=(..., "regime") request can include it
  caution   known unresolved issue (n_sellers paradox, D-18): off by default
  optional  available for experiments but off by default (redundant, weak, or unverified timing)
The model-input lists below are built from this registry; tests assert that no target / outcome / identifier is in them.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Feature:
    name: str
    kind: str                 # numeric | categorical | binary
    stage: str                # purchase | approval | history | delivery
    status: str = "default"   # default | regime | caution | optional
    log1p: bool = False       # candidate for a log1p transform (skewed, non-negative)
    note: str = ""


FEATURES: list[Feature] = [
    # ---- order composition (known at purchase) ---------------------------------------------------------
    Feature("price_total", "numeric", "purchase", log1p=True, note="sum of item prices"),
    Feature("freight_total", "numeric", "purchase", log1p=True, note="sum of item freight values"),
    Feature("freight_to_price", "numeric", "purchase", log1p=True, note="freight_total / price_total"),
    Feature("n_items", "numeric", "purchase", log1p=True),
    Feature("n_products", "numeric", "purchase", log1p=True, note="unique products"),
    Feature("n_categories", "numeric", "purchase", "optional", note="unique categories; 99.2% equal to 1 and tied to n_products (near-constant check)"),
    Feature("n_sellers", "numeric", "purchase", "caution", note="unique sellers; multi-seller paradox unresolved (D-18)"),
    Feature("multi_seller", "binary", "purchase", "caution", note="n_sellers > 1 (D-18)"),
    Feature("weight_total_g", "numeric", "purchase", log1p=True, note="sum of known item weights; 0 g treated as missing"),
    Feature("volume_total_cm3", "numeric", "purchase", log1p=True),
    Feature("longest_side_max_cm", "numeric", "purchase", log1p=True),
    Feature("weight_incomplete", "binary", "purchase", note="1 if any item weight is missing"),
    Feature("category_primary", "categorical", "purchase", note="English category of the primary item; 'unknown' kept (D-13)"),
    Feature("weight_max_g", "numeric", "purchase", "optional", log1p=True, note="heaviest single item; redundant with weight_total_g"),
    Feature("photos_mean", "numeric", "purchase", "optional", note="catalogue snapshot; timing unverified"),
    Feature("desc_len_mean", "numeric", "purchase", "optional", note="catalogue snapshot; timing unverified"),
    Feature("shipping_limit_days", "numeric", "purchase", "optional", note="seller shipping deadline minus purchase; timing assumed"),
    # ---- payment (recorded at approval; NOT inputs at order placement, D-43) -----------------------------------
    Feature("payment_type_first", "categorical", "approval", note="first payment method"),
    Feature("max_installments", "numeric", "approval", log1p=True),
    Feature("uses_voucher", "binary", "approval"),
    Feature("n_payments", "numeric", "approval", "optional", log1p=True),
    # ---- geography -------------------------------------------------------------------------------------
    Feature("customer_state", "categorical", "purchase"),
    Feature("seller_state_primary", "categorical", "purchase"),
    Feature("same_state", "binary", "purchase", note="customer state == primary seller state"),
    Feature("distance_primary_km", "numeric", "purchase", log1p=True, note="haversine between prefix centroids (D-17)"),
    Feature("distance_max_km", "numeric", "purchase", "optional", log1p=True, note="farthest seller of a multi-seller order"),
    Feature("distance_missing", "binary", "purchase", note="1 if the primary distance could not be computed"),
    Feature("customer_coord_missing", "binary", "purchase", "optional", note="component of distance_missing"),
    Feature("seller_coord_missing_primary", "binary", "purchase", "optional", note="component of distance_missing"),
    Feature("customer_lat", "numeric", "purchase", "optional", note="prefix centroid; for tree experiments"),
    Feature("customer_lng", "numeric", "purchase", "optional"),
    Feature("seller_lat_primary", "numeric", "purchase", "optional"),
    Feature("seller_lng_primary", "numeric", "purchase", "optional"),
    # ---- time --------------------------------------------------------------------------------------------
    Feature("purchase_weekday", "categorical", "purchase", note="Mon..Sun; weak effect (Phase 2)"),
    Feature("purchase_hour", "numeric", "purchase", note="0..23; weak effect (Phase 2)"),
    Feature("approval_lag_h", "numeric", "approval", log1p=True, note="approval minus purchase; NOT known at order placement (D-43), approval-time alternative only"),
    Feature("promised_days", "numeric", "purchase", "regime", note="EXCLUDED until its availability at order placement is established (D-26, D-44); also changed around 2018-05-23"),
    # ---- point-in-time history (as of the PURCHASE timestamp; strictly earlier observed outcomes) --------
    Feature("hist_seller_mean_days", "numeric", "history", log1p=True, note="mean delivery days of the seller's earlier delivered single-seller orders"),
    Feature("hist_seller_late_rate", "numeric", "history", note="late rate of the seller's earlier delivered orders"),
    Feature("hist_seller_low_rate", "numeric", "history", note="poor-review rate of the seller's earlier answered reviews"),
    Feature("hist_seller_n_prior", "numeric", "history", log1p=True, note="fewest prior DELIVERED single-seller orders (outcomes observed) among the order's sellers"),
    Feature("hist_seller_orders_placed", "numeric", "history", log1p=True, note="orders already PLACED with the seller (fewest among the order's sellers); known at purchase, no maturity needed"),
    Feature("hist_seller_delivery_missing", "binary", "history", note="1 if some seller lacks the minimum delivery history"),
    Feature("hist_seller_review_missing", "binary", "history", note="1 if some seller lacks the minimum review history"),
    Feature("hist_seller_mean_days_max", "numeric", "history", "optional", log1p=True, note="worst seller of a multi-seller order"),
    Feature("hist_seller_late_rate_max", "numeric", "history", "optional"),
    Feature("sys_trailing_late_rate", "numeric", "history", note="late rate of ALL deliveries completed in the 14 days before purchase"),
    Feature("sys_trailing_log_days", "numeric", "history", note="mean log1p(days) of those deliveries"),
    Feature("sys_missing", "binary", "history"),
    Feature("state_trailing_late_rate", "numeric", "history", note="same, for the customer's state over 28 days"),
    Feature("state_missing", "binary", "history"),
]
FEATURE_INDEX = {f.name: f for f in FEATURES}

# Delivery-stage fields: legal inputs ONLY for the post-delivery dissatisfaction formulation (D-23, undecided).
# They are outcomes of the delivery use cases, so they live in the outcomes file, not in the feature table.
DELIVERY_STAGE_FEATURES: list[Feature] = [
    Feature("delivered_days", "numeric", "delivery", log1p=True, note="purchase-to-delivery days (= duration target)"),
    Feature("delivered_days_late", "numeric", "delivery", note="calendar days after the promised date (negative = early)"),
    Feature("delivered_late", "binary", "delivery", note="= late target"),
    Feature("delivered_transit_days", "numeric", "delivery", log1p=True, note="carrier to customer"),
]
DELIVERY_STAGE_SOURCE = {"delivered_days": "days_purchase_to_delivery", "delivered_days_late": "days_late",
                         "delivered_transit_days": "transit_days"}   # delivered_late is derived from days_late > 0

# Modelling formulations. Business use cases: (1) delivery duration, (2) late delivery, (3) dissatisfaction, (4) seller
# segmentation (unsupervised, built from seller_profile.py), plus optional anomaly detection (D-08). Dissatisfaction has two
# formulations: "dissatisfaction_early" (predicted at order placement, the approved one) and the NON-DEFAULT alternative
# "dissatisfaction_post_delivery" (predicted at delivery, may read four delivery-stage fields; D-30).
USE_CASES = ("delivery_duration", "late_delivery", "dissatisfaction_early", "dissatisfaction_post_delivery")
POPULATION_COLUMN = {"delivery_duration": "pop_delivery_duration", "late_delivery": "pop_late_delivery",
                     "dissatisfaction_early": "pop_dissat_early", "dissatisfaction_post_delivery": "pop_dissat_post_delivery"}
TARGET_COLUMN = {"delivery_duration": "target_days", "late_delivery": "target_late",
                 "dissatisfaction_early": "target_poor_review", "dissatisfaction_post_delivery": "target_poor_review"}
OBSERVATION_COLUMN = {"delivery_duration": "obs_time_delivery", "late_delivery": "obs_time_delivery",
                      "dissatisfaction_early": "obs_time_review", "dissatisfaction_post_delivery": "obs_time_review"}

# ------------------------------------------------------------------------- columns that must never be model inputs
IDENTIFIER_COLUMNS = ["order_id", "customer_id", "customer_unique_id", "primary_seller_id",
                      "customer_zip_code_prefix", "seller_zip_code_prefix"]
TARGET_COLUMNS = ["target_days", "target_days_from_approval", "target_late", "target_poor_review", "target_poor_review_delivered_only",
                  "alt_score_eq1", "alt_score_le3", "alt_first_review_le2", "alt_min_score_le2"]
RETROSPECTIVE_COLUMNS = [
    "order_status", "order_delivered_carrier_date", "order_delivered_customer_date", "days_purchase_to_delivery",
    "days_approval_to_delivery", "days_late", "handoff_h", "transit_days", "delivered_ok",
    "score_latest", "score_first", "score_min", "n_reviews", "has_comment", "review_creation_date",
    "review_answer_timestamp", "review_time_tied", "flag_no_approval", "flag_carrier_before_approval",
    "flag_delivery_before_carrier", "flag_delivery_before_approval", "flag_delivery_not_after_purchase",
    "flag_review_before_delivery", "payment_total", "split", "promise_regime", "obs_time_delivery", "obs_time_review"]
PROHIBITED_INPUTS = set(IDENTIFIER_COLUMNS) | set(TARGET_COLUMNS) | set(RETROSPECTIVE_COLUMNS)


PREDICTION_TIMES = ("purchase", "approval")     # "purchase" = order placement, the approved default (D-43); "approval" = non-default alternative


def allowed_stages(use_case: str, prediction_time: str = "purchase") -> set[str]:
    """Stages whose information exists at the prediction time. Default 'purchase' = order placement (D-43, approved):
    approval-stage inputs (approval lag and payment fields) are NOT available. 'approval' is a non-default alternative
    that adds them back. History features are cut at the purchase timestamp, so they are legal under both."""
    if prediction_time not in PREDICTION_TIMES:
        raise ValueError(f"prediction_time must be one of {PREDICTION_TIMES}")
    base = {"purchase", "history"} | ({"approval"} if prediction_time == "approval" else set())
    return base | {"delivery"} if use_case == "dissatisfaction_post_delivery" else base


def input_features(use_case: str, statuses: tuple[str, ...] = ("default",), prediction_time: str = "purchase") -> list[Feature]:
    """Registered inputs for a use case, filtered by status (e.g. statuses=('default','regime') adds promised_days)."""
    if use_case not in USE_CASES:
        raise KeyError(f"unknown use case {use_case!r}; choose from {USE_CASES}")
    stages = allowed_stages(use_case, prediction_time)
    pool = FEATURES + (DELIVERY_STAGE_FEATURES if "delivery" in stages else [])
    return [f for f in pool if f.stage in stages and f.status in statuses]


def input_columns(use_case: str, statuses: tuple[str, ...] = ("default",), prediction_time: str = "purchase") -> dict[str, list[str]]:
    """Column lists grouped by kind for the preprocessing factories: numeric, log (subset of numeric), categorical, binary."""
    feats = input_features(use_case, statuses, prediction_time)
    return {
        "numeric": [f.name for f in feats if f.kind == "numeric"],
        "log": [f.name for f in feats if f.kind == "numeric" and f.log1p],
        "categorical": [f.name for f in feats if f.kind == "categorical"],
        "binary": [f.name for f in feats if f.kind == "binary"],
    }


def all_input_names(use_case: str, statuses: tuple[str, ...] = ("default",), prediction_time: str = "purchase") -> list[str]:
    c = input_columns(use_case, statuses, prediction_time)
    return c["numeric"] + c["categorical"] + c["binary"]


def schema_as_records() -> list[dict]:
    return [dict(name=f.name, kind=f.kind, stage=f.stage, status=f.status, log1p=f.log1p, note=f.note)
            for f in FEATURES + DELIVERY_STAGE_FEATURES]


# ------------------------------------------------------------------------- missing-value documentation (Task 4)
# name -> (reason, treatment, indicator). Treatment is applied inside the preprocessing pipeline, fitted on training rows only.
# "indicator" says whether a missingness flag is useful and which column carries it.
MISSINGNESS: dict[str, tuple[str, str, str]] = {
    "weight_total_g": ("catalogue weight missing or 0 g (physically impossible, treated as missing)", "training-median imputation", "yes: weight_incomplete (kept by design although rare)"),
    "volume_total_cm3": ("catalogue dimensions missing", "training-median imputation", "yes: weight_incomplete (same products)"),
    "longest_side_max_cm": ("catalogue dimensions missing", "training-median imputation", "covered by weight_incomplete"),
    "weight_max_g": ("catalogue weight missing", "training-median imputation", "covered by weight_incomplete"),
    "photos_mean": ("products without catalogue photo/description data (610 products)", "training-median imputation (optional feature)", "no: optional feature, not used by default"),
    "desc_len_mean": ("same as photos_mean", "training-median imputation (optional feature)", "no: optional feature, not used by default"),
    "max_installments": ("order without a payment row (1 order)", "training-median imputation", "no: 1 order"),
    "n_payments": ("order without a payment row (1 order)", "training-median imputation", "no: 1 order"),
    "payment_type_first": ("order without a payment row (1 order)", "explicit 'unknown' category", "implicit: the 'unknown' level"),
    "distance_primary_km": ("customer or seller postal prefix has no valid centroid (D-17)", "training-median imputation", "yes: distance_missing"),
    "distance_max_km": ("same as distance_primary_km", "training-median imputation", "covered by distance_missing"),
    "customer_lat": ("customer prefix has no valid centroid", "training-median imputation", "yes: customer_coord_missing (optional)"),
    "customer_lng": ("same", "training-median imputation", "covered by customer_coord_missing"),
    "seller_lat_primary": ("seller prefix has no valid centroid", "training-median imputation", "yes: seller_coord_missing_primary (optional)"),
    "seller_lng_primary": ("same", "training-median imputation", "covered by seller_coord_missing_primary"),
    "category_primary": ("product without category (610) or untranslated (2)", "explicit 'unknown' category (D-13)", "implicit: the 'unknown' level"),
    "hist_seller_mean_days": ("structural: seller has fewer than 5 earlier delivered orders at purchase time", "training-median imputation", "yes: hist_seller_delivery_missing"),
    "hist_seller_late_rate": ("structural: same", "training-median imputation", "yes: hist_seller_delivery_missing"),
    "hist_seller_mean_days_max": ("structural: same", "training-median imputation", "covered by hist_seller_delivery_missing"),
    "hist_seller_late_rate_max": ("structural: same", "training-median imputation", "covered by hist_seller_delivery_missing"),
    "hist_seller_low_rate": ("structural: fewer than 5 earlier answered reviews", "training-median imputation", "yes: hist_seller_review_missing"),
    "sys_trailing_late_rate": ("structural: fewer than 50 deliveries in the trailing 14 days (start of the data)", "training-median imputation", "yes: sys_missing"),
    "sys_trailing_log_days": ("same", "training-median imputation", "yes: sys_missing"),
    "state_trailing_late_rate": ("structural: fewer than 30 deliveries in the customer state in 28 days", "training-median imputation", "yes: state_missing"),
    "same_state": ("order without items (no seller state); outside every modelling population", "most-frequent imputation (never used in practice)", "no"),
}

# ------------------------------------------------------------------------- candidate subsets (Task 6)
# Linear models: drop one member of each strongly redundant pair found in the training-only VIF/correlation review.
# This is a PROPOSAL; tree models keep the full default set. Model-dependent selection (Lasso, RFE, importances) is deferred.
# The missing-history flag kept is the one that pairs with the use case's own history target: the delivery flag for the delivery
# use cases, the review flag for the dissatisfaction use cases (they correlate 0.96, so the choice matters little).
_BASE_REDUNDANT = {
    "freight_to_price": "ratio of two included columns (price_total, freight_total); rho -0.80 with price_total",
    "longest_side_max_cm": "rho 0.81 with volume_total_cm3",
    "hist_seller_orders_placed": "rho 0.99 with hist_seller_n_prior (VIF about 40 together); n_prior is kept because it is the denominator of the history rates",
}


def linear_redundant(use_case: str = "delivery_duration") -> dict[str, str]:
    """Columns proposed for removal from LINEAR / distance-based inputs for one use case (tree models keep everything)."""
    d = dict(_BASE_REDUNDANT)
    if use_case.startswith("dissatisfaction"):
        d["hist_seller_delivery_missing"] = "rho 0.96 with hist_seller_review_missing; dissatisfaction use cases keep the review flag"
    else:
        d["hist_seller_review_missing"] = "rho 0.96 with hist_seller_delivery_missing (nearly the same event); delivery use cases keep the delivery flag"
    if use_case == "dissatisfaction_post_delivery":
        d["delivered_transit_days"] = "rho 0.89 with delivered_days; transit is a component of the total delivery time"
    return d


LINEAR_REDUNDANT = linear_redundant("delivery_duration")


def linear_subset(cols: dict[str, list[str]], use_case: str = "delivery_duration") -> dict[str, list[str]]:
    """The default column lists with the proposed redundant members removed (for linear / distance models)."""
    drop = set(linear_redundant(use_case))
    return {k: [c for c in v if c not in drop] for k, v in cols.items()}


FEATURE_CONFIGS = ("full", "reduced")


def feature_config(use_case: str, config: str = "full", statuses: tuple[str, ...] = ("default",),
                   prediction_time: str = "purchase") -> dict[str, list[str]]:
    """Column lists grouped by kind for one use case and one configuration (D-45).

    full     every default input (tree models, and the reference for the linear comparison)
    reduced  the full set minus the VIF-redundant members (candidate for linear / distance-based models, PROPOSED)
    """
    if config not in FEATURE_CONFIGS:
        raise ValueError(f"config must be one of {FEATURE_CONFIGS}")
    cols = input_columns(use_case, statuses, prediction_time)
    return cols if config == "full" else linear_subset(cols, use_case)
