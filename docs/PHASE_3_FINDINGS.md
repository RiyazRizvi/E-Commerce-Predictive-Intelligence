# Phase 3 Findings - Preprocessing and Feature Engineering

**Status:** implementation executed and verified; **conceptual review and approval pending** (owner). Nothing in this phase is APPROVED; each decision below is marked IMPLEMENTED (code exists), VERIFIED (a test or notebook check confirms it), PROPOSED or open.
**Evidence:** every number comes from the saved outputs of `notebooks/03_feature_engineering.ipynb` (fresh-kernel execution: 0 errors, 0 stderr, all code cells of the 46-cell notebook executed, 7 figures inspected), from the test run (`pytest`: 65 passed), or from the mutation-check commands described in section 13. Raw CSVs were fingerprinted (SHA-256) before and after: unchanged. `notebooks/01_data_understanding.ipynb` and `notebooks/02_eda.ipynb` are untouched (`git diff --stat` on both is empty).
**Not done by design:** no predictive model training (the only fitted estimators are the auxiliary regressions used for VIF), no hyperparameter tuning, no SMOTE or class balancing, no evaluation on the reserved test window (row counts only), no clustering, no trained-model artifact, no commit or push for this phase.
**Reading rule used everywhere:** each statistic is computed on the **development window** (purchases before 2018-06-01) or on a training fold; the reserved test window and the immature tail receive row counts only.

---

## 1. Executive summary

- **Reusable foundation built in `src/`** (data loading, order table, targets, features, history, seller profiles, splits, pipelines, diagnostics), imported by the notebook; the notebook does not duplicate the implementation. The module reproduces every Phase 2 fact it re-derives (99,441 orders; 80,450 / 18,971 / 20 split; 1,278 multi-seller orders; 490 orders with items and no distance; 279 customers and 7 sellers without a coordinate centroid).
- **Four modelling populations** (development / reserved test / immature): delivery duration and late delivery 77,826 / 18,569 / 0; dissatisfaction (early stage) 77,264 / 18,487 / 0; dissatisfaction (post-delivery stage) 72,978 / 18,120 / 0. Working targets: duration from purchase in fractional days; late = calendar date of delivery after the promised date (development rate **7.53%**, 5,862 of 77,826); poor review = latest review score <= 2 (**13.55%** early stage).
- **33 default inputs per use case** (20 numeric, 5 categorical, 8 binary; 37 for the post-delivery dissatisfaction stage), out of 51 registered features (55 with the delivery-stage fields). 29 default inputs if the prediction time is purchase instead of approval.
- **History features are point-in-time by construction and by test.** Tripling every outcome observed from 2018-06-01 on changes **no** development feature; changing one order's outcome changes no feature of any order purchased before that outcome was observed. Two deliberate code mutations (a `side` flip in the as-of lookup and removal of the label-maturity condition from the fold rule) each make tests fail.
- **Redundancy is concentrated in a few pairs.** With the default design the largest VIF is 41.9 (`hist_seller_n_prior` and `hist_seller_orders_placed`, rho 0.99); dropping four proposed columns for linear models brings the maximum to 3.2. Trees keep everything.
- **Five expanding-window chronological folds** (two-month validation windows, 2017-08 to 2018-05) with a **label-maturity rule**: a training row's outcome must be observed before the validation window begins. This removes 1,510 to 4,188 purchased-before-but-unobserved rows per fold (delivery use cases).
- **Two findings need your decision first (section 17):** (a) 2,517 development orders have a review but were never delivered, and 69-93% of them are poor reviews, so an early-stage dissatisfaction model trained on delivered orders only would be scoring a very different group in deployment (D-30); (b) as-of history for reserved-test rows uses outcomes observed earlier inside the test window (production-like; D-32).

---

## 2. Implementation summary

| Module | Responsibility | Reused from |
|---|---|---|
| `src/data/loading.py` | load the nine raw CSVs read-only (strings for identifiers and postal prefixes), SHA-256 fingerprints, window constants | Phase 2 notebook section 0 |
| `src/data/order_table.py` | geolocation centroids, haversine, item/payment/review aggregation to one row per order, order table, reconciliation asserts | Phase 2 section 1 (1a-1e) |
| `src/features/targets.py` | outcome-derived fields, targets, populations, exclusion reasons, attrition table, label-maturity counts | Phase 2 sections 2-4 |
| `src/features/schema.py` | feature registry (kind, stage, status), prohibited-column lists, missing-value documentation, candidate subsets | Phase 2 section 7 inventory |
| `src/features/history.py` | as-of engines (`asof_prior_mean`, `asof_window_mean`) and the order-level history features | Phase 2 `searchsorted` prototypes (sections 2.7, 4, 3.x) |
| `src/features/seller_profile.py` | one row per seller at a snapshot, minimum-history table, stability | Phase 2 section 5 |
| `src/features/dataset.py` | `build_tables`, `save_tables`, `load_tables`, `assemble_model_frame`, `fold_indices`; `python -m src.features.dataset` regenerates `data/processed/` | new orchestration |
| `src/preprocessing/splits.py` | reserved/immature windows, expanding-window folds, label-maturity membership, counts, JSON definition | new |
| `src/preprocessing/pipelines.py` | three preprocessing factories, log-target wrapper, schema guards | new |
| `src/preprocessing/diagnostics.py` | missingness, outliers, correlation pairs, near-constant, VIF (auxiliary regressions) | Phase 2 section 6-7 |
| `tests/` (5 files) | 65 tests, see section 13 | new |

**Reliability improvements over the Phase 2 exploratory code** (each is covered by a test or a notebook check):
1. A product weight of 0 g is treated as missing (Phase 2 summed the zeros); order weight and volume sums stay NaN when every item is missing (`min_count=1`); `weight_incomplete` flags partial information.
2. The haversine argument is clipped to [0, 1] before `arcsin` (rounding safety); distances are asserted to lie in [0, 6000] km.
3. Review selection has a total order (order, answer timestamp, `review_id`) with a stable sort, so ties resolve identically on every run; no tie occurs in this file (0 tied orders), but the rule no longer depends on row order.
4. History pools every order with an observed outcome (not only the development delivered orders), attributes outcomes only from single-seller orders, looks up **every** seller of an order, and uses the purchase timestamp as the cut-off (Phase 2 used the primary seller only).
5. Populations follow explicit sequential rules with an exclusion reason for every excluded order, instead of an implicit filter.
6. Seller profiles use only outcomes observed before a snapshot (Phase 2 profiled all development orders, including deliveries observed after 2018-06-01).

---

## 3. Target definitions and modelling populations (Task 1)

**Working prediction boundary: order approval** (D-03, PROPOSED). Targets are measured from **purchase** (D-01), so the boundary affects only which orders are eligible and which features are legal, not the target.

### 3.1 Inclusion rules and counts

| Rule (applied in order) | Development | Reserved test | Immature tail | Total |
|---|---|---|---|---|
| all orders | 80450 | 18971 | 20 | 99441 |
| status delivered with a customer delivery timestamp | 77867 | 18603 | 0 | 96470 |
| ... with an approval timestamp (prediction boundary exists) | 77853 | 18603 | 0 | 96456 |
| ... delivery not before approval (outcome unobserved at the boundary) | 77826 | 18569 | 0 | 96395 |
| ... with at least one item (features can be built) | 77826 | 18569 | 0 | 96395 |
| ... delivery after purchase (positive duration) | 77826 | 18569 | 0 | 96395 |
| ... delivery population with a review (dissatisfaction, early stage) | 77264 | 18487 | 0 | 95751 |
| ... review answered at/after delivery (dissatisfaction, post-delivery stage) | 72978 | 18120 | 0 | 91098 |
| ALTERNATIVE: approved, with items and a review, any delivery status (not a use case yet) | 79113 | 18789 | 1 | 97903 |

Counts changed relative to Phase 2 (77,867 delivered development orders became 77,826) for documented reasons only: 14 development orders have no approval timestamp (no prediction boundary) and 27 were delivered **before** their approval timestamp (the outcome would already be known at the boundary). Both groups are listed in the exclusion reasons and are not relabelled or imputed. No delivered development order lacks items, and none has a non-positive duration.

Orders outside the delivery population, by reason (all windows): not delivered - shipped 1,107, canceled 625, unavailable 609, invoiced 314, processing 301, created 5, approved 2; delivered status without a timestamp 8; no approval timestamp 14; delivery before approval 61. **None of these orders is labelled on time, late or zero days**; their targets are NaN. The 1,107 stuck 'shipped' orders remain a separate undelivered group (D-15).

### 3.2 Population counts per use case

| Use case | Development | Reserved test (counts only) | Immature tail | Total |
|---|---|---|---|---|
| delivery_duration | 77826 | 18569 | 0 | 96395 |
| late_delivery | 77826 | 18569 | 0 | 96395 |
| dissatisfaction_early | 77264 | 18487 | 0 | 95751 |
| dissatisfaction_post_delivery | 72978 | 18120 | 0 | 91098 |

The reserved test window supplies **row counts only**. The immature tail (20 orders) has no mature outcome for any use case.

### 3.3 Target definitions

| Use case | Target | Definition | Development result |
|---|---|---|---|
| Delivery duration | `target_days` | delivery timestamp minus **purchase** timestamp, fractional days; valid delivered orders only; no imputation; extremes kept | mean 13.50, median 11.19, p99 47.9, max 209.6 days; 292 orders over 60 days (98.6% of them late), 63 over 100; skew 3.79 raw, -0.02 after log1p |
| Delivery duration (comparison) | `target_days_from_approval` | delivery minus approval | stored for comparison (D-01) |
| Late delivery | `target_late` | 1 if `date(delivered) > date(promised)`; calendar dates because promised timestamps are all 00:00:00 (D-02) | 7.53% late (5,862 of 77,826; 1 : 12.3). By promise regime: 7.63% (76,718 orders, promise before 2018-05-23) vs 0.63% (1,108 orders after the shift) |
| Dissatisfaction | `target_poor_review` | 1 if the latest review's score <= 2 | 13.55% (early population, n = 77,264); 9.71% in the post-delivery population (n = 72,978) |

**Alternative dissatisfaction definitions** (stored as `alt_*`, sensitivity only; development early population): score == 1: 10.39%; score <= 3: 22.15%; first review <= 2: 13.53%; minimum review score <= 2: 13.59%. Switching from the latest to the first review changes the label for 85 orders (of 77,264).

**Review policy (D-05, deterministic):** one review per order, the latest by answer timestamp, ties broken by `review_id`; review count, first score and minimum score are kept. 513 development orders have 2 reviews and 4 have 3; there are no timestamp ties in this file.

**Two populations for dissatisfaction.** The *early* stage predicts before delivery is known. The *post-delivery* stage adds four delivery-stage fields (`delivered_days`, `delivered_days_late`, `delivered_late`, `delivered_transit_days`) and keeps only reviews answered at or after delivery. Its rate is lower (9.71% vs 13.55%) because reviews answered **before** delivery are mostly about late orders: selecting on review time is itself a selection effect (D-23).

### 3.4 Open sub-question under D-23: orders outside the delivery population

The early-stage population requires a **delivered** order, but at approval time delivery is not yet known; a deployed early-stage model would also score orders that are later canceled, unavailable or stuck. Development orders with a review that fall outside the delivery population (2,517 in total):

| Order status | Reviewed orders (development) | Poor-review rate % |
|---|---|---|
| approved | 2.0 | 50.0 |
| canceled | 446.0 | 77.1 |
| created | 3.0 | 66.7 |
| delivered | 42.0 | 9.5 |
| invoiced | 270.0 | 83.0 |
| processing | 294.0 | 93.2 |
| shipped | 893.0 | 69.3 |
| unavailable | 567.0 | 84.7 |

The alternative population `pop_dissat_any_status` (approved, with items, with a review, any delivery status; 79,113 development orders, 15.02% poor reviews) and its target `target_poor_review_any` are **stored but not a use case**; this is your decision (section 17).

### 3.5 Label maturity at the development/test boundary

| Use case | Development rows | Label observed before 2018-06-01 | Observed later |
|---|---|---|---|
| delivery_duration | 77826 | 75388 | 2438 |
| dissatisfaction_early | 77264 | 74601 | 2663 |

2,343 of the 2,438 development delivery labels that are observed after 2018-06-01 belong to May-2018 purchases (long deliveries finish later). Training only on labels observed before the boundary would drop these slow deliveries, biasing the final training month toward fast deliveries; training on all development labels uses outcomes observed during the test window for development rows. Both counts are reported and the choice is open (D-37).

### 3.6 Seller segmentation population (no clustering performed)

One record per seller at a **historical snapshot**, using only information observable before it (orders purchased before the snapshot; delivery outcomes already observed; reviews already answered). Two snapshots are stored: **2018-03-01** (fit snapshot, 2,072 sellers) and **2018-06-01** (end of development, 2,559 sellers), plus a **later window 2018-03-01 to 2018-06-01** (1,581 sellers) used only to assess stability.

Minimum-history threshold evaluation (single-seller delivered orders observed before the snapshot):

Development-end snapshot (2018-06-01):

| Min delivered single-seller orders | Sellers | Share of delivered orders % | Median late-rate half-width (points) |
|---|---|---|---|
| 5.0 | 1371.0 | 97.3 | 12.1 |
| 10.0 | 971.0 | 93.7 | 9.1 |
| 20.0 | 657.0 | 87.9 | 6.7 |
| 30.0 | 498.0 | 82.8 | 5.5 |
| 50.0 | 330.0 | 74.2 | 4.4 |
| 100.0 | 166.0 | 59.0 | 3.6 |

Fit snapshot (2018-03-01):

| Min delivered single-seller orders | Sellers | Share of delivered orders % | Median late-rate half-width (points) |
|---|---|---|---|
| 5.0 | 1094.0 | 97.0 | 11.8 |
| 10.0 | 749.0 | 92.6 | 8.1 |
| 20.0 | 502.0 | 86.2 | 6.0 |
| 30.0 | 375.0 | 80.4 | 4.8 |
| 50.0 | 235.0 | 70.2 | 3.9 |
| 100.0 | 108.0 | 53.2 | 2.8 |

Stability of profile features between the fit snapshot (>= 30 orders) and the later window (>= 10 orders), 229 sellers present in both:

| Profile feature | Sellers | Spearman (fit snapshot vs later window) |
|---|---|---|
| `mean_days` | 229 | 0.537 |
| `late_rate` | 229 | 0.275 |
| `low_score_rate` | 229 | 0.397 |
| `avg_price` | 229 | 0.907 |
| `avg_freight` | 229 | 0.83 |
| `median_distance_km` | 228 | 0.671 |
| `cross_state_share` | 229 | 0.744 |
| `freight_share` | 229 | 0.87 |
| `top_category_share` | 229 | 0.871 |

- The proposed threshold of **30** keeps 498 sellers (82.8% of delivered single-seller orders) at the end of development and 375 at the fit snapshot; 229 are also active in the later window. Phase 2 reported 512 sellers at 30 orders because it counted deliveries observed after 2018-06-01; with the point-in-time rule it is 498 (verified: 512 -> 498 when only deliveries observed before the snapshot count).
- Price, freight, mix and geography features are stable (0.67-0.91); **late rate persists only 0.28**, low-score rate 0.40 and mean duration 0.54. Operational-quality features are noisy per seller, so clustering on them needs the threshold and possibly shrinkage (D-21, D-40).
- Late-window orders not yet delivered at a snapshot are missing from the outcome features, which biases the most recent weeks toward fast deliveries (documented, not corrected).

---

## 4. Data preparation and reconciliation (Task 2)

- Raw CSVs are loaded read-only; identifiers and postal prefixes are strings (23,995 customer prefixes start with 0 and keep it). Fingerprints before and after the notebook and `python -m src.features.dataset`: unchanged.
- **Aggregate before joining:** items, payments and reviews are reduced to one row per order; geolocation to one centroid per prefix (median coordinates of points inside a mainland-Brazil box; Fernando de Noronha prefix 53990 kept). All joins start from the orders table and are left joins; the number of rows and `order_id` uniqueness are asserted.
- **Reconciliation (asserted in `validate_order_table`, tested):** 99,441 orders; item rows 112,650 (sum of `n_items`); price sum 13,591,643.70 and freight sum 2,251,909.54 match the raw items; payment rows 103,886 and payment value sum match; review rows 99,224 match; `n_sellers <= n_items`; every distance lies in [0, 6000] km (observed 0 to 3,579 km, median 432 km). 112,095 of 112,650 item rows have a distance.
- **Multi-seller orders (1,278):** `n_sellers`, primary item = highest price (ties: lowest item id), `distance_primary_km` and `distance_max_km`; outcomes of multi-seller orders are never attributed to a single seller in history features (D-18).
- **Retrospective fields are kept apart from inputs:** features, targets, outcomes and meta are four separate tables (section 14), and the schema lists every identifier, target, outcome and review column as prohibited for inputs (tested).

---

## 5. Feature inventory (Task 3)

Each feature is registered with its **kind**, the stage at which it becomes known and a **status**: `default` (in the default candidate set), `regime` (depends on a regime that changed; off by default), `caution` (known unresolved issue; off by default), `optional` (available but off by default).

### 5.1 Counts

| Use case | default: numeric | categorical | binary | default total | default if predicting at purchase | all registered | log1p candidates |
|---|---|---|---|---|---|---|---|
| delivery_duration | 20 | 5 | 8 | 33 | 29 | 51 | 14 |
| late_delivery | 20 | 5 | 8 | 33 | 29 | 51 | 14 |
| dissatisfaction_early | 20 | 5 | 8 | 33 | 29 | 51 | 14 |
| dissatisfaction_post_delivery | 23 | 5 | 9 | 37 | 33 | 55 | 16 |

`default if predicting at purchase` drops four approval-stage inputs (`approval_lag_h`, `payment_type_first`, `max_installments`, `uses_voucher`); every default set otherwise assumes the proposed approval boundary (D-03). History features are cut at the purchase timestamp and are legal under both settings.

### 5.2 Registry

| Feature | Kind | Known at | Status | log1p candidate | Note |
|---|---|---|---|---|---|
| `price_total` | numeric | purchase | default | yes | sum of item prices |
| `freight_total` | numeric | purchase | default | yes | sum of item freight values |
| `freight_to_price` | numeric | purchase | default | yes | freight_total / price_total |
| `n_items` | numeric | purchase | default | yes |  |
| `n_products` | numeric | purchase | default | yes | unique products |
| `n_categories` | numeric | purchase | optional |  | unique categories; 99.2% equal to 1 and tied to n_products (near-constant check) |
| `n_sellers` | numeric | purchase | caution |  | unique sellers; multi-seller paradox unresolved (D-18) |
| `multi_seller` | binary | purchase | caution |  | n_sellers > 1 (D-18) |
| `weight_total_g` | numeric | purchase | default | yes | sum of known item weights; 0 g treated as missing |
| `volume_total_cm3` | numeric | purchase | default | yes |  |
| `longest_side_max_cm` | numeric | purchase | default | yes |  |
| `weight_incomplete` | binary | purchase | default |  | 1 if any item weight is missing |
| `category_primary` | categorical | purchase | default |  | English category of the primary item; 'unknown' kept (D-13) |
| `weight_max_g` | numeric | purchase | optional | yes | heaviest single item; redundant with weight_total_g |
| `photos_mean` | numeric | purchase | optional |  | catalogue snapshot; timing unverified |
| `desc_len_mean` | numeric | purchase | optional |  | catalogue snapshot; timing unverified |
| `shipping_limit_days` | numeric | purchase | optional |  | seller shipping deadline minus purchase; timing assumed |
| `payment_type_first` | categorical | approval | default |  | first payment method |
| `max_installments` | numeric | approval | default | yes |  |
| `uses_voucher` | binary | approval | default |  |  |
| `n_payments` | numeric | approval | optional | yes |  |
| `customer_state` | categorical | purchase | default |  |  |
| `seller_state_primary` | categorical | purchase | default |  |  |
| `same_state` | binary | purchase | default |  | customer state == primary seller state |
| `distance_primary_km` | numeric | purchase | default | yes | haversine between prefix centroids (D-17) |
| `distance_max_km` | numeric | purchase | optional | yes | farthest seller of a multi-seller order |
| `distance_missing` | binary | purchase | default |  | 1 if the primary distance could not be computed |
| `customer_coord_missing` | binary | purchase | optional |  | component of distance_missing |
| `seller_coord_missing_primary` | binary | purchase | optional |  | component of distance_missing |
| `customer_lat` | numeric | purchase | optional |  | prefix centroid; for tree experiments |
| `customer_lng` | numeric | purchase | optional |  |  |
| `seller_lat_primary` | numeric | purchase | optional |  |  |
| `seller_lng_primary` | numeric | purchase | optional |  |  |
| `purchase_weekday` | categorical | purchase | default |  | Mon..Sun; weak effect (Phase 2) |
| `purchase_hour` | numeric | purchase | default |  | 0..23; weak effect (Phase 2) |
| `approval_lag_h` | numeric | approval | default | yes | approval minus purchase; legal only if predicting at approval (D-03) |
| `promised_days` | numeric | purchase | regime |  | promised window; changed around 2018-05-23 (D-26); availability to confirm |
| `hist_seller_mean_days` | numeric | history | default | yes | mean delivery days of the seller's earlier delivered single-seller orders |
| `hist_seller_late_rate` | numeric | history | default |  | late rate of the seller's earlier delivered orders |
| `hist_seller_low_rate` | numeric | history | default |  | poor-review rate of the seller's earlier answered reviews |
| `hist_seller_n_prior` | numeric | history | default | yes | fewest prior DELIVERED single-seller orders (outcomes observed) among the order's sellers |
| `hist_seller_orders_placed` | numeric | history | default | yes | orders already PLACED with the seller (fewest among the order's sellers); known at purchase, no maturity needed |
| `hist_seller_delivery_missing` | binary | history | default |  | 1 if some seller lacks the minimum delivery history |
| `hist_seller_review_missing` | binary | history | default |  | 1 if some seller lacks the minimum review history |
| `hist_seller_mean_days_max` | numeric | history | optional | yes | worst seller of a multi-seller order |
| `hist_seller_late_rate_max` | numeric | history | optional |  |  |
| `sys_trailing_late_rate` | numeric | history | default |  | late rate of ALL deliveries completed in the 14 days before purchase |
| `sys_trailing_log_days` | numeric | history | default |  | mean log1p(days) of those deliveries |
| `sys_missing` | binary | history | default |  |  |
| `state_trailing_late_rate` | numeric | history | default |  | same, for the customer's state over 28 days |
| `state_missing` | binary | history | default |  |  |
| `delivered_days` | numeric | delivery | default | yes | purchase-to-delivery days (= duration target) |
| `delivered_days_late` | numeric | delivery | default |  | calendar days after the promised date (negative = early) |
| `delivered_late` | binary | delivery | default |  | = late target |
| `delivered_transit_days` | numeric | delivery | default | yes | carrier to customer |

Notes on the registry:
- `promised_days` is **off by default** (status `regime`): its availability at prediction time is unconfirmed and it changed regime around 2018-05-23 (D-26). Adding it is `statuses=("default", "regime")`.
- `n_sellers` and `multi_seller` are **off by default** (`caution`): multi-seller orders look faster and on time yet have 48.9% low scores in Phase 2 (D-18).
- Geographic features follow Phase 2 (prefix centroids, haversine, missing-distance flag). `customer_coord_missing` is scoped to orders that have items, so its count equals the customers actually used (the old definition also fired for every order without items).
- `hist_seller_n_prior` counts earlier **delivered** single-seller orders (the denominator of the history rates); `hist_seller_orders_placed` counts earlier **placed** orders (all statuses), known at purchase with no maturity rule. This is the brief's "seller historical order volume". They correlate 0.99, so linear models keep `hist_seller_n_prior` only.
- Weekday and hour are kept as weak candidates (Phase 2: eta-squared 0.008 and 0.0006; weekday-vs-late and hour-vs-late did not survive the Bonferroni threshold). Raw calendar month and any time index are **not** features (D-25).
- Promised-window regime: `promise_regime` (before/after 2018-05-23) lives in `order_meta` for evaluation reporting only, never as an input.

### 5.3 Point-in-time history (leakage control)

- **Rule:** a feature for an order uses only outcomes observed **strictly before its purchase timestamp** (delivery outcome: delivery date; review outcome: answer date; ties excluded by `searchsorted(side="left")`). The purchase cut-off is valid whichever prediction time is approved later.
- **Seller features:** mean duration, late rate and poor-review rate of the seller's earlier outcomes, plus counts. Pools use single-seller delivered orders only. Each seller of an order is looked up separately; an order's value is the mean (and, for two optional columns, the max) over its sellers, and is available only if **every** seller has the minimum history.
- **Minimum history:** 5 earlier outcomes per seller (D-22). Below it the value is NaN, `hist_seller_delivery_missing` / `hist_seller_review_missing` is 1, and the fallback is the **training-fold median** applied by the pipeline. No statistic learned from data is stored in the feature table. Shrinkage toward a prior is not applied (open).
- **System and state windows:** late rate and mean log duration of all deliveries completed in the trailing 14 days (>= 50 deliveries), and the customer state's late rate over 28 days (>= 30 deliveries). Window lengths and counts are defaults to be tuned on validation folds only, never on the reserved window.
- **Coverage in the development window:** seller delivery history 83.2%, seller review history 82.3%, system window 99.4%, state window 94.8% of orders; coverage grows from 0% in 2016 to about 87% by mid-2017.
- **Reserved-window rows** receive as-of features that use outcomes observed earlier inside the reserved window (a deterministic lookup, nothing fitted; it mirrors production). A stricter alternative, `HistoryConfig(freeze_history_at=2018-06-01)`, uses no outcome observed on or after the freeze date even for later rows (tested). Which to use is open (D-32).

---

## 6. Missing values (Task 4)

Development delivery population (77,826 orders). Targets are never imputed. Imputation statistics are learned **only** inside the pipeline on the training rows: median for numeric, most-frequent for binary, the constant `unknown` for categorical.

| Feature | Missing (dev) | % | Reason | Treatment | Indicator useful? |
|---|---|---|---|---|---|
| `hist_seller_low_rate` | 12964 | 16.66 | structural: fewer than 5 earlier answered reviews | training-median imputation | yes: hist_seller_review_missing |
| `hist_seller_late_rate_max` | 12238 | 15.72 | structural: same | training-median imputation | covered by hist_seller_delivery_missing |
| `hist_seller_mean_days_max` | 12238 | 15.72 | structural: same | training-median imputation | covered by hist_seller_delivery_missing |
| `hist_seller_mean_days` | 12238 | 15.72 | structural: seller has fewer than 5 earlier delivered orders at purchase time | training-median imputation | yes: hist_seller_delivery_missing |
| `hist_seller_late_rate` | 12238 | 15.72 | structural: same | training-median imputation | yes: hist_seller_delivery_missing |
| `state_trailing_late_rate` | 3941 | 5.06 | structural: fewer than 30 deliveries in the customer state in 28 days | training-median imputation | yes: state_missing |
| `photos_mean` | 1245 | 1.6 | products without catalogue photo/description data (610 products) | training-median imputation (optional feature) | no: optional feature, not used by default |
| `desc_len_mean` | 1245 | 1.6 | same as photos_mean | training-median imputation (optional feature) | no: optional feature, not used by default |
| `sys_trailing_log_days` | 443 | 0.57 | same | training-median imputation | yes: sys_missing |
| `sys_trailing_late_rate` | 443 | 0.57 | structural: fewer than 50 deliveries in the trailing 14 days (start of the data) | training-median imputation | yes: sys_missing |
| `distance_primary_km` | 398 | 0.51 | customer or seller postal prefix has no valid centroid (D-17) | training-median imputation | yes: distance_missing |
| `distance_max_km` | 398 | 0.51 | same as distance_primary_km | training-median imputation | covered by distance_missing |
| `customer_lng` | 210 | 0.27 | same | training-median imputation | covered by customer_coord_missing |
| `customer_lat` | 210 | 0.27 | customer prefix has no valid centroid | training-median imputation | yes: customer_coord_missing (optional) |
| `seller_lat_primary` | 189 | 0.24 | seller prefix has no valid centroid | training-median imputation | yes: seller_coord_missing_primary (optional) |
| `seller_lng_primary` | 189 | 0.24 | same | training-median imputation | covered by seller_coord_missing_primary |
| `weight_total_g` | 16 | 0.02 | catalogue weight missing or 0 g (physically impossible, treated as missing) | training-median imputation | yes: weight_incomplete (kept by design although rare) |
| `volume_total_cm3` | 16 | 0.02 | catalogue dimensions missing | training-median imputation | yes: weight_incomplete (same products) |
| `weight_max_g` | 16 | 0.02 | catalogue weight missing | training-median imputation | covered by weight_incomplete |
| `longest_side_max_cm` | 16 | 0.02 | catalogue dimensions missing | training-median imputation | covered by weight_incomplete |
| `n_payments` | 1 | 0.0 | order without a payment row (1 order) | training-median imputation | no: 1 order |
| `max_installments` | 1 | 0.0 | order without a payment row (1 order) | training-median imputation | no: 1 order |
| `payment_type_first` | 1 | 0.0 | order without a payment row (1 order) | explicit 'unknown' category | implicit: the 'unknown' level |

All other candidate features have no missing values in the development window. Every feature with missing values has a documented reason (asserted in the notebook). `weight_incomplete` (16 development positives, 99.98% zero) stays a default input although near-constant: it is a missingness indicator that accompanies imputed weights by design, unlike `n_categories` (99.2% equal to 1 and tied to `n_products`), which was moved to `optional` after the near-constant check.

---

## 7. Outliers (Task 4)

- **Flagged, not removed.** Tukey-fence counts describe the tails (price: 7.96% above the fence, freight 9.66%, weight 14.11%, distance 7.95%, approval lag 9.78%); none of these are errors. Rows removed or invalidated because of outliers: **0**.
- **Valid extreme outcomes are preserved:** 292 durations above 60 days and 63 above 100 days (max 209.6) are real, mostly late deliveries.
- **Rows excluded by documented business rules** (not statistics): 41 development orders (14 without approval, 27 delivered before approval), listed in section 3.1.
- **Other timestamp inconsistencies inside the development delivery population (flagged and kept, D-09; notebook section 2):** carrier pickup before approval 551 orders (0.71%); delivery before the carrier pickup 23 (0.03%); delivery at or before purchase 0; review answered before delivery 4,286 (5.51%, relevant to the dissatisfaction stage, D-30). **Carrier-before-approval matters for the approval boundary:** on those rows the recorded approval comes after the pickup and the median approval lag is 53.5 h (p90 120 h) against 0.33 h (p90 34 h) for all other rows, so `approval_lag_h` and the approval-time boundary (D-03) are probably unreliable there. The rows are kept, the flag is stored in `order_outcomes`, and a sensitivity check is left for Phase 4.
- **Data quirks noted:** `shipping_limit_days` has a maximum of about 1,050 days in the delivery population (99.9th percentile 37 days; optional feature, no treatment applied); `n_payments` reaches 26.
- **Capping and robust scaling are experimental alternatives**: the notebook shows a training-fold p99 cap for `price_total` (fold 4) without touching any target; nothing is capped in the saved tables. Held-out targets are never altered.

---

## 8. Encoding, scaling and transformations (Task 5)

- **Categorical (one-hot):** `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.002, sparse_output=False)`; missing values become the explicit level `unknown` first. Rare-category grouping is learned from the **training rows only**: in fold 4, `category_primary` goes from 72 training levels to 41 columns and `customer_state` from 27 to 24 (AC, AM, AP, RR grouped). A category never seen in training (for example state `ZZ`) activates the infrequent column instead of failing. Identifiers (orders, customers, sellers, postal prefixes) are not inputs.
- **Scaling:** `StandardScaler` (default) for linear and distance-based pipelines, `RobustScaler` as a parameter, **no scaling** for tree pipelines. Fitted on the training fold; the notebook shows validation means are not re-centred (for example `weight_total_g` validation mean -0.029).
- **log1p candidates (14 numeric features):** skewness before and after, development window:

| Feature | skew raw | skew log1p |
|---|---|---|
| `price_total` | 10.09 | 0.28 |
| `freight_total` | 8.08 | 0.34 |
| `freight_to_price` | 10.95 | 1.95 |
| `n_items` | 7.82 | 3.95 |
| `n_products` | 7.7 | 6.13 |
| `weight_total_g` | 6.61 | 0.44 |
| `volume_total_cm3` | 7.37 | 0.04 |
| `longest_side_max_cm` | 1.54 | 0.54 |
| `max_installments` | 1.59 | 0.79 |
| `distance_primary_km` | 1.65 | -1.08 |
| `approval_lag_h` | 4.52 | 0.98 |
| `hist_seller_mean_days` | 0.97 | -0.19 |
| `hist_seller_n_prior` | 2.6 | -0.27 |
| `hist_seller_orders_placed` | 2.51 | -0.27 |

  The target `target_days` has skew 3.79 raw and -0.02 after log1p; the round trip `expm1(log1p(y))` is exact to 8.5e-14. **A lower skew does not prove a transform helps** (D-20 stays PROPOSED); the choice is decided by validated comparison in days in Phase 4. `log_mode` is `replace` (default), `both` (keep the original plus a log copy) or `none`; `log_target_regressor` is an unfitted `TransformedTargetRegressor(log1p / expm1)` for the raw-vs-log target comparison. `n_items` (3.95) and `n_products` (6.13) stay skewed after log1p, which is expected for small integer counts.

---

## 9. Multicollinearity and redundancy (Task 6)

Computed on the development rows of each use-case population. VIF uses **auxiliary regressions** (each numeric/binary column regressed on the others, with an intercept) after median imputation and log1p on the log candidates; categorical dummies are excluded to keep the design non-redundant. The values were cross-checked against the inverse correlation matrix (maximum difference 2.5e-12) and the function is unit-tested on constant, collinear and perfectly collinear columns.

**Pairs with |Spearman rho| >= 0.7 (delivery design):**

| Feature A | Feature B | Spearman rho |
|---|---|---|
| `hist_seller_n_prior` | `hist_seller_orders_placed` | 0.992 |
| `hist_seller_delivery_missing` | `hist_seller_review_missing` | 0.963 |
| `volume_total_cm3` | `longest_side_max_cm` | 0.813 |
| `price_total` | `freight_to_price` | -0.797 |
| `weight_total_g` | `volume_total_cm3` | 0.783 |
| `distance_primary_km` | `same_state` | -0.753 |
| `sys_trailing_late_rate` | `sys_trailing_log_days` | 0.72 |
| `sys_trailing_late_rate` | `state_trailing_late_rate` | 0.714 |

**Highest VIF, default delivery design (28 numeric/binary columns):**

| Feature | VIF |
|---|---|
| `hist_seller_n_prior` | 41.87 |
| `hist_seller_orders_placed` | 38.87 |
| `hist_seller_review_missing` | 14.36 |
| `hist_seller_delivery_missing` | 14.05 |
| `price_total` | 7.02 |
| `freight_to_price` | 5.48 |
| `freight_total` | 4.39 |
| `volume_total_cm3` | 3.97 |

**Three designs, before and after the proposed linear subset:**

| Design | Columns | Max VIF (default) | Highest | Columns after linear subset | Max VIF after | Highest after |
|---|---|---|---|---|---|---|
| delivery_duration | 28 | 41.9 | hist_seller_n_prior | 24 | 3.18 | weight_total_g |
| dissatisfaction_early | 28 | 41.9 | hist_seller_n_prior | 24 | 3.18 | weight_total_g |
| dissatisfaction_post_delivery | 32 | 42.9 | hist_seller_n_prior | 27 | 3.19 | weight_total_g |

- **Near-constant columns (top value >= 98%):** `weight_incomplete` (99.98%), `distance_missing` (99.49%), `sys_missing` (99.43%) - all missingness indicators. No column is constant.
- **Proposed linear/distance subset** (PROPOSED; trees keep the full default set): drop `freight_to_price` (a ratio of two included columns, rho -0.80 with `price_total`), `longest_side_max_cm` (rho 0.81 with volume), `hist_seller_orders_placed` (rho 0.99 with `hist_seller_n_prior`, kept because it is the rates' denominator) and one of the two missing-history flags (rho 0.96). The flag kept is the one paired with the use case's own history target: `hist_seller_delivery_missing` for the delivery use cases, `hist_seller_review_missing` for the dissatisfaction use cases. For the post-delivery design `delivered_transit_days` is also dropped (rho 0.89 with `delivered_days`, a component of it).
- High VIF affects the **interpretation of linear coefficients**, not tree predictions. Nothing is removed from the saved feature table. Model-dependent selection (Lasso, RFE, importances) is deferred to the modelling phases, and Phase 2's finding stands that weakly correlated features (weight, price) are not discarded on correlation alone.

---

## 10. Chronological splitting and validation (Task 7)

- **Windows (D-16, unchanged by this phase; kept fixed even though the promise regime differs):** development = purchases before 2018-06-01 (80,450 orders); reserved test = 2018-06-01 to 2018-08-31 (18,971); immature tail = after 2018-08-31 (20).
- **Expanding-window folds (PROPOSED, D-36), ordered by purchase time:** five folds with two-month validation windows starting 2017-08, 2017-10, 2017-12, 2018-02 and 2018-04 (the last ends 2018-05-31). They cover the November 2017 peak, the Feb-Mar 2018 spike and the 2018-05-23 promise change. Earlier months are too thin to validate on (2016 has a few hundred orders).
- **Training rule with label maturity:** a row trains a fold only if its purchase **and** its label observation (delivery date, or review answer date) precede the validation start. Sorting by purchase date alone would let slow deliveries finish after the cut. An order cannot be on both sides of a fold (asserted in the module and in the tests); training sets are nested (expanding).
- **Prediction-time proxy:** folds are ordered by purchase time; history features are cut at purchase time, so every legal feature is observable before it.
- **Reserved test and immature rows never appear in any fold** (tested for every use case and fold). Fold counts below are actual:

**Delivery duration and late delivery (same population):**

| Fold | Validation window (purchase) | Training rows | Validation rows | Excluded from training: label not yet observed |
|---|---|---|---|---|
| fold1 | 2017-08-01 .. 2017-09-30 | 16545 | 8335 | 1510 |
| fold2 | 2017-10-01 .. 2017-11-30 | 24804 | 11766 | 1586 |
| fold3 | 2017-12-01 .. 2018-01-31 | 33968 | 12580 | 4188 |
| fold4 | 2018-02-01 .. 2018-03-31 | 47770 | 13558 | 2966 |
| fold5 | 2018-04-01 .. 2018-05-31 | 60442 | 13532 | 3852 |

**Dissatisfaction, early stage:**

| Fold | Validation window (purchase) | Training rows | Validation rows | Excluded from training: label not yet observed |
|---|---|---|---|---|
| fold1 | 2017-08-01 .. 2017-09-30 | 16017 | 8275 | 1902 |
| fold2 | 2017-10-01 .. 2017-11-30 | 24164 | 11683 | 2030 |
| fold3 | 2017-12-01 .. 2018-01-31 | 32996 | 12472 | 4881 |
| fold4 | 2018-02-01 .. 2018-03-31 | 46614 | 13455 | 3735 |
| fold5 | 2018-04-01 .. 2018-05-31 | 59834 | 13460 | 3970 |

**Dissatisfaction, post-delivery stage:**

| Fold | Validation window (purchase) | Training rows | Validation rows | Excluded from training: label not yet observed |
|---|---|---|---|---|
| fold1 | 2017-08-01 .. 2017-09-30 | 15612 | 8053 | 1829 |
| fold2 | 2017-10-01 .. 2017-11-30 | 23568 | 10883 | 1926 |
| fold3 | 2017-12-01 .. 2018-01-31 | 32150 | 11873 | 4227 |
| fold4 | 2018-02-01 .. 2018-03-31 | 44830 | 11732 | 3420 |
| fold5 | 2018-04-01 .. 2018-05-31 | 56793 | 12996 | 3189 |

- **Regimes are not averaged away:** fold 2 contains the November 2017 peak (late 12.4% in Phase 2), fold 4 the Feb-Mar spike (late 14.1% and 19.0%) and fold 5 the promise change of 2018-05-23; per-fold results should be reported, not only a mean.
- **Final training labels (open, D-37):** 75,388 of 77,826 development delivery labels are observed before 2018-06-01 (2,438 observed later), 74,601 of 77,264 for dissatisfaction (2,663 later), 70,552 of 72,978 for the post-delivery stage (2,426 later).
- **Metadata saved:** `split_definition.json` (rules and boundaries) and, per order, one membership column per use case and fold in `order_meta.parquet` (`delivery_duration__fold1` ... `dissatisfaction_post_delivery__fold5`, values `train` / `validation` / empty).
- **Seller segmentation** is evaluated separately from supervised folds: fit snapshot 2018-03-01, later-window stability by feature persistence (section 3.6); no labels, no test window.

---

## 11. Pipeline architecture (Task 8)

```
raw CSVs --load_raw--> order table (1 row / order) --derive_outcomes--> outcomes ----> targets + populations (+ meta, folds)
                              |                                                  \
                              +--> history features (as-of purchase) ------------> order_features.parquet  (inputs only)
data/processed/: order_features | order_targets | order_meta | order_outcomes | seller_profiles_* | split_definition.json | feature_schema.json

assemble_model_frame(use_case)  ->  X (inputs), y (target), meta   (population rows only; prohibited columns asserted absent)
fold_indices(meta, use_case, fold)  ->  train ids, validation ids
make_preprocessor(kind, input_columns(use_case))  ->  UNFITTED ColumnTransformer   (fit inside each fold's training rows only)
with_estimator(preprocessor, estimator) / log_target_regressor(estimator)  ->  future model pipelines (nothing trained here)
```

| Factory | Numeric | Binary | Categorical |
|---|---|---|---|
| `make_linear_preprocessor` | median imputer -> (log1p for candidates) -> `StandardScaler` (or `RobustScaler`) | most-frequent imputer | constant `unknown` -> one-hot (`infrequent_if_exist`, 0.2%) |
| `make_tree_preprocessor` | median imputer only (no log, no scaling) | most-frequent imputer | same |
| `make_distance_preprocessor` | same as linear; how strongly one-hot columns weigh in a distance is left to the clustering/KNN phase | same | same |

- `ColumnTransformer(remainder="drop")` with pandas output; the schema guard `check_schema` fixes column order and rejects missing or prohibited columns, and a fitted preprocessor rejects input with missing columns (tested) - the training schema is reproducible at inference.
- **Encoded width depends on the fitted fold** because rare-category grouping is learned per training set (linear pipeline, delivery design: 113, 112, 114, 116 and 117 output columns for folds 1-5; printed by the notebook, section 13). Each fitted preprocessor's schema (`describe_fitted`) must be saved with its model in the modelling phases.
- No global preprocessor is fitted on development plus test; no preprocessor is persisted in this phase.

---

## 12. Data leakage prevention measures

1. **Reserved window sealed:** features, tests and all notebook statistics use development rows; the test window gets counts only; no fold contains a reserved or immature row (tested).
2. **Targets, outcomes, review fields and identifiers are not inputs:** four separate tables; the schema's prohibited list is checked against every input list for every use case and every status combination (tested), and `assemble_model_frame` asserts it.
3. **Point-in-time history:** strictly earlier observed outcomes (tested synthetically, on the Phase 3 notes' worked example, at a tie, and on real data by perturbing all outcomes from 2018-06-01 and a single order's outcome).
4. **Multi-seller outcomes are never attributed to one seller** (tested: changing only multi-seller outcomes changes no seller history).
5. **Label maturity** in every fold (tested; the mutation that removes it fails 5 tests).
6. **Learned preprocessing only on training rows** (tested: imputation medians, scaler statistics and rare-category grouping come from the training rows; validation is not re-centred).
7. **Stage control:** delivery-stage fields exist only for the post-delivery dissatisfaction formulation, and `prediction_time="purchase"` removes the approval-stage inputs (both tested).
8. **Retrospective review information stays out of inputs;** only as-of review history (answered before purchase) is used.
9. **Dependency on the regime:** raw month and any time index are not features; `promised_days` is off by default.

**Disclosure:** during development a debugging print showed the mean of each target over the whole population of a use case, **including reserved-window rows**. It informed no decision, no later statistic uses reserved rows, and the values are deliberately not reproduced here. The Phase 3 notes PDF already states that earlier test-window previews and Phase 1 aggregate statistics were seen; this is one more such exposure and is recorded for transparency.

---

## 13. Tests and results

`python -m pytest` from the project root (needs `data/raw/*.csv`; about 30 seconds because the tables are rebuilt once per session): **65 passed, 0 failed** (also executed inside the notebook, section 15).

| File | Tests | What it checks |
|---|---|---|
| `test_order_level.py` | 9 | unique order-level rows; aggregates reconcile with the raw tables; Phase 2 facts reproduced; postal prefixes are strings with leading zeros; one centroid per prefix; haversine sanity; deterministic review selection with ties; raw files unchanged by loading; coordinate flags scoped to orders with items |
| `test_targets.py` | 13 | calendar-date late rule; undelivered orders unlabeled with a documented reason; development late rate 7.53%; positive fractional durations with extremes kept; inconsistent timestamps excluded; poor-review definition; no prohibited column in any input list; model frames separate inputs from targets; delivery-stage fields only in the post-delivery stage; promise and multi-seller features off by default; linear-subset drops; prediction-time switch; alternative population nesting |
| `test_history.py` | 11 | worked example (1/3 on Jan 10); future outcomes cannot change earlier features; tie at query time excluded; minimum history gives NaN; trailing window; real-data perturbation from 2018-06-01; one order's outcome never changes earlier features; every pooled outcome is observed after its own purchase; multi-seller outcomes not attributed; orders-placed counts only earlier purchases; frozen history ignores all outcomes from the freeze date |
| `test_splits.py` | 12 (parametrised over the four use cases) | chronological integrity, label maturity, disjoint and nested folds; no reserved or immature row in any fold; maturity actually removes rows; window counts; fold-index helper |
| `test_pipelines.py` | 14 | complete numeric output for all three factories; imputation and scaling fitted on training rows only; trees unscaled; unseen and missing categories; rare grouping from training counts; `log_mode`; safe log; schema guards; log-target wrapper; per-fold independence on real data; schema reproducible at inference |
| `test_diagnostics.py` | 6 | VIF on collinear/constant/perfectly collinear data and against the inverse correlation matrix; correlation pairs; near-constant; missingness report; outlier report flags without changing data; no log skew for negative features |

**Mutation checks (evidence that the tests can fail), re-run on the final code:** (1) flipping `side="left"` to `side="right"` in every as-of lookup makes 2 history tests fail (the tie test and the orders-placed test); (2) removing the label-maturity condition from the fold rule makes 5 tests in `test_splits.py` fail; (3) shifting every outcome observation time 400 days earlier makes 3 real-data history tests fail. All mutations were reverted (files verified identical to the delivered versions) and the suite is green. (The real-data perturbation test cannot detect a tie flip because ties are rare in this data; that is why the synthetic tie test exists.) Pytest runs with `filterwarnings = error`, so any pandas/sklearn warning would fail a test.

---

## 14. Files produced

| Path | Content |
|---|---|
| `src/data/`, `src/features/`, `src/preprocessing/` | modules listed in section 2 |
| `tests/` | `conftest.py` and five test files |
| `notebooks/03_feature_engineering.ipynb` | executed from a fresh kernel, outputs saved |
| `pyproject.toml` | pinned dependencies (numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, pyarrow 26.0.1, matplotlib 3.11.2, seaborn 0.13.2; dev: pytest 9.2.0, nbformat, nbconvert, ipykernel), pytest settings, package discovery for `src` only |
| `data/processed/order_features.parquet` | 99,441 rows x 52 columns (`order_id` + 51 registered inputs); no targets or outcomes |
| `data/processed/order_targets.parquet` | targets and alternative targets (NaN outside their populations) |
| `data/processed/order_meta.parquet` | split, purchase and approval time, status, promise regime, populations, exclusion reasons, label-observation times, fold memberships (evaluation metadata, not inputs) |
| `data/processed/order_outcomes.parquet` | retrospective delivery/review fields and quality flags (also the source of the delivery-stage dissatisfaction fields) |
| `data/processed/seller_profiles_*.parquet` | seller profiles at 2018-03-01 and 2018-06-01, and the later window |
| `data/processed/split_definition.json`, `feature_schema.json` | split rules and feature registry (written by `python -m src.features.dataset`) |
| `data/processed/phase3_facts.json` | numbers recorded by the notebook (written by the notebook only, not by the module) |

`data/processed/` is regenerable from the raw files (`python -m src.features.dataset`, about 12 seconds) and is listed in `.gitignore`, as are `*.egg-info/`. No trained-model artifact exists.

---

## 15. Limitations

- **Decisions D-03 and D-23 are still PROPOSED** and drive populations and defaults; the code supports both settings but the saved targets and populations assume approval-time prediction and the delivered-only early population.
- **Label censoring at the boundary** biases the last training months toward fast deliveries when only matured labels are used; using all labels uses outcomes observed during the reserved window.
- **Reserved-window base rate:** the promise regime changed on about 2018-05-23, so the reserved window will probably show a much lower late rate for policy reasons (the stored `promise_regime` lets evaluation report this); this phase deliberately did not look at it.
- **Seller history is noisy and sparse**: 16.8% of development orders lack seller history; rates from 5 outcomes are imprecise (half-width about 12 points) and no shrinkage is applied yet.
- **Multi-seller orders (1.2%)** are included but their delivery time may be measured oddly (Phase 2 paradox, unresolved); `n_sellers` stays off.
- **Catalogue snapshot fields** (`photos_mean`, `desc_len_mean`) and `shipping_limit_days` have unverified timing and are optional.
- **Distance is approximate** (prefix centroids; 398 development orders lack it and are flagged).
- **Approval timestamp reliability:** 551 delivered development orders have an approval recorded after the carrier pickup (section 7); `approval_lag_h` may be unreliable on them.
- **Fold-dependent encoded width** requires saving each fitted schema with its model.
- **No predictive evidence** is offered for any feature, subset or transformation: Phase 3 builds and checks the foundation; usefulness is measured in the modelling phases.

---

## 16. Counts that changed since earlier phases

| Quantity | Earlier | Now | Why |
|---|---|---|---|
| Delivered development orders | 77,867 (Phase 2) | 77,826 | 14 without approval, 27 delivered before approval (approval-time population rules) |
| Reviewed delivered development orders | 77,304 (Phase 2) | 77,264 | 40 of the 41 excluded orders had a review |
| Sellers with >= 30 delivered single-seller orders, development | 512 (Phase 2) | 498 | only deliveries observed before the 2018-06-01 snapshot count (verified by recomputing) |
| Customers without a coordinate centroid | 278 (Phase 1) | 279 | unchanged since Phase 2 (D-17: 4 prefixes lose their centroid when off-Brazil points are ignored) |
| `customer_coord_missing` | n/a | scoped to orders with items | the unscoped flag also fired for every order without items |

---

## 17. Unresolved decisions requiring your approval

1. **D-03 / D-27 - prediction boundary:** order approval (default) or purchase (`prediction_time="purchase"`, 29 default inputs). The 41 development orders excluded for approval reasons would be re-admitted at purchase time.
2. **D-30 / D-23 - dissatisfaction stage and population:** early (delivered orders only), early on all approved orders with a review (`pop_dissat_any_status`), or post-delivery. This is the largest open modelling-validity question (section 3.4).
3. **D-32 - history for reserved-window rows:** continue as-of through the window (production-like, current) or freeze at 2018-06-01.
4. **D-37 - final training labels:** all development labels, or only labels observed before 2018-06-01.
5. **D-38 - `promised_days`:** include it (regime-dependent, availability unconfirmed) or exclude it; and whether `n_sellers` may return once the multi-seller paradox is understood.
6. **D-36 - fold design:** two-month validation windows from 2017-08 (proposed); alternatives are longer windows or fewer folds.
7. **D-31 - history parameters:** minimum 5 outcomes, 14-day system window, 28-day state window, minimum counts 50 and 30 (tune on validation folds only); shrinkage toward an as-of prior is not implemented.
8. **D-39 - linear/distance subset** and **D-35 - rare-category threshold 0.2%**.
9. **D-40 / D-21 - seller threshold:** 30 delivered single-seller orders at a snapshot (498 / 375 / 229 sellers), or 10 with shrinkage; snapshot date 2018-03-01.
10. **D-20 - raw vs log target** remains a Phase 4 comparison.
11. Approval of the earlier PROPOSED items D-01..D-26 and P-01..P-09 is still outstanding; this phase depends on D-16 (window), D-03 and D-23 most.

---

## 18. Resuming (Phase 4 start)

1. `cd` to the project root; use the project `.venv` (Python 3.12). `data/raw/*.csv` must be present (it is not in git); to rebuild the environment elsewhere: `pip install -e ".[dev]"` (installs the pinned dependencies and the `src` package).
2. `python -m pytest` (65 tests, about 30 s) then `python -m src.features.dataset` (rebuilds `data/processed/`), or open `notebooks/03_feature_engineering.ipynb` and Restart & Run All (about 50 s).
3. Record your decisions in `docs/DECISIONS.md` (change PROPOSED to APPROVED with a date), starting with D-16, D-03 / D-27, D-23 / D-30, D-32, D-37.
4. In Phase 4, start from `assemble_model_frame("delivery_duration", tables)`, `fold_indices(...)`, `make_preprocessor("linear" | "tree", input_columns(...))`, `with_estimator(...)` and `log_target_regressor(...)`; never fit a preprocessor outside a training fold and never use the reserved window until the final evaluation.
