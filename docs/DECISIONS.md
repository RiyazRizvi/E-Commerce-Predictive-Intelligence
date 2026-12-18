# Decisions Log

**Legend:** `PROPOSED` = recommended by the analysis, awaiting owner approval. `APPROVED` = confirmed by the owner. **No decision below is approved yet.**
Evidence references point to `notebooks/01_data_understanding.ipynb` (section) and `docs/PHASE_1_FINDINGS.md`.

## Phase 0 baseline (from the Project Blueprint v1.0; proposed scope, not experimentally validated)

| Item | Status |
|---|---|
| Prediction timestamp: order approval, subject to field-availability verification | PROPOSED (blueprint) |
| MVP: delivery duration + delay risk, then poor-review prediction | PROPOSED (blueprint) |
| Customer vs seller segmentation chosen after repeat-purchase check | Open gate -> see D-07 |
| Anomaly detection only if a meaningful investigation workflow exists | Open gate -> see D-08 |
| Chronological validation, final test set untouched | PROPOSED (blueprint) |

## Phase 1 proposed decisions

| ID | Decision | Justification (evidence) | Status |
|---|---|---|---|
| D-01 | Delivery-duration population = `order_status == delivered` with a customer delivery timestamp (96,470 orders). Start with duration measured from **purchase** as the primary target and keep the approval-based duration as a comparison. | Purchase-based is complete for all 96,470; approval-based loses 14 rows (no approval) and has 61 negative values (approval after delivery). Approval-time prediction still makes the *features* approval-time. | PROPOSED |
| D-02 | Late delivery = `date(delivered) > date(estimated)`; undelivered orders are unlabeled (not on-time). | Estimates are stored at 00:00:00 for 100% of orders; the raw timestamp rule labels 1,292 same-day deliveries late (8.11% vs 6.77%). Scope stated by owner in the Phase 2 brief: calendar-date comparison is the preliminary definition; Formal approval still pending. | PROPOSED |
| D-03 | Prediction time = `order_approved_at`. Orders without it (160) are outside the approval-time population. | Matches the blueprint contract; 14 otherwise-eligible delivered orders would drop. Field availability at approval remains unverified for several features (see Findings section 9). | PROPOSED |
| D-04 | Dissatisfaction target is **not** chosen yet. Candidate: `score <= 2` (12.8% positive) with `score == 1` (9.8%) and `score <= 3` (21.1%) as sensitivity checks. Decide the prediction stage (at approval vs at/after delivery) first. | Lateness is by far the strongest signal (62.4% vs 9.3% low scores) but is unknown at approval; the stage changes which features are legal. Also: 5,126 reviews are dated before delivery, 93.2% of them on late orders (mean score 1.99 vs 4.28), i.e. the score may reflect the wait; relevant when choosing the stage and the review-selection rule. | PROPOSED (needs discussion) |
| D-05 | Reviews are reduced to one row per order before joining; default rule: latest review by answer timestamp, with count and min score kept as flags. | 547 orders have 2-3 reviews and scores disagree on 202; review_id is not a key. | PROPOSED |
| D-06 | Geolocation is reduced to one row per postal prefix (median lat/lng + row count) before any join; off-country points are flagged, not deleted; 53990 (Fernando de Noronha) is kept as valid. | Naive join creates 15,083,733 rows; 26.2% rows are duplicates; 42 rows are outside the mainland bounding box, 11 of which are a real island. | PROPOSED |
| D-07 | Prefer **seller** behavioural segmentation over customer RFM, restricted to sellers with a minimum history (threshold, e.g. >= 30 orders = 634 sellers, to be chosen later). | Customers: 3.12% repeat, 252 with >= 3 orders. Sellers: 1,271 with >= 10 orders, 1,845 active in >= 3 months. Scope stated by owner in the Phase 2 brief: seller segmentation is core, customer segmentation is not; the history threshold is still open (see D-21). Formal approval still pending. | PROPOSED |
| D-08 | Anomaly detection stays optional and exploratory; outputs are labelled "unusual", never "fraud". | No labels, no workflow; candidate rule counts exist (389 payment mismatches, 4,124 freight > price, 64 durations > 100 days, 10 high-late-rate sellers). Scope stated by owner in the Phase 2 brief: anomaly detection remains optional; Formal approval still pending. | PROPOSED |
| D-09 | Invalid or inconsistent records (1,359 carrier-before-approval, 23 delivery-before-carrier, 61 negative approval durations, etc.) are **flagged and kept** in Phase 1; any exclusion rule is decided in Phase 2/3 with its impact measured. | Instruction not to remove/impute; removal can bias targets (carrier-before-approval is a 1.4% pattern, not random noise). | PROPOSED |
| D-10 | Use chronological splits and add a target-maturity cutoff for the end of the extract. Candidate: exclude purchases after 2018-08 (only 20 orders after that; none delivered). This cutoff addresses *recent* orders only; it does **not** address the 1,107 stuck 'shipped' orders (see D-15). | Late rate drifts strongly by quarter (3.4% -> 12.9% -> 4.2%); orders after Aug 2018 have no outcomes. | PROPOSED |
| D-11 | All postal prefixes are strings (5 characters, zero padded). | 23,995 customer prefixes start with 0; integer typing drops 23,986 matches (99,163 -> 75,177). | PROPOSED |
| D-12 | Historical seller/customer/region aggregates must be point-in-time: use only orders whose **outcome was observed** before the prediction time. | Median share of a seller's lifetime delivered history visible at approval is 44%. | PROPOSED |
| D-13 | Product category translation: use English names where available; keep an explicit "unknown" level for the 610 products without category and for the 2 untranslated categories (24 item rows). | 1.42% of item rows have no category. | PROPOSED |
| D-15 | The 1,107 'shipped' orders without a delivery date are **not** treated as ordinary censoring and not silently dropped: report them as a separate undelivered group; decide later whether to exclude (documented, late rate biased down: 6.77% vs at most 7.83%) or model them as their own outcome. | Median age at extract end 283 days; 93.2% older than 90 days; present in every month 2017-12..2018-08. | PROPOSED |
| D-14 | Do not add new dependencies in Phase 1; pandas/numpy/matplotlib/seaborn only. | Keeps the learning surface small; blueprint says to introduce tools only as needed. | PROPOSED |

## Previously recorded in docs/DATA_DICTIONARY.md (before Phase 1 continued) - pending approval

These were written down earlier as "preliminary engineering decisions"; they are listed here so the project has a single log. None has been formally approved.

| ID | Decision | Notes from Phase 1 | Status |
|---|---|---|---|
| P-01 | Preserve the original (raw) datasets | Verified: SHA-256 of all 9 CSVs identical before/after the notebook run | PROPOSED (consistent with Phase 1 work) |
| P-02 | Convert timestamp columns to datetime | Done in memory only | PROPOSED |
| P-03 | Flag chronological inconsistencies | See D-09 | PROPOSED |
| P-04 | Do not blindly remove statistical outliers | See Findings section 5 / D-09 | PROPOSED |
| P-05 | Do not impute missing delivery target values | Structural missingness (canceled/shipped) | PROPOSED |
| P-06 | Initially use delivered orders with valid delivery timestamps for delivery modelling | Same as D-01 (96,470 orders) | PROPOSED |
| P-07 | Treat postal codes as categorical identifiers and preserve leading zeros | The **original customers cell loads zips as int** (leading zeros lost); new cells use strings (see D-11) | PROPOSED |
| P-08 | Use customer_unique_id for historical customer behaviour | Only 3.12% of 96,096 people are repeat customers | PROPOSED |
| P-09 | Deprioritize traditional RFM segmentation; investigate seller segmentation | Supported by Phase 1 numbers; see D-07 | PROPOSED |

## Owner directions received in the Phase 2 brief (scope statements, not formal approvals of D-xx items)

| Direction | How it is used |
|---|---|
| Four core use cases (duration, late risk, dissatisfaction, seller segmentation); anomaly detection stays optional; no new business scope or order-lifecycle workflows | Phase 2 covers only these; no anomaly work was done |
| Prediction timing is an internal modelling choice, finalised during feature engineering | Features are classified by when they become known (purchase / approval / after) instead of one fixed prediction time |
| Preliminary late target uses calendar-date comparison | Used as the working definition (D-02 remains PROPOSED until formally approved) |
| Keep a chronological final test period reserved from feature selection | Implemented as D-16 (window proposed by the assistant, awaiting approval) |
| Add SciPy or Statsmodels only if required | SciPy added, Statsmodels not (D-19) |

## Phase 2 proposed decisions

| ID | Decision | Justification (evidence) | Status |
|---|---|---|---|
| D-16 | Reserve purchases from **2018-06-01 to 2018-08-31** (18,971 orders) as the final chronological test window; use only earlier purchases (80,450 orders) for all EDA and feature decisions; exclude the 20 orders after 2018-08-31 as immature. | Needed to protect the test set (blueprint rule). Consequences: development contains the Feb-Mar 2018 spike; **the promised window was lengthened abruptly from about 2018-05-23 (median 20.3 -> 33.1 days; late 7.7% -> 0.6%), eight days before the window starts, so the test window probably has a low late base rate for policy reasons.** Alternatives to consider: move the window start, or evaluate the late model separately before/after the policy change. | PROPOSED (decide first: Phase 3 depends on it) |
| D-17 | Distance = haversine between **median prefix centroids**, ignoring geolocation points outside the Brazil bounding box except prefix 53990; missing coordinates give a missing distance plus a flag (no imputation). | Resolves the geolocation many-to-one hazard (D-06). 31 off-Brazil rows ignored; 279 customers (Phase 1 said 278: ignoring off-Brazil points leaves 4 prefixes with no valid centroid), 7 sellers and 490 orders-with-items lack a distance. Centroid distance is approximate. | PROPOSED |
| D-18 | Multi-seller orders (1,278): carry `n_sellers`; primary item = highest price (ties: lowest item id); `distance_primary` plus `distance_max`; seller outcome profiles use single-seller orders only. **Do not rely on `n_sellers` until its paradox is understood.** | Multi-seller orders look faster/on time (late 1.4% vs 7.6%) but have 48.9% low scores (vs 13.1%); a recorded-delivery-date artefact is plausible but unverified. | PROPOSED |
| D-19 | Add **SciPy 1.18.1** to the `.venv` for hypothesis tests (already installed); do not add Statsmodels; leave `pyproject.toml` unchanged until you decide how dependencies are tracked. | Chi-square, Mann-Whitney, Welch, Kruskal-Wallis, Box-Cox and Q-Q plots need it. This departs from D-14 (Phase 1: no new dependencies) because Phase 2 explicitly allowed it if required. A fresh environment will **not** reproduce the notebook until the dependency is recorded somewhere (`pyproject.toml` is empty). | IMPLEMENTED (installed), approval PENDING |
| D-20 | Analyse and (later) model delivery duration on the **log(1 + days)** scale or with a robust loss; report errors back on the day scale. Final choice belongs to Phase 4. | Skew 3.79 raw vs -0.02 after log1p; heteroscedasticity with distance. | PROPOSED |
| D-21 | Seller segmentation minimum history: start with **>= 30 delivered single-seller orders** (512 sellers, 82.9% of delivered orders); consider >= 10 (997 sellers, 93.8%) with shrinkage. | Late-rate half-width +/- 5.7 points at 30 orders vs +/- 9.1 at 10; persistence of late rate only 0.25. | PROPOSED |
| D-22 | Historical features are point-in-time: seller history needs >= 5 prior orders **already delivered** (reviews already answered for score features) before the purchase time; trailing system window starting at 14 days (to be tuned by validation, never on the test window). | Naive seller mean rho 0.33 vs 0.23 point-in-time (0.42 vs 0.17 for <= 10-order sellers). | PROPOSED |
| D-23 | Decide the dissatisfaction **stage** (early vs post-delivery) before selecting features; keep `score <= 2` as the working target with `== 1` and `<= 3` as sensitivity checks; use the latest review per order. | Early-known features separate weakly (0.54-0.59) while post-delivery variables reach 0.68-0.70; 85 label flips out of 77,304 between latest and first review. | PROPOSED |
| D-24 | Keep all development months, including Nov 2017 and Feb-Mar 2018; document the regime and evaluate sensitivity to it rather than deleting it. | Spike is broad, not a mix effect; deleting it would hide a real operating regime. | PROPOSED |
| D-25 | Do not use raw calendar month or a time index as a model feature; evaluate trailing system-state features instead. | Month V = 0.19 for late (it memorises regimes); only 20 months of history. | PROPOSED |
| D-26 | Treat the promised window as a regime-dependent quantity: keep the 23-31 May 2018 development orders but report late-rate results with and without them, record the policy change, and do not assume a constant promise rule in features or evaluation. | Promise median 20.3 -> 33.1 days from about 2018-05-23 while actual duration is unchanged; late 7.7% -> 0.6%. The cause is unknown. | PROPOSED |

## Approved decisions

_None yet._
