# Phase 1 Findings - Dataset Understanding and Validation

**Status:** investigation executed; conceptual review and final approval **pending** (owner).
**Evidence:** every number below comes from the executed cells of `notebooks/01_data_understanding.ipynb` (section numbers in brackets). Raw CSVs were fingerprinted (SHA-256) before and after the run and are unchanged.
**Not done by design:** no modelling, no permanent cleaning or imputation, no feature pipeline, no Phase 2 EDA.

---

## 1. Executive summary

- All nine datasets load cleanly; keys are well-behaved **except** geolocation (no key, 26% duplicate rows) and reviews (`review_id` is not unique).
- Foreign keys are clean: no orphan child rows in any relationship. The risks are *cardinality*, not missing links.
- **Delivery duration** is feasible: 96,470 delivered orders have a usable target. It is right-skewed (log-like), with a small number of invalid or extreme values.
- **Late delivery** is feasible but imbalanced: 6.77% late under a calendar-date rule (8.11% under the raw timestamp rule), and the rate swings strongly over time (3-4% in most quarters, 8.7% in 2017Q4, 12.9% in 2018Q1).
- **Customer dissatisfaction** is feasible: 12.8% of rated delivered orders score <= 2. Actual lateness is the strongest signal seen (62.4% low scores when late vs 9.3% on time) but is **not known at approval time**.
- **Segmentation:** customer segmentation is weak (3.12% repeat customers); seller segmentation is more supported (1,271 sellers with >= 10 orders) but extremely concentrated.
- **Anomaly detection** has candidate rule-based signals but no ground truth; treat as optional.
- Biggest design risks: **time-dependence** (needs chronological splitting), **missing outcomes** (1,107 stuck 'shipped' orders that bias the late rate downward, plus an almost empty tail after Aug 2018), **leakage through post-approval fields and through whole-period historical aggregates**, and **join multiplication**.

## 2. Important findings per dataset

| Dataset | Rows | Granularity | Key | Headline findings |
|---|---|---|---|---|
| Orders | 99,441 | order | order_id | Timestamps inconsistent in places (1,359 carrier-before-approval, 23 delivery-before-carrier); 2,965 missing delivery dates; extract effectively ends Aug 2018 |
| Customers | 99,441 | order-customer link | customer_id | 96,096 people; 3.12% repeat; 23,995 prefixes start with 0 (must stay strings) |
| Order items | 112,650 | item in order | (order_id, order_item_id) | 775 orders without items; 9,803 multi-item orders; 1,278 multi-seller orders |
| Products | 32,951 | product | product_id | 610 products with no category/text/photo data; 4 zero-weight; 2 missing weight |
| Sellers | 3,095 | seller | seller_id | 59.7% in SP; 18 noisy city strings |
| Payments | 103,886 | payment record | (order_id, payment_sequential) | 2,246 multi-method orders; 389 orders do not reconcile with items+freight |
| Reviews | 99,224 | review | none reliable | review_id duplicated 814x; 547 multi-review orders; 768 orders unreviewed; 5,127 reviews dated before delivery |
| Geolocation | 1,000,163 | coordinate sample | none | 19,015 prefixes; 26.2% exact duplicates; naive join -> 15.1 M rows; 42 off-country screen hits |
| Category translation | 71 | category | product_category_name | 2 used categories missing (24 item rows); BOM in header |

## 3. Verified relationships and cardinalities [Section 7]

| Relationship | Result |
|---|---|
| customers -> orders (customer_id) | one-to-one, 0 unmatched either side |
| orders -> order_items | one-to-many; 775 orders without items; 0 orphan items |
| products -> order_items | one-to-many; 0 unmatched either side |
| sellers -> order_items | one-to-many; 0 unmatched either side |
| orders -> payments | one-to-many (max 29); 1 delivered order without payment |
| orders -> reviews | one-to-many (max 3); 768 orders without a review |
| translation -> products | one-to-many; 2 categories (13 products) unmatched; 610 products have no category |
| zip prefix -> geolocation | one-to-many (max 1,146); **join explosion** |
| review_id <-> order_id | many-to-many |

**Join-multiplication evidence:** customers LEFT JOIN geolocation = 15,083,733 rows (vs 99,441). orders x items x payments x reviews = 119,143 rows; 12,947 orders are multiplied. Aggregating children to one row per order first keeps exactly 99,441 rows.

## 4. Data quality issues (flagged, nothing removed)

| Area | Issue | Count |
|---|---|---|
| Orders | delivered without delivery timestamp | 8 |
| Orders | canceled with delivery timestamp | 6 |
| Orders | carrier timestamp before approval | 1,359 |
| Orders | delivery before carrier handoff | 23 |
| Delivery target | approval after delivery (negative approval->delivery) | 61 |
| Delivery target | delivered but no approval timestamp | 14 |
| Delivery target | duration > 60 days / > 100 days | 306 / 64 |
| Items | shipping_limit_date before approval | 127 |
| Items | freight greater than price | 4,124 |
| Products | no category/name/description/photos | 610 |
| Products | zero weight / missing weight | 4 / 2 |
| Category | categories missing from translation | 2 (24 item rows) |
| Payments | payment_value == 0 | 9 |
| Payments | not reconciling with items+freight (paid more / less) | 297 / 92 |
| Payments | non-contiguous payment_sequential | 80 |
| Reviews | review_id attached to multiple orders | 789 |
| Reviews | multi-review orders (scores disagree on 202) | 547 |
| Reviews | dated before purchase (calendar dates) | 64 |
| Geolocation | exact duplicate rows | 261,831 |
| Geolocation | prefixes with state disagreement / multiple city spellings | 8 / 8,556 |
| Geolocation | rows outside mainland bounding box (26 north of Brazil, 11 Fernando de Noronha = valid, 5 south of the box at lat < -34, Argentina-like) | 42 |
| Geolocation | customer / seller rows without coordinates | 278 / 7 |
| Sellers | noisy city strings | 18 |

## 5. Interesting statistical observations

- Purchase-to-delivery duration: median 10.2 days, 95th pct 29.3, 99th pct 46.1, max 210; skew 3.83 on the raw scale but 0.04 after log1p.
- Promised window (estimate minus purchase) median 23.2 days, so most orders arrive about 12 days **earlier** than promised (median days_late = -12). Using the promise as a duration predictor is off by 12.7 days on average; a constant median would be off by 6.1 days. (Only a yardstick for later phases - no model was trained.)
- Approval lag: median 0.34 h but 17.5% of orders are approved more than 24 h after purchase (99th pct 90 h).
- Late rate by purchase quarter: 2017Q1-Q3 ~3.4-3.9%; 2017Q4 8.7%; **2018Q1 12.9%**; 2018Q2 4.2%; 2018Q3 4.8%.
- Late orders carry far worse ratings: mean 2.27 vs 4.29 (on time); the score falls steadily with days late (1-3 days late: 3.29, 4-7: 2.10, >7: 1.70).
- **Reviews dated before delivery (5,127; 5,126 matched to delivered-with-timestamp orders) are not random errors:** 93.2% of them belong to late orders (4,777 of 5,126) and their mean score is 1.99 vs 4.28 for reviews dated on/after delivery. Customers evidently reviewed *while waiting*. This is target-design information (the score can reflect the wait, not the product), not a defect to delete.
- Seller concentration: median seller handled 6 orders; the top 10% of sellers handle 68.4% of orders; the top 1% handle 26.2%.
- Customers: only 252 of 96,096 people have 3 or more orders.
- Weight is heavily skewed (median 700 g, 99th pct 22.5 kg).

## 6. Preliminary ML use-case feasibility [Section 8]

| Use case | Eligible population | Feasibility | Main concerns |
|---|---|---|---|
| Delivery duration (regression) | 96,470 delivered orders with delivery timestamp (96,456 with approval timestamp) | **Good** | skewed target, 61 negative / 14 missing-approval cases, extreme tail, temporal drift, start-of-clock choice |
| Late delivery (classification) | same 96,470 | **Good, imbalanced** (1:13.8) | definition (date vs timestamp), 1,107 'shipped' orders that never received a delivery date (not simple censoring; see 11.2), temporal drift in base rate |
| Dissatisfaction (classification) | 95,824 delivered orders with a review (646 delivered unreviewed) | **Feasible** | target choice, multi-review orders, stage (what is known when), non-response bias, 5,126 reviews written before delivery (93% of them on late orders) |
| Segmentation | sellers: 1,271 with >= 10 orders, 634 with >= 30; customers: 2,997 repeat | **Sellers more feasible than customers** | heavy concentration, short histories, no ground truth |
| Anomaly detection | various rule-based candidates | **Optional / exploratory** | no labels, no investigation workflow; unusual != fraud |

**Seller vs customer segmentation:** 41.1% of sellers have >= 10 orders and 1,845 sellers are active in >= 3 distinct months, whereas only 3.12% of customers ever reorder (252 have >= 3 orders). Seller segmentation has a defensible volume of repeat observations; customer RFM does not. Seller segmentation would still need to use point-in-time features if its outputs ever feed a predictive model.

## 7. Potential target definitions (proposed, none final)

**Delivery duration**
- A: days from `order_purchase_timestamp` to `order_delivered_customer_date` (complete for all 96,470; 14 more than approval-based).
- B: days from `order_approved_at` to delivery (matches the approval prediction time; 14 missing, 61 negative).
- Modelling scale (raw vs log) is a later decision; log makes the distribution close to symmetric.

**Late delivery**
- Proposed: `late = date(delivered) > date(estimated)`; 6,534 late of 96,470 (6.77%). The raw-timestamp rule would add 1,292 orders delivered on the promised day after midnight (8.11%).
- Assumptions: the estimate is a calendar-day promise; undelivered orders are unlabeled, not on-time.

**Dissatisfaction** (rates among 95,824 reviewed delivered orders, latest review per order)

| Definition | Positive rate |
|---|---|
| score == 1 | 9.76% |
| score <= 2 | 12.81% |
| score <= 3 | 21.07% |
| score != 5 | 40.78% |

Also open: latest vs first vs minimum review for multi-review orders, and whether a prediction stage other than approval is intended.

## 8. Potential feature candidates (not a feature pipeline)

- Order: purchase hour/day/month, approval lag (if approval is the prediction time, lag is known), promised window length (if estimate is known at approval).
- Basket: n_items, n_sellers, n_products, price total, freight total, freight/price ratio.
- Product: category (73 levels - grouping needed), weight, volume, photo count, description length, missing-listing flag.
- Geography: customer state, seller state, same-state flag, customer-seller distance from prefix centroids, customer/seller prefix coverage flag.
- Payments (availability uncertain): payment type, instalments, multi-method flag.
- Point-in-time history: seller recent late rate / volume / mean review score; regional recent delivery performance.

## 9. Data leakage risks [Section 9]

Prediction time = `order_approved_at` (proposed).

| Class | Fields |
|---|---|
| **Available at prediction time** | purchase timestamp, approval timestamp, customer and seller location, static product attributes (as snapshot) |
| **Uncertain (needs justification before use)** | estimated delivery date (likely shown at checkout), item price/freight/basket, shipping_limit_date (127 rows before approval), payment type/instalments/value |
| **After prediction time (never for delivery models)** | order_status (final), carrier handoff date, delivered-customer date, all review fields |
| **Targets (never inputs)** | delivered-customer date -> duration/late; review_score -> dissatisfaction |
| **Needs point-in-time calculation** | any seller/customer/region aggregate (late rate, average score, volume) |
| **Stage-dependent** | actual lateness for dissatisfaction: valid only for a model run at or after delivery |

Evidence for the aggregate risk: for sellers with >= 30 delivered orders, at an order's approval time the median share of the seller's *entire* delivered history that had already completed is only **44%** (IQR 20-70%). A whole-period seller aggregate would therefore leak the remaining outcomes. Filter by when the outcome was **observed** (delivery date before the prediction time), not by purchase date.

Other leakage-related facts: 1,359 carrier dates precede approval; 17.5% of approvals are more than 24 h after purchase; 80 orders have non-contiguous payment sequences (payments may have been altered later); products/sellers/customers are snapshots without history.

## 10. Recommended preprocessing strategies (proposed)

1. Preserve raw files; build derived tables in `data/interim` / `data/processed` only after approval.
2. Read postal prefixes as strings, never integers.
3. Aggregate every child table to one row per order before joining; aggregate geolocation to one row per prefix (median coordinate, row count as a quality flag).
4. Keep problematic rows with **flags** (e.g. carrier-before-approval, negative approval duration, no approval timestamp, off-country coordinates) rather than deleting or imputing.
5. Define eligible populations explicitly per use case (e.g. delivered + delivery timestamp + approval timestamp for approval-time models).
6. Split chronologically; apply a target-maturity cutoff (see questions).
7. Treat missing product listing data as its own category/flag.
8. Use a "latest review per order" rule only after the dissatisfaction target is approved.

## 11. Unresolved questions

1. **Extract end and maturity.** Purchases end 2018-10-17, but only 20 orders fall in Sept-Oct 2018 (none delivered) and reviews end 2018-08-31. What cutoff defines a "mature" order? (Months 2018-03 to 2018-08 look complete: 97.1-98.8% of orders have a delivery date.)
2. **What are the 1,107 'shipped' orders with no delivery date?** They are **not** mainly end-of-extract censoring: median age at extract end is 283 days, 93.2% (1,032) are older than 90 days and they are spread over every month from 2017-12 to 2018-08 (43-133 per month). They look like orders that were stuck, lost or never logged as delivered. Excluding them biases the late rate **downward** (6.77% among delivered; 7.83% if all counted as late - a sensitivity bound), and a maturity cutoff does not remove this bias. Decide: exclude and document, or model as a separate 'undelivered' outcome.
3. Is the estimated delivery date actually visible to the customer at approval time?
4. Is cart content (items, price, freight) final at approval? Were the 127 early `shipping_limit_date` values set at checkout?
5. Which timestamp starts the duration clock (purchase or approval)?
6. Why does 2018Q1 show 12.9% late - a real operational event (e.g. seasonal/strike effects) or an artifact? (Not investigated: this belongs to Phase 2.)
7. How to attribute multi-seller orders (1,278) to a seller?
8. Which 'not defined' / zero-value payments are errors vs legitimate (all 3 not_defined are canceled orders)?
9. Are the 5 geolocation points south of the bounding box (lat < -34, Argentina-like) and the 26 northern points typos? Do they affect any customer/seller prefix used in orders?

## 12. Decisions requiring approval

See `docs/DECISIONS.md` (all items are *proposed*, none approved):

- D-01 delivery target clock and eligible population
- D-02 late-delivery definition (calendar-date rule)
- D-03 prediction time
- D-04 dissatisfaction target and stage
- D-05 review aggregation to one row per order
- D-06 geolocation aggregation
- D-07 segmentation target (seller preferred)
- D-08 anomaly detection scope
- D-09 treatment of invalid records (flag, do not remove)
- D-10 temporal split and maturity cutoff
- D-11 string identifiers for postal prefixes
- D-12 point-in-time rule for historical aggregates
- D-13 category translation / unknown level
- D-14 no new dependencies in Phase 1
- D-15 handling of the 1,107 stuck 'shipped' orders
- P-01..P-09 earlier preliminary decisions recorded in the data dictionary, now logged for approval
