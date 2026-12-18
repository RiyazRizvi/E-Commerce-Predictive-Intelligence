# Data Dictionary

## 1. Orders Dataset

**File:** olist_orders_dataset.csv

**Purpose:** Contains order lifecycle information,
including purchase, approval, shipping and delivery.

### Dataset Profile

- Total records: 99,441
- Total columns: 8
- Primary key: order_id
- Foreign key candidate: customer_id
- Granularity: One row per order
- Duplicate rows: 0
- Duplicate order IDs: 0

### Data Quality Findings

- Missing approval timestamps: 160
- Missing carrier timestamps: 1,783
- Missing customer delivery timestamps: 2,965
- Delivered orders without delivery timestamps: 8
- Cancelled orders with delivery timestamps: 6
- Carrier timestamp before approval: 1,359
- Customer delivery before carrier: 23
- Customer delivery before purchase: 0

### Preliminary Engineering Decisions

- Preserve the original dataset.
- Convert timestamp columns to datetime.
- Flag chronological inconsistencies.
- Do not blindly remove statistical outliers.
- Do not impute missing delivery target values.
- Initially consider delivered orders with valid
  delivery timestamps for delivery modelling.

### ML Relevance

- Delivery duration prediction (Regression)
- Late delivery prediction (Classification)
- Temporal feature engineering
- Historical operational performance

### Status

Initial exploration completed.
Final preprocessing decisions are pending.


### Phase 1 addendum - Orders column definitions and extra findings

| Column | Type | Meaning |
|---|---|---|
| order_id | identifier | Order key (unique) |
| customer_id | identifier | Per-order customer key (unique per order; links to customers) |
| order_status | categorical (nominal) | delivered 96,478; shipped 1,107; canceled 625; unavailable 609; invoiced 314; processing 301; created 5; approved 2 |
| order_purchase_timestamp | datetime | When the order was placed (2016-09-04 to 2018-10-17) |
| order_approved_at | datetime | Payment/order approval (proposed prediction time); 160 missing; median 0.34 h after purchase, 17.5% more than 24 h after |
| order_delivered_carrier_date | datetime | Handoff to the carrier; 1,783 missing |
| order_delivered_customer_date | datetime | Actual delivery to the customer (target source); 2,965 missing |
| order_estimated_delivery_date | datetime (date only) | Promised delivery date; **100% of values are exactly 00:00:00** |

- The 1,107 `shipped` orders never receive a delivery date; their median age at extract end is 283 days (93.2% older than 90 days), so they look stuck/lost/unlogged, not just recent.
- Only 20 orders exist for Sept-Oct 2018 (none delivered); months 2018-03 to 2018-08 have 97.1-98.8% of orders with a delivery date.
- Eligible for delivery-time targets: 96,470 delivered orders with a delivery timestamp; median purchase-to-delivery 10.2 days, 95th pct 29.3, max 210.


## 2. Customers Dataset

**File:** olist_customers_dataset.csv

### Dataset Profile

- Total records: 99,441
- Columns: 5
- Primary key: customer_id
- Missing values: 0
- Duplicate rows: 0
- Unique customer identities: 96,096

### Customer Behaviour Findings

- Single-order customers: 93,099 (96.88%)
- Repeat customers: 2,997 (3.12%)
- Maximum orders per customer: 17
- Frequency counts include all order statuses.

### Relationship Validation

- Orders to Customers: One-to-One
- Joining column: customer_id
- Unmatched records: 0 in both directions

### Engineering Decisions

- Treat postal codes as categorical identifiers.
- Preserve leading zeros in postal codes.
- Use customer_unique_id for historical behaviour.
- Deprioritize traditional RFM segmentation.
- Investigate seller performance segmentation.

### ML Relevance

- Geospatial feature engineering
- Regional delivery performance
- Historical customer behaviour

### Status

Initial exploration completed.

### Phase 1 addendum - Customers column definitions and extra findings

| Column | Type | Meaning |
|---|---|---|
| customer_id | identifier | Per-order customer key (one per order; the join key to orders) |
| customer_unique_id | identifier | The person; stable across a person's orders (max 17 customer_ids for one person) |
| customer_zip_code_prefix | identifier (string, 5 chars) | Postal prefix |
| customer_city | free text | City |
| customer_state | categorical (27 states) | Brazilian state (SP 41,746; RJ 12,852; MG 11,635; RS 5,466; PR 5,045) |

- 14,994 distinct prefixes; **23,995 customer rows have a prefix starting with 0**. The original notebook cell loads this column as an integer, which loses leading zeros and contradicts the "preserve leading zeros" decision above; the new cells reload it as a string (only 75,177 rows would match geolocation as integers vs 99,163 as strings).
- 278 customer rows (157 prefixes) have no geolocation entry.
- Customer state equals the geolocation modal state for all 99,163 matched rows.

---

> **Sections 3-11 were added in Phase 1 (continued).** Every number comes from the executed cells of `notebooks/01_data_understanding.ipynb`.
> Column meanings are the standard descriptions of the public Olist dataset; where a meaning is inferred from the data rather than documented, it is marked *(inferred)*.
> Postal codes are strings everywhere below (leading zeros matter).

## 3. Order Items Dataset

**File:** olist_order_items_dataset.csv  |  **Purpose:** the products (and seller) inside each order, with price and freight.

### Dataset Profile

- Records: 112,650 | Columns: 7
- **Granularity: one row per item within an order.**
- Composite primary key: (order_id, order_item_id) - 0 duplicates; order_item_id is always 1..n within an order.
- Foreign keys: order_id -> orders, product_id -> products, seller_id -> sellers (0 orphans each).
- Missing values: 0 | Duplicate rows: 0

| Column | Type | Meaning |
|---|---|---|
| order_id | identifier (string) | Order the item belongs to |
| order_item_id | integer, sequence | Position of the item in the order (1..n) |
| product_id | identifier | Product sold |
| seller_id | identifier | Seller fulfilling the item |
| shipping_limit_date | datetime | Seller's deadline to hand the item to the carrier |
| price | continuous, money | Item price |
| freight_value | continuous, money | Freight charged for the item |

### Findings

- 98,666 orders have items; **775 orders have none** (603 unavailable, 164 canceled, 5 created, 2 invoiced, 1 shipped).
- 88,863 orders have one item; 9,803 have more than one (max 21). 1,278 orders contain more than one seller. 7,088 (order, product) pairs repeat (same product bought several times is stored as separate rows).
- price: median 74.99, 99th percentile 890, max 6,735; 0 prices <= 0. freight: median 16.26, 383 zero values; freight > price on 4,124 item rows.
- shipping_limit_date is before approval on 127 item rows (before purchase: 0).
- Order-level aggregation (`items_agg`) reduces items to exactly one row per order (98,666 rows).

### ML Relevance
Basket size, value, freight, seller identity, number of sellers per order (multi-seller orders add coordination risk). Product-seller links give the only route from orders to sellers.

### Status
Profiled. Handling of multi-seller orders (which seller to attribute) is an open decision.

---

## 4. Products Dataset

**File:** olist_products_dataset.csv  |  **Purpose:** product master data.

### Dataset Profile

- Records: 32,951 | Columns: 9 | Granularity: one row per product
- Primary key: product_id (0 duplicates; 0 duplicate rows)
- All 32,951 products appear in order items and every item's product exists (0 orphans both ways).

| Column | Type | Meaning |
|---|---|---|
| product_id | identifier | Product key |
| product_category_name | categorical (nominal, 73 values) | Category in Portuguese |
| product_name_lenght | discrete numeric | Characters in product name (**sic**: source misspells "length") |
| product_description_lenght | discrete numeric | Characters in description (**sic**) |
| product_photos_qty | discrete numeric | Number of photos |
| product_weight_g | continuous | Weight in grams |
| product_length_cm / height_cm / width_cm | continuous | Package dimensions in cm |

### Findings

- **610 products (1.85%) have no category, name length, description length or photo count** (all four missing together); they appear in 1,603 item rows (1.42%).
- 2 products have no weight or dimensions (one of them also lacks all text fields).
- 4 products have weight 0 g (all `cama_mesa_banho`); 0 products have zero dimensions; 1 product weighs more than 30 kg (max 40,425 g).
- Weight is heavily right-skewed (median 700 g, 99th percentile 22,538 g).
- Product data is a **static snapshot** with no version or date.

### ML Relevance
Weight, volume and category are natural predictors of freight and handling time. Missingness itself may be informative (the 610 missing-listing products).

### Status
Profiled. Imputation or an explicit "unknown" level is a Phase 3 decision.

---

## 5. Sellers Dataset

**File:** olist_sellers_dataset.csv  |  **Purpose:** seller master data (location).

### Dataset Profile

- Records: 3,095 | Columns: 4 | Granularity: one row per seller
- Primary key: seller_id (0 duplicates) | Missing: 0 | Duplicate rows: 0
- All 3,095 sellers appear in order items; no item has an unknown seller.

| Column | Type | Meaning |
|---|---|---|
| seller_id | identifier | Seller key |
| seller_zip_code_prefix | identifier (string, 5 chars) | Postal prefix |
| seller_city | free text | City (noisy) |
| seller_state | categorical (23 states) | Brazilian state |

### Findings

- 2,246 distinct postal prefixes. 59.7% of sellers are in SP (1,849), then PR 349, MG 244, SC 190, RJ 171, RS 129.
- 18 seller_city values contain digits, '@' or '/' (e.g. `sao paulo / sao paulo`, a bare postal code) - free-text noise; prefer prefix/state over city text.
- 7 seller rows have a prefix absent from geolocation.

### ML Relevance
Seller location (distance to customer, same-state flag), seller history (volume, reliability - requires point-in-time calculation), seller segmentation.

### Status
Profiled.

---

## 6. Order Payments Dataset

**File:** olist_order_payments_dataset.csv  |  **Purpose:** how each order was paid.

### Dataset Profile

- Records: 103,886 | Columns: 5
- **Granularity: one row per payment record within an order.**
- Composite key: (order_id, payment_sequential) - 0 duplicates. Foreign key: order_id -> orders (0 orphans).
- Missing: 0 | Duplicate rows: 0

| Column | Type | Meaning |
|---|---|---|
| order_id | identifier | Order |
| payment_sequential | integer sequence | Order of the payment method used for the order |
| payment_type | categorical (nominal) | credit_card 76,795; boleto 19,784; voucher 5,775; debit_card 1,529; not_defined 3 |
| payment_installments | discrete numeric | Instalments chosen (0-24) |
| payment_value | continuous, money | Amount of this payment record |

### Findings

- 96,479 orders have one payment record; 2,246 orders use more than one payment *type*; max 29 records on one order.
- 80 orders have payment_sequential that is not 1..n (gaps).
- 9 rows have payment_value 0 (6 voucher, 3 `not_defined`; the 3 `not_defined` rows belong to canceled orders). 2 rows have 0 instalments.
- Installments > 1 occur only with credit cards (0 exceptions).
- 1 delivered order has no payment record.
- **Reconciliation** (98,665 orders with items and payments): 98,276 match items + freight within 1 cent; 297 paid more, 92 paid less (differences up to +182.81 / -51.62). Likely vouchers, instalment interest or rounding - flagged, not corrected.

### ML Relevance
Payment method, instalments and order value may relate to risk and satisfaction. Availability at the approval moment is **uncertain**.

### Status
Profiled. Aggregate to one row per order before any join.

---

## 7. Order Reviews Dataset

**File:** olist_order_reviews_dataset.csv  |  **Purpose:** post-purchase feedback.

### Dataset Profile

- Records: 99,224 | Columns: 7 | Granularity: one row per review (**not** one per order)
- **review_id is not a primary key**: 814 duplicated review_id values; 789 review_ids are attached to more than one order. (review_id, order_id) is unique.
- Foreign key: order_id -> orders (0 orphans). Duplicate rows: 0.

| Column | Type | Meaning |
|---|---|---|
| review_id | identifier (not unique) | Review identifier |
| order_id | identifier | Order reviewed |
| review_score | ordinal (1-5) | Star rating |
| review_comment_title | free text | Optional title (88.3% missing) |
| review_comment_message | free text | Optional message (58.7% missing) |
| review_creation_date | date (stored as midnight datetime) | Date the review/survey was created *(inferred: 99.91% of values are exactly 00:00:00)* |
| review_answer_timestamp | datetime | When the review was answered |

### Findings

- Score distribution (latest review per order): 1 = 11.5%, 2 = 3.2%, 3 = 8.2%, 4 = 19.3%, 5 = 57.8%.
- 98,673 orders have a review; **768 have none** (646 delivered, 75 shipped, 20 canceled, 14 unavailable, 13 other).
- 547 orders have more than one review (543 with 2, 4 with 3 -> 551 extra rows); on 202 of these the scores disagree. First and latest review differ for 201 orders.
- Reviews exist for undelivered orders too (e.g. 609 reviews for canceled orders, mean score 1.81).
- **Timing (calendar dates):** 64 reviews are dated before the purchase date; 243 before the carrier-handoff date; **5,127 before the actual delivery date**. (Comparing the date against raw timestamps would have wrongly reported 8,320 / 74.) The 5,126 early reviews matched to delivered orders are **93.2% late orders**, with mean score 1.99 vs 4.28 for later reviews: customers reviewed while still waiting, so the score can reflect the wait. This is a target-design issue more than a data-quality defect.
- Review window: 2016-10-02 to 2018-08-31.

### ML Relevance
The prediction target for customer dissatisfaction. Never an input to delivery models.

### Status
Profiled. Choice of "latest vs first vs min review" and of the threshold is a pending decision.

---

## 8. Geolocation Dataset

**File:** olist_geolocation_dataset.csv  |  **Purpose:** coordinates for Brazilian postal-code prefixes.

### Dataset Profile

- Records: 1,000,163 | Columns: 5 | Missing: 0
- **Granularity: many coordinate samples per prefix** - 19,015 distinct prefixes, median 29 rows, max 1,146 rows for one prefix.
- **There is no primary key.** 261,831 rows (26.2%) are exact duplicates.

| Column | Type | Meaning |
|---|---|---|
| geolocation_zip_code_prefix | identifier (string, 5 chars) | Postal prefix |
| geolocation_lat / lng | continuous | Coordinates of one sample |
| geolocation_city | free text | City (8,556 prefixes have more than one spelling) |
| geolocation_state | categorical | State (8 prefixes list two states) |

### Findings

- Within-prefix spread is small for most prefixes (median std about 0.004 degrees, about 400 m) but 219 prefixes have a spread above 0.5 degrees.
- **42 rows lie outside an approximate mainland-Brazil bounding box.** 26 have latitude above +5.3 (e.g. Europe/Atlantic coordinates under Brazilian state labels); 11 are Fernando de Noronha (prefix 53990, a real Brazilian island - *legitimate*); 5 lie south of the box (lat < -34, Argentina-like). These are screened, not deleted.
- **Join hazard:** a naive LEFT JOIN of customers to geolocation turns 99,441 rows into 15,083,733.
- Coverage: 278 customer rows (157 prefixes) and 7 seller rows have no geolocation entry.
- Customer state equals the geolocation modal state for all 99,163 matched customers.
- With integer-typed prefixes (leading zero lost) only 75,177 customer rows match instead of 99,163; 23,995 customer prefixes start with 0.

### ML Relevance
Customer-seller distance and regional features. Requires aggregation to one row per prefix (median coordinate) first; prefix centroids are approximate, not addresses.

### Status
Profiled. The aggregation rule and treatment of off-country points are proposed, not approved.

---

## 9. Product Category Translation

**File:** product_category_name_translation.csv  |  **Purpose:** Portuguese -> English category names.

- Records: 71 | Columns: 2 | Primary key: product_category_name (no duplicates; English names are also unique)
- File begins with a byte-order mark; read with `encoding="utf-8-sig"` or the first column is mis-named.
- 2 categories used by products are **missing** from the table: `pc_gamer` and `portateis_cozinha_e_preparadores_de_alimentos` (13 products, 24 item rows). Products with no category (610) also have no translation.
- All 71 translation categories are used by products.

Status: Profiled. Reference data only; no ML target.

---

## 10. Verified Relationships and Cardinalities

| Relationship (parent -> child) | Key | Orphan child rows | Parents without child | Max child rows / key | Cardinality |
|---|---|---|---|---|---|
| customers -> orders | customer_id | 0 | 0 | 1 | one-to-one |
| orders -> order_items | order_id | 0 | 775 | 21 | one-to-many |
| products -> order_items | product_id | 0 | 0 | 527 | one-to-many |
| sellers -> order_items | seller_id | 0 | 0 | 2,033 | one-to-many |
| orders -> payments | order_id | 0 | 1 | 29 | one-to-many |
| orders -> reviews | order_id | 0 | 768 | 3 | one-to-many |
| translation -> products | category | 13 (2 categories not in translation) | 0 | 3,029 | one-to-many |
| zip prefix -> geolocation rows | prefix | 278 customers / 7 sellers unmatched | - | 1,146 | one-to-many (**explosive**) |
| customer_unique_id -> customer_id | - | - | - | 17 | one person, many customer_ids |
| review_id <-> order_id | - | - | - | 3 | **many-to-many** |

(Max items per product is across 112,650 item rows; "13 orphans" for translation counts product rows in the two untranslated categories.)

## 11. Safe Join Pattern

Naive chaining orders x items x payments x reviews yields 119,143 rows for 99,441 orders; **12,947 orders** are multiplied. The rule is: aggregate each child to one row per order (`items_agg`, `payments_agg`, `reviews_agg`), then LEFT JOIN on `order_id`. The notebook's `order_level` table keeps exactly 99,441 rows. This table is exploratory only; it is not a finalized feature pipeline.

---

## 12. Phase 3 Derived Tables (`data/processed/`, regenerable, git-ignored)

Built by `python -m src.features.dataset` from the raw CSVs (never modified); `phase3_facts.json` is written by `notebooks/03_feature_engineering.ipynb` only. All order-level files have **99,441 rows, one per `order_id`**, in the same order, and are kept separate on purpose: inputs never share a file with targets or evaluation metadata. Definitions and evidence: `docs/PHASE_3_FINDINGS.md`; the machine-readable registry is `feature_schema.json`.

| File | Rows x columns | Content |
|---|---|---|
| `order_features.parquet` | 99,441 x 52 | `order_id` + the 51 registered model inputs only (no target, outcome, review or identifier column) |
| `order_targets.parquet` | 99,441 x 10 | `order_id` + targets, NaN outside the target's population (below) |
| `order_meta.parquet` | 99,441 x 35 | window, times, populations, exclusion reasons, label-observation times, fold memberships (evaluation metadata; never inputs) |
| `order_outcomes.parquet` | 99,441 x 15 | retrospective delivery/review fields and data-quality flags |
| `seller_profiles_snapshot_2018-03-01.parquet` | 2,072 sellers | profile at the fit snapshot |
| `seller_profiles_snapshot_2018-06-01.parquet` | 2,559 sellers | profile at the end of development |
| `seller_profiles_later_window_2018-03-01_to_2018-06-01.parquet` | 1,581 sellers | profile of the later window (stability assessment) |
| `split_definition.json`, `feature_schema.json`, `phase3_facts.json` | - | split rules, feature registry, numbers recorded by the notebook |

### Targets (`order_targets.parquet`)

| Column | Definition | Population |
|---|---|---|
| `target_days` | delivery timestamp minus purchase timestamp, fractional days | delivery population (96,395 orders; 77,826 development) |
| `target_days_from_approval` | delivery minus approval, days (comparison only) | same |
| `target_late` | 1 if `date(delivered) > date(promised)` (calendar dates), else 0 | same |
| `target_poor_review` | 1 if the latest review's score <= 2 (ties by `review_id`) | delivery population with a review (early stage; 95,751 orders; 77,264 development). Also used, restricted to `pop_dissat_post_delivery`, for the post-delivery stage |
| `target_poor_review_any` | same rule | alternative population `pop_dissat_any_status` (approved, with items, with a review, any status; 97,903 orders) |
| `alt_score_eq1`, `alt_score_le3`, `alt_first_review_le2`, `alt_min_score_le2` | sensitivity definitions | early population |

### Populations and metadata (`order_meta.parquet`)

`split` (`development` purchase < 2018-06-01; `reserved_test` 2018-06-01..2018-08-31; `immature_tail` after), `purchase_ts`, `approved_at`, `order_status`, `promise_regime` (`short_promise` before 2018-05-23, `long_promise` from it; evaluation reporting only), `pop_delivery_duration`, `pop_late_delivery`, `pop_dissat_early`, `pop_dissat_post_delivery`, `pop_dissat_any_status`, `exclusion_reason_delivery`, `exclusion_reason_dissat` (empty if included), `obs_time_delivery`, `obs_time_review` (when the label is observed), and fold columns `<use_case>__fold1` .. `fold5` (`train`, `validation` or empty).

### Feature groups (`order_features.parquet`; stage = when the value is known)

| Group | Columns | Notes |
|---|---|---|
| Order composition (purchase) | `price_total`, `freight_total`, `freight_to_price`, `n_items`, `n_products`, `n_categories`, `n_sellers`, `multi_seller`, `weight_total_g`, `weight_max_g`, `volume_total_cm3`, `longest_side_max_cm`, `weight_incomplete`, `category_primary`, `photos_mean`, `desc_len_mean`, `shipping_limit_days` | items aggregated per order before joining; 0 g weight treated as missing; `unknown` category kept; `n_sellers`/`multi_seller` are `caution`, last three are `optional` |
| Payment (approval) | `payment_type_first`, `max_installments`, `uses_voucher`, `n_payments` | legal if predicting at approval (D-03) |
| Geography (purchase) | `customer_state`, `seller_state_primary`, `same_state`, `distance_primary_km`, `distance_max_km`, `distance_missing`, `customer_coord_missing`, `seller_coord_missing_primary`, `customer_lat/lng`, `seller_lat_primary`, `seller_lng_primary` | haversine between median prefix centroids (D-17); coordinate-missing flags are scoped to orders with items |
| Time | `purchase_weekday` (Mon..Sun), `purchase_hour`, `approval_lag_h` (approval stage), `promised_days` (`regime`, off by default) | no raw month or time index (D-25) |
| Point-in-time history (as of the purchase timestamp) | `hist_seller_mean_days`, `hist_seller_late_rate`, `hist_seller_low_rate`, `hist_seller_n_prior`, `hist_seller_orders_placed`, `hist_seller_delivery_missing`, `hist_seller_review_missing`, `hist_seller_mean_days_max`, `hist_seller_late_rate_max`, `sys_trailing_late_rate`, `sys_trailing_log_days`, `sys_missing`, `state_trailing_late_rate`, `state_missing` | strictly earlier observed outcomes; NaN below the minimum history (5 seller outcomes; 50 system / 30 state deliveries) plus flag; no learned statistic stored |
| Delivery stage (not in this file) | `delivered_days`, `delivered_days_late`, `delivered_late`, `delivered_transit_days` | built from `order_outcomes` only for the post-delivery dissatisfaction formulation |

### Outcomes and flags (`order_outcomes.parquet`)

`delivered_ok`, `days_purchase_to_delivery`, `days_approval_to_delivery`, `days_late` (calendar days, negative = early), `handoff_h`, `transit_days`, `score_latest`, `n_reviews`, and flags `flag_no_approval`, `flag_carrier_before_approval`, `flag_delivery_before_carrier`, `flag_delivery_before_approval`, `flag_delivery_not_after_purchase`, `flag_review_before_delivery`. Flagged records are kept; only `no_approval` and `delivery_before_approval` change eligibility (documented in the exclusion reasons).

### Seller profile columns

`seller_id`, `seller_state`, `orders`, `items`, `revenue`, `avg_price`, `avg_freight`, `freight_share`, `n_products`, `n_categories`, `top_category_share`, `n_customer_states`, `cross_state_share`, `median_distance_km`, `first_order`, `last_order`, `active_days`, `delivered_orders`, `mean_days`, `median_days`, `late_rate`, `mean_score`, `low_score_rate`, `reviewed_orders`, `late_handoff_share`, `window_start`, `snapshot`. Outcome columns use only single-seller delivered orders delivered before the snapshot and reviews answered before it.
