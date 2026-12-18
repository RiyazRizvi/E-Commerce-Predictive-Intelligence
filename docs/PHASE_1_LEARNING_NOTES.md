# Phase 1 Learning Notes

Study guide for the concepts that mattered in Phase 1. Every example uses numbers from our own data (notebook section in brackets). Each concept has: definition, why it matters, our example, implementation, interpretation, and an interview-ready answer.

---

## 1. Granularity (what does one row mean?)

**Definition.** The real-world thing one row represents (an order, an item in an order, a payment record, a review, a coordinate sample).
**Why it matters.** Every join, aggregate and model assumes a row grain. Mixing grains silently duplicates or drops information.
**Our example.** Orders: one row per order. Order items: one row per item (112,650 rows for 98,666 orders). Payments: one row per payment record. Geolocation: one row per coordinate sample, *not* per postal code. [Sections 1, 4, 6]
**Implementation.**
```python
items.groupby("order_id").size()          # rows per order = the grain mismatch made visible
```
**Interpretation.** 9,803 orders have several item rows, so "an order" is not "a row" in the items table. A model whose rows are orders needs the items table reduced to one row per order first.
**Interview-ready.** "Before joining anything I write down the grain of each table. If grains differ, I aggregate the finer table to the grain of the modelling unit, otherwise I get row multiplication or leakage."

## 2. Primary keys, composite keys and key validation

**Definition.** A key uniquely identifies a row; a composite key needs several columns.
**Why it matters.** An assumed-unique key that is not unique corrupts joins without raising an error.
**Our example.** `order_id` is unique in orders. In items the key is (`order_id`, `order_item_id`). In reviews `review_id` is *not* unique (814 repeats; 789 review_ids appear on several orders). Geolocation has no key at all. [Sections 1, 5, 6]
**Implementation.**
```python
reviews["review_id"].duplicated().sum()
reviews.duplicated(["review_id", "order_id"]).sum()     # 0 -> this pair is unique
```
**Interpretation.** Column names like `review_id` suggest uniqueness; only a test proves it.
**Interview-ready.** "I never trust a column name as a key. I test uniqueness and non-null, and document composite keys."

## 3. Cardinality and referential integrity

**Definition.** Cardinality = how many child rows per parent key (one-to-one, one-to-many, many-to-many). Referential integrity = every foreign key points to an existing parent.
**Why it matters.** Integrity tells you whether you lose rows; cardinality tells you whether you multiply them.
**Our example.** customers->orders one-to-one (0 unmatched). orders->items one-to-many (775 orders without items). review_id<->order_id many-to-many. All foreign keys are clean (0 orphans), so the risk here is multiplication, not missing links. [Section 7]
**Implementation.** The `check_relationship` helper: orphan child rows `(~child_key.isin(parent_key)).sum()`, parents without children, and `value_counts().max()` on each side.
**Interpretation.** A table with `max_child_rows_per_key = 1` joins safely; anything above 1 needs aggregation first.
**Interview-ready.** "I validate relationships in both directions and report unmatched keys and maximum fan-out before I join."

## 4. Join explosion (row multiplication)

**Definition.** A join that returns more rows than the left table because the right side has several matches per key.
**Why it matters.** It silently inflates counts, revenues and weights some entities more heavily (a data-leakage-like bias in training).
**Our example.** customers LEFT JOIN geolocation: 99,441 -> **15,083,733** rows. orders x items x payments x reviews: 99,441 -> 119,143 rows, with 12,947 orders multiplied. [Sections 6, 7]
**Implementation.**
```python
geo_zip = geo.groupby("geolocation_zip_code_prefix").agg(geo_lat=("geolocation_lat","median"), ...)
customers_z.merge(geo_zip, ..., how="left")     # still 99,441 rows
```
**Interpretation.** Aggregate the many-side first; then assert `len(result) == len(left)`.
**Interview-ready.** "After every join I assert the row count and key uniqueness. For one-to-many joins I aggregate the child to the parent's grain first."

## 5. Identifier dtype (strings, not integers)

**Definition.** Codes such as postal prefixes are labels, not quantities.
**Why it matters.** Integer parsing destroys leading zeros, so keys stop matching.
**Our example.** Reading `customer_zip_code_prefix` as int: only 75,177 of 99,163 matchable customers join to geolocation; as 5-character strings: 99,163. 23,995 prefixes start with "0". [Section 6]
**Implementation.** `pd.read_csv(..., dtype={"customer_zip_code_prefix": str})`.
**Interpretation.** A silent 24% join loss caused by a data type, not by the data.
**Interview-ready.** "I load identifiers as strings and compare match rates before and after type handling."

## 6. Statistical variable types

**Definition.** Nominal (unordered categories), ordinal (ordered), discrete, continuous, datetime, identifier, free text.
**Why it matters.** The type decides valid summaries, encodings and models.
**Our example.** `review_score` is ordinal (1-5): the gap between 1 and 2 stars is not necessarily the gap between 4 and 5. `payment_type` is nominal. `price` is continuous and skewed. Postal prefix is an identifier, not numeric. `product_category_name` is nominal with 73 levels. [Data dictionary]
**Interpretation.** Averaging review scores is tempting, but a threshold (<= 2) is often better aligned with a business decision.
**Interview-ready.** "I classify each column by type before choosing summaries or encodings; ordinal targets need care when treated as numbers."

## 7. Missing data: structural vs random

**Definition.** Missing completely at random, at random, or *not* at random (missingness carries information).
**Why it matters.** The right treatment differs; deleting or imputing the wrong way biases the model.
**Our example.** 610 products are missing category, name length, description length and photo count together (a pattern, not noise). Delivery timestamps are missing mostly because the order was canceled or is still shipping - missing is *structural*, not an error. [Sections 2, 8.1]
**Implementation.** `no_category[[...]].isna().all(axis=1).sum()` (610 of 610); cross-tab missingness by `order_status`.
**Interpretation.** Never impute a delivery date: an order not delivered has no outcome, not a "typical" one.
**Interview-ready.** "I first explain why values are missing; structural gaps define the eligible population, others may become a missing-indicator feature."

## 8. Eligible population and target availability

**Definition.** The rows for which the target is validly observed and the prediction question applies.
**Why it matters.** Training on the wrong population answers the wrong question and inflates metrics.
**Our example.** 99,441 orders -> 96,478 delivered -> 96,470 with a delivery timestamp -> 96,456 with an approval timestamp. [Section 8.1]
**Implementation.** The `funnel` series (progressive boolean filters).
**Interpretation.** Each filter is a documented choice. The 8 "delivered without timestamp" and 14 "no approval" orders are small but show why the definition must be explicit.
**Interview-ready.** "I define eligibility as a funnel and report counts at each step."

## 9. Right-censoring, maturity and "missing outcomes that are not censoring"

**Definition.** Right-censoring: the outcome has not happened *yet* when the data was cut, so absence of the event is not evidence of "no event". A different case: outcomes that are missing because of a failure process (lost or stuck orders) that is not about timing at all.
**Why it matters.** Dropping unfinished cases biases the outcome rate; the *kind* of missingness decides the remedy (a maturity cutoff helps censoring, not stuck orders).
**Our example.** 1,107 orders are "shipped" with no delivery date. The tempting story is "the extract ended before they arrived". The data disagrees: their median age at the end of the extract is 283 days, 93.2% are older than 90 days and they appear in every month from 2017-12 to 2018-08 (43-133 per month). They look stuck/lost/unlogged. Counting them all as late would lift the late rate from 6.77% to 7.83% (a sensitivity bound). Genuine end-of-extract effect: only 20 orders exist after Aug 2018. [Section 8.2]
**Implementation.** `shipped["age_days_at_extract_end"].quantile(...)`; monthly counts of shipped orders.
**Interpretation.** Analysing only delivered orders makes late-delivery risk look *better* than it is; the bias cannot be removed by a date cutoff.
**Interview-ready.** "I test the censoring story before relying on it: I check the age distribution of unresolved cases. If they are old, it is survivorship bias, so I report the bias direction and a sensitivity range."

## 10. Date vs timestamp comparisons

**Definition.** A "date" has no time of day; comparing a date stored as midnight with a full timestamp creates artificial differences.
**Why it matters.** It changes the target definition and the class balance.
**Our example.** Estimated delivery is always 00:00:00. Delivered on the promised day at 15:00 counts late under the raw rule: 7,826 late (8.11%) vs 6,534 (6.77%) on calendar dates - 1,292 orders differ. For reviews, comparing the date-only `review_creation_date` with delivery timestamps shows 8,320 "before delivery" vs 5,127 on calendar dates - and those 5,127 are not noise: 93.2% belong to late orders (mean score 1.99 vs 4.28), i.e. customers reviewed while waiting. [Sections 5, 8.2, 8.3]
**Implementation.**
```python
delivered["order_delivered_customer_date"].dt.normalize() > delivered["order_estimated_delivery_date"].dt.normalize()
```
**Interview-ready.** "I align temporal granularity on both sides before comparing; the target definition must reflect the business promise (a calendar day)."

## 11. Prediction time and data leakage

**Definition.** Leakage = using information at training/prediction that would not exist at the real prediction moment (or that encodes the target).
**Why it matters.** Leaked models score brilliantly offline and fail in production.
**Our example.** With prediction at order approval: `order_status`, carrier date, delivery date and review fields are all post-approval; `order_status = delivered` is almost the target itself. Some fields are *uncertain* (estimated date, payments, shipping limit; 127 shipping limits precede approval). [Section 9]
**Implementation.** The `feature_availability` table: each field classified as available / uncertain / after prediction time / target.
**Interpretation.** Existence in the table does not mean availability. Lateness is the strongest predictor of bad reviews (62.4% vs 9.3% low scores) but is only legal for a later-stage model.
**Interview-ready.** "I state the prediction timestamp first, then classify every feature by whether it existed at that moment. Anything uncertain gets verified or excluded."

## 12. Point-in-time (as-of) historical aggregates

**Definition.** A historical feature (e.g. seller late rate) computed using only information observed before the prediction time.
**Why it matters.** Whole-dataset aggregates leak future outcomes and make offline results optimistic.
**Our example.** For sellers with >= 30 delivered orders, at an order's approval only a median **44%** of the seller's whole delivered history is complete. [Section 9]
**Implementation.** `np.searchsorted(sorted_delivery_times, approval_time)` counts deliveries completed before approval.
**Interpretation.** Filter on when the *outcome was observed* (delivery date), not on purchase date.
**Interview-ready.** "I build aggregates as-of the prediction time using outcome-observed time, and I verify them with a time split."

## 13. Skewness, outliers vs invalid values, and log-scale views

**Definition.** Skewed distributions have long tails; outliers are unusual but possible, invalid values are impossible/inconsistent.
**Why it matters.** The distinction determines whether to keep, flag or exclude; skew influences metrics and model choice.
**Our example.** Delivery duration: skew 3.83 raw, 0.04 after log1p; 306 deliveries > 60 days are unusual but plausible; 61 negative approval->delivery durations are inconsistent. Price and freight are right-skewed; a log axis reveals structure. [Sections 1, 8.1]
**Implementation.** `df[col].skew()`, `np.log1p`, `sns.histplot(..., log_scale=True)`.
**Interview-ready.** "I do not delete extreme values just because they are extreme; I separate impossible values (flag/exclude) from rare real events (keep, consider robust loss or transforms)."

## 14. Class imbalance and non-stationarity (base-rate drift)

**Definition.** Imbalance: classes with very different frequencies. Non-stationarity: the data-generating process changes over time.
**Why it matters.** Accuracy becomes misleading; random splits overstate performance when the base rate drifts.
**Our example.** On-time:late is 1:13.8 (6.77% late). Late rate by quarter: ~3.4-3.9% (2017Q1-Q3), 8.7% (2017Q4), 12.9% (2018Q1), 4.2% (2018Q2). [Section 8.2]
**Interpretation.** A random split would mix quarters; a model should be evaluated chronologically, with PR-AUC/recall in view (blueprint metrics).
**Interview-ready.** "I look at the base rate over time before choosing the split and the metrics; with drift I use chronological validation."

## 15. Target design (label definition is a modelling decision)

**Definition.** Turning a business question into a measurable label.
**Why it matters.** Different definitions produce different prevalence, populations and decisions.
**Our example.** Dissatisfaction: score == 1 (9.8%), <= 2 (12.8%), <= 3 (21.1%), != 5 (40.8%). Multi-review orders (547) make "which review?" part of the definition. 646 delivered orders have no review, so non-responders are outside the labeled data (selection effect). [Section 8.3]
**Interview-ready.** "I compare candidate label definitions by prevalence, population and business meaning before locking one, and I note who is missing from the labeled data."

## 16. Reconciliation and business-consistency checks

**Definition.** Checking that numbers from different tables agree according to business logic.
**Why it matters.** It finds errors no schema check would.
**Our example.** Payment totals vs item price + freight: 98,276 of 98,665 orders match; 297 paid more and 92 paid less. Carrier before approval (1,359) and delivery before carrier (23) are chronological inconsistencies. [Sections 4, 1 of notebook]
**Interpretation.** Causes may be vouchers, interest or logging; the right response is to flag, not "fix".
**Interview-ready.** "Beyond null checks I validate cross-table totals and event order, and I keep flags so downstream decisions are traceable."

## 17. Snapshot dimensions

**Definition.** A table that records only the *current* state of an entity (no history).
**Why it matters.** Features from it may reflect information after the event being predicted.
**Our example.** Products and sellers carry no version/date; product weight or category could have been edited after purchase. [Section 9]
**Interview-ready.** "I flag snapshot dimensions as a leakage risk and state the assumption if I must use them."

## 18. Aggregation of many-to-one relationships to model grain

**Definition.** Collapsing a child table (items, payments, reviews, geolocation) to one summary row per parent.
**Our example.** `items_agg`, `payments_agg`, `reviews_agg` produce 98,666, 99,440 and 98,673 rows respectively; the combined `order_level` table keeps exactly 99,441 orders. [Sections 1, 4, 5, 7]
**Interpretation.** The choice of aggregate (latest review? min score? total payment?) is itself a modelling decision recorded in DECISIONS.md.
**Interview-ready.** "I choose aggregates by what is known at prediction time and keep counts/flags so information about multiplicity is not lost."
