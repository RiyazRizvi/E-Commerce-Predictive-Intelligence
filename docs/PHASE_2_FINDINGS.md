# Phase 2 Findings - Exploratory Data Analysis

**Status:** implementation and analysis executed; **conceptual review and approval pending** (owner).
**Evidence:** every number comes from the saved outputs of `notebooks/02_eda.ipynb` (section numbers in brackets). A fresh-kernel re-run from the project folder reproduced all 149 recorded facts with 0 errors; all 18 charts were inspected visually. Raw CSVs were fingerprinted (SHA-256) before and after: unchanged.
**Not done by design:** no model training, no balancing (SMOTE etc.), no clustering model, no final preprocessing pipeline, no permanent removal or imputation, nothing written to disk apart from this documentation.
**Dependency change:** SciPy 1.18.1 was installed into `.venv` for hypothesis tests (chi-square, Mann-Whitney, Welch, Kruskal-Wallis, Q-Q plots, Box-Cox). Statsmodels was not needed. `pyproject.toml` is empty and was not touched (see DECISIONS D-19).

---

## 1. Executive summary

- **A chronological test window is sealed.** Purchases from 2018-06-01 to 2018-08-31 (18,971 orders) are used for nothing but row counts and label-coverage counts; every relationship, test and threshold below uses the **development window** (80,450 orders, purchases before 2018-06-01; 77,867 delivered with a delivery timestamp). 20 orders after 2018-08-31 are excluded as immature. [0, 8]
- **Delivery duration** is well described by **geography**: distance (Spearman 0.54), same-state shipping (7.1 vs 13.7 median days) and customer state (eta^2 0.24). Order-level attributes (price, weight, items) add little linearly. The target is right-skewed (3.79) and almost symmetric on a log scale (-0.02). [2]
- **The company's promise is very conservative:** median 23.5 days promised vs 11.2 actual; 91.3% of orders arrive early. As a duration estimate the promise is worse than a constant median (MAE 12.7 vs 6.5 days), but it still carries signal (Spearman 0.50). [2.2]
- **Late delivery (7.53% in development, 1 : 12.3)** is dominated by **time, not by order characteristics**: 2.8-6.6% in most months but **14.1% (Feb 2018) and 19.0% (Mar 2018)** (and 12.4% in Nov 2017). The spike is broad (16 of 16 comparable states worse, seller-level lateness widespread), is not explained by order mix, and shows up in the **carrier phase** (median 7.2 -> 10.6 days). Its cause is not in the data. [3]
- **Individual early features separate late orders only weakly** (best: distance AUC 0.60, freight 0.59, point-in-time seller history 0.57-0.58). [3.5]
- **Dissatisfaction is mostly explained by lateness** (64.2% low scores when late vs 9.5% on time; odds ratio 17.1), but lateness is not known early. Early-known signals separate dissatisfied orders weakly (best 0.55-0.59). [4]
- **Naive seller-history features are leaky:** a whole-period seller mean has Spearman 0.33 with an order's duration; the honest point-in-time version has 0.23 (0.42 vs 0.17 for sellers with <= 10 orders). [2.7]
- **Multi-seller orders are paradoxical:** recorded as faster and almost never late (1.4% vs 7.6%), yet 48.9% low scores (vs 13.1%). A measurement artefact in the recorded delivery date is plausible but unverified. [3.5, 4.6]
- **Seller segmentation** is feasible for roughly 500-1,000 sellers with enough history; volume is extremely concentrated (Gini 0.78) and late-rate estimates are mostly noise below about 30 orders. [5]
- **The promise policy changes over time.** For orders purchased from about 2018-05-23 the median promised window jumps from 20.3 days (1-22 May) to 33.1 days (23-31 May) while the actual median stays around 11 days; late falls from 7.7% to 0.6%. So *late* reflects promise policy as well as delivery performance, `promised_days` is regime-dependent, and the reserved window (which starts 8 days later) probably has a low base rate for reasons unrelated to delivery speed. [3.7b]
- **Statistics:** 15 recorded tests. 13 are far below the Bonferroni threshold (0.0033) because n is large; **weekday vs late (p = 0.0043, V 0.016) and hour vs late (p = 0.022, V 0.011) are not significant after correction and have negligible effects**, the clearest example that significance is not importance. Effect sizes range from negligible to very large (late vs low score, OR 17). Seller-cluster bootstraps make intervals about four times wider (same-state ratio CI 0.521-0.552 vs naive 0.532-0.540) without changing the conclusion. [6]

## 2. Populations and the reserved test period [0, Section 1]

| Window | Rule | Orders |
|---|---|---|
| Development | purchase < 2018-06-01 | 80,450 |
| Reserved test (proposed) | 2018-06-01 .. 2018-08-31 | 18,971 (row and label-coverage counts only) |
| Immature tail | after 2018-08-31 | 20 |

Delivery/late EDA population: **77,867** delivered orders with a delivery timestamp (77,469 with a distance). Dissatisfaction population: **77,304** of those with a review (563 without, 0.72%).
Development orders without a label (2,583): shipped 956, unavailable 580, canceled 463, processing 300, invoiced 275, other 9. They are never counted as on-time.

Consequence: the development window contains the 2018 Feb-Mar spike while the later months were calmer (Phase 1 had already shown quarterly late rates for the whole period). The reserved window will therefore probably have a **lower base rate** than development: a distribution shift to expect, not a bug.

**Exploratory order-level dataset** (in memory only, 99,441 rows = one per order, every join validated): children aggregated first; postal prefixes as strings; prefix centroid = median of valid geolocation points (31 off-Brazil rows ignored, Fernando de Noronha kept); 279 customers (Phase 1 reported 278: ignoring off-Brazil points leaves 4 prefixes without a valid centroid) and 7 sellers without coordinates and 490 orders with items but no distance remain missing (flagged); multi-seller orders (1,278) carry `n_sellers`, primary item = highest price, distance to the primary and to the farthest seller. Aggregates reconcile with the raw tables (items 112,650; payments 103,886; reviews 99,224).

## 3. Findings by use case

### 3.1 Delivery duration [Section 2]
| Topic | Finding |
|---|---|
| Distribution | median 11.18, mean 13.50, p95 31.13, max 210 days; skew 3.79 raw, 1.07 sqrt, **-0.02 log1p**, Box-Cox lambda 0.11 skew 0.01; Q-Q plot straight in the centre, bending at both tails |
| Extremes | 3,751 above the Tukey fence (31.6 d); 292 above 60 d; 63 above 100 d. 98.6% of the >60 d orders are late; share rises with distance (0.12% under 150 km, 1.1% over 1,500 km) |
| Promise vs actual | promised median 23.5 d; early delivery 91.3%; median gap -12.0 d; MAE promise 12.73 vs median constant 6.46; Spearman(promise, actual) 0.50 |
| Distance | Spearman 0.541 (cluster CI 0.517-0.563); Pearson 0.395 raw, 0.555 log-log; median 5.1 d (nearest decile) -> 19.0 d (farthest); IQR 4.3 -> 12.1 d (spread grows with distance) |
| Same state | 34.9% of orders; 7.1 vs 13.7 median days; geometric-mean ratio 0.536 (cluster CI 0.521-0.552); Cohen d -1.20 |
| State | eta^2: customer state 0.243, distance decile 0.313, seller state 0.009 |
| Freight | Spearman 0.41 with duration, but 0.58 with distance and 0.49 with weight; within distance quartiles 0.10-0.28 |
| Weak/none | approval lag 0.10, price 0.09, weight 0.08, volume 0.06, items -0.03, sellers -0.05, hour 0.00 |
| Category | eta^2 0.017; office_furniture is the outlier (18.9 d median, 11.9 kg) |
| Time | month eta^2 0.046; weekday 0.008; hour 0.0006 |
| Seller history | naive 0.329 vs point-in-time 0.231 (65,827 orders, 84.5% coverage); <= 10-order sellers: 0.416 vs 0.167 |
| Collinearity | weight-volume 0.78, distance-promise 0.64, distance-freight 0.58, price-weight 0.55 |

### 3.2 Late delivery [Section 3]
| Topic | Finding |
|---|---|
| Base rate | 5,862 / 77,867 = **7.53%** (1 : 12.3); raw-timestamp rule 8.74% (calendar-date rule used, assumption: the estimate is a calendar-day promise) |
| Population limit | 956 stuck `shipped` orders unlabelled; if all were late the rate would be 8.65% -> the delivered-only rate understates risk |
| Monthly | most months 2.8-6.6%; Nov 2017 12.4%; Feb 2018 14.1%; **Mar 2018 19.0%**; Jan 2018 5.7%; Apr 2018 4.5%; weekly peak 26.3% (week of 2018-02-26) |
| Seasonality | same calendar months in 2017: Feb 3.0%, Mar 4.6% -> no evidence of a repeating pattern; one earlier year cannot establish seasonality either way |
| Feb-Mar 2018 vs other months | 16.62% vs 4.74%; risk ratio 3.51 (cluster CI 3.22-3.81); phi 0.183 |
| Mix explanation? | baseline rates on the Feb-Mar mix predict 4.67% (state), 4.72% (distance), 4.75% (category), 4.75% (same-state) -> mix explains almost nothing |
| Breadth | 16/16 states worse (median +14.2 points); sellers with >15% late: 2.6% -> 52.0% (n=152); top-10 sellers 19.8% of late orders vs 14.8% of orders; seller baseline/spike late-rate correlation 0.29 |
| Phase | seller phase (approval -> handoff) median 44.5 -> 50.7 h; **carrier phase 7.2 -> 10.6 days** (p90 18.0 -> 27.7); promised window slightly shorter (24.1 -> 22.7 d); approval lag unchanged |
| Volume | weekly volume 1,596 (Feb-Mar) vs 838 (baseline); weekly volume vs late rate Spearman 0.57 (73 weeks, autocorrelated); Dec 2017 had 1,160/week with 7.5% late, so volume alone is not sufficient |
| Regions | customer state V 0.155 (0.127 without elevated months): AL 24.2%, MA 18.3%, CE 16.4%, RJ 14.0% vs SP 4.4%, PR 4.6%, MG 5.4%; seller state V 0.045 |
| Distance | 3.5% (<50 km) -> 13.3% (>1,500 km); V 0.095; same-state 4.3% vs cross-state 9.3% |
| Category | V 0.036 (4.6% luggage_accessories .. 9.0% baby) |
| Single-feature separation | distance 0.60, freight 0.59, PIT seller mean days 0.58, PIT seller late rate 0.57, approval lag 0.54, price 0.53; promise 0.48 |
| Calendar | weekday V 0.016; hour band V 0.011 (negligible) |
| System state | trailing 14-day system late rate: order-level AUC 0.55; weekly Spearman with that week's late rate 0.37, decaying with lag |
| Promise policy | median promised window 20.3 d (purchases 1-22 May 2018) vs 33.1 d (23-31 May); daily median 16.2 d on 22 May, 25.2 on 23 May, 30-41 d afterwards; actual median 8.7 -> 11.5 d; late 7.7% -> 0.6%. Preceded by a mid-May slowdown (late 10-16% for 14-21 May purchases; median actual 15-17 d for 17-20 May). The cause is not in the data |

Interpretation limits: the period comparison describes **where and in which phase** the spike appears; **why** it happened (carrier, capacity, event) is not in the dataset and is not assumed.

### 3.3 Customer dissatisfaction [Section 4]
| Topic | Finding |
|---|---|
| Label coverage | 99.28% of delivered development orders reviewed; 99.1-99.7% in every recent month (no tail truncation) |
| Scores | 1: 10.4%, 2: 3.2%, 3: 8.6%, 4: 19.9%, 5: 57.9%; mean 4.12 (J-shape) |
| Target candidates | `==1` 10.4%, `<=2` 13.5%, `<=3` 22.1%, `!=5` 42.1%; late/on-time positive-rate ratio 8.2x, 6.8x, 4.2x, 2.2x; `<=2` by month 9.4%-21.2% (monthly late vs low-score rate rho 0.77) |
| Multiple reviews | 496 orders (0.64%); label flips: 85 (latest vs first), 38 (latest vs min); prevalence differs by < 0.1 pt -> the rule hardly matters |
| Timing | answer median 40.7 h after the creation date; 23.3% within 24 h; 5.9% (4,565) dated before delivery, 95.3% of them late orders (mean score 1.91 vs 4.26): reviewed while waiting |
| Lateness | low-score rate: early > 7 d 9.1% ... late 1-3 d 34.1% ... late > 7 d 80.0%; late vs on-time 64.2% vs 9.5% (OR 17.1, CI 16.1-18.2; difference 54.7 pts, cluster CI 53.4-56.1) |
| Duration | Spearman(duration, score) -0.25 (-0.13 within on-time orders) |
| Other | Spearman with score: items -0.11, freight -0.10, sellers -0.09, distance -0.07, price -0.03; price quintiles 11.4% -> 16.3% low scores; categories V 0.066 (office_furniture 22.4% .. luggage_accessories 7.9%) |
| Basket | multi-seller 48.9% vs 13.1% low scores (48.6% vs 9.0% among on-time orders); single-seller orders: 12.0%, 23.1%, 27.6%, 31.4% for 1, 2, 3, 4+ items |
| Early vs late knowledge | after delivery: duration 0.70, days late 0.68, carrier days 0.67; at/before approval: freight 0.59, PIT seller low-score 0.56, items 0.56, PIT seller days 0.56, distance 0.55, price 0.54, PIT seller late 0.54, promise 0.53 |

### 3.4 Seller behaviour [Section 5]
- 2,559 sellers received development orders (median 6). Gini 0.78 (orders), 0.79 (revenue); top 10% handle 67.6% of orders; bottom half 3.8%.
- Candidate thresholds (delivered single-seller orders): >= 10 -> 997 sellers covering 93.8% of delivered orders; **>= 30 -> 512 sellers covering 82.9%**; >= 50 -> 339 covering 74.4%.
- Late-rate noise: +/- 9.1 points at 10 orders, +/- 5.7 at 30, +/- 4.5 at 50 (typical rate about 6%).
- Persistence between first and second half of a seller's history (>= 40 orders, n=406): delivery days 0.54, review score 0.35, **late rate only 0.25** (CI 0.15-0.34).
- Feature skew: orders 4.5, revenue 4.2, average price 3.7, average freight 6.3 (log -> 0.4-1.8). Redundant pairs (|rho| >= 0.7): score / low-score rate -0.93, price / freight share -0.89, categories / top-category share -0.85, cross-state share / median distance 0.77, orders / states served 0.77.
- Seller-level late rate vs mean score -0.58; volume vs late rate 0.05.
- Seller segmentation is better supported than customer segmentation (3.12% repeat customers); no clustering was run.

## 4. Statistical tests [Section 6]

All hypotheses are two-sided unless noted. With tens of thousands of observations most p-values are tiny, so the **effect size** is what is interpreted. Orders cluster by seller, so seller-cluster bootstraps (2,000 resamples of sellers, fixed seed) back the headline results. The test family is the 15 rows below; the one-feature separation screens (probability of superiority per feature) in Sections 3.5 and 4.7 are **descriptive**, not tests, except the two recorded as rows 7-8.

| # | Question (H0: no difference/association) | Test and why | n | p | Effect size | 95% CI |
|---|---|---|---|---|---|---|
| 1 | Same-state vs cross-state log-duration | Welch t (unequal variances; log makes data near-symmetric), Mann-Whitney as check | 77,867 | < 1e-300 | Cohen d -1.20; ratio 0.536 | cluster [0.521, 0.552]; naive [0.532, 0.540] |
| 2 | Duration across category groups | Kruskal-Wallis (skewed, many groups) | 77,867 | 3.4e-279 | eta^2 0.017 | - |
| 3 | Duration across weekdays | Kruskal-Wallis | 77,867 | 1.7e-111 | eta^2 0.008 | - |
| 4 | Late rate across customer states (>= 300 orders) | chi-square independence | 76,903 | < 1e-300 | V 0.155 (0.127 w/o elevated months) | - |
| 5 | Late rate across distance bands | chi-square | 77,469 | 1.2e-147 | V 0.095 | - |
| 6 | Late rate across categories (>= 800 orders) | chi-square | 70,367 | 1.3e-10 | V 0.036 | - |
| 7 | Freight differs late vs on-time | Mann-Whitney (heavily skewed) | 77,867 | 6.0e-109 | P(late > on-time) 0.587 | - |
| 8 | Promised window differs late vs on-time | Mann-Whitney | 77,867 | 3.1e-05 | P 0.484 | - |
| 9 | Late rate Feb-Mar 2018 vs other months | chi-square 2x2 + risk ratio | 70,579 | < 1e-300 | RR 3.51; phi 0.183 | cluster [3.22, 3.81] |
| 10 | Low score vs late delivery | chi-square 2x2 + odds ratio | 77,304 | < 1e-300 | OR 17.1; phi 0.42 | OR [16.1, 18.2]; rate diff cluster [53.4, 56.1] pts |
| 11 | Low score across categories (>= 600 reviews) | chi-square | 69,872 | 5.2e-52 | V 0.066 (0.075 on-time only) | - |
| 12 | Seller late rate persists across halves | Spearman (Fisher-z approx.) | 406 sellers | 5.4e-07 | rho 0.25 | [0.15, 0.34] |
| 13 | Late rate across seller states (>= 300 orders) | chi-square | 77,107 | 1.5e-29 | V 0.045 | - |
| 14 | Late rate by purchase weekday | chi-square | 77,867 | **4.3e-03 (above 0.0033)** | V 0.016 | - |
| 15 | Late rate by purchase hour band | chi-square | 77,867 | **2.2e-02 (above 0.0033)** | V 0.011 | - |

Also: Spearman(distance, duration) 0.541, seller-cluster bootstrap CI [0.517, 0.563]. With 15 tests the Bonferroni threshold is 0.05/15 = 0.0033. **Two tests (weekday and hour vs late) are above it**, and their effects (V 0.016, 0.011) are negligible; the other 13 pass easily, which is expected with large n and is not evidence of importance.
Assumptions and dependence: independence is violated by seller and time clustering (handled only for the headline tests); chi-square expected counts are large; rank-based tests avoid normality; time autocorrelation was acknowledged but not modelled. Correlation is not causation: late orders may carry other problems, and category effects are confounded with geography and weight.
Practical significance: same-state, Feb-Mar 2018 and late-vs-score effects are large; category, weekday, hour and seller-state effects are small or negligible.

## 5. Feature-target relationships and candidate feature inventory [Section 7]

Strength column: rough correlation-like scale (|Spearman|, |2*AUC-1|, Cramer's V, sqrt(eta^2)), comparable only approximately. **Weak linear correlation is not a reason to drop a feature.**

| Feature | Role | Known when | Duration | Late | Dissatisfaction | Leakage risk / note |
|---|---|---|---|---|---|---|
| distance_primary_km (and max) | candidate | purchase | rho 0.54 | AUC 0.60 | AUC 0.55 | low; log-transform; 490 missing + flag |
| same_state | candidate | purchase | rho -0.50 | AUC 0.42 | AUC 0.46 | low; overlaps distance |
| customer_state | candidate | purchase | eta^2 0.243 | V 0.154 | V 0.097 | low; regime-dependent regional pattern |
| seller_state_primary | candidate | purchase | eta^2 0.007 | V 0.047 | V 0.037 | low |
| category_primary | candidate | purchase | eta^2 0.017 | V 0.038 | V 0.067 | low; group rare, explicit 'unknown' |
| price_total | candidate | purchase (cart final?) | rho 0.09 | AUC 0.53 | AUC 0.54 | low-uncertain |
| freight_total | candidate | purchase (cart final?) | rho 0.41 | AUC 0.59 | AUC 0.59 | proxy for distance/weight |
| freight_to_price | candidate | purchase | rho 0.13 | AUC 0.52 | AUC 0.52 | low; extreme tail |
| weight_total_g, volume_total_cm3 | candidate | purchase (snapshot) | rho 0.08 / 0.06 | AUC 0.52 / 0.51 | AUC 0.53 / 0.53 | catalog snapshot; r = 0.78 with each other |
| n_items | candidate | purchase | rho -0.03 | AUC 0.49 | AUC 0.56 | low; relevant for dissatisfaction |
| n_sellers / multi_seller | candidate | purchase | rho -0.05 | AUC 0.49 | AUC 0.52 | **uncertain, paradoxical; investigate first** |
| n_products, n_categories | candidate | purchase | rho -0.04 | AUC 0.49 | AUC 0.53 | redundant with n_items |
| photos_mean, desc_len_mean | candidate | purchase (snapshot) | rho -0.03 | AUC 0.49 | AUC 0.48 | weak; 2.2% missing |
| promised_days | candidate | **uncertain** (checkout?) | rho 0.50 | AUC 0.48 | AUC 0.53 | verify availability |
| approval_lag_h | candidate | approval | rho 0.10 | AUC 0.54 | AUC 0.51 | requires approval |
| purchase weekday / hour | candidate | purchase | eta^2 0.008 | V 0.016 | V 0.013 | negligible |
| purchase_month / time index | candidate | purchase | eta^2 0.046 | V 0.190 | V 0.108 | **avoid raw month**: memorises regimes, only 20 months |
| payment type / instalments / voucher | candidate | uncertain | rho 0.05 | AUC 0.52 | AUC 0.53 | verify timing |
| pit_seller_mean_days / late_rate | PIT | purchase (history) | rho 0.23 | AUC 0.57 | AUC 0.56 | **naive version leaks (0.33)**; >= 5 prior delivered orders |
| pit_seller_low_rate | PIT | purchase (history) | n/a | n/a | AUC 0.56 | use answer timestamps as-of |
| sys_trailing_late_rate (14 d) | PIT | purchase (history) | rho 0.00 | AUC 0.55 | AUC 0.52 | modest; tracks weekly regime (0.37) |
| regional trailing performance; seller volume/tenure so far | PIT | purchase (history) | not computed | not computed | not computed | candidates for Phase 3 |
| handoff_h | retrospective | after handoff | rho 0.35 | AUC 0.63 | AUC 0.58 | never an early input |
| transit_days, days_late | retrospective | after delivery | rho 0.90 / 0.42 | AUC 0.93 / 1.00 | AUC 0.67 / 0.68 | **leakage** for delivery models; legal only for post-delivery dissatisfaction |
| review fields, order_status, carrier/delivery dates | retrospective | after | - | - | - | never inputs |
| days_purchase_to_delivery, late, score <= 2 | targets | outcome | - | - | - | proposed definitions |
| order/customer/seller/product ids, zip prefixes | identifiers | - | - | - | - | strings; join keys only |

### Full candidate feature inventory (generated by the notebook, Section 7)

| feature | role | source | meaning | type | vs duration | vs late | vs dissatisfaction | preprocessing | available | leakage risk | next action |
|---|---|---|---|---|---|---|---|---|---|---|---|
| distance_primary_km / distance_max_km | candidate | geolocation + sellers + customers | great-circle distance between seller and customer prefix centroids (primary / farthest seller) | continuous, right-skewed | rho=0.54 | AUC=0.60 | AUC=0.55 | log transform; keep missing flag (1.3% missing); centroids are approximate | at purchase (locations known) | low | keep; strongest single feature for duration; compare with state features (they overlap) |
| same_state | candidate | customers + sellers | customer and primary-seller states are equal | binary | rho=-0.50 | AUC=0.42 | AUC=0.46 | none | at purchase | low | keep; large effect on duration (d = -1.2) and lateness; may be redundant with distance |
| customer_state | candidate | customers | destination state | nominal (27 levels) | eta2=0.243 | V=0.154 | V=0.097 | target/frequency encoding or one-hot with rare-level grouping; evaluate with chronological split | at purchase | low | keep; clear regional gradient; the regional pattern is also regime-dependent |
| seller_state_primary | candidate | sellers | state of the primary seller | nominal (23 levels) | eta2=0.007 | V=0.047 | V=0.037 | rare-level grouping | at purchase | low | low priority for duration (eta2 ~ 0.01) but shows a lateness difference; test later |
| category_primary | candidate | products + translation | English category of the highest-priced item | nominal (73 levels, 1 'unknown') | eta2=0.017 | V=0.038 | V=0.067 | group rare categories; explicit 'unknown'; consider target encoding inside CV folds | at purchase | low | keep as secondary feature; effect mostly via weight/geography; matters a bit more for dissatisfaction |
| price_total | candidate | order_items | sum of item prices | continuous, heavy right tail | rho=0.09 | AUC=0.53 | AUC=0.54 | log transform | at purchase (cart assumed final) | low-uncertain: cart may change after checkout | keep; weak for duration/late, modest for dissatisfaction |
| freight_total | candidate | order_items | sum of freight charges | continuous, heavy right tail | rho=0.41 | AUC=0.59 | AUC=0.59 | log transform; note it already encodes distance and weight | at purchase (cart assumed final) | low-uncertain | keep but check redundancy with distance/weight |
| freight_to_price | candidate | order_items | freight divided by item price | continuous, extreme right tail | rho=0.13 | AUC=0.52 | AUC=0.52 | log or winsorise in model-specific steps | at purchase | low | weak everywhere; test, do not drop on correlation alone |
| weight_total_g / weight_max_g | candidate | products | total / heaviest item weight | continuous, right-skewed | rho=0.08 | AUC=0.52 | AUC=0.53 | log; 26 item rows zero/missing weight -> flag, no silent fix | at purchase (catalog snapshot) | low-uncertain: snapshot without history | keep; weak linear, may interact with distance |
| volume_total_cm3 | candidate | products | sum of L x H x W per item | continuous, right-skewed | rho=0.06 | AUC=0.51 | AUC=0.53 | log; correlated with weight (0.78) | at purchase (catalog snapshot) | low-uncertain | keep one of weight/volume or both with care for linear models |
| n_items | candidate | order_items | number of item rows | discrete | rho=-0.03 | AUC=0.49 | AUC=0.56 | cap at 4+ | at purchase | low | unexpectedly relevant for dissatisfaction (partly multi-seller); keep |
| n_sellers / multi_seller | candidate | order_items | number of distinct sellers in the order | discrete / binary | rho=-0.05 | AUC=0.49 | AUC=0.52 | binary flag; only 1.3% of orders | at purchase | UNCERTAIN: unexplained relationship (faster and less late, yet 49% low scores); possible measurement artefact | investigate before use; do not assume causal |
| n_products / n_categories | candidate | order_items + products | distinct products / categories in the order | discrete | rho=-0.04 | AUC=0.49 | AUC=0.53 | cap | at purchase | low | redundant with n_items; low priority |
| photos_mean / desc_len_mean | candidate | products | average photo count / description length of items | discrete / continuous | rho=-0.03 | AUC=0.49 | AUC=0.48 | missing for 2.2% (products without listing data) -> indicator + median or 'unknown' | at purchase (catalog snapshot) | low-uncertain | weak; keep for dissatisfaction experiments only |
| promised_days | candidate | orders | estimated delivery date minus purchase time | continuous | rho=0.50 | AUC=0.48 | AUC=0.53 | none | UNCERTAIN: assumed shown at checkout | medium: if the promise is set using information not available at the prediction time; REGIME-DEPENDENT: the policy changed around 2018-05-23 (median 20.3 -> 33.1 days) | verify availability and when the policy changed; informative for duration (rho 0.50) but weakly protective for lateness; do not assume a constant promise rule |
| approval_lag_h | candidate | orders | hours from purchase to approval | continuous, right-skewed | rho=0.10 | AUC=0.54 | AUC=0.51 | log1p; 160 missing (no approval) | at approval only | medium: defines the prediction moment (needs approval) | keep if prediction time is approval; weak |
| purchase_weekday / purchase_hour | candidate | orders | calendar descriptors of purchase time | nominal / ordinal-cyclic | eta2=0.008 | V=0.016 | V=0.013 | cyclic or categorical | at purchase | low | negligible for lateness (V ~ 0.01); small for duration |
| purchase_month / trend index | candidate | orders | month of purchase or a time index | ordinal / continuous time | eta2=0.046 | V=0.190 | V=0.108 | do not one-hot calendar months: the data cover 20 months, not a seasonal cycle | at purchase | medium: encodes the period, so it can only memorise regimes | avoid as a raw feature; prefer trailing system-state features |
| payment_type_first / max_installments / uses_voucher | candidate | payments | first payment method, maximum instalments, voucher flag | nominal / discrete / binary | rho=0.05 | AUC=0.52 | AUC=0.53 | rare-type grouping; 'not_defined' = 3 rows | UNCERTAIN: probably at/after approval | medium: payment records may be added later (80 orders with sequence gaps) | weak so far; verify timing before using |
| pit_seller_mean_days / pit_seller_late_rate | PIT | orders + order_items | primary seller's mean duration / late rate over earlier orders already delivered before purchase (>= 5 orders) | continuous | rho=0.23 | AUC=0.57 | AUC=0.56 | min-history rule; shrink towards the global mean for small histories; NaN for new sellers + flag | at purchase (history only) | HIGH if computed over the whole period: naive version is inflated (rho 0.33 vs 0.23) | build with as-of logic only; reuse the searchsorted pattern; validate with a time split |
| pit_seller_low_rate | PIT | orders + reviews | share of low scores in the seller's earlier orders whose reviews were already answered | continuous | n/a | n/a | AUC=0.56 | min 5 reviews; shrinkage | at purchase (history only) | HIGH if answer timestamps are ignored | build with answer-time as-of logic |
| sys_trailing_late_rate | PIT | orders | late rate of all orders delivered in the 14 days before the purchase | continuous | rho=-0.00 | AUC=0.55 | AUC=0.52 | need >= 50 deliveries in the window; choose window by validation | at purchase (history only) | medium: a window ending after purchase would leak | candidate: tracks the weekly regime (see the weekly correlation above) but separates individual late orders only modestly; evaluate window length by validation |
| regional trailing late rate / duration (state, 14-30 days) | PIT | orders + customers | same idea restricted to the customer state | continuous | - | - | - | min counts per state; shrink | at purchase (history only) | medium | not computed in this notebook; candidate for Phase 3 |
| seller order volume / tenure so far | PIT | order_items + orders | seller's number of earlier orders and days since first order | discrete / continuous | - | - | - | log | at purchase (history only) | medium: counts must use only earlier orders | not computed here; candidate for Phase 3 |
| handoff_h | retrospective | orders | hours from approval to carrier handoff (seller phase) | continuous | rho=0.35 | AUC=0.63 | AUC=0.58 | carrier-before-approval rows flagged | after approval (known after handoff) | HIGH for any early model | analysis only; usable as feature only for a model run after handoff |
| transit_days | retrospective | orders | days from carrier handoff to delivery | continuous | rho=0.90 | AUC=0.93 | AUC=0.67 | - | after delivery | HIGH (it is nearly the target) | never an input to delivery models |
| days_late / late (as input) | retrospective | orders | delivery vs promise | integer / binary | rho=0.42 | AUC=1.00 | AUC=0.68 | - | after delivery | HIGH for delivery models; valid only for a post-delivery dissatisfaction model | keep out of early models; strongest dissatisfaction correlate |
| review fields (score, comment, creation/answer time) | retrospective | reviews | customer feedback | ordinal / text / datetime | - | - | - | - | after delivery | HIGH (target for dissatisfaction) | never an input to delivery or early dissatisfaction models |
| order_status, carrier date, delivery date | retrospective | orders | lifecycle fields | nominal / datetime | - | - | - | - | after approval | HIGH | never inputs; define populations and targets only |
| days_purchase_to_delivery | target | orders | regression target (proposed) | continuous, skewed | - | - | - | model on log scale or with robust loss; decide in Phase 4 | outcome | - | primary delivery target; approval-based variant kept for comparison |
| late (calendar-date rule) | target | orders | classification target (proposed) | binary, 7.5% positive in development | - | - | - | no balancing applied; metrics decided in Phase 5 | outcome | - | proposed definition; base rate shifts strongly by regime and also with the promise policy (late 7.7% -> 0.6% for 23-31 May 2018 purchases) |
| low review score (<= 2) | target | reviews | dissatisfaction target candidate (13.5% positive) | binary | - | - | - | decide threshold and stage before Phase 6 | outcome | - | not final; '== 1' and '<= 3' remain candidates |
| order_id, customer_id, customer_unique_id, seller_id, product_id, zip prefixes | identifier | all | keys and location codes | identifier (string) | - | - | - | keep as strings; never feed raw IDs to a model | - | high-cardinality IDs memorise entities | use for joins and grouping only |

Note: eta^2 for seller state is 0.009 in the delivery section and 0.007 in the inventory because the inventory pools levels with fewer than 300 orders into 'other'.

**Strongest candidates by use case (rough strength, early-known only):**
- Duration: distance (0.54), same_state (0.50), customer_state (0.49), freight (0.41), PIT seller mean days (0.23); `promised_days` (0.50) if its availability is confirmed.
- Late: distance (0.20), freight (0.18), same_state (0.16), customer_state (0.15), PIT seller history (0.14), trailing system late rate (0.10). Raw month (0.19) is strong but should not be used as such.
- Dissatisfaction (early stage): freight (0.18), PIT seller low-score rate (0.12), PIT seller days (0.12), n_items (0.12), distance (0.10), customer state (0.10).

## 6. Potential leakage risks (updated)

1. **Outcomes and post-event fields** (carrier-phase time, delivery date, lateness, review fields, final order status) must never enter delivery models; lateness is legal only for a model run after delivery.
2. **Whole-period seller or system aggregates** include the order itself and the future: naive seller mean has rho 0.33 vs 0.23 point-in-time; for small sellers 0.42 vs 0.17.
3. **Point-in-time rule:** history must be filtered by when the outcome was *observed* (delivery date; review *answer* time), not by purchase date.
4. **Time identity features** (raw month, trend index) let a model memorise the Feb-Mar regime and fail on the later test window.
5. **Regime-dependent promise:** `promised_days` changed policy around 2018-05-23 (median 20.3 -> 33.1 days) and therefore also changes what *late* means; a model trained before the change meets a different promise rule afterwards.
6. **Review timing:** 5.9% of reviews are dated before delivery; review dates and answer times are post-event by construction.
7. **Uncertain availability:** promised date, cart contents, shipping limit, payment records, catalog snapshot attributes.
8. **Group-level target encodings** (state/category/seller) must be fitted inside training folds only.
9. **Test window discipline:** no threshold, feature choice or transformation may be tuned on 2018-06-01 onwards.

## 7. Preprocessing and feature-engineering recommendations (proposed, for Phase 3)

1. Work on log(1 + days) or a robust loss for duration (skew 3.79 -> -0.02); keep the raw scale for reporting.
2. Keep postal prefixes as strings; use prefix-centroid distance with a missing-distance flag; use log distance.
3. Log-transform price, freight, weight, volume, freight-to-price and basket counts; cap item counts at 4+.
4. Group rare categories and states; keep an explicit 'unknown' for missing categories.
5. Do not drop weak-correlation features on Pearson alone; examine interactions (distance x weight, same_state x distance) and non-linear models first.
6. Build point-in-time seller, regional and trailing-system features with as-of logic (searchsorted pattern in the notebook); use a minimum history and shrink small samples toward the global mean; flag new sellers.
7. Do not use raw calendar month or a time index; evaluate a trailing system state instead. Treat `promised_days` as regime-dependent (a policy change was observed on about 2018-05-23).
8. Split chronologically; keep 2018-06-01..2018-08-31 untouched until final evaluation; expect a lower late base rate in the test window; do not delete Feb-Mar 2018.
9. Define the late and dissatisfaction labels only on delivered (and reviewed) orders; keep undelivered orders as a separate reported group.
10. Decide an early-stage vs post-delivery formulation for dissatisfaction before choosing features.
11. For seller clustering later: sellers with >= 30 delivered orders (candidate), log-transform skewed features, remove duplicates of redundant pairs.
12. Resolve the multi-seller measurement question before treating `n_sellers` as a feature.

## 8. Limitations

- **Association, not causation** throughout. In particular the Feb-Mar 2018 explanation is unknown.
- 20 months of history: no valid statement about annual seasonality; one earlier year only.
- Prefix-centroid distances are approximate (median of coordinate samples per 5-digit prefix); 1.3% of orders have no distance.
- Population limits: results describe delivered orders (and reviewed ones); stuck `shipped` orders and non-responders are absent; late rate is probably understated.
- The development window contains the unusual spike; relationships estimated on it may differ in a calmer period.
- Seller-cluster bootstraps address seller dependence only; time dependence is not modelled; p-values are optimistic.
- The final week of the development window (purchases 23-31 May 2018) has an unusually long promise (33 days), so its late rate (0.6%) is not comparable with earlier weeks.
- Phase 1 quarterly late rates for all periods had already been seen, so the reserved window's *aggregate* base-rate level is not completely blind (no finer analysis was done on it).
- Delivered-order outcomes of single-seller orders are used for seller profiles; multi-seller orders are excluded there.
- All 18 charts were inspected after generation; three were repaired (an empty log-log histogram, squashed axes, an outlier week). Numbers in the text come from printed outputs, not from reading charts.

## 9. Unresolved questions

1. Why do multi-seller orders show faster/on-time delivery but 48.9% low scores? Is the delivery timestamp the first parcel's arrival?
2. What caused Feb-Mar 2018 (and the milder Nov 2017)? The data show the carrier phase slowing; the cause needs outside information.
3. Is the estimated delivery date visible at the chosen prediction time?
4. Are cart contents and shipping limits final at approval?
5. What to do with 956 stuck `shipped` development orders (exclude, report, or model separately)?
6. Which dissatisfaction target (`<= 2` working) and stage (early vs post-delivery)?
7. The promise window was lengthened abruptly from about 2018-05-23, eight days before the reserved window starts. Is a reserved window with a lower, policy-driven late base rate acceptable, or should the window (or the late definition) change? (D-16)
8. Which minimum seller history (>= 30 delivered orders proposed)?
9. Why does `office_furniture` take about 19 days (weight, seller location or handling)?

## 10. Decisions requiring approval

See `docs/DECISIONS.md` (all proposed, none approved; decide **D-16 first**, because every Phase 3 choice depends on the reserved window, then D-23): D-16 reserved test window; D-17 distance method; D-18 multi-seller attribution; D-19 SciPy dependency; D-20 log duration scale; D-21 seller history threshold; D-22 point-in-time rules; D-23 dissatisfaction stage; D-24 keep the Feb-Mar 2018 regime; D-25 no raw time features; D-26 promise window treated as regime-dependent.
