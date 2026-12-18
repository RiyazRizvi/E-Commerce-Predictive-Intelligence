# Phase 3 Learning Notes

Concise notes on the decisions made while building the preprocessing and feature-engineering foundation. They cover this project's implementation and findings only; the general concepts are in `docs/Phase_3_Preprocessing_and_Feature_Engineering_Notes.pdf`. Every concept has the same five fields: **Definition**, **Why it matters**, **Our example**, **Actual finding**, **Interview-ready**. Section numbers refer to `notebooks/03_feature_engineering.ipynb` and to `docs/PHASE_3_FINDINGS.md`. Your understanding of these notes is **pending your review**; nothing here is approved.

---

## 1. A feature registry as the data contract
**Definition.** One place lists every model input with its kind, the stage at which it becomes known, and a status; everything that is not an input (targets, outcomes, identifiers, review fields) is listed as prohibited.
**Why it matters.** Leakage usually enters through a convenient column. A written contract that is checked by tests makes "is this column legal?" a mechanical question.
**Our example.** `src/features/schema.py`: 51 registered inputs with stage (purchase / approval / history / delivery) and status (default / regime / caution / optional). [notebook 3]
**Actual finding.** 33 default inputs per use case (20 numeric, 5 categorical, 8 binary); the post-delivery dissatisfaction stage adds four delivery fields (37). `promised_days`, `n_sellers` and `multi_seller` are registered but off by default because of unresolved issues. The tests assert that no target, outcome, review or identifier column is in any input list, for every use case and status combination.
**Interview-ready.** "I wrote a feature registry with the time each field becomes known and a prohibited-columns list, and I test that no input list intersects it, so leakage prevention is checked, not assumed."

## 2. Prediction time and feature availability
**Definition.** The prediction time is the moment a prediction would be made; a feature is legal only if its value exists then.
**Why it matters.** The same column can be a strong feature or a leak depending on when you predict (for example delivery lateness for a review model).
**Our example.** Working boundary: order approval (D-03, proposed). `approval_lag_h` and the payment fields are known at approval, not at purchase. [3]
**Actual finding.** 33 default inputs at approval, 29 if predicting at purchase (`prediction_time="purchase"` removes four approval-stage inputs). History features are cut at the purchase timestamp, so they are valid under both. Orders with no approval timestamp (14) and orders delivered before approval (27) leave the development populations.
**Interview-ready.** "I tag every feature with when it becomes available and make the prediction time a parameter, so changing that decision changes the feature set in one place."

## 3. A population is a rule, and undelivered is not on time
**Definition.** The modelling population is the set of rows for which the target is observable and the features are legal; everyone else has a missing target and a reason.
**Why it matters.** Labelling undelivered orders as on time (or zero days) would invent outcomes and bias the model; silently dropping them hides who the model will actually see.
**Our example.** Sequential inclusion rules with counts per window, and an exclusion reason for every excluded order. [2]
**Actual finding.** 80,450 development orders become 77,826 delivery-eligible; reasons include shipped 956 (1,107 across all windows), canceled, unavailable, invoiced, no approval, delivery before approval. The 77,867 of Phase 2 became 77,826 because 14 lack approval and 27 were delivered before approval.
**Interview-ready.** "I keep the target missing for undelivered orders, document every exclusion with a reason and count, and report how the population changed from the previous phase."

## 4. Target definitions and their alternatives
**Definition.** A target is a precise rule that turns raw fields into a label; alternatives are recorded so the choice can be tested later.
**Why it matters.** Rules that look alike (raw timestamp vs calendar date; latest vs first review) give different labels.
**Our example.** Late = date(delivered) > date(promised); poor review = latest score <= 2; duration measured from purchase. [2]
**Actual finding.** Development late rate 7.53% (5,862 of 77,826); poor review 13.55% (score == 1: 10.39%, score <= 3: 22.15%); using the first review instead of the latest changes 85 labels. Review ties are broken by `review_id` so the result never depends on row order (no tie exists in this file).
**Interview-ready.** "The promised date is stored at midnight, so I compare calendar dates; I pick the latest review with a deterministic tie-break and keep the alternatives for sensitivity checks."

## 5. Point-in-time (as-of) historical features
**Definition.** A historical feature for an order uses only outcomes that were already observed, strictly before the order's cut-off time.
**Why it matters.** A seller's whole-period rate contains the future and the current order's own outcome; the model would learn something unavailable in production.
**Our example.** Seller mean duration, late rate and poor-review rate, trailing system and state late rates, all as of the purchase timestamp with `np.searchsorted(side="left")`. [4]
**Actual finding.** The Phase 3 notes' example gives 1/3 on Jan 10, not 3/5. On real data, tripling every outcome observed from 2018-06-01 on changes no development feature; changing one order's outcome changes no feature of any order purchased before that outcome was observed.
**Interview-ready.** "I look up history with a strict as-of cut-off and prove it by perturbing future outcomes and checking that earlier features do not move."

## 6. Observation time is not purchase time
**Definition.** An outcome becomes known when it is observed (delivery date, review answer date), which can be long after the purchase.
**Why it matters.** Ordering rows by purchase date alone lets a slow delivery from last week look "known" when it is not.
**Our example.** Seller history pools use delivery dates and review answer dates as the observation times. [4, 11]
**Actual finding.** Median delivery takes 11 days but the tail reaches 209; in the fold training sets, 1,510 to 4,188 rows are excluded per fold because they were purchased before the validation start but not yet delivered.
**Interview-ready.** "A label is usable only after it is observed, so my training rule requires both the purchase and the label observation to precede the validation window."

## 7. Minimum history, fallbacks and missing-history indicators
**Definition.** A rate from very few outcomes is mostly noise, so a minimum count is required; below it the value is missing, flagged, and filled later from training data.
**Why it matters.** A late rate from one order is 0% or 100%; filling it with a global mean computed on all data would leak.
**Our example.** At least 5 earlier outcomes per seller (D-22); NaN plus `hist_seller_delivery_missing`; the pipeline's median imputer, fitted on the training fold, is the fallback. [4, 5]
**Actual finding.** 83.2% of development orders have seller delivery history (16.8% do not); coverage rises from 0% in 2016 to about 87% by mid-2017. With 5 outcomes the late-rate half-width is about 12 points, so shrinkage remains an open question. No learned value is stored in the feature table.
**Interview-ready.** "I keep the feature table free of learned statistics: missing history is NaN with an indicator, and the fallback is fitted on the training fold."

## 8. Multi-seller orders and attribution
**Definition.** When an order has several sellers, an outcome cannot be assigned to one of them without an arbitrary choice.
**Why it matters.** Attributing it to the "primary" seller puts noise into that seller's history and hides the others.
**Our example.** Outcome pools use single-seller orders only; each seller of an order is looked up separately and values are combined per order; the order has history only if every seller qualifies. [4]
**Actual finding.** 1,278 multi-seller orders (1.2% of development orders). A test changes only multi-seller outcomes and confirms that no seller-history feature changes. `n_sellers` stays off by default until the Phase 2 paradox (faster and on time, yet 48.9% low scores) is understood.
**Interview-ready.** "I never attribute a shared outcome to one party: pools are single-seller and each seller of a multi-seller order is looked up on its own."

## 9. Missing values: why they are missing decides the treatment
**Definition.** Missingness can be structural (the value cannot exist), a data gap, or an error; the treatment and whether to add an indicator follow from the reason.
**Why it matters.** Imputing a structural gap as if it were random hides information; imputing with statistics from all data leaks.
**Our example.** A table gives each feature its reason, treatment and whether an indicator is useful; median for numerics, most-frequent for flags, `unknown` for categories. [5]
**Actual finding.** The largest gaps are structural: no seller history (15.7% of development orders), no review history (16.7%), no state window (5.1%). Geographic gaps are small (distance 0.51%, 398 orders; 279 customers and 7 sellers have no centroid) and weight gaps tiny (16 orders). Targets are never imputed; every feature with gaps has a documented reason.
**Interview-ready.** "Most of our missingness is 'not enough history yet', so I flag it, impute inside the fold from training data, and never impute a target."

## 10. Outliers: flag, understand, keep valid extremes
**Definition.** An outlier is an unusual value; it is invalid only if a business or data rule says so.
**Why it matters.** Removing real extreme deliveries hides exactly the cases a late-risk model must learn.
**Our example.** Tukey-fence counts per feature; durations over 60 and 100 days kept; capping demonstrated only as an experimental alternative fitted on a training fold. [6]
**Actual finding.** 7.96% of orders are above the price fence, 9.66% above the freight fence, 14.11% above the weight fence; 292 deliveries exceed 60 days (98.6% late) and 63 exceed 100. Rows removed because of outliers: 0. The only exclusions are rule-based: 41 development orders without approval or delivered before approval.
**Interview-ready.** "I flag statistical outliers but remove only records that break a documented rule; extreme but real delivery times are the signal, not noise."

## 10b. Mixed-scale features and why "weight 0 g" became missing
**Definition.** Data-quality rules translate physical impossibilities into missing values instead of leaving them as numbers.
**Why it matters.** A zero weight summed into an order total silently understates it and corrupts ratios and scaling.
**Our example.** Zero weights are treated as missing; sums stay NaN when every item is missing; `weight_incomplete` flags partial information. [5]
**Actual finding.** 4 products have a recorded weight of 0 g; 16 development orders have an item whose weight is missing or zero, and `weight_incomplete` flags them. The Phase 2 code summed the zeros; the module no longer does.
**Interview-ready.** "I convert impossible values to missing and flag them, instead of letting them pass as real measurements."

## 11. One-hot encoding, rare and unseen categories
**Definition.** One-hot encoding turns a category into 0/1 columns; rare levels can be grouped; a level never seen in training can map to an 'infrequent' column.
**Why it matters.** A model must never crash on a new category, and rare levels create columns that are mostly zeros and unstable.
**Our example.** `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.002)` after filling missing with `unknown`; identifiers are not inputs. [7]
**Actual finding.** In fold 4, `category_primary` drops from 72 training levels to 41 columns and `customer_state` from 27 to 24 (AC, AM, AP, RR grouped). A state never seen in training (`ZZ`) activates the infrequent column. Because grouping is fitted on each training set, the encoded width differs by fold (112 to 117 columns).
**Interview-ready.** "Rare-category grouping is learned on the training fold, unseen categories fall into an infrequent bucket, and I save each fitted schema because its width depends on the fold."

## 12. Scaling depends on the model family
**Definition.** Scaling changes units; standardisation centres and rescales by the training mean and standard deviation, robust scaling uses median and IQR.
**Why it matters.** Distance-based and penalised models are sensitive to units (grams vs kilometres); trees are not.
**Our example.** `StandardScaler` for linear and distance pipelines, `RobustScaler` as an option, nothing for trees; always fitted on the training fold. [8]
**Actual finding.** `weight_total_g` has a training maximum of 184,400 g: 37.7 standard deviations after standardisation and 100 IQRs after robust scaling, so both keep the extreme; scaling does not remove outliers. Validation means are not exactly zero (for example -0.029), because the scaler never sees validation data.
**Interview-ready.** "Scaling is a model-family choice, and the scaler is fitted on the training fold; if it were fitted on all data, the validation set would leak into the preprocessing."

## 13. Log transformations: a candidate, not a verdict
**Definition.** log(1 + x) compresses a long right tail and is defined for zero.
**Why it matters.** It can stabilise linear models, but lower skewness does not prove better predictions, and a log target changes the loss and the back-transform.
**Our example.** 14 numeric inputs marked as log candidates; `log_mode` replace / both / none; an unfitted `TransformedTargetRegressor` for the raw-vs-log target comparison. [9]
**Actual finding.** Skew: price 10.09 to 0.28, weight 6.61 to 0.44, volume 7.37 to 0.04, target 3.79 to -0.02; counts stay skewed (`n_products` 6.13 after log1p). The decision is deferred to a Phase 4 comparison measured in days.
**Interview-ready.** "I prepared both versions and a raw-vs-log target switch, but I will decide on validated error in days, not on skewness."

## 14. Multicollinearity and VIF
**Definition.** VIF regresses each feature on all the others; VIF = 1/(1 - R²) says how much of a feature is linearly redundant.
**Why it matters.** Redundant inputs make linear coefficients unstable and hard to interpret; trees are largely unaffected for prediction.
**Our example.** Auxiliary-regression VIF on the development rows, three designs, before and after a proposed linear subset. [10]
**Actual finding.** Default design: highest VIF 41.9 (`hist_seller_n_prior`; with `hist_seller_orders_placed`, rho 0.99), 14.4 and 14.1 for the two missing-history flags (rho 0.96), 7.0 for `price_total`. Dropping four columns brings the maximum to 3.2 for the delivery designs. The post-delivery design also needs `delivered_transit_days` dropped (rho 0.89 with `delivered_days`). The function matches the inverse-correlation computation to 2.5e-12. Nothing is deleted from the saved table.
**Interview-ready.** "VIF is a warning for linear models: I propose a linear subset, keep everything for trees, and defer model-based selection to the modelling phases."

## 15. Chronological validation with label maturity
**Definition.** Expanding-window validation trains on the past and validates on the next period; label maturity additionally requires each training label to be observed before the validation window starts.
**Why it matters.** Random k-fold breaks time order; purchase-date ordering alone still leaks slow deliveries.
**Our example.** Five folds with two-month validation windows from 2017-08; the reserved June-August 2018 window is never used. [11]
**Actual finding.** Delivery training sizes 16,545 / 24,804 / 33,968 / 47,770 / 60,442 with 8,335 to 13,558 validation rows each. Regimes differ by fold (Nov-2017 peak, Feb-Mar spike, 2018-05-23 promise change), so per-fold results should be reported, not averaged away. 2,438 development labels are observed only after 2018-06-01, so the final-training label policy is an open decision.
**Interview-ready.** "I validate forward in time with mature labels only, keep the last three months untouched, and report per-fold results because the operating regime changes."

## 16. Selection effects hidden in a population
**Definition.** Choosing which rows enter the training population can change the target's meaning.
**Why it matters.** A model trained on a convenient population can look good and fail on the population it will really score.
**Our example.** The early-stage dissatisfaction population requires a delivered order; the post-delivery population requires the review to be answered after delivery. [2]
**Actual finding.** 2,517 development orders have a review but were never delivered, and 69-93% of them are poor reviews (shipped 69.3%, canceled 77.1%, unavailable 84.7%, invoiced 83.0%, processing 93.2%). The post-delivery population has a lower poor-review rate (9.71% vs 13.55%) because reviews answered before delivery are mostly about late orders. Both are documented and the choice is left to you (D-30).
**Interview-ready.** "Before modelling I check who is missing from the training population and whether they differ on the target; here the missing group is much more dissatisfied than the delivered one."

## 17. Seller profiles at a snapshot and their stability
**Definition.** A profile is computed from what was observable before a snapshot date; stability asks whether it predicts the same seller's later profile.
**Why it matters.** A clustering based on unstable or leaked features produces segments that do not last.
**Our example.** Snapshot 2018-03-01 (fit) and a later window to 2018-06-01; minimum-history thresholds from 5 to 100 orders. [12]
**Actual finding.** Threshold 30 keeps 498 sellers at the development end (512 in Phase 2 before deliveries observed after the snapshot were excluded), 375 at the fit snapshot, 229 in both. Price and freight profile features are stable (0.83-0.91); late rate persists only 0.28 and low-score rate 0.40. No clustering was run.
**Interview-ready.** "Seller profiles are computed as of a snapshot and I measure how stable each feature is across a later window before clustering on it."

## 18. Pipelines, ColumnTransformer and fold-independent fitting
**Definition.** A `Pipeline` chains steps; a `ColumnTransformer` routes numeric, binary and categorical columns to their own steps; `fit` learns statistics, `transform` only applies them.
**Why it matters.** One fitted object guarantees the same schema in training and inference and makes per-fold fitting trivial.
**Our example.** Linear, tree and distance factories return unfitted transformers; `with_estimator` and `log_target_regressor` are the future model interface; nothing is trained. [13]
**Actual finding.** Fitted on fold 4's training rows, the preprocessors give 116 columns with zero missing values in both training and validation; a tested case shows the training median fills a missing validation value and that two folds learn different statistics. A fitted preprocessor rejects input with missing columns.
**Interview-ready.** "Preprocessing is a factory that returns an unfitted pipeline, fitted inside each fold, so statistics never cross the train/validation boundary and the schema is reproducible at inference."

## 19. Testing for leakage: perturbation and mutation
**Definition.** A perturbation test changes data that must not matter and checks the output does not change; a mutation test breaks the code on purpose to prove the tests can fail.
**Why it matters.** A green test that cannot fail proves nothing.
**Our example.** Future outcomes perturbed on synthetic and real data; the strict as-of comparison flipped; the maturity condition removed. [15]
**Actual finding.** 65 tests pass. Flipping `side="left"` fails 2 history tests; removing the maturity condition fails 5 split tests; shifting all outcome times 400 days earlier fails 3 real-data history tests. The real-data perturbation cannot see a tie flip because ties are rare, which is why a synthetic tie test exists.
**Interview-ready.** "I test the leakage rules by perturbing future data and by mutating the code to confirm the tests fail when the rule is broken."

## 20. Test-window history and the line between production and leakage
**Definition.** As-of features for a later row may legitimately use outcomes observed earlier, including earlier rows of the reserved window; nothing is fitted from them.
**Why it matters.** It mirrors production but makes reserved-window targets influence reserved-window inputs, which a reader may mistake for leakage.
**Our example.** `HistoryConfig(freeze_history_at=...)` freezes history at 2018-06-01 as the stricter alternative. [4]
**Actual finding.** Current default: as-of through the window (a deterministic lookup, no fitting). The freeze option is tested: perturbing all outcomes from the freeze date changes no row at all. Which setting to use is open (D-32).
**Interview-ready.** "Production features use everything observed so far; I made the stricter 'frozen at the boundary' mode available and let the owner choose which matches the evaluation protocol."
