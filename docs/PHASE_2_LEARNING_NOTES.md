# Phase 2 Learning Notes

Concise concept notes. Every concept has the same five fields: **Definition**, **Why it matters**, **Our example**, **Actual finding**, **Interview-ready**. Notebook sections refer to `notebooks/02_eda.ipynb`. Understanding is **pending your review**; nothing here is marked as mastered.

---

## 1. Development window and a sealed test period
**Definition.** Data is split by time; the later part is reserved for one final evaluation and never used to make choices.
**Why it matters.** Any feature choice, threshold or transformation tuned while looking at the test data makes the final score optimistic (selection leakage).
**Our example.** Purchases from 2018-06-01 to 2018-08-31 (18,971 orders) are only counted (rows and review coverage); all EDA uses the 80,450 earlier orders. [0]
**Actual finding.** The development window contains the Feb-Mar 2018 spike (late 16.6%), and its last weeks have a much longer promise (late 0.6%), so the reserved window will probably have a lower base rate for reasons unrelated to model quality.
**Interview-ready.** "I fixed the chronological holdout before looking at feature-target relationships and asserted in the notebook that no analysis frame contains it. A different base rate in the holdout is expected distribution shift, which I document rather than tune away."

## 2. Skewness and transformations (log, Box-Cox)
**Definition.** Skewness measures asymmetry. A log transform compresses a long right tail; Box-Cox finds the power that makes data most symmetric.
**Why it matters.** Linear models, error metrics and many tests behave better on near-symmetric targets; extreme values dominate squared-error losses.
**Our example.** Delivery duration. [2.1]
**Actual finding.** Skew 3.79 raw, 1.07 after square root, -0.02 after log(1 + days); Box-Cox lambda 0.11 (almost a log). Excess kurtosis 38 raw. The Q-Q plot is straight in the centre and bends at both tails, so log-normal is an approximation.
**Interview-ready.** "The duration is right-skewed; log(1+x) brings skewness to about zero, so I would model on the log scale or use a robust loss, and report errors back on the original scale."

## 3. Pearson vs Spearman correlation
**Definition.** Pearson measures linear association on raw values; Spearman measures monotonic association on ranks.
**Why it matters.** Skewed, non-linear relationships look weaker under Pearson; outliers distort it.
**Our example.** Distance vs duration; freight vs duration. [2.3, 2.4]
**Actual finding.** Distance: Pearson 0.395 raw, **0.555 log-log**, Spearman **0.541**. Freight: Pearson 0.18, Spearman 0.41. The relationships are monotonic but curved.
**Interview-ready.** "A larger Spearman than Pearson tells me the relation is monotonic but curved or outlier-affected; I check log scales before concluding it is weak."

## 4. Covariance vs correlation
**Definition.** Covariance is the joint variability in the variables' units; correlation rescales it to [-1, 1].
**Why it matters.** Covariance values cannot be compared across variables or units.
**Our example.** Distance and duration measured with kilometres and with metres. [2.4]
**Actual finding.** cov = 2,341.7 with km and 2,341,728 with metres, while the correlation stays 0.395.
**Interview-ready.** "Covariance depends on units; correlation is unit-free, so I compare correlations, not covariances."

## 5. Correlation is not causation, and confounding
**Definition.** A correlation may come from a third variable or from the reverse direction.
**Why it matters.** Acting on a confounded association gives wrong conclusions.
**Our example.** Freight vs duration; late delivery vs bad reviews. [2.4, 4.5]
**Actual finding.** Freight-duration Spearman 0.41, but freight correlates 0.58 with distance and 0.49 with weight; within distance quartiles the freight-duration correlation drops to 0.10-0.28. Late orders get 64.2% low scores vs 9.5%, yet late orders may also suffer other problems.
**Interview-ready.** "I stratify or condition on the likely confounder and see how much of the association remains; I describe results as association unless the design supports causation."

## 6. Heteroscedasticity (non-constant spread)
**Definition.** The variability of the target changes with a predictor.
**Why it matters.** It breaks the equal-variance assumption of ordinary least squares and makes prediction intervals wrong.
**Our example.** Duration spread by distance decile. [2.3]
**Actual finding.** The IQR grows from 4.3 days (nearest decile) to 12.1 days (farthest); the 95th percentile rises from 15.5 to 43 days.
**Interview-ready.** "The spread of delivery time grows with distance, so a constant-variance linear model is misspecified; a log target, weighted fitting or tree models are better choices, and I will check residual plots."

## 7. Probability distributions and the normal distribution (practical use)
**Definition.** A distribution describes how values are spread; the normal is symmetric and bell-shaped.
**Why it matters.** Many tests and linear-model diagnostics assume approximately normal residuals or sampling distributions.
**Our example.** Normal Q-Q plot of log(1 + days). [2.1]
**Actual finding.** Near-normal in the centre with a heavier upper tail and a floor at short durations. With n = 77,867 a formal normality test would reject anything, so we use the plot and rank-based tests where tails matter.
**Interview-ready.** "I judge normality with Q-Q plots and effect sizes, not with a p-value that is bound to be tiny at large n."

## 8. Hypothesis testing: null, alternative, p-value
**Definition.** H0 is "no effect"; the p-value is the probability of data at least this extreme if H0 were true.
**Why it matters.** It tells whether an observed difference could be noise, not whether it is large or important.
**Our example.** 15 recorded tests [6], e.g. late rate in Feb-Mar 2018 vs other months (chi-square 2,368, p < 1e-300).
**Actual finding.** 13 of 15 tests are far below the Bonferroni threshold 0.0033, including a duration-by-weekday effect with eta^2 = 0.008 (p = 1.7e-111). The two weakest tests, **weekday vs late (p = 0.0043, V = 0.016)** and **hour vs late (p = 0.022, V = 0.011)**, are not significant after correction. A tiny p-value therefore does not mean an important effect, and a borderline p-value goes with a negligible effect.
**Interview-ready.** "A p-value answers 'is it distinguishable from noise?'. I report an effect size and an interval beside it, and I correct for the number of tests I ran."

## 9. Effect size (Cohen d, Cramer's V, eta^2, odds/risk ratio, common-language AUC)
**Definition.** A standardised measure of how big an effect is, independent of sample size.
**Why it matters.** It gives practical significance.
**Our example.** Same-state duration, late vs low score, weekday, state vs late, freight late vs on-time. [2.3, 2.6, 3, 4.5]
**Actual finding.** Same-state vs cross-state: Cohen d -1.20 (very large). Late vs low score: odds ratio 17.1, phi 0.42. Weekday on duration: eta^2 0.008 (negligible). State vs late: Cramer's V 0.155 (small to medium); category vs late V 0.036 (tiny). Freight, late vs on-time: P(late > on-time) = 0.587 (weak).
**Interview-ready.** "I use Cohen d for mean differences, Cramer's V for categorical association, odds or risk ratios for 2x2 tables, and the probability of superiority (equal to a single-feature AUC) for rank tests."

## 10. Choosing the test: t-test, Mann-Whitney, chi-square, Kruskal-Wallis
**Definition.** Parametric tests assume a distribution (usually normal); rank-based tests assume less.
**Why it matters.** The wrong test gives misleading p-values.
**Our example.** Same-state duration (Welch on log days, Mann-Whitney as check); freight (Mann-Whitney); late rate across states (chi-square); duration across categories and weekdays (Kruskal-Wallis). [2.3, 2.5, 3]
**Actual finding.** Welch t = -154 on log days with Cohen d -1.20; Kruskal-Wallis H = 1,383 across category groups (eta^2 0.017); chi-square 1,845 across states (V 0.155). Different tests, but all agree on direction here.
**Interview-ready.** "Two groups, roughly normal after transformation: Welch. Skewed or ordinal: Mann-Whitney. Many groups: Kruskal-Wallis. Two categorical variables: chi-square with Cramer's V."

## 11. Confidence intervals, Wilson intervals and the bootstrap
**Definition.** A confidence interval is a range of plausible values for a parameter; the bootstrap builds it by resampling; the Wilson interval is a reliable interval for a proportion.
**Why it matters.** A point estimate without uncertainty hides how reliable a seller's or a state's rate is.
**Our example.** Monthly late rates with Wilson intervals [3.2]; seller late-rate precision [5.1].
**Actual finding.** A seller's late-rate estimate is +/- 9.1 points wide at 10 orders, +/- 5.7 at 30 and +/- 4.5 at 50, against a typical rate near 6%. Monthly intervals are narrow (about +/- 0.5 to 1 point) for months with thousands of orders.
**Interview-ready.** "For proportions I use Wilson rather than the normal approximation, especially with small counts or rates near zero, and I show intervals so small samples are not over-read."

## 12. Non-independent observations and the cluster bootstrap
**Definition.** Observations that share a cluster (same seller) are correlated; treating them as independent shrinks standard errors.
**Why it matters.** Naive p-values and intervals are over-confident.
**Our example.** Resampling **sellers** instead of orders for the same-state effect and for Spearman(distance, duration). [2.3, 6]
**Actual finding.** Same-state ratio 0.536: cluster CI 0.521-0.552 vs naive 0.532-0.540 (about four times wider). Spearman 0.541: cluster CI 0.517-0.563 vs naive about +/- 0.005. Conclusions unchanged, certainty lower.
**Interview-ready.** "When rows cluster, I resample clusters. The point estimate stays the same but the interval is honest."

## 13. Multiple comparisons
**Definition.** Running many tests inflates the chance of a false positive.
**Why it matters.** "Significant" results may be accidents when many are tried.
**Our example.** 15 tests in the family; Bonferroni threshold 0.05/15 = 0.0033. [6]
**Actual finding.** Two tests fall above the threshold (weekday vs late p = 0.0043, hour vs late p = 0.022), both with negligible effects; the other 13 pass easily because n is large. The per-feature separation screens in Sections 3.5 and 4.7 are descriptive and outside the family.
**Interview-ready.** "I keep tests few and planned, state the family and adjustment, and let effect sizes decide what matters."

## 14. Univariate, bivariate and multivariate analysis
**Definition.** One variable; two variables; several at once.
**Why it matters.** Bivariate patterns can weaken, vanish or reverse once another variable is considered.
**Our example.** Univariate: duration distribution. Bivariate: duration by distance, late rate by state. Multivariate: Spearman matrix and within-quartile freight analysis. [2.1-2.8]
**Actual finding.** Freight looks like a strong driver (0.41) in two dimensions but much weaker within distance bands (0.10-0.28); weight-volume correlate 0.78.
**Interview-ready.** "I start univariate, move to bivariate, then check whether the bivariate story survives conditioning on the main confounders."

## 15. Multicollinearity (preview)
**Definition.** Predictors that are strongly correlated with each other.
**Why it matters.** Linear models become unstable and coefficients hard to interpret; tree models are less affected.
**Our example.** Weight, volume, price, distance, freight and the promised window. [2.8]
**Actual finding.** Weight-volume 0.78, distance-promise 0.64, distance-freight 0.58, price-weight 0.55; for sellers, average price vs freight share -0.89 and mean score vs low-score rate -0.93. VIF itself belongs to Phase 3.
**Interview-ready.** "Collinearity inflates the variance of linear-model coefficients; I check pairwise correlations early, then VIF, and keep one of a redundant pair or use regularisation."

## 16. Direct standardisation (mix vs performance) - explaining a spike
**Definition.** Apply one period's group-specific rates to another period's group mix to see how much of a change is only a change in mix.
**Why it matters.** It separates "different customers" from "worse service".
**Our example.** Feb-Mar 2018 late rate vs the rest. [3.7]
**Actual finding.** 16.62% vs 4.74%. Baseline state rates on the Feb-Mar state mix give 4.67% (distance 4.72%, category 4.75%). The deterioration is broad: 16 of 16 states worse, sellers above 15% late up from 2.6% to 52.0%, carrier phase median 7.2 -> 10.6 days.
**Interview-ready.** "I tested the mix explanation by direct standardisation and rejected it; the data show where and in which phase service slowed, not why."

## 17. Non-stationarity, regimes and seasonality claims
**Definition.** Statistical properties (here the late-delivery base rate) change over time.
**Why it matters.** Models trained on one regime can fail on another; random splits hide this.
**Our example.** Monthly late rate; same months in two years. [3.2, 3.6]
**Actual finding.** Most months 2.8-6.6%; Nov 2017 12.4%, Feb 2018 14.1%, Mar 2018 19.0%. The same calendar months in 2017 were normal (3.0%, 4.6%). Twenty months can show a regime, not a seasonal cycle.
**Interview-ready.** "I avoid raw calendar month as a feature with under two years of data; I prefer trailing, point-in-time system features and chronological validation."

## 18. Point-in-time features (leakage in history)
**Definition.** A historical feature computed only from information that was known when the prediction would be made.
**Why it matters.** Whole-period aggregates include the future and the order itself, so they look stronger offline than they can be in production.
**Our example.** Seller mean duration vs the order's own duration. [2.7]
**Actual finding.** Naive Spearman 0.329 vs point-in-time 0.231 on the same 65,827 orders; for sellers with <= 10 orders, 0.416 vs 0.167. Filter by when the **outcome was observed** (delivery date; review answer time), not by purchase date.
**Interview-ready.** "A feature that looks stronger when computed carelessly is a leakage alarm. I compute it as-of the prediction time and compare."

## 19. Retrospective analysis vs predictive features (the availability ladder)
**Definition.** Variables are ordered by when they become known: purchase < approval < handoff < delivery < review.
**Why it matters.** A model can only use what exists at its prediction moment; retrospective relationships overstate what is predictable early.
**Our example.** One-feature separation for dissatisfaction. [4.7]
**Actual finding.** After delivery: duration 0.70, days late 0.68, carrier days 0.67. At or before approval: freight 0.59, seller history 0.56, items 0.56, distance 0.55. Most of the visible lateness-score link is unavailable early.
**Interview-ready.** "Before reporting a feature's strength I ask when it is known; a strong retrospective association says little about an early-stage model."

## 20. Measurement artefacts and paradoxes
**Definition.** A recorded value may not measure what we assume.
**Why it matters.** Interpreting an artefact as a real effect leads to wrong features and wrong decisions.
**Our example.** Multi-seller orders. [3.5, 4.6]
**Actual finding.** They look faster and almost never late (1.4% vs 7.6%) yet have 48.9% low scores vs 13.1% (48.6% vs 9.0% among on-time orders); they are *more* often delivered, so cancellations do not explain it. A plausible, **unverified** explanation: the recorded delivery date reflects only the first parcel.
**Interview-ready.** "When a variable contradicts business intuition I check the measurement process before interpreting it, and I say plainly when the explanation is a hypothesis."

## 21. Survivorship and population limits
**Definition.** Analysing only cases that survived a process (delivered, reviewed) biases results.
**Why it matters.** The reported rate may be better or worse than the true one.
**Our example.** Late rate among delivered orders; review coverage. [3.1, 4]
**Actual finding.** 7.53% late among delivered development orders; the 956 stuck `shipped` orders are unlabelled, and counting them all late gives 8.65% (a bound). 99.28% of delivered orders have a review.
**Interview-ready.** "I state the eligible population and give a sensitivity bound for what is excluded."

## 22. Rate stability, minimum history and persistence
**Definition.** A rate estimated from few events is noisy; persistence asks whether a unit's rate stays stable over time.
**Why it matters.** Segmentation or features built on noisy or non-persistent rates mostly encode luck.
**Our example.** Seller late rate, delivery days and review score. [5.1]
**Actual finding.** Late-rate half-width +/- 9.1 points at 10 orders, +/- 5.7 at 30. First- vs second-half Spearman for sellers with >= 40 orders: delivery days 0.54, review score 0.35, **late rate only 0.25** (lateness is dominated by system-wide regimes). Candidate threshold: >= 30 delivered orders (512 sellers).
**Interview-ready.** "Before treating a rate as a trait I check its noise at the available volume and its persistence over time; otherwise I shrink it or leave it out."

## 23. Concentration (Gini, Lorenz curve)
**Definition.** How unequally a quantity is spread across units.
**Why it matters.** A few large units dominate pooled statistics, and unweighted clustering is dominated by many tiny units.
**Our example.** Seller order volume. [5.1]
**Actual finding.** Gini 0.78 (orders) and 0.79 (revenue); the top 10% of sellers handle 67.6% of orders and the bottom half 3.8%.
**Interview-ready.** "I look at concentration before clustering or averaging over units; I set a minimum volume and consider weighting."

## 24. A label that depends on a policy: promise-dependent lateness
**Definition.** "Late" compares delivery with a promise; if the promise rule changes, the label changes even when delivery speed does not.
**Why it matters.** A late-delivery model learned under one promise policy may be miscalibrated under another; evaluation on a period with a different policy is not like-for-like.
**Our example.** Promised window by purchase date. [3.7b]
**Actual finding.** The median promise rose from 20.3 days (purchases 1-22 May 2018) to 33.1 days (23-31 May; 16.2 -> 25.2 days between 22 and 23 May), while the median actual duration stayed near 11 days; late fell from 7.7% to 0.6%. The cause is not in the data, and the change precedes the reserved window by eight days.
**Interview-ready.** "I check how the target is constructed as well as how the world behaves: a label derived from a promise inherits changes in promise policy, so I monitor the promise as well as performance."
