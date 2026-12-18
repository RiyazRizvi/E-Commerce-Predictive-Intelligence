# E-Commerce Predictive Intelligence — Master Development Checklist

## Phase 0 — Problem Definition & Architecture
Learning priority: Completed

- [x] Define business problem and proposed solution
- [x] Finalize core and optional use cases
- [x] Select dataset and technology stack
- [x] Design high-level architecture
- [x] Create project blueprint PDF
- [x] Initialize project folder and environment

## Phase 1 — Dataset Understanding & Validation
Learning priority: Nearly completed

- [x] Inspect all nine datasets
- [x] Understand primary, foreign and composite keys
- [x] Validate cardinality and referential integrity
- [x] Investigate missing values and duplicates
- [x] Investigate chronological inconsistencies
- [x] Understand granularity and join explosion
- [x] Validate preliminary use case feasibility
- [ ] Understand censoring and survivorship bias
- [ ] Review target definitions and leakage risks
- [ ] Finalize essential decisions and documentation

## Phase 2 — Exploratory Data Analysis & Statistics
Learning priority: High

> Status 2026-12-18: **implementation complete** in `notebooks/02_eda.ipynb`; boxes below stay unticked until *you* confirm the concept (conceptual review pending). Notes in brackets say where each topic is demonstrated.

- [x] Mean, median, mode, variance and standard deviation
- [x] Percentiles, quartiles and IQR
- [x] Histograms, box plots and skewness
- [ ] Probability distributions and normal distribution  _(implemented: 02_eda §2.1 Q-Q plot, Box-Cox; learning notes 2, 7)_
- [ ] Covariance and correlation  _(implemented: §2.4, §2.8; learning notes 3, 4)_
- [ ] Pearson vs Spearman correlation  _(implemented: §2.3-2.4; learning note 3)_
- [ ] Correlation vs causation  _(implemented: §2.4, §3.7, §4.5; learning notes 5, 20)_
- [ ] Hypothesis testing, null and alternative hypotheses  _(implemented: §6, 12 tests; learning notes 8, 10)_
- [ ] P-values and statistical significance  _(implemented: §6; learning notes 8, 9, 13)_
- [ ] Confidence intervals  _(implemented: Wilson, bootstrap, cluster bootstrap; learning notes 11, 12)_
- [ ] Univariate, bivariate and multivariate analysis  _(implemented: §2-§5; learning note 14)_
- [ ] Feature-target relationship analysis  _(implemented: §2.4, §3.5, §4.6-4.7, §7)_
- [ ] Temporal, geographical and operational patterns  _(implemented: §2.3, §2.6, §3.2-3.7; learning notes 16, 17)_
- [ ] Document significant statistical findings  _(documented: docs/PHASE_2_FINDINGS.md)_

## Phase 3 — Preprocessing & Feature Engineering
Learning priority: High

> Status 2026-12-18: **implementation complete and verified** (`src/`, `tests/`, `notebooks/03_feature_engineering.ipynb`); boxes below stay unticked until *you* confirm the concept (conceptual review and decision approval pending). Notes in brackets say where each topic is implemented; learning notes are in `docs/PHASE_3_LEARNING_NOTES.md`.

- [ ] Define final target variables and eligible populations  _(implemented: `src/features/targets.py`, notebook §2; decisions D-27..D-30; learning notes 3, 4, 16)_
- [ ] Define prediction-time feature availability internally  _(implemented: `src/features/schema.py` stages and `prediction_time`; D-27, D-38; learning notes 1, 2)_
- [ ] Handle missing values appropriately  _(implemented: schema `MISSINGNESS`, pipelines, notebook §5; D-33, D-34; learning notes 7, 9)_
- [ ] Handle duplicates and inconsistent records  _(implemented: one row per order asserted, review tie-break, delivery-before-approval and no-approval exclusions; D-27, D-29; learning notes 3, 4, 10b)_
- [ ] Outlier detection and treatment  _(implemented: flag-only report, nothing removed, capping experimental; notebook §6; D-34; learning note 10)_
- [ ] Categorical vs numerical variables  _(implemented: registry kinds; learning note 1)_
- [ ] One-hot, ordinal and appropriate categorical encoding  _(implemented: one-hot with infrequent/unseen handling; notebook §7; D-35; learning note 11)_
- [ ] Normalization vs standardization  _(implemented: Standard / Robust / none per model family; notebook §8; learning note 12)_
- [ ] Feature transformations: log and other methods  _(implemented: log1p candidates, `log_mode`, log-target wrapper; notebook §9; D-35; learning note 13)_
- [ ] Temporal feature engineering  _(implemented: weekday, hour, approval lag, trailing windows; raw month excluded; D-25; learning notes 5, 15)_
- [ ] Geospatial features and distance calculations  _(implemented: centroid haversine, same-state, missing flags; `src/data/order_table.py`; D-17)_
- [ ] Order-level aggregation  _(implemented and reconciled: `src/data/order_table.py`; notebook §1; tests)_
- [ ] Point-in-time historical features  _(implemented and tested: `src/features/history.py`; D-31, D-32; learning notes 5-8, 19, 20)_
- [ ] Feature selection and feature importance  _(partly: correlation and redundancy review and a proposed linear subset, D-39; model-based selection deferred to Phases 4-6)_
- [ ] Multicollinearity and VIF  _(implemented: auxiliary-regression VIF, three designs; notebook §10; learning note 14)_
- [ ] Train-validation-test splitting  _(implemented: reserved window plus five expanding folds with label maturity; notebook §11; D-36, D-37; learning note 15)_
- [ ] Data leakage prevention  _(implemented and tested: findings §12; learning notes 5, 6, 19)_
- [ ] Reusable Scikit-learn preprocessing pipelines  _(implemented: linear / tree / distance factories; notebook §13; learning note 18)_

## Phase 4 — Regression — Delivery Duration
Learning priority: Maximum

- [ ] Mean and median baseline models
- [ ] Simple and multiple Linear Regression
- [ ] Coefficients, intercept and residuals
- [ ] Ordinary Least Squares
- [ ] Loss functions and mathematical intuition
- [ ] Gradient descent and learning rate
- [ ] Linear Regression assumptions
- [ ] Homoscedasticity and heteroscedasticity
- [ ] Residual diagnostics
- [ ] Bias-variance trade-off
- [ ] Underfitting and overfitting
- [ ] L1 regularization — Lasso
- [ ] L2 regularization — Ridge
- [ ] Elastic Net
- [ ] Decision Tree Regression
- [ ] Random Forest Regression
- [ ] Bagging and boosting
- [ ] Gradient Boosting and XGBoost
- [ ] MAE, MSE, RMSE and R-squared
- [ ] Compare models and justify selection

## Phase 5 — Classification — Late Delivery Risk
Learning priority: Maximum

- [ ] Majority-class baseline
- [ ] Logistic Regression
- [ ] Sigmoid, logits and decision boundaries
- [ ] Binary cross-entropy loss
- [ ] K-Nearest Neighbours
- [ ] Support Vector Machines and kernels
- [ ] Decision Trees, Gini impurity and entropy
- [ ] Random Forest Classification
- [ ] Boosting and gradient boosting classifiers
- [ ] Confusion matrix: TP, FP, TN, FN
- [ ] Accuracy, precision, recall and F1-score
- [ ] ROC curve and ROC-AUC
- [ ] Precision-recall curve and PR-AUC
- [ ] Class imbalance and class weights
- [ ] Oversampling, undersampling and SMOTE
- [ ] Threshold optimization
- [ ] Probability calibration
- [ ] Compare classifier with thresholded regression
- [ ] Finalize model based on actual results

## Phase 6 — Classification — Customer Dissatisfaction
Learning priority: High

- [ ] Define and validate dissatisfaction target
- [ ] Resolve multiple and missing review records
- [ ] Identify relevant features and leakage risks
- [ ] Establish baseline classification model
- [ ] Apply appropriate algorithms from previous phase
- [ ] Investigate delivery and satisfaction relationships
- [ ] Evaluate class imbalance and prediction quality
- [ ] Explore predicted delay risk as a feature if justified
- [ ] Interpret errors and finalize model

## Phase 7 — Unsupervised Learning — Seller Segmentation
Learning priority: Maximum

- [ ] Understand supervised vs unsupervised learning
- [ ] Construct seller-level behavioural features
- [ ] Determine minimum seller history requirements
- [ ] Distance metrics and feature scaling
- [ ] K-Means and centroid-based clustering
- [ ] Within-cluster sum of squares and elbow method
- [ ] Hierarchical clustering and dendrograms
- [ ] DBSCAN and density-based clustering
- [ ] PCA and dimensionality reduction
- [ ] Silhouette score
- [ ] Compare clustering approaches
- [ ] Interpret and validate business relevance of clusters

## Phase 8 — Model Evaluation & Optimization
Learning priority: Very high

- [ ] Establish consistent evaluation protocols
- [ ] K-fold cross-validation
- [ ] Stratified cross-validation
- [ ] Time-series and chronological validation
- [ ] Grid Search and Random Search
- [ ] Hyperparameter optimization with Optuna
- [ ] Learning curves and validation curves
- [ ] Bias-variance and generalization analysis
- [ ] Feature importance and permutation importance
- [ ] SHAP and local/global explainability
- [ ] Error analysis across customer and seller groups
- [ ] Training and inference performance comparison
- [ ] Final untouched test set evaluation
- [ ] Document model limitations and final selection

## Phase 9 — ML Pipelines & Experiment Tracking
Learning priority: High

- [ ] Convert notebook experiments into reusable Python modules
- [ ] Configuration-driven training pipelines
- [ ] Reproducible experiments and random seeds
- [ ] MLflow experiment tracking
- [ ] Track parameters, metrics and artifacts
- [ ] Model serialization
- [ ] Model registry and versioning
- [ ] Dataset and feature versioning strategy
- [ ] Separate training and inference pipelines
- [ ] Reproduce a trained model from configuration

## Phase 10 — Backend API & Application
Learning priority: High

- [ ] Design inference architecture
- [ ] FastAPI prediction endpoints
- [ ] Input validation and prediction schemas
- [ ] Reuse fitted preprocessing pipelines
- [ ] Real-time inference
- [ ] Batch inference
- [ ] Delivery intelligence interface
- [ ] Customer satisfaction interface
- [ ] Seller segmentation interface
- [ ] Prediction explainability interface
- [ ] Simulate incoming orders using historical data

## Phase 11 — Monitoring & Retraining
Learning priority: High

- [ ] Understand data drift
- [ ] Understand concept drift
- [ ] Understand target/base-rate drift
- [ ] Training-serving skew
- [ ] Feature distribution monitoring
- [ ] Model performance monitoring
- [ ] Drift detection using Evidently or equivalent
- [ ] Simulate drift using historical time periods
- [ ] Define retraining triggers and strategy
- [ ] Model promotion and rollback strategy

## Phase 12 — Testing, Deployment & Portfolio
Learning priority: High

- [ ] Unit tests for preprocessing and features
- [ ] Integration tests for training and inference
- [ ] Data leakage and schema validation tests
- [ ] API testing
- [ ] Dockerize application
- [ ] GitHub Actions CI/CD
- [ ] Deployment and reproducibility demonstration
- [ ] Complete professional README
- [ ] Final architecture diagram
- [ ] Verified experiment results and model comparison
- [ ] GitHub portfolio preparation
- [ ] Resume project description and achievement bullets
- [ ] Project-specific interview questions and answers
- [ ] End-to-end mock technical interview