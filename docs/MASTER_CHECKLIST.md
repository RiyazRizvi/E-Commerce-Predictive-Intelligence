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

- [ ] Define final target variables and eligible populations
- [ ] Define prediction-time feature availability internally
- [ ] Handle missing values appropriately
- [ ] Handle duplicates and inconsistent records
- [ ] Outlier detection and treatment
- [ ] Categorical vs numerical variables
- [ ] One-hot, ordinal and appropriate categorical encoding
- [ ] Normalization vs standardization
- [ ] Feature transformations: log and other methods
- [ ] Temporal feature engineering
- [ ] Geospatial features and distance calculations
- [ ] Order-level aggregation
- [ ] Point-in-time historical features
- [ ] Feature selection and feature importance
- [ ] Multicollinearity and VIF
- [ ] Train-validation-test splitting
- [ ] Data leakage prevention
- [ ] Reusable Scikit-learn preprocessing pipelines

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