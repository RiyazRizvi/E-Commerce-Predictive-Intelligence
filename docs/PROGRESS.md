# Project Progress

**Last updated:** 2026-12-18

## Current status

| Phase | Status |
|---|---|
| Phase 0 - Problem definition and architecture | Completed |
| Phase 1 - Dataset understanding and validation | Completed; key concepts reviewed with your mentor (per your Phase 2 and Phase 3 briefs). Decisions D-01..D-15 and P-01..P-09 are still recorded as **PROPOSED** because no formal approval was given; three Phase 1 boxes in `MASTER_CHECKLIST.md` are still unticked as you left them |
| Phase 2 - EDA and statistics | Implementation and analysis complete (`notebooks/02_eda.ipynb`); concepts reviewed with your mentor (per your Phase 3 brief). Decisions D-16..D-26 are still **PROPOSED** |
| Phase 3 - Preprocessing and feature engineering | **Implementation complete and verified** (`src/`, `tests/`, `notebooks/03_feature_engineering.ipynb`; 65 tests pass; notebook executed from a fresh kernel with 0 errors). **Conceptual review and approval pending.** Decisions D-27..D-42 recorded as PROPOSED / IMPLEMENTED / VERIFIED / OPEN; none APPROVED |
| Phase 4 - Regression (delivery duration) | **Not started** |

No predictive model has been trained and nothing has been evaluated on the reserved test window (row counts only). No raw CSV was changed (SHA-256 verified). The Phase 1 and Phase 2 notebooks are untouched (`git diff --stat` on both is empty). Nothing from Phase 3 has been committed or pushed.

## Completed in Phase 3

- **Populations and targets** for the four core use cases, with sequential inclusion rules, an exclusion reason for every excluded order and counts per window: delivery duration and late delivery 77,826 / 18,569 / 0 (development / reserved test / immature); dissatisfaction early 77,264 / 18,487 / 0; dissatisfaction post-delivery 72,978 / 18,120 / 0. Seller segmentation: one row per seller at snapshots 2018-03-01 and 2018-06-01 (threshold 30: 498 / 375 sellers, 229 in both). No clustering.
- **Reusable modules** in `src/data`, `src/features`, `src/preprocessing`; the notebook imports them. Phase 2 facts are reproduced by the module and by tests.
- **Features:** 51 registered inputs (default 33 per use case, 29 if predicting at purchase), including point-in-time seller, system and state history with minimum-history rules, missing-history flags and no learned statistic stored in the feature table.
- **Missing values, outliers, encoding, scaling, log candidates, VIF and redundancy** documented and implemented as preprocessing factories (linear, tree, distance) that are fitted per training fold only.
- **Chronological validation:** five expanding-window folds with a label-maturity rule; reserved and immature windows never used.
- **Tests:** 65 pass (leakage, maturity, split integrity, reconciliation, targets, pipelines, VIF), including two mutation checks that fail as intended.
- **Data written** (git-ignored, regenerable): `data/processed/` (features, targets, meta, outcomes, seller profiles, split definition, schema, facts).
- **Dependencies** pinned in `pyproject.toml` (D-41).
- **Documentation:** `PHASE_3_FINDINGS.md`, `PHASE_3_LEARNING_NOTES.md`, `DECISIONS.md` (D-27..D-42), `DATA_DICTIONARY.md` (section 12), `MASTER_CHECKLIST.md` annotations, this file.
- **Findings to read first:** (a) 2,517 development orders have a review but were never delivered and 69-93% are poor reviews, which challenges the delivered-only early-stage dissatisfaction population (D-30); (b) reserved-window rows receive as-of history that uses earlier reserved-window outcomes (D-32); (c) 2,438 development delivery labels are only observed after 2018-06-01 (D-37).

## Remaining (needs you)

1. Study `docs/PHASE_3_LEARNING_NOTES.md` with your mentor and re-run `notebooks/03_feature_engineering.ipynb`.
2. Decide, in this order: **D-16** (reserved window), **D-03 / D-27** (prediction boundary), **D-23 / D-30** (dissatisfaction stage and population), **D-32** (history for reserved rows), **D-37** (final training labels), **D-38** (`promised_days`, `n_sellers`), then D-31, D-35, D-36, D-39, D-40.
3. Answer the unresolved questions in `docs/PHASE_3_FINDINGS.md` section 17 (and the Phase 2 questions that are still open: multi-seller paradox, promised-date availability, regime change of 2018-05-23).
4. Approve (or change) the earlier PROPOSED items D-01..D-26 and P-01..P-09.
5. Give explicit approval to start Phase 4.

## Exact resumption steps

1. From the project root with the project `.venv` (Python 3.12) and `data/raw/*.csv` present (gitignored): `python -m pytest` (65 tests, about 30 s); `python -m src.features.dataset` (rebuilds `data/processed/`, about 12 s). On another machine: `pip install -e ".[dev]"`.
2. Open `notebooks/03_feature_engineering.ipynb`, select the project kernel and **Restart & Run All** (about 50 s; it runs the test suite at the end).
3. Read `docs/PHASE_3_FINDINGS.md`, then `docs/DECISIONS.md`; record approvals by changing the status to `APPROVED` with a date.
4. Only after approval, start Phase 4 (regression for delivery duration) from `assemble_model_frame("delivery_duration", tables)`, `fold_indices(...)`, `make_preprocessor(...)`, `with_estimator(...)` and `log_target_regressor(...)`. Never fit a preprocessor outside a training fold and never touch the reserved window until the final evaluation.

## Notes

- `02_eda.ipynb` and `03_feature_engineering.ipynb` are self-contained: they reload the raw CSVs; `03` imports the reusable modules from `src/`.
- Not touched in Phase 3: `README.md` (restored from the remote repository's initial commit), `PROJECT_PLAN.md`, `ARCHITECTURE.md`, `EXPERIMENTS.md`, `INTERVIEW_NOTES.md` (empty).
- `.gitignore` now also ignores `data/processed/` and `*.egg-info/`.
