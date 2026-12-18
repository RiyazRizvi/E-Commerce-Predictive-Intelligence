# Project Progress

**Last updated:** 2026-12-18

## Current status

| Phase | Status |
|---|---|
| Phase 0 - Problem definition and architecture | Completed |
| Phase 1 - Dataset understanding and validation | Completed; key concepts reviewed with your mentor (per your Phase 2 brief). Decisions D-01..D-15 and P-01..P-09 are still recorded as **PROPOSED** because no formal approval was given; three Phase 1 boxes in `MASTER_CHECKLIST.md` are still unticked as you left them |
| Phase 2 - EDA and statistics | **Implementation and analysis complete** (`notebooks/02_eda.ipynb`, executed, 0 errors). **Conceptual review and approval pending.** |
| Phase 3 - Preprocessing and feature engineering | **Not started** |

No model has been trained. No record has been removed or imputed. Raw CSVs are unchanged (SHA-256 verified in both notebooks). The Phase 1 notebook is untouched.

## Completed in Phase 2

- Chronological holdout defined first (purchases 2018-06-01..2018-08-31 reserved; analysis uses 80,450 earlier orders); asserted absent from every analysis frame.
- Exploratory order-level table (99,441 rows, in memory only): all joins validated, aggregates reconciled, prefix-centroid haversine distances, explicit multi-seller handling.
- Delivery-duration EDA, late-delivery EDA (including the Feb-Mar 2018 spike investigation), dissatisfaction EDA, seller-behaviour EDA.
- 15 hypothesis tests with effect sizes, a Bonferroni note (2 of 15 not significant after correction) and seller-cluster bootstrap intervals; correlation analysis (Pearson, Spearman, covariance, matrices).
- Candidate feature inventory (identifiers, targets, candidates, point-in-time, retrospective).
- Documentation: `PHASE_2_FINDINGS.md`, `PHASE_2_LEARNING_NOTES.md`, `DECISIONS.md` (D-16..D-26), this file, and annotations in `MASTER_CHECKLIST.md`.
- Dependency: SciPy 1.18.1 installed into `.venv` (D-19); `pyproject.toml` is empty and unchanged, so **a fresh environment will not reproduce the notebook until the dependency is recorded**.
- Late finding to review first: the promised delivery window was lengthened abruptly around 2018-05-23, eight days before the reserved test window (D-16, D-26).

## Remaining (needs you)

1. Study `docs/PHASE_2_LEARNING_NOTES.md` with your mentor; re-run `02_eda.ipynb` yourself.
2. Review proposed decisions D-16..D-26 (start with **D-16**, the reserved window, because every Phase 3 choice depends on it, then D-23) (and the still-open D-01..D-15, P-01..P-09) in `docs/DECISIONS.md`; approve, change or reject each.
3. Answer the unresolved questions in `docs/PHASE_2_FINDINGS.md` section 9 (especially the multi-seller paradox, availability of the promised date, the dissatisfaction stage, the reserved window).
4. Decide how dependencies are tracked (`pyproject.toml` / requirements) now that SciPy is installed.
5. Give explicit approval to move to Phase 3.

## Exact resumption steps

1. Open `notebooks/02_eda.ipynb` (reload from disk if it was already open), select the project `.venv` kernel and **Restart & Run All** from the `notebooks/` folder (about 25 seconds; paths are relative to that folder).
2. Confirm the last cell prints "Raw CSV files unchanged", "Reserved test window ... absent from every analysis frame" and the facts JSON.
3. Read `docs/PHASE_2_FINDINGS.md`, then `docs/DECISIONS.md`; record approvals by changing `PROPOSED` to `APPROVED` with a date.
4. Only after approval, start Phase 3 with the approved targets, eligible populations, reserved window and point-in-time rules.

## Notes

- `02_eda.ipynb` is self-contained: it reloads the raw CSVs and rebuilds the order-level table; it does not depend on `01_data_understanding.ipynb`.
- Not touched: `README.md`, `PROJECT_PLAN.md`, `ARCHITECTURE.md`, `EXPERIMENTS.md`, `INTERVIEW_NOTES.md` (empty), `pyproject.toml` (empty), `src/` (empty).
