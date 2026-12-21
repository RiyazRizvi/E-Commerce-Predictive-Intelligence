# E-Commerce Predictive Intelligence

An end-to-end, scientifically honest ML engineering project on the public **Olist Brazilian e-commerce** dataset: point-in-time feature
engineering, four experimental models, a hash-verified inference layer, raw-order feature serving, an MLflow registry, drift monitoring,
a FastAPI backend and a React dashboard.

> **Read this first.** (The application itself shows this once, as a small "Historical Data Demo" indicator, and gathers the details under Model Performance → Model Limitations.) All four models are **experimental** (`production_ready = false`) and are not approved for operational decisions.
> The late-delivery classifier performed *below baseline* on the reserved test window; dissatisfaction performance is modest and carries
> the unresolved D-65 review-history look-ahead; seller segmentation has weak separation. The application is a **historical replay** of the
> development window (before 2018-06-01): there is no live ingestion and no real-time monitoring. The reserved test window is consumed
> and is not used for selection.

## Architecture

```
raw order ─► FeatureBuilder + point-in-time HistoryStore ─► 29 features ─► Predictor (SHA-256-verified artifacts) ─► FastAPI ─► React dashboard
                          src/features/serving.py                src/inference/                 api/                 frontend/
 MLflow (tracking + registry) ◄── src/tracking (historical import, snapshot export)      src/monitoring (drift, alert rates)      src/training (candidates)
```

Serving uses the verified local artifacts in `models/`. MLflow is the tracking/registry layer only; the API reads an exported snapshot
and never imports MLflow. Details: `docs/ARCHITECTURE.md`, decisions: `docs/DECISIONS.md`.

## Requirements

Python 3.12, Node 18+ (frontend), Docker (optional). The datasets (`data/raw`, `data/processed`) and model binaries (`models/*.joblib`) are **not in git**:
regenerate the tables with `python -m src.features.dataset` once `data/raw/*.csv` (Kaggle Olist) is in place; model binaries come from the project notebooks.

## Run locally (no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/ci.txt                      # runtime + API + pytest (pinned)
uvicorn api.main:app --host 127.0.0.1 --port 8765       # loads models + history store (~10 s); /ready turns 200 when done
# second terminal
cd frontend && npm ci && npm run dev                    # http://127.0.0.1:5273  (proxies /api to 127.0.0.1:8765)
```
API documentation: http://127.0.0.1:8765/docs . Stop with Ctrl-C in each terminal.

## Run with Docker Compose

```bash
docker compose up --build        # web UI http://127.0.0.1:8766 · API docs http://127.0.0.1:8766/docs · API http://127.0.0.1:8765
docker compose down              # stop and remove this project's containers and network (nothing else is touched)
```
`models/`, `data/raw`, `data/processed` and `reports/` are mounted **read-only**; nothing is baked into the images. Ports bind to `127.0.0.1` only.
Copy `.env.example` to `.env` to change ports. MLflow is not part of the compose stack and nothing internal is exposed.

## Pages

Overview · Order Intelligence (pick a past order, get a delivery estimate and two risk flags in plain language; edit the order; compare a page of orders) · Seller Intelligence
(seller groups, sizes, what sets them apart, find a seller) · Model Performance (how well each tool works, plus a dedicated Model Limitations view) · Model Monitoring (what changed between two periods,
reference vs current charts, adjustable sensitivity) · Model Registry (recorded model versions; technical details on request).

## API (all under `/api/v1`, plus `/health` and `/ready`)

`GET meta · models · models/{id} · models/{id}/performance · orders/examples[...] · sellers[...] · sellers/segments · monitoring/report · monitoring/features/{f} · monitoring/models/{m} · registry`
and `POST orders/predict · orders/predict/batch · sellers/segment`. Errors share one shape: `{"error": {"type", "message", "issues": []}}`.

## Tests

```bash
python -m pytest -q -rs                       # backend; tests needing data/models SKIP (and say so) when those are absent
cd frontend && npm test && npm run typecheck  # unit/integration tests with a mocked API
cd frontend && API_BASE=http://127.0.0.1:8765 npx vitest run src/__tests__/contract.test.ts   # against a running backend
```

## Training and registration (explicit, never automatic)

```bash
python -m src.training list                                   # the four frozen experiment specs
python -m src.training check --model late_delivery            # spec == stored artifact configuration (no training)
python -m src.training evaluate --model late_delivery         # development chronological CV + threshold selection
python -m src.training train --model late_delivery --run-name try1   # writes candidates/late_delivery/try1 (never models/)
python -m src.training register --candidate candidates/late_delivery/try1 --model late_delivery --confirm   # explicit; no alias, no promotion
python -m src.tracking.mlflow_registry                        # idempotent historical import of the four existing models
python -m src.tracking.snapshot                               # export registry state for the dashboard
python -m src.monitoring.replay                               # write the historical-replay monitoring report
```

## Public deployment

Live (Vercel Hobby, free plan): https://ecommerce-pi-web.vercel.app (React dashboard) in front of https://ecommerce-pi-api.vercel.app (FastAPI serving the real models from a hash-verified snapshot of historical data).
It is a non-commercial demonstration of historical data up to 2018-06-01, not a live system. The first request after an idle period can take about 15 s (cold start).
Commands, architecture, measurements and what is NOT yet verified (cloud memory, WAF rate-limit enforcement) are in `deploy/README.md`; the free `is-a.dev` subdomain is a later step.
Data: Olist Brazilian E-Commerce Public Dataset, CC BY-NC-SA 4.0 (see `NOTICE`).

## Limitations

See the in-app banner and `docs/DECISIONS.md` (D-51, D-52, D-62, D-65, D-67, D-75, D-76).
