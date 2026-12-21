"""API contract and integration tests (FastAPI TestClient; models and reference data are loaded once for the module).

They exercise the real verified artifacts and the development-window data, so they are skipped when data/raw, data/processed or the model
binaries (all kept outside git) are missing. No test evaluates on the reserved test window.
"""
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BIN = ["delivery_duration_pipeline.joblib", "late_delivery_classifier.joblib", "customer_dissatisfaction_classifier.joblib", "seller_segmentation.joblib"]
pytestmark = pytest.mark.skipif(not all((MODELS / b).exists() for b in BIN) or not (ROOT / "data/processed/order_features.parquet").exists()
                                or not (ROOT / "data/raw/olist_orders_dataset.csv").exists(), reason="model binaries, data/raw and data/processed are kept outside git")
SUP = ["delivery_duration", "late_delivery", "customer_dissatisfaction"]


@pytest.fixture(scope="module")
def client():
    from api.main import create_app
    with TestClient(create_app()) as c:
        yield c


@pytest.fixture(scope="module")
def state(client):
    return client.app.state.app_state


def strict(resp):
    """Parse a response refusing NaN / Infinity (invalid JSON)."""
    def boom(x):
        raise AssertionError(f"non-finite constant {x} in JSON")
    return json.loads(resp.text, parse_constant=boom)


def raw_of(client, oid):
    r = client.get(f"/api/v1/orders/examples/{oid}")
    assert r.status_code == 200
    return strict(r)["raw_order"]


# ----------------------------------------------------------------------------------------------- system
def test_health_ready_and_docs(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready" and r.json()["checks"]["models_verified"] is True
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for p in ["/api/v1/orders/predict", "/api/v1/orders/predict/batch", "/api/v1/sellers/segment", "/api/v1/monitoring/report", "/api/v1/registry", "/api/v1/models/{model_id}/performance"]:
        assert p in paths


def test_not_ready_before_startup():
    from api.main import create_app
    c = TestClient(create_app(preload=False))               # no lifespan -> nothing loaded
    assert c.get("/health").status_code == 200
    r = c.get("/ready")
    assert r.status_code == 503 and r.json()["status"] == "loading"
    r = c.get("/api/v1/models")
    assert r.status_code == 503 and r.json()["error"]["type"] == "not_ready"


def test_meta_states_every_scientific_limitation(client):
    m = strict(client.get("/api/v1/meta"))
    assert m["all_experimental"] is True and m["mode"] == "historical_replay" and all(v for v in m["artifact_integrity"].values())
    ids = {x["id"] for x in m["limitations"]}
    assert {"experimental", "late_below_baseline", "dissatisfaction_modest", "segmentation_weak", "replay_only", "test_consumed", "negative_predictions", "monitoring_heuristics",
            "scores_not_probabilities", "in_sample"} <= ids
    assert all(x["title"] and x["scope"] and "D-" not in x["text"] and "production_ready" not in x["text"] for x in m["limitations"])
    # nothing typed in: the figures quoted in the limitation texts are the recorded ones
    side = json.loads((MODELS / "late_delivery_classifier.metadata.json").read_text())["evaluation"]["reserved_test_existing"]
    late = next(x for x in m["limitations"] if x["id"] == "late_below_baseline")
    assert f"{side['ROC_AUC']:.2f}" in late["text"] and f"{side['AP']:.3f}" in late["text"] and late["hint"]
    # the display catalogue is served, not hard-coded in the interface
    assert {t["model_id"] for t in m["tools"]} == {"delivery_duration", "late_delivery", "customer_dissatisfaction", "seller_segmentation"} and len(m["feature_labels"]) >= 29
    assert m["scope"]["seller_min_delivered_orders"] == 30 and set(m["change_labels"]) >= {"ok", "warn", "alert"}      # plain language; internal ids live in `source` only
    assert all(x["production_ready"] is False for x in m["models"])
    assert "D-65" in json.dumps(m["limitations"])


# ----------------------------------------------------------------------------------------------- models
def test_models_endpoints_report_recorded_values_only(client, state):
    ms = strict(client.get("/api/v1/models"))
    assert [m["model_id"] for m in ms] == sorted(state.loader.model_ids) or len(ms) == 4
    by = {m["model_id"]: m for m in ms}
    assert by["late_delivery"]["threshold"] == 0.04 and by["customer_dissatisfaction"]["threshold"] == 0.13
    assert all(m["production_ready"] is False and m["artifact_verified"] is True and m["status"] == "experimental" for m in ms)
    perf = strict(client.get("/api/v1/models/late_delivery/performance"))
    side = json.loads((MODELS / "late_delivery_classifier.metadata.json").read_text())
    assert perf["evaluation"] == side["evaluation"] and perf["limitations"] == side["limitations"]       # nothing recomputed or invented
    assert perf["evaluation"]["reserved_test_existing"]["ROC_AUC"] == pytest.approx(0.4205502707468577)
    assert client.get("/api/v1/models/nope").status_code == 404
    assert strict(client.get("/api/v1/models/seller_segmentation"))["metadata"]["output_contract"]["cluster_mapping"]["0"] == "Reliable Lower-Volume Sellers"


# ----------------------------------------------------------------------------------------------- example orders
def test_example_orders_are_development_only_filterable_and_paged(client, state):
    r = strict(client.get("/api/v1/orders/examples?limit=5&offset=0"))
    assert r["total"] == 79780 and len(r["items"]) == 5 and "D-77" in r["scope"]
    assert state.examples["purchase_ts"].max() < pd.Timestamp("2018-06-01")
    ms = strict(client.get("/api/v1/orders/examples?multi_seller=true&limit=3"))
    assert ms["total"] == int(state.examples["multi_seller"].sum()) and all(i["multi_seller"] for i in ms["items"])
    sp = strict(client.get("/api/v1/orders/examples?state=sp&month=2018-03&limit=100"))
    assert all(i["customer_state"] == "SP" and i["purchase_ts"].startswith("2018-03") for i in sp["items"])
    p1 = strict(client.get("/api/v1/orders/examples?limit=3&offset=0"))["items"]
    p2 = strict(client.get("/api/v1/orders/examples?limit=3&offset=3"))["items"]
    assert {i["order_id"] for i in p1}.isdisjoint({i["order_id"] for i in p2})
    assert client.get("/api/v1/orders/examples?limit=1000").status_code == 422
    assert client.get("/api/v1/orders/examples/facets").json()["total"] == 79780


def test_reserved_window_orders_are_not_examples(client, state):
    meta = pd.read_parquet(ROOT / "data/processed/order_meta.parquet").set_index("order_id")
    oid = meta.index[meta["split"] == "reserved_test"][0]
    assert client.get(f"/api/v1/orders/examples/{oid}").status_code == 404


# ----------------------------------------------------------------------------------------------- prediction parity and workflow
def _targeted(state):
    ex = state.examples
    return list(dict.fromkeys([ex.index[1000], ex.index[50000], ex.index[ex["multi_seller"].to_numpy()][3], ex.index[ex["cold_start_seller"].to_numpy()][5],
                               ex.index[(ex["distance_missing"] == 1).to_numpy()][2]]))


def test_api_predictions_equal_the_inference_layer_on_the_training_features(client, state):
    from src.features.serving import SERVING_FEATURES, CATEGORICAL_FEATURES
    key = pd.read_parquet(ROOT / "data/processed/order_features.parquet").set_index("order_id")
    for oid in _targeted(state):
        out = strict(client.post("/api/v1/orders/predict", json=raw_of(client, oid)))
        row = key.loc[[oid], SERVING_FEATURES].astype({c: object for c in CATEGORICAL_FEATURES})
        for c in SERVING_FEATURES:                                            # the 29 features equal the training table
            a, b = out["features"][c], row[c].iloc[0]
            assert (a is None and pd.isna(b)) or a == b or a == pytest.approx(float(b)), (oid, c)
        ref = {m: state.predictor.predict(m, row).iloc[0] for m in SUP}
        p = out["predictions"]
        assert p["delivery_duration"]["predicted_days"] == float(ref["delivery_duration"]["predicted_days"])
        for m in SUP[1:]:
            assert p[m]["probability"] == float(ref[m]["probability"]) and p[m]["alert"] == bool(ref[m]["predicted_class"]) and p[m]["threshold"] == float(ref[m]["threshold"])
        assert out["production_ready"] is False and out["status"] == "experimental" and all(not v["production_ready"] for v in p.values())


def test_cold_start_order_has_null_history_and_a_valid_json_response(client, state):
    oid = state.examples.index[state.examples["cold_start_seller"].to_numpy()][5]
    r = client.post("/api/v1/orders/predict", json=raw_of(client, oid))
    assert r.status_code == 200
    out = strict(r)
    assert out["features"]["hist_seller_mean_days"] is None and out["features"]["hist_seller_delivery_missing"] == 1 and out["flags"]["cold_start_seller_history"] is True


def test_negative_regression_prediction_is_flagged_not_modified(client):
    oid = "dd71d407875ef4dd2c29c8eabd2bc56e"
    out = strict(client.post("/api/v1/orders/predict", json=raw_of(client, oid)))
    d = out["predictions"]["delivery_duration"]
    assert d["predicted_days"] < 0 and d["negative_prediction"] is True and out["flags"]["negative_prediction"] is True
    assert d["predicted_days"] == pytest.approx(-0.0945, abs=2e-3)               # the documented unclipped value (D-62)


def test_historical_scoring_workflow_and_recorded_outcome_is_labelled_in_sample(client, state):
    oid = state.examples.index[20000]
    ex = strict(client.get(f"/api/v1/orders/examples/{oid}"))
    assert "in-sample" in ex["recorded_outcome"]["caution"] and ex["raw_order"]["order_id"] == oid
    assert set(ex["raw_order"]) == {"order_id", "order_purchase_timestamp", "customer_zip_code_prefix", "customer_state", "items"}     # placement-time fields only
    out = strict(client.post("/api/v1/orders/predict", json=ex["raw_order"]))
    assert out["order_id"] == oid and len(out["features"]) == 29 and set(out["predictions"]) == set(SUP)


def test_batch_prediction_preserves_order_and_equals_single_calls(client, state):
    ids = _targeted(state)[:4]
    orders = [raw_of(client, i) for i in ids]
    b = strict(client.post("/api/v1/orders/predict/batch", json={"orders": orders}))
    assert b["count"] == 4 and [r["order_id"] for r in b["results"]] == ids
    one = strict(client.post("/api/v1/orders/predict", json=orders[2]))
    for m in SUP:     # batch BLAS arithmetic may differ from a single row in the last bit (~1e-16); decisions must be identical
        x, y = b["results"][2]["predictions"][m], one["predictions"][m]
        assert {k: v for k, v in x.items() if not isinstance(v, float)} == {k: v for k, v in y.items() if not isinstance(v, float)}
        for k in ("probability", "predicted_days"):
            if k in x:
                assert x[k] == pytest.approx(y[k], abs=1e-12)


def test_batch_limit_and_empty_batch(client, state):
    orders = [raw_of(client, i) for i in _targeted(state)[:3]]
    old = state.settings
    state.settings = dataclasses.replace(old, max_batch_orders=2)
    try:
        r = client.post("/api/v1/orders/predict/batch", json={"orders": orders})
        assert r.status_code == 413 and r.json()["error"]["type"] == "payload_too_large"
    finally:
        state.settings = old
    assert client.post("/api/v1/orders/predict/batch", json={"orders": []}).status_code == 422


# ----------------------------------------------------------------------------------------------- invalid requests
def test_invalid_orders_get_explanatory_422s(client, state):
    base = raw_of(client, _targeted(state)[0])
    err = lambda r: r.json()["error"]
    r = client.post("/api/v1/orders/predict", json={**base, "order_status": "delivered"})
    assert r.status_code == 422 and err(r)["type"] == "invalid_raw_order" and "not available at order placement" in json.dumps(err(r))
    r = client.post("/api/v1/orders/predict", json={**base, "items": [{**base["items"][0], "price": "10"}]})
    assert r.status_code == 422 and err(r)["type"] == "invalid_request"                      # no silent string -> number conversion
    r = client.post("/api/v1/orders/predict", json={**base, "customer_zip_code_prefix": 1046})
    assert r.status_code == 422
    r = client.post("/api/v1/orders/predict", json={**base, "customer_zip_code_prefix": "1046"})
    assert r.status_code == 422 and "5-digit" in json.dumps(err(r))
    r = client.post("/api/v1/orders/predict", json={**base, "items": []})
    assert r.status_code == 422
    r = client.post("/api/v1/orders/predict", json={k: v for k, v in base.items() if k != "customer_state"})
    assert r.status_code == 422 and any(i["field"] == "customer_state" for i in err(r)["issues"])
    r = client.post("/api/v1/orders/predict", json={**base, "items": [{**base["items"][0], "product_id": "0" * 32}]})
    assert r.status_code == 422 and err(r)["type"] == "unknown_reference"
    r = client.post("/api/v1/orders/predict", json={**base, "order_purchase_timestamp": "2018-07-15T09:00:00"})
    assert r.status_code == 422 and err(r)["type"] == "outside_history_horizon"
    r = client.post("/api/v1/orders/predict", content="not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert client.get("/api/v1/orders/examples/nope").status_code == 404


# ----------------------------------------------------------------------------------------------- sellers
def test_seller_segments_sizes_profiles_and_snapshots(client, state):
    snaps = {s["snapshot"]: s for s in strict(client.get("/api/v1/sellers/snapshots"))}
    assert snaps["2018-06-01"]["eligible"] == 498 and snaps["2018-03-01"]["eligible"] == 375 and snaps["2018-03-01"]["in_sample_for_model"] is True
    seg = strict(client.get("/api/v1/sellers/segments?snapshot=2018-06-01"))
    assert sum(c["size"] for c in seg["clusters"]) == seg["eligible_sellers"] == 498
    assert [c["segment"] for c in seg["clusters"]] == ["Reliable Lower-Volume Sellers", "Operationally Struggling Sellers", "High-Volume Sellers"]
    assert len(seg["feature_names"]) == 12 and set(seg["clusters"][0]["feature_means"]) == set(seg["feature_names"])
    assert seg["model"]["stored_metrics"]["silhouette"] == pytest.approx(0.162888) and seg["production_ready"] is False
    assert sum(c["size"] for c in strict(client.get("/api/v1/sellers/segments?snapshot=2018-03-01"))["clusters"]) == 375
    assert client.get("/api/v1/sellers/segments?snapshot=1999-01-01").status_code == 404


def test_seller_list_filters_and_ineligible_sellers_have_no_segment(client, state):
    el = strict(client.get("/api/v1/sellers?eligible=true&limit=200"))
    assert el["total"] == 498 and all(s["segment"] is not None for s in el["items"])
    inel = strict(client.get("/api/v1/sellers?eligible=false&limit=5"))
    assert inel["total"] == 2559 - 498 and all(s["segment"] is None and s["cluster_id"] is None for s in inel["items"])
    sid = inel["items"][0]["seller_id"]
    d = strict(client.get(f"/api/v1/sellers/{sid}"))
    assert d["eligible"] is False and "segmentation is not defined" in d["eligibility_reason"] and d["segment"] is None
    c0 = strict(client.get("/api/v1/sellers?cluster_id=2&limit=3&sort=revenue"))
    assert all(s["cluster_id"] == 2 for s in c0["items"]) and [s["revenue"] for s in c0["items"]] == sorted((s["revenue"] for s in c0["items"]), reverse=True)
    assert client.get("/api/v1/sellers?sort=bogus").status_code == 404 and client.get("/api/v1/sellers/nope").status_code == 404


def _seller_row(state, eligible=True, orders=None):
    f = state.sellers["2018-06-01"]
    feats = [x["name"] for x in state.loader.load("seller_segmentation").metadata["input_contract"]["features"]]
    r = f[f["eligible_for_segmentation"] == eligible].iloc[0]
    row = {"seller_id": r["seller_id"], "delivered_orders": int(r["delivered_orders"] if orders is None else orders), **{c: (None if pd.isna(r[c]) else float(r[c])) for c in feats}}
    return row, r


def test_segment_endpoint_matches_the_snapshot_assignment_and_enforces_eligibility(client, state):
    row, r = _seller_row(state, True)
    out = strict(client.post("/api/v1/sellers/segment", json={"sellers": [row]}))
    assert out["results"][0]["cluster_id"] == int(r["cluster_id"]) and out["results"][0]["segment"] == r["segment"] and out["production_ready"] is False
    bad, _ = _seller_row(state, True, orders=29)
    rej = client.post("/api/v1/sellers/segment", json={"sellers": [row, bad | {"seller_id": "s29"}]})
    assert rej.status_code == 422 and rej.json()["error"]["type"] == "seller_not_eligible"
    ok = strict(client.post("/api/v1/sellers/segment", json={"sellers": [row, bad | {"seller_id": "s29"}], "on_ineligible": "exclude"}))
    assert ok["ineligible_ids"] == ["s29"] and {x["seller_id"]: x["segment"] for x in ok["results"]}["s29"] is None
    edge, _ = _seller_row(state, True, orders=30)
    assert client.post("/api/v1/sellers/segment", json={"sellers": [edge | {"seller_id": "s30"}]}).status_code == 200
    noelig = {k: v for k, v in row.items() if k != "delivered_orders"}
    assert client.post("/api/v1/sellers/segment", json={"sellers": [noelig]}).status_code == 422             # eligibility cannot be verified
    assert client.post("/api/v1/sellers/segment", json={"sellers": [row], "on_ineligible": "maybe"}).status_code == 422


# ----------------------------------------------------------------------------------------------- monitoring
def test_monitoring_report_equals_the_library_report(client, state):
    from src.monitoring.replay import run_replay
    api = strict(client.get("/api/v1/monitoring/report"))
    lib = run_replay(predictor=state.predictor)
    assert api["schema_version"] == "monitoring_report/1.1" and api["mode"] == "historical_replay"
    assert api["summary"] == json.loads(json.dumps(lib["summary"])) and api["windows"] == lib["windows"]
    f = {x["feature"]: x for x in api["features"]}
    assert f["sys_trailing_late_rate"]["psi"] == pytest.approx(lib["features"][[x["feature"] for x in lib["features"]].index("sys_trailing_late_rate")]["psi"])
    assert 1.9 < f["sys_trailing_late_rate"]["psi"] < 2.0 and f["sys_trailing_late_rate"]["bins"] and api["performance"]["status"] == "no_ground_truth"
    assert api["windows"]["reference"]["label"] == "Jan–Feb 2018" and api["windows"]["current"]["label"] == "Apr–May 2018"
    assert api["windows"]["reference"]["orders"] == 13997 and api["windows"]["current"]["scorable_orders_with_items"] == 13787     # D-77 denominators


def test_monitoring_thresholds_are_configurable_and_validated(client):
    base = strict(client.get("/api/v1/monitoring/report"))
    lax = strict(client.get("/api/v1/monitoring/report?psi_warn=4&psi_alert=9&ks_warn=0.8&ks_alert=0.9"))
    b, l = {x["feature"]: x for x in base["features"]}, {x["feature"]: x for x in lax["features"]}
    assert l["sys_trailing_late_rate"]["psi"] == b["sys_trailing_late_rate"]["psi"] and l["freight_total"]["status"] == "ok" and b["freight_total"]["status"] == "alert"
    assert lax["config"]["psi_alert"] == 9
    assert client.get("/api/v1/monitoring/report?psi_warn=0.5&psi_alert=0.2").status_code == 422
    assert client.get("/api/v1/monitoring/report?psi_warn=-1").status_code == 422


def test_monitoring_feature_and_model_endpoints(client):
    f = strict(client.get("/api/v1/monitoring/features/customer_state"))
    assert f["kind"] == "categorical" and f["levels"] and sum(x["reference_share"] for x in f["levels"]) <= 1.0000001
    m = strict(client.get("/api/v1/monitoring/models/late_delivery"))
    assert m["alert_rate"]["threshold"] == 0.04 and m["score_distribution"]["bins"] and m["production_ready"] is False
    assert client.get("/api/v1/monitoring/features/nope").status_code == 404 and client.get("/api/v1/monitoring/models/nope").status_code == 404


# ----------------------------------------------------------------------------------------------- registry and integrity
def test_registry_comes_from_the_snapshot_and_keeps_registry_and_project_versions_apart(client):
    r = strict(client.get("/api/v1/registry"))
    if not r["available"]:
        pytest.skip("no registry snapshot in reports/registry (created by python -m src.tracking.snapshot)")
    assert sorted(m["name"] for m in r["models"]) == sorted(["customer_dissatisfaction", "delivery_duration", "late_delivery", "seller_segmentation"])
    for m in r["models"]:
        v = m["versions"][0]
        assert v["registry_version"] == "1" and v["aliases"] == [] and m["aliases"] == {} and r["project_versions"][m["name"]] == "0.1.0"
    assert "different numbers" in r["explanation"]


def test_registry_snapshot_absent_is_reported_not_faked(tmp_path):
    from api.state import load_registry_snapshot
    assert load_registry_snapshot(tmp_path) is None


def test_artifacts_verified_and_unchanged(client, state):
    manifest = json.loads((MODELS / "manifest.json").read_text())
    import hashlib
    for e in manifest["models"]:
        assert hashlib.sha256((MODELS / e["artifact"]).read_bytes()).hexdigest() == e["sha256"]
    assert all(state.verified.values()) and len(state.verified) == 4


def test_api_does_not_import_mlflow_at_runtime():
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); import api.main; print('mlflow' in sys.modules)"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr[-400:]
    for p in (ROOT / "api").rglob("*.py"):
        assert "import mlflow" not in p.read_text(), p


def test_every_data_path_in_the_api_honours_the_configured_directories():
    """Docker mounts data elsewhere than the project folders: no API code may fall back to the default PROCESSED_DIR / RAW_DIR / models/."""
    import re
    for p in (ROOT / "api").rglob("*.py"):
        t = p.read_text()
        assert not re.search(r"run_replay\((?!frame=)", t), f"{p.name}: run_replay must receive the preloaded frame"
        assert "PROCESSED_DIR" not in t and "PROJECT_ROOT /" not in t.replace("PROJECT_ROOT / \"models\"", "").replace('PROJECT_ROOT / "data"', "").replace('PROJECT_ROOT / "reports"', "") or p.name == "config.py", p.name
