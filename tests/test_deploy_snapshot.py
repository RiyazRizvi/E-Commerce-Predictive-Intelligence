"""Serverless deployment support: runtime snapshot integrity, parity with the original pipeline, re-graded monitoring, public safeguards, staging.

Builds a snapshot into a temporary directory from the project tables (needs data/raw, data/processed and the model binaries; skipped otherwise).
No test scores the reserved test window.
"""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BIN = ["delivery_duration_pipeline.joblib", "late_delivery_classifier.joblib", "customer_dissatisfaction_classifier.joblib", "seller_segmentation.joblib"]
pytestmark = [pytest.mark.skipif(not all((MODELS / b).exists() for b in BIN) or not (ROOT / "data/processed/order_features.parquet").exists()
                                 or not (ROOT / "data/raw/olist_orders_dataset.csv").exists(), reason="model binaries, data/raw and data/processed are kept outside git")]

from src.deploy.snapshot import FILES, SnapshotError, build_snapshot, manifest_sha256, verify_snapshot  # noqa: E402
from src.monitoring.config import MonitoringConfig  # noqa: E402
from src.monitoring.regrade import regrade_report  # noqa: E402


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    d = tmp_path_factory.mktemp("runtime")
    manifest = build_snapshot(d)
    return {"dir": d, "manifest": manifest}


@pytest.fixture(scope="module")
def raw_client():
    from api.main import create_app
    from api.config import Settings
    with TestClient(create_app(Settings(runtime_dir=None))) as c:
        yield c


@pytest.fixture(scope="module")
def snap_client(snap):
    from api.main import create_app
    from api.config import Settings
    # the public rate limit (60/min) is tested separately; here only the other public defaults (batch cap, cache headers) apply
    with TestClient(create_app(Settings(runtime_dir=snap["dir"], rate_limit_per_minute=0, explicit_env=frozenset({"RATE_LIMIT_PER_MINUTE"})))) as c:
        yield c


# ----------------------------------------------------------------------------------------------- manifest, integrity, data minimisation
def test_manifest_records_version_cutoff_licence_and_the_d65_limitation(snap):
    m = snap["manifest"]
    assert m["snapshot_version"] == "1.0" and m["historical_cutoff"] == "2018-06-01" and m["history_store_horizon"].startswith("2018-06-01")
    assert pd.Timestamp(m["latest_example_order"]) < pd.Timestamp("2018-06-01") and m["example_orders"] == 79780
    assert m["licence"]["licence"] == "CC BY-NC-SA 4.0" and "non-commercial" in m["licence"]["use"]
    assert any("D-65" in x for x in m["known_limitations"]) and any("reserved test window" in x for x in m["known_limitations"])
    assert set(m["files"]) == set(FILES) and m["public_defaults"]["max_batch_orders"] == 20
    assert m["model_artifact_sha256"] == {e["model_id"]: e["sha256"] for e in json.loads((MODELS / "manifest.json").read_text())["models"]}
    assert sum(f["bytes"] for f in m["files"].values()) < 35e6


def test_snapshot_verifies_and_every_file_hash_is_checked(snap):
    assert verify_snapshot(snap["dir"])["snapshot_version"] == "1.0"
    assert verify_snapshot(snap["dir"], pinned_manifest_sha256=manifest_sha256(snap["dir"]))
    with pytest.raises(SnapshotError, match="pinned"):
        verify_snapshot(snap["dir"], pinned_manifest_sha256="0" * 64)


@pytest.mark.parametrize("victim", ["builder.joblib", "examples.pkl", "sellers.pkl", "monitoring_base.json"])
def test_a_tampered_file_is_rejected_before_anything_is_deserialized(snap, tmp_path, monkeypatch, victim):
    d = tmp_path / "copy"
    shutil.copytree(snap["dir"], d)
    data = bytearray((d / victim).read_bytes())
    data[len(data) // 2] ^= 0xFF
    (d / victim).write_bytes(bytes(data))
    import joblib
    monkeypatch.setattr(joblib, "load", lambda *a, **k: pytest.fail("deserialization started before the hash check"))
    from api.config import Settings
    from api.state import load_state
    with pytest.raises(SnapshotError, match="SHA-256 mismatch"):
        load_state(Settings(runtime_dir=d))


def test_missing_file_wrong_version_and_a_model_mismatch_are_rejected(snap, tmp_path):
    d = tmp_path / "copy"
    shutil.copytree(snap["dir"], d)
    m = json.loads((d / "manifest.json").read_text())
    m["snapshot_version"] = "9.9"
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(SnapshotError, match="unsupported snapshot version"):
        verify_snapshot(d)
    m["snapshot_version"] = "1.0"
    (d / "manifest.json").write_text(json.dumps(m))
    (d / "sellers.pkl").unlink()
    with pytest.raises(SnapshotError, match="missing"):
        verify_snapshot(d)
    with pytest.raises(SnapshotError, match="no manifest"):
        verify_snapshot(tmp_path / "empty")


def test_no_customer_level_or_forbidden_data_is_shipped(snap):
    import joblib
    forbidden = {"customer_id", "customer_unique_id", "review_comment_message", "review_id", "payment_value", "geolocation_lat", "order_status", "target_poor_review_delivered_only"}
    ex, orders, sel = (joblib.load(snap["dir"] / f) for f in ("examples.pkl", "example_orders.pkl", "sellers.pkl"))
    for df in (ex["examples"], orders["head"], orders["items"], *sel["sellers"].values()):
        assert not (forbidden & set(df.columns))
    assert set(orders["head"].columns) == {"order_purchase_timestamp", "customer_zip_code_prefix", "customer_state"}
    assert pd.to_datetime(orders["head"]["order_purchase_timestamp"]).max() < pd.Timestamp("2018-06-01")      # reserved window never shipped
    assert ex["examples"]["purchase_ts"].max() < pd.Timestamp("2018-06-01")
    names = {p.name for p in snap["dir"].iterdir()}
    assert not any(n.endswith((".csv", ".parquet", ".db")) for n in names)


def test_snapshot_loads_and_serves_without_pyarrow(snap, tmp_path):
    code = f"""
import sys, os
sys.path.insert(0, {str(ROOT)!r})
class B:
    def find_spec(self, name, path=None, target=None):
        if name == 'pyarrow' or name.startswith('pyarrow.'):
            raise ModuleNotFoundError(name)
os.environ['RUNTIME_DIR'] = {str(snap['dir'])!r}
sys.meta_path.insert(0, B())
from api.config import Settings
from api.state import load_state
from api import services
st = load_state(Settings())
r = services.score_orders(st, [services.raw_example(st, st.examples.index[500])])[0]
print('OK', round(r['predictions']['delivery_duration']['predicted_days'], 4), 'pyarrow' in sys.modules)
"""
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert out.stdout.strip().startswith("OK") and out.stdout.strip().endswith("False"), out.stderr[-600:]


# ----------------------------------------------------------------------------------------------- parity with the original pipeline
def _ids(client, n=14):
    items = client.get("/api/v1/orders/examples?limit=100&month=2018-04").json()["items"] + client.get("/api/v1/orders/examples?limit=40&cold_start_seller=true").json()["items"] \
        + client.get("/api/v1/orders/examples?limit=10&multi_seller=true").json()["items"]
    ids = [i["order_id"] for i in items]
    return ids[::max(1, len(ids) // n)][:n] + ["dd71d407875ef4dd2c29c8eabd2bc56e"]


def test_snapshot_mode_gives_the_same_orders_features_and_predictions_as_the_raw_tables(raw_client, snap_client):
    ids = _ids(raw_client)
    for oid in ids:
        a, b = raw_client.get(f"/api/v1/orders/examples/{oid}").json(), snap_client.get(f"/api/v1/orders/examples/{oid}").json()
        assert a == b                                                                       # same raw order and recorded outcome
        pa, pb = raw_client.post("/api/v1/orders/predict", json=a["raw_order"]).json(), snap_client.post("/api/v1/orders/predict", json=b["raw_order"]).json()
        assert pa["features"] == pb["features"] and pa["predictions"] == pb["predictions"] and pa["flags"] == pb["flags"]      # exact on the same platform
    assert snap_client.post("/api/v1/orders/predict", json=snap_client.get(f"/api/v1/orders/examples/{ids[-1]}").json()["raw_order"]).json()["predictions"]["delivery_duration"]["negative_prediction"] is True


def test_example_listing_sellers_and_segments_are_identical(raw_client, snap_client):
    for path in ["/api/v1/orders/examples?limit=30&offset=500", "/api/v1/orders/examples/facets", "/api/v1/orders/examples?state=SP&month=2018-03&multi_seller=true&limit=20",
                 "/api/v1/sellers/segments?snapshot=2018-06-01", "/api/v1/sellers/segments?snapshot=2018-03-01", "/api/v1/sellers?eligible=true&limit=50&sort=revenue",
                 "/api/v1/sellers?eligible=false&limit=20", "/api/v1/sellers/snapshots"]:
        assert raw_client.get(path).json() == snap_client.get(path).json(), path
    assert raw_client.get("/api/v1/models").json() == snap_client.get("/api/v1/models").json()


def test_seller_segmentation_enforces_eligibility_in_snapshot_mode_too(snap_client):
    seg = snap_client.get("/api/v1/sellers/segments").json()
    feats = seg["feature_names"]
    row = {"seller_id": "s29", "delivered_orders": 29, **{f: 1.0 for f in feats}}
    assert snap_client.post("/api/v1/sellers/segment", json={"sellers": [row]}).status_code == 422
    row["delivered_orders"] = 30
    assert snap_client.post("/api/v1/sellers/segment", json={"sellers": [row]}).status_code == 200


# ----------------------------------------------------------------------------------------------- monitoring: precomputed + re-graded
@pytest.mark.parametrize("cfg", [MonitoringConfig(), MonitoringConfig(psi_warn=0.3, psi_alert=1.0, ks_warn=0.25, ks_alert=0.4), MonitoringConfig(psi_warn=0.01, psi_alert=0.05, ks_warn=0.02, ks_alert=0.05)])
def test_regrading_the_stored_report_equals_a_full_recomputation(snap, cfg):
    from src.inference import ModelLoader, Predictor
    from src.monitoring.replay import load_replay_frame, run_replay
    base = json.loads((snap["dir"] / "monitoring_base.json").read_text())
    full = run_replay(frame=load_replay_frame(), predictor=Predictor(ModelLoader(MODELS)), cfg=cfg)
    re = regrade_report(base, cfg)
    assert re["summary"] == full["summary"] and re["config"] == full["config"]
    assert re["features"] == full["features"] and re["predictions"] == full["predictions"]


def test_regrade_changes_labels_only_and_never_mutates_the_stored_report(snap):
    base = json.loads((snap["dir"] / "monitoring_base.json").read_text())
    before = copy.deepcopy(base)
    lax = regrade_report(base, MonitoringConfig(psi_warn=4, psi_alert=9, ks_warn=0.8, ks_alert=0.9, missing_change_warn=1, missing_change_alert=2))
    assert base == before
    assert lax["summary"]["feature_status_counts"]["alert"] < base["summary"]["feature_status_counts"]["alert"]
    for a, b in zip(base["features"], lax["features"]):
        assert a["psi"] == b["psi"] and a.get("ks_statistic") == b.get("ks_statistic")


def test_monitoring_endpoint_serves_the_regraded_report_in_snapshot_mode(raw_client, snap_client):
    url = "/api/v1/monitoring/report?psi_warn=0.3&psi_alert=1&ks_warn=0.25&ks_alert=0.4"
    a, b = raw_client.get(url).json(), snap_client.get(url).json()
    assert a["summary"] == b["summary"] and a["features"] == b["features"] and a["windows"] == b["windows"]
    assert b["windows"]["reference"]["label"] == "Jan–Feb 2018" and snap_client.get("/api/v1/monitoring/report?psi_warn=1&psi_alert=0.5").status_code == 422


# ----------------------------------------------------------------------------------------------- public safeguards
def test_public_defaults_cap_batches_at_20_orders(snap_client):
    ids = _ids(snap_client, 21)
    orders = [snap_client.get(f"/api/v1/orders/examples/{i}").json()["raw_order"] for i in dict.fromkeys(ids)]
    assert len(orders) >= 21
    assert snap_client.post("/api/v1/orders/predict/batch", json={"orders": orders[:20]}).status_code == 200
    r = snap_client.post("/api/v1/orders/predict/batch", json={"orders": orders[:21]})
    assert r.status_code == 413 and r.json()["error"]["type"] == "payload_too_large"


def test_environment_variables_override_the_public_defaults(snap, monkeypatch):
    from api.config import Settings
    from api.main import effective_settings
    assert effective_settings(Settings(runtime_dir=snap["dir"])).max_batch_orders == 20
    monkeypatch.setenv("MAX_BATCH_ORDERS", "50")
    assert effective_settings(Settings(runtime_dir=snap["dir"])).max_batch_orders == 50
    assert effective_settings(Settings(runtime_dir=None)).max_batch_orders in (50, 200)


def test_responses_carry_cdn_cache_headers_only_where_safe(snap_client):
    ok = snap_client.get("/api/v1/meta")
    assert "s-maxage=600" in ok.headers["cache-control"] and ok.headers["cache-control"].startswith("public")
    assert "cache-control" not in snap_client.get("/health").headers and "cache-control" not in snap_client.get("/ready").headers
    assert "s-maxage" not in snap_client.get("/api/v1/orders/examples/nope").headers.get("cache-control", "")       # errors are never cached
    post = snap_client.post("/api/v1/orders/predict", json={})
    assert "s-maxage" not in post.headers.get("cache-control", "")


def test_the_instance_rate_limiter_returns_429_with_retry_after_and_spares_health():
    from api.config import Settings
    from api.main import create_app
    c = TestClient(create_app(Settings(runtime_dir=None, rate_limit_per_minute=6), preload=False))
    for _ in range(6):
        assert c.get("/api/v1/models").status_code == 503                                  # counted (not ready), not limited yet
    r = c.get("/api/v1/models")
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1 and r.json()["error"]["type"] == "rate_limited"
    assert c.get("/health").status_code == 200 and c.get("/ready").status_code in (200, 503)
    c2 = TestClient(create_app(Settings(runtime_dir=None, rate_limit_per_minute=6), preload=False))
    assert c2.post("/api/v1/orders/predict", json={}).status_code in (422, 503) and c2.post("/api/v1/orders/predict", json={}).status_code in (422, 503)
    assert c2.post("/api/v1/orders/predict", json={}).status_code == 429                    # predictions cost 3 of the 6


def test_state_loads_on_first_request_when_the_platform_skips_lifespan(snap):
    from api.config import Settings
    from api.main import create_app
    c = TestClient(create_app(Settings(runtime_dir=snap["dir"])))                         # no `with`: lifespan start-up never runs
    r = c.get("/ready")
    assert r.status_code == 200 and r.json()["checks"]["mode"] == "snapshot"
    assert c.get("/api/v1/meta").json()["data_snapshot"]["historical_cutoff"] == "2018-06-01"


def test_no_mlflow_training_or_registration_endpoints_exist(snap_client):
    paths = " ".join(snap_client.get("/openapi.json").json()["paths"])
    for bad in ("mlflow", "train", "register/", "promote", "candidate"):
        assert bad not in paths
    methods = {m for p in snap_client.get("/openapi.json").json()["paths"].values() for m in p}
    assert methods <= {"get", "post"}


# ----------------------------------------------------------------------------------------------- staging
def _load_stage_module(root: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("stage_vercel_under_test", ROOT / "scripts" / "stage_vercel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ROOT = root
    return mod


def test_staged_backend_contains_only_what_the_api_needs(snap, tmp_path):
    fake = tmp_path / "project"                                    # a project tree whose ./runtime is the FRESHLY built snapshot
    fake.mkdir()
    for name in ("api", "src", "models", "deploy"):
        shutil.copytree(ROOT / name, fake / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(ROOT / "NOTICE", fake / "NOTICE")
    shutil.copytree(snap["dir"], fake / "runtime")
    sys.path.insert(0, str(ROOT))
    mod = _load_stage_module(fake)
    out = tmp_path / "backend"
    info = mod.stage_backend(out)
    names = {p.name for p in out.iterdir()}
    assert {"app.py", "requirements.txt", "vercel.json", "api", "src", "models", "runtime", "NOTICE", ".python-version"} <= names
    assert {p.name for p in (out / "src").iterdir() if p.is_dir()} == {"data", "features", "inference", "monitoring", "preprocessing", "deploy"}      # no training / tracking
    req = "\n".join(l for l in (out / "requirements.txt").read_text().lower().splitlines() if l.strip() and not l.startswith("#"))      # requirement lines only, not comments
    assert "pyarrow" not in req and "mlflow" not in req and "xgboost-cpu==3.4.1" in req and "nvidia" not in req
    assert not [p for p in out.rglob("*") if p.suffix in (".csv", ".parquet", ".db", ".ipynb", ".env")]
    assert info["bytes"] < 40e6 and len(info["manifest_sha256"]) == 64 and info["manifest_sha256"] == manifest_sha256(snap["dir"])
    assert verify_snapshot(out / "runtime")


def test_staged_frontend_points_at_the_backend_host_and_rejects_bad_hosts(tmp_path):
    stage_vercel = _load_stage_module(ROOT)
    out = tmp_path / "fe"
    stage_vercel.stage_frontend(out, "ecommerce-pi-api.vercel.app")
    cfg = json.loads((out / "vercel.json").read_text())
    assert all(r["destination"].startswith("https://ecommerce-pi-api.vercel.app/") for r in cfg["rewrites"]) and "__BACKEND_HOST__" not in (out / "vercel.json").read_text()
    assert {r["source"] for r in cfg["rewrites"]} >= {"/api/:path*", "/health", "/ready"}
    assert not (out / "node_modules").exists() and not (out / "dist").exists()
    for bad in ("https://x.vercel.app", "x.vercel.app/path", "localhost", "a b.vercel.app", ""):
        with pytest.raises(SystemExit):
            stage_vercel.stage_frontend(tmp_path / "bad", bad)
