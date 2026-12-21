"""MLflow historical import: idempotency, tags and contracts, signatures, dependencies, isolated-interpreter prediction parity.

Most tests run against a TEMPORARY sqlite tracking store (never the owner's mlflow.db). One read-only class checks the live local
server at http://127.0.0.1:5050 and is skipped when it is not running. Needs the model binaries and data/processed (both outside git).
"""
import hashlib
import io
import json
import subprocess
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pytest

mlflow = pytest.importorskip("mlflow")
from mlflow import MlflowClient  # noqa: E402

from src.inference import ModelLoader  # noqa: E402
from src.tracking.mlflow_registry import EXPERIMENTS, import_all, import_historical_model  # noqa: E402
from src.tracking.parity import verify_registered_parity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BINARIES = ["delivery_duration_pipeline.joblib", "late_delivery_classifier.joblib", "customer_dissatisfaction_classifier.joblib", "seller_segmentation.joblib"]
IDS = list(EXPERIMENTS)
LIVE = "http://127.0.0.1:5050"
pytestmark = [pytest.mark.skipif(not all((MODELS / b).exists() for b in BINARIES) or not (ROOT / "data/processed/order_features.parquet").exists(),
                                 reason="model binaries and data/processed are kept outside git"),
              pytest.mark.filterwarnings("ignore::DeprecationWarning"), pytest.mark.filterwarnings("ignore::FutureWarning"),
              pytest.mark.filterwarnings("ignore::UserWarning")]


def _sha_all():
    return {b: hashlib.sha256((MODELS / b).read_bytes()).hexdigest() for b in BINARIES}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    d = tmp_path_factory.mktemp("mlflow")
    uri, art = f"sqlite:///{d}/m.db", f"file://{d}/art"
    before = _sha_all()
    results = import_all(tracking_uri=uri, artifact_root=art)
    return {"uri": uri, "art": art, "results": {r.model_id: r for r in results}, "before": before, "client": MlflowClient(uri, uri)}


def _runs(client, model_id):
    exp = client.get_experiment_by_name(EXPERIMENTS[model_id])
    return client.search_runs([exp.experiment_id])


def test_every_model_gets_one_run_and_one_registered_version(store):
    c = store["client"]
    for m in IDS:
        assert len(_runs(c, m)) == 1
        assert [str(v.version) for v in c.search_model_versions(f"name='{m}'")] == ["1"]
        assert store["results"][m].created_run and store["results"][m].created_version


def test_a_second_import_creates_nothing(store):
    c = store["client"]
    again = import_all(tracking_uri=store["uri"], artifact_root=store["art"])
    for r in again:
        assert not r.created_run and not r.created_version and r.registry_version == "1"
    for m in IDS:
        assert len(_runs(c, m)) == 1 and len(c.search_model_versions(f"name='{m}'")) == 1


def test_dry_run_changes_nothing(tmp_path):
    uri = f"sqlite:///{tmp_path}/d.db"
    r = import_historical_model("late_delivery", tracking_uri=uri, dry_run=True)
    assert r.run_id is None and r.registry_version is None
    assert MlflowClient(uri, uri).search_registered_models() == []


def test_original_joblib_artifacts_are_unchanged_and_still_verify(store):
    assert _sha_all() == store["before"]
    assert all(ModelLoader(MODELS).verify_all().values())


def test_runs_are_labelled_historical_imports_with_recorded_values(store):
    c, loader = store["client"], ModelLoader(MODELS)
    for m in IDS:
        run = _runs(c, m)[0]
        md = loader.load(m).metadata
        t = run.data.tags
        assert t["run_type"] == "historical_import" and t["not_new_training"] == "true" and t["metric_source"] == "recorded_sidecar"
        assert t["artifact_sha256"] == md["artifact"]["sha256"] and t["production_ready"] == "false"
        assert t["approved_for_operational_decisions"] == "false" and t["project_model_version"] == "0.1.0"
        assert run.data.params["project_model_version"] == "0.1.0" and run.data.metrics
    late = _runs(c, "late_delivery")[0]
    assert late.data.metrics["reserved_test_existing.ROC_AUC"] == pytest.approx(0.4205502707468577, abs=0)   # a recorded value, not re-evaluated
    assert late.data.params["hp.C"] == "0.1"
    arts = {a.path for a in c.list_artifacts(late.info.run_id)}
    assert {"late_delivery_classifier.joblib", "late_delivery_classifier.metadata.json", "contract_summary.json"} <= arts


def test_registered_versions_preserve_thresholds_mapping_and_eligibility(store):
    c, loader = store["client"], ModelLoader(MODELS)
    tag = lambda m: c.get_model_version(m, "1").tags
    assert tag("late_delivery")["decision_threshold"] == "0.04" and tag("customer_dissatisfaction")["decision_threshold"] == "0.13"
    assert "decision_threshold" not in tag("delivery_duration") and "decision_threshold" not in tag("seller_segmentation")
    seg = tag("seller_segmentation")
    assert json.loads(seg["cluster_mapping"]) == {str(k): v for k, v in loader.load("seller_segmentation").cluster_names.items()}
    assert seg["min_delivered_orders"] == "30" and "Predictor" in seg["eligibility_enforced_by"]
    assert "D-65" in tag("customer_dissatisfaction")["known_limitation"]
    for m in IDS:
        assert tag(m)["production_ready"] == "false" and tag(m)["project_model_version"] == "0.1.0"
        assert c.get_registered_model(m).aliases in ({}, None, [])     # registering is not promoting: no alias, no stage set
    with open(MODELS / "seller_segmentation.metadata.json") as f:       # eligibility and mapping in the sidecar are unchanged
        assert json.load(f)["output_contract"]["cluster_mapping"]["0"] == "Reliable Lower-Volume Sellers"


def test_signatures_and_dependencies_are_logged(store):
    mlflow.set_tracking_uri(store["uri"]); mlflow.set_registry_uri(store["uri"])
    for m in IDS:
        sig = mlflow.models.get_model_info(f"models:/{m}/1").signature
        assert sig is not None and len(sig.inputs.inputs) == (12 if m == "seller_segmentation" else 29)
    # classifiers return probabilities (the threshold is NOT applied inside the registered model)
    assert mlflow.models.get_model_info("models:/late_delivery/1").signature.outputs.inputs[0].shape == (-1, 2)
    for m in ("late_delivery", "customer_dissatisfaction"):
        p = Path(mlflow.artifacts.download_artifacts(f"models:/{m}/1"))
        assert "def clip_log1p" in (p / "code" / "src" / "preprocessing" / "pipelines.py").read_text()   # travels with the model
        reqs = (p / "requirements.txt").read_text()
        assert "scikit-learn==" in reqs and "cloudpickle==" in reqs and "pandas==" in reqs


@pytest.mark.parametrize("model_id", IDS)
def test_registered_model_matches_original_in_an_isolated_interpreter(store, model_id):
    r = verify_registered_parity(model_id, tracking_uri=store["uri"], version=1)
    assert r.identical and r.max_abs_diff == 0.0 and r.decisions_identical in (True, None) and r.rows > 400
    if model_id != "delivery_duration":
        assert not r.project_code_used and r.src_from and "code" in r.src_from        # `src` came from the model's own code directory


def test_a_version_registered_before_the_utility_existed_is_recognised_not_duplicated(tmp_path):
    uri, art = f"sqlite:///{tmp_path}/legacy.db", f"file://{tmp_path}/art"
    c = MlflowClient(uri, uri)
    data = (MODELS / "delivery_duration_pipeline.joblib").read_bytes()
    pipeline = ModelLoader(MODELS).load("delivery_duration").pipeline
    mlflow.set_tracking_uri(uri); mlflow.set_registry_uri(uri)
    exp = c.create_experiment(EXPERIMENTS["delivery_duration"], artifact_location=f"{art}/legacy")
    with mlflow.start_run(experiment_id=exp, run_name="owner notebook import"):
        mlflow.log_artifact(str(MODELS / "delivery_duration_pipeline.joblib"))
        info = mlflow.sklearn.log_model(pipeline, name="delivery_duration_model", serialization_format="cloudpickle")
    mlflow.register_model(info.model_uri, "delivery_duration")
    r = import_historical_model("delivery_duration", tracking_uri=uri, artifact_root=art)
    assert r.pre_existing and not r.created_run and not r.created_version and r.registry_version == "1" and r.has_signature is False
    assert len(c.search_model_versions("name='delivery_duration'")) == 1
    assert c.get_model_version("delivery_duration", "1").tags == {}                    # the owner's version was not modified
    assert hashlib.sha256(data).hexdigest() == r.sha256


def test_a_partial_import_is_replaced_not_duplicated(tmp_path):
    uri, art = f"sqlite:///{tmp_path}/p.db", f"file://{tmp_path}/art"
    c = MlflowClient(uri, uri)
    sha = ModelLoader(MODELS).load("seller_segmentation").metadata["artifact"]["sha256"]
    exp = c.create_experiment(EXPERIMENTS["seller_segmentation"], artifact_location=f"{art}/seg")
    stale = c.create_run(exp, tags={"artifact_sha256": sha, "run_type": "historical_import"})          # interrupted before the model was logged
    r = import_historical_model("seller_segmentation", tracking_uri=uri, artifact_root=art)
    live = c.search_runs([exp])
    assert len(live) == 1 and live[0].info.run_id != stale.info.run_id and r.created_version and r.registry_version == "1"


def test_inference_path_does_not_depend_on_mlflow():
    for p in (ROOT / "src" / "inference").glob("*.py"):
        assert "mlflow" not in p.read_text().lower(), p.name
    # run with the venv interpreter so numpy/pandas resolve
    import sys
    out = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r}); import src.inference; print('mlflow' in sys.modules)"],
                         capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr[-300:]


def test_generated_tracking_files_are_git_ignored():
    r = subprocess.run(["git", "check-ignore", "mlflow.db", "mlflow_backup.db", "mlartifacts/1/x", "mlruns/0/y"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode == 128:
        pytest.skip("not a git checkout")
    assert set(r.stdout.split()) == {"mlflow.db", "mlflow_backup.db", "mlartifacts/1/x", "mlruns/0/y"}


# ---------------------------------------------------------------------------------------------- live local server (read-only)
def _server_up():
    try:
        return urllib.request.urlopen(f"{LIVE}/health", timeout=2).read() == b"OK"
    except Exception:
        return False


@pytest.mark.skipif(not _server_up(), reason="local MLflow server on 127.0.0.1:5050 is not running")
class TestLiveRegistry:
    def test_four_models_are_registered_with_the_recorded_hashes(self):
        c, loader = MlflowClient(LIVE, LIVE), ModelLoader(MODELS)
        for m in IDS:
            versions = c.search_model_versions(f"name='{m}'")
            assert [str(v.version) for v in versions] == ["1"] and versions[0].status == "READY"
            run = c.get_run(versions[0].run_id)
            assert run.data.tags.get("production_ready", "false") == "false" or m == "delivery_duration"
            if m != "delivery_duration":                                        # the owner's v1 predates the tagging convention
                assert versions[0].tags["artifact_sha256"] == loader.load(m).metadata["artifact"]["sha256"]
            assert c.get_registered_model(m).aliases in ({}, None, [])

    @pytest.mark.parametrize("model_id", IDS)
    def test_live_versions_match_the_original_pipeline(self, model_id):
        r = verify_registered_parity(model_id, tracking_uri=LIVE, version=1)
        assert r.identical and r.max_abs_diff == 0.0 and r.decisions_identical in (True, None)

    def test_rerunning_the_import_against_the_live_server_creates_nothing(self):
        for r in import_all(tracking_uri=LIVE):
            assert not r.created_run and not r.created_version and r.registry_version == "1"
