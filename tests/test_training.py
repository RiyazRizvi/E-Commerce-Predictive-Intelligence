"""Training automation: spec fidelity (no training), data selection, safety rules, candidate training, evaluation, explicit registration.

Candidates are written to temporary directories and registered only in temporary SQLite stores. The reserved test window is never read.
Skipped when data/processed or the model binaries (outside git) are missing.
"""
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BIN = ["delivery_duration_pipeline.joblib", "late_delivery_classifier.joblib", "customer_dissatisfaction_classifier.joblib", "seller_segmentation.joblib"]
pytestmark = [pytest.mark.skipif(not all((MODELS / b).exists() for b in BIN) or not (ROOT / "data/processed/order_features.parquet").exists(),
                                 reason="model binaries and data/processed are kept outside git"),
              # the stored logistic models were defined with `C`; scikit-learn 1.10 deprecates it in favour of alpha=1/C. The frozen definition keeps C.
              pytest.mark.filterwarnings("ignore:'C' was deprecated:FutureWarning"), pytest.mark.filterwarnings("ignore::DeprecationWarning:mlflow"),
              pytest.mark.filterwarnings("ignore::UserWarning:mlflow")]

from src.data.loading import TEST_START  # noqa: E402
from src.inference import ModelLoader  # noqa: E402
from src.training import data as tdata  # noqa: E402
from src.training import evaluate as ev  # noqa: E402
from src.training.check import check_spec  # noqa: E402
from src.training.run import UnsafeOutputError, check_output_dir, train_candidate  # noqa: E402
from src.training.specs import SPECS  # noqa: E402

IDS = list(SPECS)
SUP = ["delivery_duration", "late_delivery", "customer_dissatisfaction"]


def _hashes():
    return {b: hashlib.sha256((MODELS / b).read_bytes()).hexdigest() for b in BIN}


@pytest.fixture(scope="module")
def loader():
    return ModelLoader(MODELS)


# ----------------------------------------------------------------------------------------------- spec fidelity (no training)
@pytest.mark.parametrize("model_id", IDS)
def test_frozen_spec_builds_the_stored_configuration_and_selects_the_recorded_rows(model_id, loader):
    r = check_spec(model_id, loader)
    assert r["same_configuration"], r["differences"]
    assert r["n_parameters_compared"] > 50                                  # the comparison is not vacuous
    assert r["same_training_records"] and r["same_threshold"]


def test_the_configuration_check_detects_a_changed_hyperparameter(loader):
    import dataclasses
    import src.training.check as chk
    spec = SPECS["late_delivery"]
    changed = dataclasses.replace(spec, params={**spec.params, "C": 1.0})
    old = chk.SPECS["late_delivery"]
    chk.SPECS["late_delivery"] = changed
    try:
        r = check_spec("late_delivery", loader)
    finally:
        chk.SPECS["late_delivery"] = old
    assert not r["same_configuration"] and any("model.C" in k for k in r["differences"])


def test_experiment_definitions_are_preserved():
    s = SPECS
    assert s["late_delivery"].threshold == 0.04 and s["customer_dissatisfaction"].threshold == 0.13
    assert s["customer_dissatisfaction"].training_strategy == "rolling_3_months" and s["delivery_duration"].target_transform.startswith("none")
    assert s["delivery_duration"].search_kind == "random" and s["late_delivery"].search_scoring == "average_precision"
    assert s["late_delivery"].search_space["model__C"] == [0.1, 1, 10] and s["customer_dissatisfaction"].search_space["model__C"] == [0.01, 0.1, 1, 10]
    assert s["seller_segmentation"].params == {"n_clusters": 3, "n_init": 20, "random_state": 42}


# ----------------------------------------------------------------------------------------------- data selection
@pytest.mark.parametrize("model_id,n", [("delivery_duration", 75429), ("late_delivery", 75429), ("customer_dissatisfaction", 18122)])
def test_final_training_rows_are_development_only_and_match_the_recorded_counts(model_id, n):
    d = tdata.load_supervised(model_id)
    assert len(d.final_ids) == n and set(d.meta["split"]) == {"development"}
    assert pd.to_datetime(d.meta.loc[d.final_ids, "purchase_ts"]).max() < TEST_START
    assert len(d.folds) == 5 and all(tr.max() is not None for _, tr, _ in d.folds)
    for name, tr, va in d.folds:                                             # chronological: training rows precede the validation window
        assert pd.to_datetime(d.meta.loc[tr, "purchase_ts"]).max() < pd.to_datetime(d.meta.loc[va, "purchase_ts"]).min()


def test_dissatisfaction_rolling_window_starts_three_months_before_the_cutoff():
    d = tdata.load_supervised("customer_dissatisfaction")
    assert pd.to_datetime(d.meta.loc[d.final_ids, "purchase_ts"]).min() >= pd.Timestamp("2018-03-01")


def test_segmentation_uses_the_375_eligible_training_snapshot_sellers():
    p, feats = tdata.load_segmentation_frame()
    assert len(p) == 375 and len(feats) == 12 and p["eligible_for_segmentation"].all() and (p["delivered_orders"] >= 30).all()


def test_the_training_package_cannot_read_the_reserved_window():
    assert "include_reserved_test" not in inspect.signature(tdata.load_supervised).parameters
    for p in (ROOT / "src" / "training").glob("*.py"):
        t = p.read_text()
        assert "include_reserved_test=True" not in t and "reserved_test\"]" not in t, p.name
        assert "promote" not in t.lower().replace("never promotes", "").replace("not a promotion", "").replace("no promotion", "").replace("promoted", "").replace("not promoted", "") or p.name == "__main__.py"


# ----------------------------------------------------------------------------------------------- evaluation
def test_threshold_selection_respects_the_alert_budget_and_prefers_recall():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.2, 4000)
    p = np.clip(0.15 * y + rng.uniform(0, 0.8, 4000), 0, 1)
    for budget in (0.1, 0.2, 0.3):
        s = ev.select_threshold(y, p, budget, grid=tuple(np.round(np.arange(0.01, 1.0, 0.01), 3)))
        assert s["alert_rate"] <= budget
        t = ev.threshold_table(y, p, tuple(np.round(np.arange(0.01, 1.0, 0.01), 3)))
        assert s["recall"] == t[t["alert_rate"] <= budget]["recall"].max()
    with pytest.raises(ValueError):
        ev.select_threshold(y, np.ones(4000), 0.0, grid=(0.5,))


def test_recorded_thresholds_are_reproduced_from_development_out_of_fold_predictions():
    for m, want in (("late_delivery", 0.04), ("customer_dissatisfaction", 0.13)):
        spec = SPECS[m]
        d = tdata.load_supervised(spec)
        cv = ev.cross_validate(spec, d)
        sel = ev.select_threshold(cv["oof"]["actual"], cv["oof"]["probability"], grid=spec.threshold_grid)
        assert sel["threshold"] == want and sel["alert_rate"] <= 0.30, m


def test_regression_cross_validation_reproduces_the_recorded_mae(loader):
    spec = SPECS["delivery_duration"]
    cv = ev.cross_validate(spec, tdata.load_supervised(spec))
    rec = loader.load("delivery_duration").metadata["evaluation"]["cross_validation_development"]
    assert cv["mean"]["MAE"] == pytest.approx(5.28, abs=0.01) and len(cv["per_fold"]) == 5
    assert "MAE" in json.dumps(rec)


# ----------------------------------------------------------------------------------------------- safety rules
def test_outputs_inside_models_are_refused_and_existing_dirs_are_not_reused(tmp_path):
    with pytest.raises(UnsafeOutputError):
        check_output_dir(MODELS / "new_run", MODELS)
    with pytest.raises(UnsafeOutputError):
        check_output_dir(MODELS, MODELS)
    d = tmp_path / "run"; d.mkdir(); (d / "x").write_text("1")
    with pytest.raises(UnsafeOutputError):
        check_output_dir(d, MODELS)
    check_output_dir(tmp_path / "fresh", MODELS)


@pytest.fixture(scope="module")
def candidates(tmp_path_factory):
    root = tmp_path_factory.mktemp("cands")
    before = _hashes()
    out = {m: train_candidate(m, "t1", out_root=root, run_cv=False) for m in IDS}
    return {"root": root, "dirs": out, "before": before}


@pytest.mark.parametrize("model_id", IDS)
def test_candidates_are_experimental_loadable_and_reproduce_the_stored_model(candidates, loader, model_id):
    d = candidates["dirs"][model_id]
    c = ModelLoader(d)
    b, s = c.load(model_id), loader.load(model_id)                           # hash-verified like any artifact
    assert c.verify_all() and b.production_ready is False and b.metadata["status"] == "experimental" and b.version == "candidate-t1"
    assert b.metadata["approved_for_operational_decisions"] is False and b.metadata["training"]["run_type"] == "training_candidate"
    assert b.threshold == s.threshold and b.cluster_names == s.cluster_names                    # thresholds and cluster mapping preserved
    if model_id == "seller_segmentation":
        p = pd.read_parquet(ROOT / "data/processed/seller_profiles_snapshot_2018-06-01.parquet")
        X = p[p["eligible_for_segmentation"]][[f["name"] for f in s.metadata["input_contract"]["features"]]]
        assert np.array_equal(b.pipeline.predict(X), s.pipeline.predict(X))
    else:
        X = tdata.load_supervised(model_id).X.iloc[::25]
        f = (lambda m: m.predict(X)) if model_id == "delivery_duration" else (lambda m: m.predict_proba(X)[:, 1])
        assert np.array_equal(f(b.pipeline), f(s.pipeline))                   # retraining the frozen spec on the same rows reproduces the stored model exactly
    assert "evaluation" in b.metadata and "reserved_test" not in json.dumps(b.metadata["evaluation"])


def test_existing_artifacts_are_unchanged_by_training(candidates):
    assert _hashes() == candidates["before"]
    assert all(ModelLoader(MODELS).verify_all().values())
    assert not any(str(p).startswith(str(MODELS)) for p in candidates["dirs"].values())


def test_candidate_cross_validation_is_recorded_for_a_classifier(tmp_path):
    d = train_candidate("late_delivery", "cv", out_root=tmp_path, run_cv=True)
    md = json.loads((d / "late_delivery_classifier.metadata.json").read_text())
    e = md["evaluation"]
    assert e["threshold_selection"]["selected"]["threshold"] == 0.04 and e["threshold_selection"]["recorded_threshold_of_the_existing_model"] == 0.04
    assert len(e["cross_validation_development"]["per_fold"]) == 5 and "reserved" not in e["note"].replace("reserved test window was not read", "")


# ----------------------------------------------------------------------------------------------- explicit registration
mlflow = pytest.importorskip("mlflow")


def test_registration_requires_confirmation_and_never_promotes(candidates, tmp_path):
    from mlflow import MlflowClient
    from src.tracking.mlflow_registry import import_historical_model
    from src.training.register import ConfirmationRequired, register_candidate
    uri, art = f"sqlite:///{tmp_path}/r.db", f"file://{tmp_path}/art"
    d = candidates["dirs"]["late_delivery"]
    with pytest.raises(ConfirmationRequired):
        register_candidate(d, "late_delivery", tracking_uri=uri)
    assert MlflowClient(uri, uri).search_registered_models() == []        # nothing happened without confirmation
    hist = import_historical_model("late_delivery", tracking_uri=uri, artifact_root=art)
    r = register_candidate(d, "late_delivery", tracking_uri=uri, confirm=True, artifact_root=art)
    r2 = register_candidate(d, "late_delivery", tracking_uri=uri, confirm=True, artifact_root=art)
    c = MlflowClient(uri, uri)
    assert hist.registry_version == "1" and r.created_version and r.registry_version == "2" and not r2.created_version and r2.registry_version == "2"
    v = c.get_model_version("late_delivery", "2")
    assert v.tags["run_type"] == "training_candidate" and v.tags["production_ready"] == "false" and v.tags["approved_for_operational_decisions"] == "false"
    assert not c.get_registered_model("late_delivery").aliases and len(c.search_model_versions("name='late_delivery'")) == 2
    run = c.get_run(v.run_id)
    assert run.data.tags["not_new_training"] == "false" and run.data.tags["metric_source"] == "development_cv_of_candidate"
    assert c.get_model_version("late_delivery", "1").tags["run_type"] == "historical_import"        # the historical import is untouched


def test_cli_lists_and_checks(capsys):
    from src.training.__main__ import main
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "late_delivery" in out and "threshold=0.13" in out
    assert main(["check", "--model", "seller_segmentation"]) == 0
    assert '"same_configuration": true' in capsys.readouterr().out
