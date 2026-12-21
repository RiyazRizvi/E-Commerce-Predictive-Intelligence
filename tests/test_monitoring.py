"""Monitoring: PSI / KS / categorical / missing-value comparison, prediction and alert-rate monitoring, report structure,
delayed-label evaluation rules, and reproduction of notebook 10 (January-February vs April-May 2018, development window only)."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from src.monitoring import (MonitoringConfig, categorical_drift, evaluate_delayed, ks_numeric, monitor_predictions, numeric_drift, psi_numeric,
                            write_report)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
HAVE_DATA = (ROOT / "data/processed/order_features.parquet").exists()
HAVE_MODELS = all((MODELS / b).exists() for b in ["delivery_duration_pipeline.joblib", "late_delivery_classifier.joblib",
                                                  "customer_dissatisfaction_classifier.joblib", "seller_segmentation.joblib"])
rng = np.random.default_rng(0)


# ----------------------------------------------------------------------------------------------- PSI / KS
def test_psi_of_identical_samples_is_zero_and_grows_with_a_shift():
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi_numeric(a, a.copy()) == pytest.approx(0.0, abs=1e-12)
    small, big = pd.Series(rng.normal(0.1, 1, 5000)), pd.Series(rng.normal(1.0, 1, 5000))
    assert 0 < psi_numeric(a, small) < psi_numeric(a, big)
    assert psi_numeric(a, big) > 0.25                                 # a one-sigma shift is a "major" shift by the conventional cut-off


def test_psi_matches_an_independent_hand_calculation():
    ref = pd.Series([1.0] * 50 + [2.0] * 50)                           # two bins by construction; no missing
    cur = pd.Series([1.0] * 80 + [2.0] * 20)
    # unique reference-quantile boundaries are [1.0, 1.5, 2.0] (linear interpolation); numpy bins are left-closed:
    # (-inf,1) | [1,1.5) | [1.5,2) | [2,inf) | missing
    rc, cc = np.array([0, 50, 0, 50, 0]) + 0.5, np.array([0, 80, 0, 20, 0]) + 0.5
    rp, cp = rc / rc.sum(), cc / cc.sum()
    assert psi_numeric(ref, cur, bins=10) == pytest.approx(float(np.sum((cp - rp) * np.log(cp / rp))))


def test_missing_values_are_their_own_psi_group_and_are_not_dropped():
    ref = pd.Series(np.r_[rng.normal(size=900), [np.nan] * 100])
    cur_same = pd.Series(np.r_[rng.normal(size=900), [np.nan] * 100])
    cur_more = pd.Series(np.r_[rng.normal(size=500), [np.nan] * 500])
    assert psi_numeric(ref, cur_more) > psi_numeric(ref, cur_same) + 0.3


def test_psi_is_finite_for_disjoint_samples_and_constant_reference():
    assert np.isfinite(psi_numeric(pd.Series([1.0] * 100), pd.Series([5.0] * 100)))
    assert np.isfinite(psi_numeric(pd.Series(np.arange(100.0)), pd.Series(np.arange(1000.0, 1100.0))))


def test_ks_equals_scipy_and_handles_empty_windows():
    a, b = pd.Series(rng.normal(size=500)), pd.Series(rng.normal(0.3, 1, 400))
    s, p = ks_numeric(a, b)
    ref = ks_2samp(a, b)
    assert (s, p) == (float(ref.statistic), float(ref.pvalue))
    assert ks_numeric(pd.Series([np.nan] * 5), b) == (None, None)


# ----------------------------------------------------------------------------------------------- numeric / categorical / missing
def test_numeric_drift_grades_with_configurable_thresholds():
    a, b = pd.Series(rng.normal(0, 1, 3000)), pd.Series(rng.normal(0.4, 1, 3000))
    d = numeric_drift(a, b)
    assert d["status_psi"] in ("warn", "alert") and d["ks_statistic"] > 0.1
    lax = numeric_drift(a, b, MonitoringConfig(psi_warn=5, psi_alert=9, ks_warn=0.9, ks_alert=0.95, missing_change_warn=1, missing_change_alert=2))
    assert lax["status"] == "ok" and d["psi"] == lax["psi"]            # thresholds change the label, never the statistic


def test_missing_value_rate_change_is_monitored():
    ref = pd.Series(np.r_[rng.normal(size=950), [np.nan] * 50])
    cur = pd.Series(np.r_[rng.normal(size=700), [np.nan] * 300])
    d = numeric_drift(ref, cur)
    assert d["reference_missing_rate"] == pytest.approx(0.05) and d["current_missing_rate"] == pytest.approx(0.30)
    assert d["status_missing"] == "alert" and d["missing_rate_change"] == pytest.approx(0.25)


def test_too_few_rows_is_reported_not_judged():
    d = numeric_drift(pd.Series(rng.normal(size=50)), pd.Series(rng.normal(size=5000)))
    assert d["status"] == "insufficient_data" and "psi" not in d
    assert categorical_drift(pd.Series(["a"] * 10), pd.Series(["b"] * 10))["status"] == "insufficient_data"


def test_categorical_identical_frequencies_show_no_drift():
    s = pd.Series(["SP"] * 600 + ["RJ"] * 300 + ["MG"] * 100)
    d = categorical_drift(s, s.sample(frac=1, random_state=1))
    assert d["psi"] == pytest.approx(0, abs=1e-12) and d["total_variation"] == 0 and d["js_distance"] == 0 and d["status"] == "ok"


def test_categorical_distances_and_new_levels():
    ref = pd.Series(["a"] * 500 + ["b"] * 500)
    cur = pd.Series(["a"] * 400 + ["b"] * 400 + ["c"] * 200)
    d = categorical_drift(ref, cur)
    assert d["new_levels"] == ["c"] and d["new_level_share_of_current"] == pytest.approx(0.2) and d["status_new_levels"] == "alert"
    assert d["total_variation"] == pytest.approx(0.2) and 0 < d["js_distance"] < 1
    opp = categorical_drift(pd.Series(["a"] * 500), pd.Series(["b"] * 500))
    assert opp["total_variation"] == pytest.approx(1.0) and opp["js_distance"] == pytest.approx(1.0)    # disjoint distributions


def test_categorical_missing_is_a_level_and_binary_uses_it():
    ref = pd.Series([0, 1] * 300)
    cur = pd.Series([0, 1] * 150 + [np.nan] * 300)
    d = categorical_drift(ref, cur)
    assert d["current_missing_rate"] == pytest.approx(0.5) and "<missing>" in d["new_levels"] and d["status_missing"] == "alert"


# ----------------------------------------------------------------------------------------------- notebook 10 reproduction
NOTEBOOK = {   # printed by notebooks/10_monitoring_practice.ipynb (all orders in the windows)
    "sys_trailing_late_rate": (1.949000, 0.420794, 0.0, 0.0),
    "hist_seller_late_rate": (0.338966, 0.269526, 0.121026, 0.129597),
    "hist_seller_mean_days": (0.137658, 0.130883, 0.121026, 0.129597),
    "hist_seller_orders_placed": (0.050788, 0.060720, 0.0, 0.0),
    "distance_primary_km": (0.015928, 0.052253, 0.011074, 0.006878),
}


def test_window_labels_are_derived_from_the_dates():
    from src.monitoring.replay import window_label
    assert window_label("2018-01-01", "2018-03-01") == "Jan–Feb 2018" and window_label("2018-04-01", "2018-06-01") == "Apr–May 2018"
    assert window_label("2018-03-01", "2018-04-01") == "Mar 2018" and window_label("2017-12-01", "2018-02-01") == "Dec 2017–Jan 2018"


def test_psi_bins_are_plotting_data_consistent_with_the_statistic():
    from src.monitoring.drift import numeric_bins
    ref = pd.Series(np.r_[rng.normal(size=950), [np.nan] * 50])
    cur = pd.Series(np.r_[rng.normal(0.5, 1, 900), [np.nan] * 100])
    b = numeric_bins(ref, cur)
    assert b[-1]["missing"] and b[-1]["reference_count"] == 50 and b[-1]["current_count"] == 100
    assert sum(x["reference_count"] for x in b) == len(ref) and sum(x["current_count"] for x in b) == len(cur)
    assert sum(x["reference_share"] for x in b) == pytest.approx(1) and b[0]["lower"] is None and b[-2]["upper"] is None
    rc, cc = np.array([x["reference_count"] for x in b]) + 0.5, np.array([x["current_count"] for x in b]) + 0.5
    rp, cp = rc / rc.sum(), cc / cc.sum()
    assert float(np.sum((cp - rp) * np.log(cp / rp))) == pytest.approx(psi_numeric(ref, cur))        # the bins ARE the PSI bins
    assert numeric_drift(ref, cur)["bins"] == b
    lv = categorical_drift(pd.Series(["a"] * 600 + ["b"] * 400), pd.Series(["a"] * 300 + ["b"] * 700))["levels"]
    assert {x["level"] for x in lv} == {"a", "b"} and sum(x["current_share"] for x in lv) == pytest.approx(1)


@pytest.mark.skipif(not HAVE_DATA, reason="data/processed is kept outside git")
def test_notebook_10_results_are_reproduced():
    from src.monitoring.replay import NOTEBOOK_FEATURES, load_replay_frame, windows
    ref, cur = windows(load_replay_frame())
    assert (len(ref), len(cur)) == (13997, 13812)
    assert list(NOTEBOOK) and set(NOTEBOOK) == set(NOTEBOOK_FEATURES)
    for f, (psi, ks, mref, mcur) in NOTEBOOK.items():
        d = numeric_drift(ref[f], cur[f])
        assert d["psi"] == pytest.approx(psi, abs=5e-7), f
        assert d["ks_statistic"] == pytest.approx(ks, abs=5e-7), f
        assert d["reference_missing_rate"] == pytest.approx(mref, abs=5e-7) and d["current_missing_rate"] == pytest.approx(mcur, abs=5e-7), f


@pytest.mark.skipif(not HAVE_DATA, reason="data/processed is kept outside git")
def test_replay_windows_never_touch_the_reserved_test_window():
    from src.data.loading import TEST_START
    from src.monitoring.replay import load_replay_frame, windows
    frame = load_replay_frame()
    for scorable in (False, True):
        ref, cur = windows(frame, scorable_only=scorable)
        assert cur["purchase_ts"].max() < TEST_START and set(ref["split"]) | set(cur["split"]) == {"development"}


# ----------------------------------------------------------------------------------------------- prediction monitoring (stub predictor)
class FakePredictor:
    """Returns chosen outputs so alert-rate / shift grading can be tested without model files."""
    def __init__(self, task, outs, threshold=0.5):
        self.outs = list(outs)
        self.loader = SimpleNamespace(load=lambda mid: SimpleNamespace(task_type=task, version="0.1.0", production_ready=False, threshold=threshold, model_id=mid))

    def predict(self, model_id, X):
        r = self.outs.pop(0)
        r.attrs["validation"] = {"unseen_categories": {}}
        return r


def _cls(p, thr=0.5):
    return pd.DataFrame({"probability": p, "predicted_class": (np.asarray(p) >= thr).astype(int)})


def test_alert_rate_change_is_graded_and_reported():
    ref = _cls(rng.uniform(0, 1, 2000))                                # about 50% alerts at 0.5
    cur = _cls(rng.uniform(0, 0.6, 2000))                              # about 17% alerts
    r = monitor_predictions(FakePredictor("binary_classification", [ref, cur]), "m", pd.DataFrame(), pd.DataFrame())
    a = r["alert_rate"]
    assert a["reference"] == pytest.approx(0.5, abs=0.03) and a["current"] < 0.2 and a["status"] == "alert" and a["absolute_change"] < -0.25
    assert r["status"] == "alert" and r["production_ready"] is False
    same = monitor_predictions(FakePredictor("binary_classification", [_cls(ref["probability"]), _cls(ref["probability"])]), "m", pd.DataFrame(), pd.DataFrame())
    assert same["alert_rate"]["status"] == "ok" and same["score_distribution"]["psi"] == pytest.approx(0, abs=1e-12) and same["status"] == "ok"


def test_regression_mean_shift_and_negative_predictions_are_reported_not_clipped():
    ref = pd.DataFrame({"predicted_days": rng.normal(13, 3, 2000)})
    cur = pd.DataFrame({"predicted_days": np.r_[rng.normal(9, 3, 1990), [-0.1] * 10]})
    r = monitor_predictions(FakePredictor("regression", [ref, cur]), "m", pd.DataFrame(), pd.DataFrame())
    assert r["mean_shift_days"]["status"] == "alert" and r["mean_shift_days"]["shift"] < -3
    assert r["negative_predictions"]["current"] >= 10 and "not clipped" in r["negative_predictions"]["handling"]


# ----------------------------------------------------------------------------------------------- delayed labels
def _preds(n=1000):
    idx = pd.RangeIndex(n)
    return pd.DataFrame({"predicted_days": rng.normal(12, 3, n), "probability": rng.uniform(0, 1, n), "predicted_class": rng.integers(0, 2, n)}, index=idx)


def test_without_outcomes_there_is_no_performance_claim():
    r = evaluate_delayed("regression", _preds(), None, as_of=pd.Timestamp("2018-09-01"), purchase_ts=pd.Series(pd.Timestamp("2018-07-01"), index=range(1000)))
    assert r["status"] == "no_ground_truth" and r["metrics"] is None and r["n_labelled"] == 0


def test_only_matured_out_of_sample_labels_are_scored():
    n = 1000
    p = _preds(n)
    purchase = pd.Series(pd.Timestamp("2018-07-01"), index=p.index)
    purchase.iloc[:300] = pd.Timestamp("2018-03-01")                    # 300 rows were in the training window -> in-sample, excluded
    observed = pd.Series(pd.Timestamp("2018-07-20"), index=p.index)
    observed.iloc[300:500] = pd.Timestamp("2018-09-30")                 # 200 labels arrive AFTER the evaluation time -> not yet known
    observed.iloc[500:520] = pd.NaT                                     # never observed
    out = pd.DataFrame({"value": p["predicted_days"] + 2.0, "observed_at": observed})
    r = evaluate_delayed("regression", p, out, as_of=pd.Timestamp("2018-08-31"), purchase_ts=purchase)
    assert r["status"] == "evaluated" and r["n_in_sample_excluded"] == 300
    assert r["n_labelled"] == 1000 - 300 - 200 - 20 and r["label_coverage"] == pytest.approx(r["n_labelled"] / 1000)
    assert r["metrics"]["bias"] == pytest.approx(-2.0) and r["metrics"]["mae"] == pytest.approx(2.0) and "caution" in r


def test_too_few_labels_or_only_in_sample_rows_are_not_judged():
    p = _preds(500)
    purchase = pd.Series(pd.Timestamp("2018-03-01"), index=p.index)
    out = pd.DataFrame({"value": 1.0, "observed_at": pd.Timestamp("2018-04-01")}, index=p.index)
    assert evaluate_delayed("regression", p, out, as_of=pd.Timestamp("2018-09-01"), purchase_ts=purchase)["status"] == "in_sample_only"
    purchase[:] = pd.Timestamp("2018-07-01")
    assert evaluate_delayed("regression", p.iloc[:50], out.iloc[:50], as_of=pd.Timestamp("2018-09-01"), purchase_ts=purchase)["status"] == "insufficient_labels"


def test_classification_metrics_use_matured_labels_only():
    n = 2000
    y = pd.Series(rng.binomial(1, 0.2, n), index=range(n))
    p = pd.DataFrame({"probability": np.clip(y * 0.4 + rng.uniform(0, 0.6, n), 0, 1)})
    p["predicted_class"] = (p["probability"] >= 0.5).astype(int)
    out = pd.DataFrame({"value": y, "observed_at": pd.Timestamp("2018-07-30")})
    r = evaluate_delayed("classification", p, out, as_of=pd.Timestamp("2018-08-31"), purchase_ts=pd.Series(pd.Timestamp("2018-07-01"), index=range(n)))
    m = r["metrics"]
    assert m["base_rate"] == pytest.approx(y.mean()) and 0 <= m["precision"] <= 1 and m["roc_auc"] > 0.6


# ----------------------------------------------------------------------------------------------- full replay report (real models)
@pytest.fixture(scope="module")
def replay():
    from src.monitoring.replay import run_replay
    return run_replay()


@pytest.mark.skipif(not (HAVE_DATA and HAVE_MODELS), reason="data/processed and model binaries are kept outside git")
class TestReplayReport:
    def test_structure_is_dashboard_ready_strict_json(self, replay, tmp_path):
        assert replay["schema_version"] == "monitoring_report/1.1" and replay["mode"] == "historical_replay"
        assert {"windows", "config", "summary", "features", "predictions", "performance", "model_limitations", "interpretation"} <= set(replay)
        assert len(replay["features"]) == 29 and {f["declared_kind"] for f in replay["features"]} == {"numeric", "binary", "categorical"}
        assert [p["model_id"] for p in replay["predictions"]] == ["delivery_duration", "late_delivery", "customer_dissatisfaction"]
        path = write_report(replay, tmp_path / "r.json")
        assert json.loads(path.read_text()) == replay                     # strict JSON (no NaN) and lossless

    def test_report_is_deterministic(self, replay):
        from src.monitoring.replay import run_replay
        assert run_replay() == replay

    def test_findings_match_the_known_notebook_findings(self, replay):
        f = {x["feature"]: x for x in replay["features"]}
        assert f["sys_trailing_late_rate"]["status"] == "alert" and f["sys_trailing_late_rate"]["psi"] > 1.5
        assert f["hist_seller_late_rate"]["status"] == "alert" and 0.3 < f["hist_seller_late_rate"]["psi"] < 0.4
        assert f["distance_primary_km"]["status"] == "ok" and f["price_total"]["status"] == "ok"
        assert replay["summary"]["overall_status"] == "alert"

    def test_performance_is_not_claimed_and_limitations_are_preserved(self, replay):
        assert replay["performance"]["status"] == "no_ground_truth"
        for m, lim in replay["model_limitations"].items():
            assert lim["production_ready"] is False and lim["limitations"], m
        assert any("below baseline" in x.lower() for x in replay["model_limitations"]["late_delivery"]["limitations"])

    def test_prediction_monitoring_equals_the_predictor_outputs(self, replay):
        from src.inference import ModelLoader, Predictor
        from src.monitoring.replay import KINDS, SERVING_FEATURES, load_replay_frame, windows
        ref, cur = windows(load_replay_frame(), scorable_only=True)
        cat = {c: object for c in SERVING_FEATURES if KINDS[c] == "categorical"}
        pr = Predictor(ModelLoader(MODELS))
        for rec in replay["predictions"]:
            if rec["task_type"] != "binary_classification":
                continue
            a = pr.predict(rec["model_id"], ref[SERVING_FEATURES].astype(cat))["predicted_class"].mean()
            b = pr.predict(rec["model_id"], cur[SERVING_FEATURES].astype(cat))["predicted_class"].mean()
            assert rec["alert_rate"]["reference"] == pytest.approx(a) and rec["alert_rate"]["current"] == pytest.approx(b)
        thr = {r["model_id"]: r["alert_rate"]["threshold"] for r in replay["predictions"] if "alert_rate" in r}
        assert thr == {"late_delivery": 0.04, "customer_dissatisfaction": 0.13}

    def test_windows_are_development_only_and_report_counts(self, replay):
        w = replay["windows"]
        assert w["reference"]["orders"] == 13997 and w["current"]["orders"] == 13812 and "in-sample" in w["note"]

    def test_artifacts_are_unchanged(self, replay):
        from src.inference import ModelLoader
        assert all(ModelLoader(MODELS).verify_all().values())


def test_monitoring_code_neither_trains_nor_writes_models_nor_uses_mlflow():
    for p in (ROOT / "src" / "monitoring").glob("*.py"):
        t = p.read_text()
        for bad in (".fit(", "joblib.dump", "mlflow", "transition_model_version", "set_registered_model_alias"):
            assert bad not in t, (p.name, bad)
