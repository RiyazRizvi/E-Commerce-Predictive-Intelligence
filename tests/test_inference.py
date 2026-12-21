"""Inference layer: artifact integrity, caching, prediction parity, input validation, thresholds, seller eligibility, batch scoring.

Development data only (load_modelling_data never returns the reserved test window by default). Tests that need the model
binaries or data/processed are skipped when those are absent (both are kept outside git).
"""
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import src.inference.loader as loader_module
from src.features.dataset import load_modelling_data
from src.inference import (ArtifactIntegrityError, EligibilityError, InvalidPredictionError, ModelLoader, ModelNotFoundError, Predictor,
                           SchemaValidationError, score_batch)
from src.inference.loader import ModelBundle

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
FIXTURE = json.loads((ROOT / "tests" / "fixtures" / "inference_reference.json").read_text())
BINARIES = {"delivery_duration": "delivery_duration_pipeline.joblib", "late_delivery": "late_delivery_classifier.joblib",
            "customer_dissatisfaction": "customer_dissatisfaction_classifier.joblib", "seller_segmentation": "seller_segmentation.joblib"}
SUPERVISED = ["delivery_duration", "late_delivery", "customer_dissatisfaction"]

pytestmark = pytest.mark.skipif(not all((MODELS / f).exists() for f in BINARIES.values()) or not (ROOT / "data/processed/order_features.parquet").exists(),
                                reason="model binaries and data/processed are kept outside git")


# ----------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def loader():
    return ModelLoader(MODELS)


@pytest.fixture(scope="module")
def predictor(loader):
    return Predictor(loader)


@pytest.fixture(scope="module")
def dev():
    d = load_modelling_data("delivery_duration", "full")
    assert set(d["meta"]["split"]) == {"development"}        # the reserved test window is never loaded here
    return d["X"]


@pytest.fixture(scope="module")
def raw_artifacts():
    """The ORIGINAL artifacts loaded directly (trusted, project-generated): the reference for parity checks."""
    return {k: joblib.load(MODELS / f) for k, f in BINARIES.items()}


@pytest.fixture(scope="module")
def eligible_sellers():
    p = pd.read_parquet(ROOT / "data/processed/seller_profiles_snapshot_2018-06-01.parquet")
    return p[p["eligible_for_segmentation"]].set_index("seller_id")


def _copy_models(tmp_path, binaries=()):
    for f in ["manifest.json", *[p.name for p in MODELS.glob("*.metadata.json")]]:
        shutil.copy(MODELS / f, tmp_path / f)
    for b in binaries:
        shutil.copy(MODELS / BINARIES[b], tmp_path / BINARIES[b])
    return tmp_path


class StubPipeline:
    """Minimal fitted-pipeline stand-in to test output handling with chosen model outputs."""
    def __init__(self, names, values, classes=(0, 1)):
        self.feature_names_in_ = np.array(names, dtype=object); self.values = np.asarray(values, dtype=float); self.classes_ = np.array(classes)

    def predict(self, X):
        return self.values[: len(X)]

    def predict_proba(self, X):
        v = self.values[: len(X)]
        return np.column_stack([1 - v, v])


def _stub_predictor(real_loader, model_id, values):
    real = real_loader.load(model_id)

    class _L:
        def load(self, _):
            return ModelBundle(model_id=real.model_id, task_type=real.task_type, pipeline=StubPipeline(real.contract.feature_names, values),
                               metadata=real.metadata, manifest_entry=real.manifest_entry, contract=real.contract, sha256=real.sha256,
                               threshold=real.threshold)
    return Predictor(_L())


# ----------------------------------------------------------------------------------------------- 1. artifact integrity
def test_all_four_artifacts_pass_sha256_verification(loader):
    assert loader.verify_all() == {m: True for m in BINARIES}
    assert {m: e["sha256"] for m, e in loader.registry.items()} == {m: loader.registry[m]["sha256"] for m in BINARIES}


def test_tampered_artifact_is_rejected_before_deserialization(tmp_path, monkeypatch):
    _copy_models(tmp_path, ["delivery_duration"])
    with open(tmp_path / BINARIES["delivery_duration"], "ab") as f:
        f.write(b"x")                                                     # one extra byte
    called = []
    monkeypatch.setattr(loader_module.joblib, "load", lambda *a, **k: called.append(1))
    with pytest.raises(ArtifactIntegrityError, match="integrity verification failed"):
        ModelLoader(tmp_path).load("delivery_duration")
    assert called == []                                                  # joblib.load (deserialization) was never reached


def test_missing_unknown_and_inconsistent_artifacts_raise(tmp_path, loader):
    _copy_models(tmp_path)                                               # no binaries
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        ModelLoader(tmp_path).load("late_delivery")
    with pytest.raises(ModelNotFoundError):
        loader.load("no_such_model")
    with pytest.raises(ArtifactIntegrityError, match="manifest not found"):
        ModelLoader(tmp_path / "nowhere")


def test_sidecar_that_disagrees_with_manifest_or_artifact_is_rejected(tmp_path):
    _copy_models(tmp_path, ["late_delivery"])
    side = tmp_path / "late_delivery_classifier.metadata.json"
    d = json.loads(side.read_text()); d["output_contract"]["decision_threshold"] = 0.05; side.write_text(json.dumps(d))
    with pytest.raises(ArtifactIntegrityError, match="threshold"):
        ModelLoader(tmp_path).load("late_delivery")
    d["output_contract"]["decision_threshold"] = 0.04; d["artifact"]["sha256"] = "0" * 64; side.write_text(json.dumps(d))
    with pytest.raises(ArtifactIntegrityError, match="disagrees with the manifest"):
        ModelLoader(tmp_path).load("late_delivery")


def test_manifest_artifact_name_must_be_a_plain_filename(tmp_path):
    _copy_models(tmp_path)
    m = json.loads((tmp_path / "manifest.json").read_text()); m["models"][0]["artifact"] = "../escape.joblib"
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ArtifactIntegrityError, match="plain file name"):
        ModelLoader(tmp_path).load(m["models"][0]["model_id"])


def test_binaries_are_not_modified_by_loading_or_predicting(loader, predictor, dev):
    before = {m: loader.registry[m]["sha256"] for m in BINARIES}
    predictor.predict("delivery_duration", dev.head(50))
    assert loader.verify_all() == {m: True for m in BINARIES} and before == {m: loader.registry[m]["sha256"] for m in BINARIES}


# ----------------------------------------------------------------------------------------------- 2. caching
def test_loader_caches_bundles_in_memory():
    ld = ModelLoader(MODELS)
    a = ld.load("late_delivery"); b = ld.load("late_delivery")
    assert a is b and ld.load_count == 1 and ld.is_loaded("late_delivery") and not ld.is_loaded("delivery_duration")
    p = Predictor(ld)
    X = load_modelling_data("late_delivery", "full")["X"].head(20)
    p.predict("late_delivery", X); p.predict("late_delivery", X)
    assert ld.load_count == 1                                            # predicting never re-deserializes
    ld.clear_cache()
    assert not ld.is_loaded("late_delivery") and ld.load("late_delivery") is not a and ld.load_count == 2
    assert ld.cache_info() == {"loaded": ["late_delivery"], "deserializations": 2}


def test_bundle_carries_thresholds_mapping_and_experimental_status(loader):
    assert loader.load("late_delivery").threshold == 0.04 and loader.load("customer_dissatisfaction").threshold == 0.13
    assert loader.load("delivery_duration").threshold is None
    seg = loader.load("seller_segmentation")
    assert seg.cluster_names == {0: "Reliable Lower-Volume Sellers", 1: "Operationally Struggling Sellers", 2: "High-Volume Sellers"}
    assert seg.min_delivered_orders == 30
    assert all(not loader.load(m).production_ready and loader.load(m).metadata["status"] == "experimental" for m in BINARIES)


# ----------------------------------------------------------------------------------------------- 3. prediction parity
def test_predictions_equal_the_original_artifacts_exactly(predictor, dev, raw_artifacts):
    X = dev.head(10000)
    reg = predictor.predict("delivery_duration", X)
    assert np.array_equal(reg["predicted_days"].to_numpy(), raw_artifacts["delivery_duration"].predict(X))
    for m in ["late_delivery", "customer_dissatisfaction"]:
        a = raw_artifacts[m]
        res = predictor.predict(m, X)
        ref = a["model"].predict_proba(X[a["feature_names"]])[:, 1]
        assert np.array_equal(res["probability"].to_numpy(), ref)
        assert np.array_equal(res["predicted_class"].to_numpy(), (ref >= a["threshold"]).astype(int))
        assert (res["threshold"] == a["threshold"]).all()


def test_predictions_match_the_recorded_development_examples(predictor, dev):
    X = dev.head(5)
    assert X.index.tolist() == FIXTURE["order_ids"]
    got = predictor.predict("delivery_duration", X)["predicted_days"].to_numpy()
    assert np.allclose(got, FIXTURE["delivery_duration"]["predicted_days"], rtol=0, atol=1e-12)
    assert np.allclose(got, [3.048548, 19.020700, 7.092121, 12.498302, 17.288956], atol=1e-6)      # values printed by the executed notebook 07
    for m in ["late_delivery", "customer_dissatisfaction"]:
        r = predictor.predict(m, X)
        assert np.allclose(r["probability"], FIXTURE[m]["probability"], rtol=0, atol=1e-12)
        assert r["predicted_class"].tolist() == [int(p >= FIXTURE[m]["threshold"]) for p in FIXTURE[m]["probability"]]


def test_seller_segmentation_matches_the_original_artifact(predictor, eligible_sellers, raw_artifacts):
    seg = raw_artifacts["seller_segmentation"]
    res = predictor.predict("seller_segmentation", eligible_sellers)
    assert np.array_equal(res["cluster_id"].to_numpy(), seg["pipeline"].predict(eligible_sellers[seg["features"]]))
    assert res["segment"].tolist() == [seg["cluster_names"][c] for c in res["cluster_id"]]
    head = predictor.predict("seller_segmentation", eligible_sellers.head(5))
    assert head.index.tolist() == FIXTURE["seller_segmentation"]["seller_ids"] and head["cluster_id"].tolist() == FIXTURE["seller_segmentation"]["cluster_id"]
    assert len(res) == 498


def test_every_development_row_satisfies_the_input_contracts(predictor, dev):
    for m in SUPERVISED:
        res = predictor.predict(m, dev)                                   # validation raises on any violation
        assert len(res) == len(dev) and res.index.equals(dev.index)


# ----------------------------------------------------------------------------------------------- 4. batch scoring
def test_batch_scoring_preserves_ids_order_and_shape(predictor, dev):
    X = dev.head(10000)
    out = score_batch(predictor, X)
    assert out.shape == (10000, 13) and out.index.equals(X.index)
    assert {c.split("__")[0] for c in out.columns} == set(SUPERVISED)
    assert (out.filter(like="production_ready") == False).all().all() and (out.filter(like="model_version") == "0.1.0").all().all()  # noqa: E712


def test_chunked_batch_scoring_is_identical_to_unchunked(predictor, dev):
    X = dev.head(2500)
    pd.testing.assert_frame_equal(score_batch(predictor, X, chunk_size=700), score_batch(predictor, X))
    with pytest.raises(ValueError):
        score_batch(predictor, X, chunk_size=0)


def test_batch_scoring_with_an_id_column_and_shuffled_rows(predictor, dev):
    X = dev.head(300).sample(frac=1, random_state=1)
    by_col = score_batch(predictor, X.reset_index().rename(columns={"index": "order_id"}), id_column="order_id")
    by_idx = score_batch(predictor, X)
    assert by_col.index.tolist() == X.index.tolist() == by_idx.index.tolist()
    pd.testing.assert_frame_equal(by_col, by_idx, check_names=False)


# ----------------------------------------------------------------------------------------------- 5. invalid inputs
@pytest.fixture()
def x20(dev):
    return dev.head(20).copy()


def _expect(predictor, X, fragment, model="late_delivery"):
    with pytest.raises(SchemaValidationError) as e:
        predictor.predict(model, X)
    assert fragment in str(e.value) or any(fragment in i.get("problem", "") for i in e.value.issues), e.value
    return e.value


def test_missing_required_column_is_rejected(predictor, x20):
    for m in SUPERVISED:
        _expect(predictor, x20.drop(columns=["price_total"]), "missing required columns", m)


def test_extra_columns_are_ignored_by_default_and_rejected_when_strict(predictor, x20):
    r = predictor.predict("late_delivery", x20.assign(extra=1))
    assert r.attrs["validation"]["extra_columns_ignored"] == ["extra"]
    with pytest.raises(SchemaValidationError, match="extra columns"):
        predictor.predict("late_delivery", x20.assign(extra=1), allow_extra_columns=False)


def test_column_order_does_not_change_predictions(predictor, x20):
    pd.testing.assert_frame_equal(predictor.predict("late_delivery", x20), predictor.predict("late_delivery", x20[x20.columns[::-1]]))


def test_numeric_strings_and_wrong_dtypes_are_rejected(predictor, x20):
    _expect(predictor, x20.assign(price_total=x20["price_total"].astype(str)), "non-numeric dtype")
    _expect(predictor, x20.assign(customer_state=1), "non-string dtype")
    _expect(predictor, x20.assign(customer_state=[1] * 20).astype({"customer_state": object}), "must be strings")


def test_non_finite_and_negative_values_are_rejected(predictor, x20):
    bad = x20.copy(); bad.iloc[2, bad.columns.get_loc("price_total")] = np.inf
    _expect(predictor, bad, "infinite")
    bad = x20.copy(); bad.iloc[3, bad.columns.get_loc("freight_total")] = -1.0                # clip_log1p would silently turn this into 0
    e = _expect(predictor, bad, "below minimum")
    assert e.issues[0]["examples"] == [x20.index[3]]


def test_missing_values_only_where_the_project_documents_them(predictor, x20):
    bad = x20.copy(); bad.iloc[1, bad.columns.get_loc("n_items")] = np.nan
    _expect(predictor, bad, "missing values not allowed")
    bad = x20.copy(); bad.iloc[1, bad.columns.get_loc("customer_state")] = None
    _expect(predictor, bad, "missing values not allowed")
    ok = x20.copy(); ok.loc[ok.index[0], ["hist_seller_mean_days", "hist_seller_late_rate"]] = np.nan; ok.loc[ok.index[0], "hist_seller_delivery_missing"] = 1
    r = predictor.predict("late_delivery", ok)
    assert r.attrs["validation"]["missing_values"]["hist_seller_mean_days"] >= 1 and np.isfinite(r["probability"]).all()


def test_missing_indicator_flags_must_agree_with_missing_values(predictor, x20):
    bad = x20.copy(); bad.loc[bad.index[0], "hist_seller_mean_days"] = np.nan                  # NaN without hist_seller_delivery_missing == 1
    _expect(predictor, bad, "inconsistent")
    bad = x20.copy(); bad.loc[bad.index[1], "sys_missing"] = 1                                 # flag without NaN
    _expect(predictor, bad, "inconsistent")


def test_binary_flags_ranges_and_closed_sets(predictor, x20):
    _expect(predictor, x20.assign(weight_incomplete=2), "binary flag must be 0 or 1")
    _expect(predictor, x20.assign(purchase_hour=24), "above maximum")
    _expect(predictor, x20.assign(hist_seller_late_rate=1.5, hist_seller_delivery_missing=0), "above maximum")
    _expect(predictor, x20.assign(purchase_weekday="Funday"), "value not in")


def test_all_problems_are_reported_together(predictor, x20):
    bad = x20.assign(price_total=-5.0, purchase_hour=99, weight_incomplete=7)
    e = _expect(predictor, bad, "3 input problem")
    assert {i["column"] for i in e.issues} == {"price_total", "purchase_hour", "weight_incomplete"}


def test_structural_problems_are_rejected(predictor, x20):
    for bad, fragment in [(x20.iloc[0:0], "no rows"), (pd.concat([x20.head(2), x20.head(2)]), "duplicate record ids"),
                          (pd.concat([x20, x20.head(1)[["price_total"]]], axis=1), "duplicate column")]:
        _expect(predictor, bad, fragment)
    with pytest.raises(SchemaValidationError, match="DataFrame"):
        predictor.predict("late_delivery", x20.to_dict("list"))
    with pytest.raises(ModelNotFoundError):
        predictor.predict("nope", x20)


def test_lossless_dtype_normalisation_does_not_change_predictions(predictor, x20):
    ref = predictor.predict("delivery_duration", x20)["predicted_days"]
    nullable = x20.assign(n_items=x20["n_items"].astype("Int64"), weight_incomplete=x20["weight_incomplete"].astype(bool),
                          customer_state=x20["customer_state"].astype("category"))
    assert np.array_equal(predictor.predict("delivery_duration", nullable)["predicted_days"], ref)


def test_unseen_categories_are_reported_not_rejected(predictor, x20):
    r = predictor.predict("late_delivery", x20.assign(customer_state="ZZ"))
    assert r.attrs["validation"]["unseen_categories"]["customer_state"] == ["ZZ"] and np.isfinite(r["probability"]).all()


# ----------------------------------------------------------------------------------------------- 6. thresholds and output handling
def test_classification_thresholds_are_applied_exactly(predictor, dev):
    for m, thr in [("late_delivery", 0.04), ("customer_dissatisfaction", 0.13)]:
        r = predictor.predict(m, dev.head(5000))
        assert (r["threshold"] == thr).all()
        assert np.array_equal(r["predicted_class"].to_numpy(), (r["probability"].to_numpy() >= thr).astype(int))
        assert 0 < r["predicted_class"].mean() < 1                                  # both classes occur on this sample


def test_threshold_boundary_is_inclusive(loader, dev):
    thr = loader.load("late_delivery").threshold
    p = _stub_predictor(loader, "late_delivery", [np.nextafter(thr, 0), thr, np.nextafter(thr, 1), 0.0, 1.0])
    r = p.predict("late_delivery", dev.head(5))
    assert r["predicted_class"].tolist() == [0, 1, 1, 0, 1]


def test_invalid_model_outputs_raise_and_negative_regression_is_not_clipped(loader, dev):
    with pytest.raises(InvalidPredictionError, match="outside"):
        _stub_predictor(loader, "late_delivery", [0.1, 1.2, 0.1, 0.1, 0.1]).predict("late_delivery", dev.head(5))
    with pytest.raises(InvalidPredictionError, match="non-finite"):
        _stub_predictor(loader, "delivery_duration", [1, 2, np.nan, 4, 5]).predict("delivery_duration", dev.head(5))
    r = _stub_predictor(loader, "delivery_duration", [-3.5, 2.0, 5.0, 7.0, 9.0]).predict("delivery_duration", dev.head(5))
    assert r["predicted_days"].tolist() == [-3.5, 2.0, 5.0, 7.0, 9.0]                  # returned unchanged
    assert r.attrs["negative_predictions"] == {"count": 1, "record_ids": [dev.index[0]], "handling": "returned unchanged (not clipped)"}


# ----------------------------------------------------------------------------------------------- 7. seller eligibility
def test_ineligible_sellers_are_rejected_before_segmentation(predictor, eligible_sellers):
    S = eligible_sellers.head(10).copy()
    S.iloc[4, S.columns.get_loc("delivered_orders")] = 29
    with pytest.raises(EligibilityError, match="fewer than 30"):
        predictor.predict("seller_segmentation", S)
    S.iloc[4, S.columns.get_loc("delivered_orders")] = 30                                 # boundary: exactly 30 is eligible
    assert len(predictor.predict("seller_segmentation", S)) == 10


def test_eligibility_column_is_required_and_strictly_validated(predictor, eligible_sellers):
    S = eligible_sellers.head(5)
    with pytest.raises(SchemaValidationError, match="eligibility cannot be verified"):
        predictor.predict("seller_segmentation", S.drop(columns=["delivered_orders"]))
    for bad in (30.5, np.nan, -1):
        with pytest.raises(SchemaValidationError, match="whole numbers"):
            predictor.predict("seller_segmentation", S.assign(delivered_orders=[bad] + [40] * 4))


def test_exclude_mode_keeps_ids_and_scores_only_eligible_sellers(predictor, eligible_sellers, raw_artifacts):
    S = eligible_sellers.head(8).copy()
    S.iloc[[1, 5], S.columns.get_loc("delivered_orders")] = 3
    S.iloc[1, S.columns.get_loc("revenue")] = -999.0                                         # garbage in an excluded row is not validated or scored
    r = predictor.predict("seller_segmentation", S, on_ineligible="exclude")
    assert r.index.equals(S.index) and r.attrs["ineligible_ids"] == S.index[[1, 5]].tolist()
    assert r["cluster_id"].isna().tolist() == [False, True, False, False, False, True, False, False] and r["segment"].iloc[1] is None
    seg = raw_artifacts["seller_segmentation"]; ok = S[S["delivered_orders"] >= 30]
    assert r.loc[ok.index, "cluster_id"].tolist() == seg["pipeline"].predict(ok[seg["features"]]).tolist()
    with pytest.raises(EligibilityError, match="no eligible"):
        predictor.predict("seller_segmentation", S.assign(delivered_orders=1), on_ineligible="exclude")
    with pytest.raises(ValueError):
        predictor.predict("seller_segmentation", S, on_ineligible="ignore")


def test_seller_features_are_validated_for_eligible_sellers(predictor, eligible_sellers):
    S = eligible_sellers.head(5)
    with pytest.raises(SchemaValidationError, match="below minimum"):
        predictor.predict("seller_segmentation", S.assign(revenue=-1.0))
    with pytest.raises(SchemaValidationError, match="above maximum"):
        predictor.predict("seller_segmentation", S.assign(late_rate=1.2))
    with pytest.raises(SchemaValidationError, match="missing values not allowed"):
        predictor.predict("seller_segmentation", S.assign(mean_days=np.nan))
    r = predictor.predict("seller_segmentation", S.assign(median_distance_km=np.nan))             # the one documented missing value
    assert r.attrs["validation"]["missing_values"] == {"median_distance_km": 5}
