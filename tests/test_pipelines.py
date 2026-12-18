"""Preprocessing: fit-on-train-only, missing values, unseen categories, schema checks."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.features.dataset import assemble_model_frame, fold_indices
from src.features.schema import input_columns
from src.preprocessing.pipelines import (check_schema, clip_log1p, describe_fitted, log_target_regressor, make_preprocessor,
                                         with_estimator)

COLS = {"numeric": ["a", "b"], "log": ["a"], "categorical": ["c"], "binary": ["f"]}


def _toy(n=200, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"a": r.gamma(2, 50, n), "b": r.normal(10, 3, n), "c": r.choice(["x", "y", "z"], n).astype(object),
                         "f": r.integers(0, 2, n)})


@pytest.mark.parametrize("kind", ["linear", "tree", "distance"])
def test_output_is_complete_and_numeric(kind):
    X = _toy(); X.loc[::7, "a"] = np.nan; X.loc[::11, "c"] = None
    out = make_preprocessor(kind, COLS).fit_transform(X)
    assert not out.isna().any().any() and all(np.issubdtype(t, np.number) for t in out.dtypes)
    assert len(out) == len(X)


def test_imputation_statistics_come_from_training_rows_only():
    train, valid = _toy(150, 1), _toy(50, 2)
    valid["b"] = valid["b"] + 1000                                        # validation looks very different
    train.loc[:5, "b"] = np.nan; valid.loc[:5, "b"] = np.nan
    pre = make_preprocessor("tree", COLS).fit(train)
    imputer = pre.named_transformers_["num"].named_steps["impute"]
    stats = dict(zip(pre.named_transformers_["num"].feature_names_in_, imputer.statistics_))
    assert np.isclose(stats["b"], train["b"].median())
    assert not np.isclose(stats["b"], pd.concat([train, valid])["b"].median())
    out = pre.transform(valid)
    assert np.isclose(out.loc[valid.index[0], "num__b"], train["b"].median())     # a missing validation value gets the TRAIN median


def test_scaler_is_fitted_on_training_data():
    train, valid = _toy(150, 1), _toy(50, 2)
    out_t = make_preprocessor("linear", COLS).fit(train).transform(train)
    assert abs(out_t["num__b"].mean()) < 1e-9 and abs(out_t["num__b"].std(ddof=0) - 1) < 1e-9
    pre = make_preprocessor("linear", COLS).fit(train)
    assert abs(pre.transform(valid)["num__b"].mean()) > 1e-6                      # validation is NOT re-centred on itself


def test_tree_preprocessor_does_not_scale_or_log():
    X = _toy()
    out = make_preprocessor("tree", COLS).fit_transform(X)
    assert np.allclose(out["num__a"], X["a"]) and np.allclose(out["num__b"], X["b"])
    assert not [c for c in out.columns if c.startswith("numlog")]


def test_unseen_and_missing_categories_are_handled_not_errors():
    train, new = _toy(300, 1), _toy(10, 2)
    new.loc[new.index[0], "c"] = "NEVER_SEEN"; new.loc[new.index[1], "c"] = None
    pre = make_preprocessor("linear", COLS, min_frequency=0.01).fit(train)
    out = pre.transform(new)
    assert out.shape[1] == pre.transform(train).shape[1] and not out.isna().any().any()
    assert out.loc[new.index[0], [c for c in out.columns if c.startswith("cat__c_")]].sum() <= 1   # at most one level active


def test_rare_categories_grouped_from_training_counts_only():
    train = _toy(400, 1); train.loc[:1, "c"] = "rare"
    pre = make_preprocessor("linear", COLS, min_frequency=0.02).fit(train)
    names = list(pre.get_feature_names_out())
    assert "cat__c_rare" not in names and any("infrequent" in n for n in names)


def test_log_mode_both_keeps_originals_and_adds_log_copy():
    X = _toy()
    names = list(make_preprocessor("linear", COLS, log_mode="both").fit(X).get_feature_names_out())
    assert "num__a" in names and "numlog__a" in names
    names = list(make_preprocessor("linear", COLS, log_mode="replace").fit(X).get_feature_names_out())
    assert "num__a" not in names and "numlog__a" in names


def test_clip_log1p_is_safe_for_unseen_negatives():
    assert np.allclose(clip_log1p(np.array([-5.0, 0.0, 1.0])), [0.0, 0.0, np.log(2)])


def test_schema_check_rejects_missing_and_prohibited_columns():
    X = _toy()
    with pytest.raises(ValueError, match="missing"):
        check_schema(X.drop(columns="b"), COLS)
    with pytest.raises(ValueError, match="prohibited"):
        check_schema(X.assign(target_late=1), {"numeric": ["a"], "log": [], "categorical": [], "binary": ["target_late"]})
    assert list(check_schema(X.sample(frac=1, random_state=0)[["f", "c", "b", "a"]], COLS).columns) == ["a", "b", "f", "c"]


def test_log_target_regressor_trains_on_log_and_predicts_in_days():
    est = log_target_regressor(Ridge())
    assert not hasattr(est, "regressor_")                                      # factory returns an UNFITTED estimator
    X = _toy()[["a", "b"]]; y = pd.Series(np.expm1(X["b"] / 5))
    est.fit(X, y)
    by_hand = Ridge().fit(X, np.log1p(y))
    assert np.allclose(est.predict(X), np.expm1(by_hand.predict(X)))            # fit on log1p(y), back-transformed with expm1
    assert (est.predict(X) > -1).all()                                         # expm1 is bounded below by -1


def test_real_fold_pipeline_fits_independently_per_fold(frames):
    X, y, m = assemble_model_frame("delivery_duration", frames)
    cols = input_columns("delivery_duration")
    medians = []
    for fold in ["fold1", "fold4"]:
        tr, va = fold_indices(m, "delivery_duration", fold)
        pre = make_preprocessor("linear", cols).fit(check_schema(X.loc[tr], cols))
        out = pre.transform(check_schema(X.loc[va], cols))
        assert not out.isna().any().any() and out.shape[1] == len(pre.get_feature_names_out())
        medians.append(pre.named_transformers_["numlog"].named_steps["impute"].statistics_.copy())
    assert not np.allclose(medians[0], medians[1])                         # each fold learned its own statistics


def test_schema_is_reproducible_at_inference(frames):
    X, y, m = assemble_model_frame("late_delivery", frames)
    cols = input_columns("late_delivery")
    tr, va = fold_indices(m, "late_delivery", "fold2")
    pipe = with_estimator(make_preprocessor("tree", cols), Ridge())
    pre = pipe.named_steps["preprocess"].fit(check_schema(X.loc[tr], cols))
    d = describe_fitted(pre)
    out = pre.transform(check_schema(X.loc[va].sample(frac=1, random_state=1), cols))     # shuffled rows, same columns
    assert list(out.columns) == d["output_features"]
    with pytest.raises(ValueError):
        pre.transform(X.loc[va].drop(columns=["distance_primary_km"]))
