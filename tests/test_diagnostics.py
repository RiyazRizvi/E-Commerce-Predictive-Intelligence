import numpy as np
import pandas as pd

from src.preprocessing.diagnostics import (correlation_pairs, missingness_report, near_constant, outlier_report, vif_table,
                                           vif_via_correlation_inverse)


def _frame(n=500, seed=0):
    r = np.random.default_rng(seed)
    a = r.normal(size=n)
    return pd.DataFrame({"a": a, "b": a * 2 + r.normal(scale=0.05, size=n), "c": r.normal(size=n), "k": 1.0})


def test_vif_flags_collinear_pair_and_drops_constant():
    t = vif_table(_frame(), ["a", "b", "c", "k"])
    assert t.attrs["dropped_constant"] == ["k"]
    assert t.loc["a", "vif"] > 100 and t.loc["b", "vif"] > 100 and t.loc["c", "vif"] < 1.2


def test_vif_matches_inverse_correlation_matrix():
    df = _frame().drop(columns="k")
    t = vif_table(df, ["a", "b", "c"])
    inv = vif_via_correlation_inverse(df, ["a", "b", "c"])
    assert np.allclose(t["vif"].sort_index(), inv.sort_index(), rtol=1e-6)


def test_perfect_collinearity_is_infinite():
    df = pd.DataFrame({"a": np.arange(50.0), "b": np.arange(50.0) * 1000.0, "c": np.random.default_rng(0).normal(size=50)})
    assert np.isinf(vif_table(df, ["a", "b", "c"]).loc["a", "vif"])


def test_correlation_pairs_and_near_constant_and_missing_report():
    df = _frame()
    assert set(correlation_pairs(df, ["a", "b", "c"], 0.9).iloc[0][["feature_a", "feature_b"]]) == {"a", "b"}
    assert "k" in near_constant(df, ["a", "k"]).index
    df.loc[:9, "c"] = np.nan
    assert missingness_report(df, ["c"]).loc["c", "missing"] == 10


def test_outlier_report_flags_without_changing_data():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 100.0]})
    before = df.copy()
    r = outlier_report(df, ["x"])
    assert r.loc["x", "above_tukey_fence"] == 1 and df.equals(before)


def test_outlier_report_skips_log_skew_for_negative_features():
    df = pd.DataFrame({"lng": [-46.6, -43.2, -51.2, -38.5, -34.9], "x": [1.0, 2, 3, 4, 50]})
    r = outlier_report(df, ["lng", "x"])
    assert np.isnan(r.loc["lng", "skew_log1p"]) and not np.isnan(r.loc["x", "skew_log1p"])
