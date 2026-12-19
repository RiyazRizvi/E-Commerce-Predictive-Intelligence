"""The loading interface handed to modelling notebooks, and the seller-segmentation threshold."""
import pandas as pd
import pytest

from src.features.dataset import load_modelling_data, save_tables
from src.features.schema import USE_CASES, feature_config
from src.features.seller_profile import SEGMENTATION_MIN_DELIVERED


@pytest.fixture(scope="module")
def saved(tables, tmp_path_factory):
    d = tmp_path_factory.mktemp("processed")
    save_tables(tables, d)
    return d


@pytest.mark.parametrize("use_case", USE_CASES)
@pytest.mark.parametrize("config", ["full", "reduced"])
def test_load_modelling_data_is_development_only_and_consistent(saved, use_case, config):
    d = load_modelling_data(use_case, config, in_dir=saved)
    X, y, meta = d["X"], d["y"], d["meta"]
    assert (meta["split"] == "development").all() and X.index.equals(y.index) and y.notna().all()
    assert list(X.columns) == feature_config(use_case, config)["numeric"] + feature_config(use_case, config)["binary"] + feature_config(use_case, config)["categorical"]
    assert len(d["folds"]) == 5 and set(d["final_train"]) <= set(X.index)
    for name, tr, va in d["folds"]:
        assert not set(tr) & set(va) and set(tr) | set(va) <= set(X.index)
        assert meta.loc[tr, "purchase_ts"].max() < meta.loc[va, "purchase_ts"].min()
    with_test = load_modelling_data(use_case, config, include_reserved_test=True, in_dir=saved)
    assert len(with_test["X"]) > len(X) and set(X.index) < set(with_test["X"].index)


def test_segmentation_threshold_is_30_and_flagged_per_seller(tables):
    assert SEGMENTATION_MIN_DELIVERED == 30
    for p in tables["profiles"].values():
        assert (p["eligible_for_segmentation"] == (p["delivered_orders"] >= 30)).all()
