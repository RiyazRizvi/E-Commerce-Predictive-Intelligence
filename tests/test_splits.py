"""Chronological split integrity and label maturity."""
import pandas as pd
import pytest

from src.data.loading import TEST_START
from src.features.dataset import assemble_model_frame, fold_indices
from src.features.schema import OBSERVATION_COLUMN, POPULATION_COLUMN, USE_CASES
from src.preprocessing.splits import make_folds


@pytest.mark.parametrize("use_case", USE_CASES)
def test_chronological_integrity_and_label_maturity(frames, tables, use_case):
    meta = frames["meta"]
    obs = OBSERVATION_COLUMN[use_case]
    prev_train = set()
    for f in tables["folds"]:
        role = meta[f"{use_case}__{f.name}"]
        train, val = meta[role == "train"], meta[role == "validation"]
        assert len(train) and len(val)
        assert (train["purchase_ts"] < f.val_start).all()                    # nothing purchased after the cut trains the fold
        assert (train[obs] < f.val_start).all()                               # label maturity: outcome observed before validation starts
        assert val["purchase_ts"].between(f.val_start, f.val_end, inclusive="left").all()
        assert not set(train["order_id"]) & set(val["order_id"])             # an order never sits on both sides
        assert prev_train <= set(train["order_id"])                           # expanding window: training sets are nested
        prev_train = set(train["order_id"])
        assert (train["split"] == "development").all() and (val["split"] == "development").all()


@pytest.mark.parametrize("use_case", USE_CASES)
def test_reserved_test_and_immature_tail_never_in_a_fold(frames, tables, use_case):
    meta = frames["meta"]
    for f in tables["folds"]:
        used = meta[meta[f"{use_case}__{f.name}"] != ""]
        assert (used["purchase_ts"] < TEST_START).all()
        assert not used["split"].isin(["reserved_test", "immature_tail"]).any()
        assert f.val_end <= TEST_START


def test_label_maturity_actually_removes_rows():
    # purchase before the cut but delivered after it: must not train that fold
    from src.preprocessing.splits import Fold, fold_membership
    meta = pd.DataFrame({"split": ["development"] * 3, "pop": [True] * 3,
                         "purchase_ts": pd.to_datetime(["2018-01-10", "2018-01-30", "2018-02-10"]),
                         "obs": pd.to_datetime(["2018-01-20", "2018-02-10", "2018-02-20"])})
    fold = Fold("f", pd.Timestamp("2018-02-01"), pd.Timestamp("2018-03-01"))
    role = fold_membership(meta, "pop", "obs", fold)
    assert list(role) == ["train", "", "validation"]


def test_window_counts_add_up(frames):
    meta = frames["meta"]
    assert meta["split"].value_counts().to_dict() == {"development": 80450, "reserved_test": 18971, "immature_tail": 20}
    for uc in USE_CASES:
        pop = meta[POPULATION_COLUMN[uc]]
        assert (meta.loc[pop, "split"] != "immature_tail").all()              # no mature outcome in the immature tail


def test_fold_indices_helper(frames, tables):
    X, y, m = assemble_model_frame("late_delivery", frames)
    tr, va = fold_indices(m, "late_delivery", "fold3")
    assert len(tr) and len(va) and not set(tr) & set(va) and set(tr) | set(va) <= set(X.index)


def test_default_folds_end_before_the_test_window():
    assert all(f.val_end <= TEST_START for f in make_folds())


@pytest.mark.parametrize("use_case", list(POPULATION_COLUMN))
def test_final_train_applies_label_maturity_at_the_reserved_window(frames, tables, use_case):
    from src.preprocessing.splits import final_train_membership, final_train_counts
    from src.data.loading import TEST_START
    m = frames["meta"]
    pop, obs = POPULATION_COLUMN[use_case], OBSERVATION_COLUMN[use_case]
    role = m[f"{use_case}__final_train"]
    assert role.eq(final_train_membership(m, pop, obs)).all() and set(role.unique()) <= {"train", ""}
    tr = m[role == "train"]
    assert (tr["split"] == "development").all() and tr[pop].all()
    assert (tr["purchase_ts"] < TEST_START).all() and (tr[obs] < TEST_START).all()        # purchase AND label before the cut-off
    c = final_train_counts(m, pop, obs)
    assert c["final_train_rows"] + c["left_out_label_not_yet_observed"] == c["development_rows"] and c["left_out_label_not_yet_observed"] > 0
    left_out = m[(m["split"] == "development") & m[pop] & (role != "train")]
    assert (left_out[obs] >= TEST_START).all()                        # the only reason a development row is left out


def test_final_train_never_contains_reserved_or_immature_rows(frames):
    m = frames["meta"]
    for uc in POPULATION_COLUMN:
        assert not m.loc[m["split"] != "development", f"{uc}__final_train"].eq("train").any()
