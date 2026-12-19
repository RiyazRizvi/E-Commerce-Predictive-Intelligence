"""Build, save, load and assemble the Phase 3 feature tables.

Files written to data/processed/ (all regenerable from the raw CSVs by `python -m src.features.dataset`):
  order_features.parquet      order_id + registered model inputs only (no targets, no retrospective fields)
  order_targets.parquet       order_id + targets and alternative targets (NaN outside their population)
  order_meta.parquet          split, purchase time, populations, exclusion reasons, label-observation times, fold roles
  order_outcomes.parquet      retrospective outcome-derived fields and data-quality flags (evaluation / delivery-stage only)
  seller_profiles_*.parquet   one row per seller at each snapshot
  split_definition.json, feature_schema.json
(phase3_facts.json is written by notebooks/03_feature_engineering.ipynb, not by this module.)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loading import PROCESSED_DIR, RAW_DIR, load_raw, raw_fingerprint
from src.data.order_table import build_order_table, validate_order_table
from src.features.history import HistoryConfig, build_history_features
from src.features.schema import (DELIVERY_STAGE_SOURCE, FEATURES, OBSERVATION_COLUMN, POPULATION_COLUMN, PROHIBITED_INPUTS,
                                 TARGET_COLUMN, USE_CASES, all_input_names, input_columns, schema_as_records)
from src.features.seller_profile import FIT_SNAPSHOT, LATER_SNAPSHOT, build_seller_profiles
from src.features.targets import build_targets_and_populations, derive_outcomes
from src.preprocessing.splits import FINAL_TRAIN_NAME, final_train_membership, fold_membership, make_folds, split_counts, split_definition

FEATURE_NAMES = [f.name for f in FEATURES]


def build_tables(raw: dict[str, pd.DataFrame] | None = None, history_cfg: HistoryConfig = HistoryConfig()) -> dict:
    """Run the whole pipeline in memory and return every table (nothing is written)."""
    raw = load_raw() if raw is None else raw
    o, items = build_order_table(raw)
    reconciliation = validate_order_table(o, raw)
    outcomes = derive_outcomes(o)
    targets, meta, attrition = build_targets_and_populations(o, outcomes)
    hist = build_history_features(o, items, outcomes, history_cfg)

    features = pd.concat([o[["order_id"]].reset_index(drop=True),
                          pd.concat([o, hist], axis=1)[FEATURE_NAMES].reset_index(drop=True)], axis=1)
    assert features["order_id"].is_unique and len(features) == len(o)
    assert not (set(features.columns) - {"order_id"}) & PROHIBITED_INPUTS

    folds = make_folds()
    meta = meta.reset_index(drop=True)
    for uc in USE_CASES:
        for f in folds:
            meta[f"{uc}__{f.name}"] = fold_membership(meta, POPULATION_COLUMN[uc], OBSERVATION_COLUMN[uc], f)
        meta[f"{uc}__{FINAL_TRAIN_NAME}"] = final_train_membership(meta, POPULATION_COLUMN[uc], OBSERVATION_COLUMN[uc])

    outcomes_df = outcomes.copy()
    profiles = {
        "fit": build_seller_profiles(o, items, outcomes, window_start=pd.Timestamp("2016-01-01"), snapshot=FIT_SNAPSHOT),
        "later_window": build_seller_profiles(o, items, outcomes, window_start=FIT_SNAPSHOT, snapshot=LATER_SNAPSHOT),
        "development_end": build_seller_profiles(o, items, outcomes, window_start=pd.Timestamp("2016-01-01"), snapshot=LATER_SNAPSHOT),
    }
    return {"raw": raw, "orders": o, "items": items, "features": features, "targets": targets.reset_index(drop=True),
            "meta": meta, "outcomes": outcomes_df, "attrition": attrition, "folds": folds, "profiles": profiles,
            "reconciliation": reconciliation, "history_cfg": history_cfg}


def save_tables(t: dict, out_dir: Path = PROCESSED_DIR) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "order_features.parquet": t["features"], "order_targets.parquet": t["targets"], "order_meta.parquet": t["meta"],
        "order_outcomes.parquet": t["outcomes"],
        "seller_profiles_snapshot_2018-03-01.parquet": t["profiles"]["fit"],
        "seller_profiles_later_window_2018-03-01_to_2018-06-01.parquet": t["profiles"]["later_window"],
        "seller_profiles_snapshot_2018-06-01.parquet": t["profiles"]["development_end"],
    }
    for name, df in paths.items():
        df.to_parquet(out_dir / name, index=False)
    (out_dir / "split_definition.json").write_text(json.dumps(split_definition(t["folds"]), indent=2))
    (out_dir / "feature_schema.json").write_text(json.dumps(schema_as_records(), indent=2))
    return {k: str(out_dir / k) for k in paths}


def load_tables(in_dir: Path = PROCESSED_DIR) -> dict:
    d = Path(in_dir)
    return {"features": pd.read_parquet(d / "order_features.parquet"), "targets": pd.read_parquet(d / "order_targets.parquet"),
            "meta": pd.read_parquet(d / "order_meta.parquet"), "outcomes": pd.read_parquet(d / "order_outcomes.parquet")}


def assemble_model_frame(use_case: str, t: dict, statuses: tuple[str, ...] = ("default",), prediction_time: str = "purchase"):
    """Return (X, y, meta) for one use case: the use-case population only, aligned by order_id, inputs separate from targets.

    The post-delivery dissatisfaction formulation is the only one that may read delivery-stage fields; they are taken from
    the outcomes table here and nowhere else.
    """
    meta, feats, targ, outc = t["meta"], t["features"], t["targets"], t["outcomes"]
    pop = meta[POPULATION_COLUMN[use_case]].to_numpy()
    names = all_input_names(use_case, statuses, prediction_time)
    cols = input_columns(use_case, statuses, prediction_time)
    X = feats.loc[pop, [c for c in names if c in feats.columns]].copy()
    if use_case == "dissatisfaction_post_delivery":
        od = outc.loc[pop]
        for name, src in DELIVERY_STAGE_SOURCE.items():
            X[name] = od[src].to_numpy()
        X["delivered_late"] = (od["days_late"] > 0).astype(int).to_numpy()
    X = X[names]
    for c in cols["categorical"]:
        X[c] = X[c].astype(object)
    X.index = feats.loc[pop, "order_id"].to_numpy()
    y = targ.loc[pop, TARGET_COLUMN[use_case]].copy()
    y.index = X.index
    assert not y.isna().any(), "a target inside its population must never be missing"
    assert not set(X.columns) & PROHIBITED_INPUTS
    m = meta.loc[pop].copy()
    m.index = X.index
    return X, y, m


def load_modelling_data(use_case: str = "delivery_duration", config: str = "full", *, include_reserved_test: bool = False,
                        in_dir: Path = PROCESSED_DIR) -> dict:
    """One call for a modelling notebook: inputs, target, metadata, column lists and the validation folds (nothing is fitted).

    Returns a dict with
      X, y, meta   the use-case population, DEVELOPMENT rows only unless include_reserved_test=True (reserved test rows are
                   never needed for training, folds or tuning; ask for them only for the one final evaluation)
      cols         column lists by kind for `config` ("full" or "reduced"), ready for make_preprocessor(kind, cols)
      folds        list of (name, train_ids, validation_ids) from the saved chronological membership columns
      final_train  order ids of the final training set (label maturity applied at the reserved-window start)
    """
    from src.features.schema import feature_config
    t = load_tables(in_dir)
    X, y, meta = assemble_model_frame(use_case, t)
    if not include_reserved_test:
        keep = (meta["split"] == "development").to_numpy()
        X, y, meta = X[keep], y[keep], meta[keep]
    cols = feature_config(use_case, config)
    X = X[cols["numeric"] + cols["binary"] + cols["categorical"]]
    names = sorted({c.split("__", 1)[1] for c in meta.columns if c.startswith(f"{use_case}__fold")})
    folds = [(n, *fold_indices(meta, use_case, n)) for n in names]
    final_train = meta.index[meta[f"{use_case}__{FINAL_TRAIN_NAME}"] == "train"]
    return {"X": X, "y": y, "meta": meta, "cols": cols, "folds": folds, "final_train": final_train}


def fold_indices(meta_uc: pd.DataFrame, use_case: str, fold_name: str):
    """(train_ids, validation_ids) for one fold of one use case, from the saved membership columns."""
    role = meta_uc[f"{use_case}__{fold_name}"]
    return role.index[role == "train"], role.index[role == "validation"]


def main() -> None:
    before = raw_fingerprint(RAW_DIR)
    t = build_tables()
    written = save_tables(t)
    assert raw_fingerprint(RAW_DIR) == before, "raw CSV changed!"
    print("wrote", len(written), "parquet files to", PROCESSED_DIR, "| raw CSVs unchanged")


if __name__ == "__main__":
    main()
