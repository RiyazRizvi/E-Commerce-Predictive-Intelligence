"""Everything the API needs, built ONCE at startup: verified models, feature builder + history store, example-order index,
seller snapshots with segmentation, monitoring replay and registry snapshot. Request handlers only read it.

Serving source: the verified local joblib artifacts through `src.inference` (SHA-256 checked before deserialization). MLflow is not
imported here; registry information comes from an exported snapshot file.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from api.config import Settings
from src.data.loading import TEST_START, load_raw
from src.features.serving import FeatureBuilder
from src.inference import ModelLoader, Predictor
from src.inference.batch import SUPERVISED_MODEL_IDS
from src.monitoring.replay import load_replay_frame

SNAPSHOTS = {"2018-06-01": "Development end (current view)", "2018-03-01": "Training snapshot (the segmentation model was fitted on this one: in-sample)"}
EXAMPLE_COLUMNS = ["purchase_ts", "customer_state", "seller_state_primary", "category_primary", "price_total", "freight_total", "n_items", "n_sellers",
                   "distance_primary_km", "hist_seller_delivery_missing", "distance_missing", "same_state"]


@dataclass
class AppState:
    settings: Settings
    loader: ModelLoader
    predictor: Predictor
    builder: FeatureBuilder
    verified: dict[str, bool]
    raw_orders: pd.DataFrame            # order_id-indexed: customer_id, purchase timestamp
    raw_customers: pd.DataFrame         # customer_id-indexed
    raw_items: pd.DataFrame
    examples: pd.DataFrame              # development-window orders with items (listing metadata only; predictions are built from raw)
    targets: pd.DataFrame               # recorded outcomes of those orders (in-sample)
    facets: dict[str, Any]
    sellers: dict[str, pd.DataFrame]    # snapshot -> profile frame with eligibility, cluster_id, segment
    segment_profiles: dict[str, list[dict]]
    registry_snapshot: dict | None
    replay_frame: pd.DataFrame | None   # features + purchase time for the monitoring replay (None when running from the snapshot)
    monitoring_cache: dict = field(default_factory=dict)
    monitoring_base: dict | None = None  # precomputed default report (snapshot mode); other thresholds are re-graded from it
    snapshot: dict | None = None         # runtime-snapshot manifest (version, cutoff, licence) when running from a snapshot
    load_seconds: dict[str, float] = field(default_factory=dict)
    ready: bool = False


def _timed(d: dict, key: str, t0: float) -> None:
    d[key] = round(time.perf_counter() - t0, 2)


def build_example_index(processed_dir) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    f = pd.read_parquet(processed_dir / "order_features.parquet").set_index("order_id")
    m = pd.read_parquet(processed_dir / "order_meta.parquet").set_index("order_id")
    t = pd.read_parquet(processed_dir / "order_targets.parquet").set_index("order_id")
    keep = (m["split"] == "development") & f["n_items"].notna()
    ex = f.loc[keep, [c for c in EXAMPLE_COLUMNS if c != "purchase_ts"]].join(m.loc[keep, ["purchase_ts"]])
    assert ex["purchase_ts"].max() < TEST_START                       # the reserved window never enters the example index
    ex = ex.sort_values(["purchase_ts"], kind="stable")
    ex["multi_seller"] = ex["n_sellers"] > 1
    ex["cold_start_seller"] = ex["hist_seller_delivery_missing"] == 1
    ex["month"] = ex["purchase_ts"].dt.strftime("%Y-%m")
    facets = {"states": sorted(ex["customer_state"].dropna().unique().tolist()),
              "categories": ex["category_primary"].value_counts().head(40).index.tolist(),
              "months": sorted(ex["month"].unique().tolist()), "total": int(len(ex)),
              "multi_seller": int(ex["multi_seller"].sum()), "cold_start_seller": int(ex["cold_start_seller"].sum()),
              "distance_missing": int((ex["distance_missing"] == 1).sum())}
    return ex, t.loc[ex.index, ["target_days", "target_late", "target_poor_review"]], facets


def segment_snapshot(predictor: Predictor, processed_dir, snapshot: str) -> tuple[pd.DataFrame, list[dict]]:
    p = pd.read_parquet(processed_dir / f"seller_profiles_snapshot_{snapshot}.parquet").set_index("seller_id", drop=False)
    res = predictor.predict("seller_segmentation", p, on_ineligible="exclude")
    p["cluster_id"] = res["cluster_id"]
    p["segment"] = res["segment"].where(p["eligible_for_segmentation"])
    bundle = predictor.loader.load("seller_segmentation")
    feats = [f["name"] for f in bundle.metadata["input_contract"]["features"]]
    el = p[p["eligible_for_segmentation"]]
    mu, sd = el[feats].mean(), el[feats].std(ddof=0).replace(0, np.nan)
    profiles = []
    for cid, name in sorted(bundle.cluster_names.items()):
        g = el[el["cluster_id"] == cid]
        profiles.append({"cluster_id": int(cid), "segment": name, "size": int(len(g)), "share_of_eligible": float(len(g) / max(len(el), 1)),
                         "feature_means": {c: float(g[c].mean()) if len(g) else None for c in feats},
                         "feature_medians": {c: float(g[c].median()) if len(g) else None for c in feats},
                         "relative_to_overall": {c: float((g[c].mean() - mu[c]) / sd[c]) if len(g) and pd.notna(sd[c]) else None for c in feats}})
    return p, profiles


def load_registry_snapshot(reports_dir) -> dict | None:
    path = reports_dir / "registry" / "registry_snapshot.json"
    return json.loads(path.read_text()) if path.exists() else None


def load_state(settings: Settings) -> AppState:
    """Snapshot mode when RUNTIME_DIR is set (serverless), otherwise rebuild from the raw tables (local / Docker)."""
    if settings.runtime_dir is not None:
        return load_state_from_snapshot(settings)
    return _load_state_from_raw(settings)


def load_state_from_snapshot(settings: Settings) -> AppState:
    """Start from the hash-verified runtime snapshot: no raw CSVs, no rebuild of the history store. Every file is verified BEFORE it is unpickled."""
    import joblib
    from src.deploy.snapshot import verify_snapshot
    t, t0 = {}, time.perf_counter()
    d = settings.runtime_dir
    manifest = verify_snapshot(d, pinned_manifest_sha256=settings.runtime_manifest_sha256)
    loader = ModelLoader(settings.models_dir)
    verified = loader.verify_all()
    if not all(verified.values()):
        raise RuntimeError(f"model artifact integrity check failed: {verified}")
    for m, sha in manifest["model_artifact_sha256"].items():          # the snapshot was built against THESE artifacts
        if loader.registry[m]["sha256"] != sha:
            raise RuntimeError(f"model {m} differs from the artifact the snapshot was built with")
    predictor = Predictor(loader)
    for m in SUPERVISED_MODEL_IDS + ("seller_segmentation",):
        loader.load(m)
    _timed(t, "models", t0); t0 = time.perf_counter()
    builder = joblib.load(d / "builder.joblib")
    ex = joblib.load(d / "examples.pkl")
    orders = joblib.load(d / "example_orders.pkl")
    sel = joblib.load(d / "sellers.pkl")
    head = orders["head"].copy()
    head["customer_id"] = head.index                                   # synthetic key: real customer ids are not shipped
    customers = head[["customer_zip_code_prefix", "customer_state"]].copy()
    _timed(t, "snapshot", t0)
    base = json.loads((d / "monitoring_base.json").read_text())
    reg = json.loads((d / "registry_snapshot.json").read_text())
    return AppState(settings, loader, predictor, builder, verified, head[["customer_id", "order_purchase_timestamp"]], customers, orders["items"], ex["examples"], ex["targets"], ex["facets"],
                    sel["sellers"], sel["profiles"], reg if reg.get("schema_version") else None, None,
                    monitoring_base=base, snapshot=manifest, load_seconds=t, ready=True)


def _load_state_from_raw(settings: Settings) -> AppState:
    t = {}
    t0 = time.perf_counter()
    loader = ModelLoader(settings.models_dir)
    verified = loader.verify_all()
    if not all(verified.values()):
        raise RuntimeError(f"model artifact integrity check failed: {verified}")
    predictor = Predictor(loader)
    for m in SUPERVISED_MODEL_IDS + ("seller_segmentation",):
        loader.load(m)                                                    # deserialize once, after the hash check
    _timed(t, "models", t0); t0 = time.perf_counter()
    raw = load_raw(settings.raw_dir)
    builder = FeatureBuilder.from_raw(raw)                                # reference data + history store (horizon 2018-06-01)
    _timed(t, "feature_builder", t0); t0 = time.perf_counter()
    items = raw["items"][["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"]].copy()
    orders = raw["orders"].set_index("order_id")[["customer_id", "order_purchase_timestamp"]]
    customers = raw["customers"].set_index("customer_id")[["customer_zip_code_prefix", "customer_state"]]
    del raw
    examples, targets, facets = build_example_index(settings.processed_dir)
    _timed(t, "examples", t0); t0 = time.perf_counter()
    sellers, profiles = {}, {}
    for snap in SNAPSHOTS:
        sellers[snap], profiles[snap] = segment_snapshot(predictor, settings.processed_dir, snap)
    _timed(t, "sellers", t0)
    return AppState(settings, loader, predictor, builder, verified, orders, customers, items, examples, targets, facets, sellers, profiles,
                    load_registry_snapshot(settings.reports_dir), load_replay_frame(settings.processed_dir), load_seconds=t, ready=True)
