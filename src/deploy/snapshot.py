"""Runtime snapshot: everything the API needs at request time, built ONCE offline from the project tables, so a serverless instance starts in
about a second instead of rebuilding the history store from the 120 MB of raw CSVs.

What it contains (and why nothing else is shipped)
  builder.joblib        reference data + point-in-time history store (the exact FeatureBuilder used locally); horizon 2018-06-01
  examples.pkl          development-window example-order index + recorded outcomes + filter facets
  example_orders.pkl    placement-time fields of those orders (zip prefix, state, timestamp) and their item lines, so an example can be re-created
  sellers.pkl           the two seller-snapshot profile tables with eligibility and the model's segment
  monitoring_base.json  the default historical-replay monitoring report (thresholds are re-graded at request time, see src.monitoring.regrade)
  registry_snapshot.json  the exported MLflow registry state (static; no live MLflow)
  manifest.json         version, creation time, historical cutoff, licence, file hashes
NOT shipped: raw CSVs, customer ids, customer unique ids, payments, review text or scores per order, geolocation points, the reserved test window.

Integrity: every file's SHA-256 is checked against manifest.json BEFORE it is deserialized (pickle is code execution); the manifest's own hash can
additionally be pinned with RUNTIME_MANIFEST_SHA256.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SNAPSHOT_VERSION = "1.0"
FILES = ("builder.joblib", "examples.pkl", "example_orders.pkl", "sellers.pkl", "monitoring_base.json", "registry_snapshot.json")
LICENCE = {"dataset": "Brazilian E-Commerce Public Dataset by Olist", "source": "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
           "licence": "CC BY-NC-SA 4.0", "use": "non-commercial demonstration; attribution required; derived data stays under the same licence"}
# Public-serving defaults applied when the API runs from a snapshot (overridable by environment variables).
PUBLIC_DEFAULTS = {"max_batch_orders": 20, "rate_limit_per_minute": 60, "public_cache_seconds": 600}
FORBIDDEN_COLUMNS = {"customer_id", "customer_unique_id", "review_comment_message", "review_comment_title", "review_id", "payment_value", "geolocation_lat", "geolocation_lng"}


class SnapshotError(Exception):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_sha256(directory: Path | str) -> str:
    return _sha(Path(directory) / "manifest.json")


def _python_strings(df: pd.DataFrame) -> pd.DataFrame:
    """pyarrow-backed string columns cannot be unpickled without pyarrow (171 MB of the deployment bundle): store plain python-backed strings."""
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.StringDtype):
            df[c] = df[c].astype(pd.StringDtype("python", na_value=np.nan))
    if isinstance(df.index.dtype, pd.StringDtype):
        df.index = df.index.astype(pd.StringDtype("python", na_value=np.nan))
    if isinstance(df.columns.dtype, pd.StringDtype):
        df.columns = df.columns.astype(pd.StringDtype("python", na_value=np.nan))
    return df


def _sanitize(obj, _seen=None):
    """Convert every DataFrame reachable from `obj` (builder, reference data, history store) to python-backed strings, in place on the object graph."""
    _seen = _seen if _seen is not None else set()
    if id(obj) in _seen:
        return obj
    _seen.add(id(obj))
    if isinstance(obj, pd.DataFrame):
        return _python_strings(obj)
    if isinstance(obj, pd.Series) and isinstance(obj.dtype, pd.StringDtype):
        return obj.astype(pd.StringDtype("python", na_value=np.nan))
    if isinstance(obj, dict):
        out = {k: _sanitize(v, _seen) for k, v in obj.items()}
        return out if any(out[k] is not obj[k] for k in obj) else obj
    if hasattr(obj, "__dict__") and type(obj).__module__.startswith("src."):
        for k, v in list(vars(obj).items()):
            new = _sanitize(v, _seen)
            if new is not v:
                setattr(obj, k, new)
    return obj


def build_snapshot(out_dir: Path | str, *, raw_dir=None, processed_dir=None, models_dir=None, reports_dir=None) -> dict:
    from api.config import Settings
    from api.state import SNAPSHOTS, build_example_index, load_registry_snapshot, segment_snapshot
    from src.data.loading import RAW_DIR, TEST_START, load_raw
    from src.features.serving import FeatureBuilder
    from src.inference import ModelLoader, Predictor
    from src.monitoring.replay import load_replay_frame, run_replay

    s = Settings()
    raw_dir, processed_dir, models_dir, reports_dir = Path(raw_dir or s.raw_dir), Path(processed_dir or s.processed_dir), Path(models_dir or s.models_dir), Path(reports_dir or s.reports_dir)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    loader = ModelLoader(models_dir)
    if not all(loader.verify_all().values()):
        raise SnapshotError("model artifacts failed their SHA-256 check; refusing to build a snapshot")
    predictor = Predictor(loader)

    raw = load_raw(raw_dir)
    builder = FeatureBuilder.from_raw(raw)
    if builder.store.horizon != TEST_START:
        raise SnapshotError("history store horizon must be the reserved-window start")
    builder = _sanitize(builder)
    joblib.dump(builder, out / "builder.joblib", compress=3)

    examples, targets, facets = build_example_index(processed_dir)
    orders = raw["orders"].set_index("order_id")
    dev = examples.index
    head = orders.loc[dev, ["customer_id", "order_purchase_timestamp"]].join(raw["customers"].set_index("customer_id")[["customer_zip_code_prefix", "customer_state"]], on="customer_id")
    head = head.drop(columns="customer_id").rename_axis("order_id")
    items = raw["items"][raw["items"]["order_id"].isin(dev)][["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"]].reset_index(drop=True)
    assert head["order_purchase_timestamp"].max() < TEST_START
    examples, targets, head, items = (_python_strings(x) for x in (examples, targets, head, items))
    joblib.dump({"examples": examples, "targets": targets, "facets": facets}, out / "examples.pkl", compress=3)
    joblib.dump({"head": head, "items": items}, out / "example_orders.pkl", compress=3)

    sellers, profiles = {}, {}
    for snap in SNAPSHOTS:
        sellers[snap], profiles[snap] = segment_snapshot(predictor, processed_dir, snap)
    sellers = {k: _python_strings(v) for k, v in sellers.items()}
    joblib.dump({"sellers": sellers, "profiles": profiles}, out / "sellers.pkl", compress=3)

    report = run_replay(frame=load_replay_frame(processed_dir), predictor=predictor)
    report["source"] = "precomputed from the development window by src.monitoring (historical replay, in-sample for the models; not real-time)"
    (out / "monitoring_base.json").write_text(json.dumps(report, allow_nan=False))
    reg = load_registry_snapshot(reports_dir)
    (out / "registry_snapshot.json").write_text(json.dumps(reg if reg is not None else {"available": False, "models": []}, allow_nan=False))

    for df in (head, items, examples, targets, *sellers.values()):
        bad = FORBIDDEN_COLUMNS & set(df.columns)
        if bad:
            raise SnapshotError(f"forbidden columns in the snapshot: {sorted(bad)}")
    manifest = {
        "snapshot_version": SNAPSHOT_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "historical_cutoff": str(TEST_START.date()), "history_store_horizon": str(builder.store.horizon),
        "latest_example_order": str(head["order_purchase_timestamp"].max()), "example_orders": int(len(head)), "item_rows": int(len(items)),
        "seller_snapshots": {k: int(len(v)) for k, v in sellers.items()}, "licence": LICENCE, "public_defaults": PUBLIC_DEFAULTS,
        "model_artifact_sha256": {e["model_id"]: e["sha256"] for e in json.loads((models_dir / "manifest.json").read_text())["models"]},
        "known_limitations": ["D-65: the training review-history definition counts a review only if its order is later delivered (small look-ahead), reproduced for exact parity",
                              "historical replay only: no live ingestion; the reserved test window (from 2018-06-01) is excluded from the history store and the examples"],
        "data_minimisation": "no raw CSVs, customer ids, customer unique ids, payments, per-order review fields or geolocation points are included",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "platform": sys.platform, "machine": platform.machine()},
        "files": {f: {"sha256": _sha(out / f), "bytes": (out / f).stat().st_size} for f in FILES},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    return manifest


def verify_snapshot(directory: Path | str, *, pinned_manifest_sha256: str | None = None) -> dict:
    """Check every file against the manifest BEFORE anything is deserialized. Returns the manifest."""
    d = Path(directory)
    mp = d / "manifest.json"
    if not mp.exists():
        raise SnapshotError(f"{d}: no manifest.json")
    if pinned_manifest_sha256 and _sha(mp) != pinned_manifest_sha256:
        raise SnapshotError("manifest.json does not match the pinned RUNTIME_MANIFEST_SHA256")
    m = json.loads(mp.read_text())
    if m.get("snapshot_version") != SNAPSHOT_VERSION:
        raise SnapshotError(f"unsupported snapshot version {m.get('snapshot_version')!r}")
    for f in FILES:
        entry = m["files"].get(f)
        p = d / f
        if entry is None or not p.exists():
            raise SnapshotError(f"{f}: missing from the snapshot")
        if _sha(p) != entry["sha256"]:
            raise SnapshotError(f"{f}: SHA-256 mismatch (file changed after the snapshot was built); refusing to load")
    return m


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Build or verify the runtime snapshot used for serverless deployment.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--out", default="runtime")
    v = sub.add_parser("verify"); v.add_argument("--dir", default="runtime")
    a = ap.parse_args()
    if a.cmd == "build":
        m = build_snapshot(a.out)
        print(f"snapshot v{m['snapshot_version']} written to {a.out}: cutoff {m['historical_cutoff']}, {m['example_orders']} example orders, {sum(f['bytes'] for f in m['files'].values()) / 1e6:.1f} MB")
        print("manifest sha256:", manifest_sha256(a.out))
    else:
        m = verify_snapshot(a.dir)
        print("snapshot verified:", m["snapshot_version"], m["created_utc"], "| manifest sha256:", manifest_sha256(a.dir))


if __name__ == "__main__":
    main()
