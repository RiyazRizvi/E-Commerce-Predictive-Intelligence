"""Historical replay: the notebook-10 comparison (Jan-Feb 2018 reference vs Apr-May 2018 current) as a reusable report.

All rows come from the DEVELOPMENT window (purchases before 2018-06-01). The reserved test window is never read into a window.
Run: python -m src.monitoring.replay [--out reports/monitoring/replay_2018-01_02_vs_2018-04_05.json]
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.data.loading import PROCESSED_DIR, PROJECT_ROOT, TEST_START
from src.features.schema import FEATURE_INDEX
from src.features.serving import SERVING_FEATURES
from src.inference import ModelLoader, Predictor
from src.monitoring.config import MonitoringConfig
from src.monitoring.report import build_monitoring_report, write_report

REFERENCE_WINDOW = ("2018-01-01", "2018-03-01")
CURRENT_WINDOW = ("2018-04-01", "2018-06-01")
NOTEBOOK_FEATURES = ["sys_trailing_late_rate", "hist_seller_mean_days", "hist_seller_late_rate", "hist_seller_orders_placed", "distance_primary_km"]
KINDS = {n: FEATURE_INDEX[n].kind for n in SERVING_FEATURES}


def window_label(start: str, end_exclusive: str) -> str:
    """'Jan-Feb 2018' style label derived from the window dates (so no month names are typed into the interface)."""
    a, b = pd.Timestamp(start), pd.Timestamp(end_exclusive) - pd.Timedelta(days=1)
    if (a.year, a.month) == (b.year, b.month):
        return a.strftime("%b %Y")
    return f"{a.strftime('%b')}–{b.strftime('%b %Y')}" if a.year == b.year else f"{a.strftime('%b %Y')}–{b.strftime('%b %Y')}"


def load_replay_frame(processed_dir=PROCESSED_DIR) -> pd.DataFrame:
    """order features joined to the purchase timestamp (order_meta.purchase_ts is the same timestamp as the raw orders file)."""
    f = pd.read_parquet(f"{processed_dir}/order_features.parquet").set_index("order_id")
    m = pd.read_parquet(f"{processed_dir}/order_meta.parquet").set_index("order_id")[["purchase_ts", "split"]]
    return f.join(m)


def windows(frame: pd.DataFrame, *, scorable_only: bool = False):
    ts = frame["purchase_ts"]
    ref = frame[(ts >= REFERENCE_WINDOW[0]) & (ts < REFERENCE_WINDOW[1])]
    cur = frame[(ts >= CURRENT_WINDOW[0]) & (ts < CURRENT_WINDOW[1])]
    if scorable_only:
        ref, cur = ref[ref["n_items"].notna()], cur[cur["n_items"].notna()]
    assert (ref["split"] == "development").all() and (cur["split"] == "development").all()
    assert pd.Timestamp(CURRENT_WINDOW[1]) <= TEST_START                       # the reserved window is never touched
    return ref, cur


def run_replay(frame: pd.DataFrame | None = None, predictor: Predictor | None = None, cfg: MonitoringConfig = MonitoringConfig()) -> dict:
    """Report on orders that HAVE items (the rows a model can score); the notebook's 5-feature table used every order (see tests)."""
    frame = load_replay_frame() if frame is None else frame
    ref_all, cur_all = windows(frame)
    ref, cur = windows(frame, scorable_only=True)
    X_ref = ref[SERVING_FEATURES].astype({c: object for c in SERVING_FEATURES if KINDS[c] == "categorical"})
    X_cur = cur[SERVING_FEATURES].astype({c: object for c in SERVING_FEATURES if KINDS[c] == "categorical"})
    win = {"reference": {"label": window_label(*REFERENCE_WINDOW), "start": REFERENCE_WINDOW[0], "end_exclusive": REFERENCE_WINDOW[1], "orders": len(ref_all), "scorable_orders_with_items": len(ref)},
           "current": {"label": window_label(*CURRENT_WINDOW), "start": CURRENT_WINDOW[0], "end_exclusive": CURRENT_WINDOW[1], "orders": len(cur_all), "scorable_orders_with_items": len(cur)},
           "note": "orders without items cannot be scored and are excluded; both windows are inside the training window (in-sample for the models)"}
    return build_monitoring_report(X_ref, X_cur, kinds=KINDS, predictor=predictor or Predictor(ModelLoader()), cfg=cfg, windows=win)


def main() -> None:
    ap = argparse.ArgumentParser(description="Historical-replay monitoring report (development window only).")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "monitoring" / "replay_2018-01_02_vs_2018-04_05.json"))
    a = ap.parse_args()
    r = run_replay()
    print("overall:", r["summary"]["overall_status"], "| features:", r["summary"]["feature_status_counts"], "| predictions:", r["summary"]["prediction_status"])
    print("written:", write_report(r, a.out))


if __name__ == "__main__":
    main()
