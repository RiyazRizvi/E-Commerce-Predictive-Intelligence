"""Write build/validation/parity_reference.json from the ORIGINAL (raw-tables) pipeline on this machine: features, predictions, seller segments,
monitoring statuses. A different platform (Linux x86_64) must reproduce them from the deployment bundle (scripts/verify_bundle.py)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from api import services  # noqa: E402
from api.config import Settings  # noqa: E402
from api.serialize import to_jsonable  # noqa: E402
from api.state import load_state  # noqa: E402
from src.monitoring.config import MonitoringConfig  # noqa: E402
from src.monitoring.replay import run_replay  # noqa: E402

N_ORDERS = 240
st = load_state(Settings())                                           # raw-tables mode: the reference
ex = st.examples
idx = np.unique(np.linspace(0, len(ex) - 1, N_ORDERS).astype(int))
special = [ex.index[ex["cold_start_seller"].to_numpy()][3], ex.index[ex["multi_seller"].to_numpy()][5], ex.index[(ex["distance_missing"] == 1).to_numpy()][2], "dd71d407875ef4dd2c29c8eabd2bc56e"]
ids = list(dict.fromkeys([ex.index[i] for i in idx] + special))
orders = [services.raw_example(st, i) for i in ids]
results = [services.score_orders(st, [o])[0] for o in orders]
seg = {snap: {sid: [None if pd.isna(r["cluster_id"]) else int(r["cluster_id"]), r["segment"]] for sid, r in df[["cluster_id", "segment"]].iterrows()} for snap, df in st.sellers.items()}
cfg = MonitoringConfig(psi_warn=0.3, psi_alert=1.0, ks_warn=0.25, ks_alert=0.4)
mon = run_replay(frame=st.replay_frame, predictor=st.predictor, cfg=cfg)
ref = {"orders": orders, "results": [to_jsonable({k: r[k] for k in ("order_id", "features", "predictions", "flags")}) for r in results], "segments": to_jsonable(seg),
       "monitoring_custom": {"config": cfg.as_dict(), "summary": mon["summary"], "feature_status": {f["feature"]: f["status"] for f in mon["features"]},
                             "prediction_status": {p["model_id"]: p["status"] for p in mon["predictions"]}}}
out = ROOT / "build" / "validation" / "parity_reference.json"
out.write_text(json.dumps(to_jsonable(ref), allow_nan=False))
print(f"reference: {len(orders)} orders, {sum(len(v) for v in seg.values())} seller rows -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
