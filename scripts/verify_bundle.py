"""Verify a deployment bundle (run on the TARGET platform, e.g. inside a linux/amd64 container): load it in snapshot mode, measure startup time and
peak memory, check response sizes, and compare features / predictions / decisions / seller assignments / monitoring statuses with the reference
produced on the original pipeline (scripts/make_parity_reference.py). Usage: python scripts/verify_bundle.py <bundle_dir> <parity_reference.json>"""
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

bundle, ref_path = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(bundle))
os.chdir(bundle)
os.environ["RUNTIME_DIR"] = str(bundle / "runtime")


class _BlockPyarrow:                                  # the bundle ships WITHOUT pyarrow: make it genuinely un-importable (as on the target)
    def find_spec(self, name, path=None, target=None):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ModuleNotFoundError(f"No module named {name!r} (blocked: the deployment bundle has no pyarrow)")
        return None


sys.meta_path.insert(0, _BlockPyarrow())


def vm_hwm_mb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / (1024 if sys.platform == "darwin" else 1)


t0 = time.perf_counter()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn, scipy, xgboost  # noqa: E402,F401
t_imports = time.perf_counter() - t0
from api import services  # noqa: E402
from api.config import Settings  # noqa: E402
from api.main import create_app, effective_settings  # noqa: E402
from api.serialize import to_jsonable  # noqa: E402
from api.state import load_state  # noqa: E402
from src.monitoring.config import MonitoringConfig  # noqa: E402
from src.monitoring.regrade import regrade_report  # noqa: E402

settings = effective_settings(Settings())
t1 = time.perf_counter()
st = load_state(settings)
t_state = time.perf_counter() - t1
print(f"platform {platform.system()} {platform.machine()} python {platform.python_version()} numpy {np.__version__} pandas {pd.__version__} sklearn {sklearn.__version__} xgboost {xgboost.__version__}")
print(f"imports {t_imports:.1f}s | snapshot state {t_state:.1f}s ({st.load_seconds}) | peak RSS after start-up {vm_hwm_mb():.0f} MB | public defaults: batch<={settings.max_batch_orders}, rate {settings.rate_limit_per_minute}/min, cache {settings.public_cache_seconds}s")

ref = json.loads(ref_path.read_text())
fails, max_feat, max_pred, n_dec, n_flag = [], 0.0, 0.0, 0, 0
lat = []
for order, want in zip(ref["orders"], ref["results"]):
    got_raw = services.raw_example(st, order["order_id"])
    if to_jsonable(got_raw) != to_jsonable(order):
        fails.append(("raw order differs", order["order_id"]))
    t = time.perf_counter()
    got = to_jsonable(services.score_orders(st, [order])[0])
    lat.append(time.perf_counter() - t)
    for k, v in want["features"].items():
        g = got["features"][k]
        if isinstance(v, (int, float)) and isinstance(g, (int, float)):
            max_feat = max(max_feat, abs(v - g) / (abs(v) + 1e-12) if v else abs(g))
        elif v != g:
            fails.append((f"feature {k}", order["order_id"], v, g))
    for m, wp in want["predictions"].items():
        gp = got["predictions"][m]
        for k in ("predicted_days", "probability"):
            if k in wp:
                max_pred = max(max_pred, abs(wp[k] - gp[k]) / (abs(wp[k]) + 1e-12))
        for k in ("alert", "negative_prediction", "threshold"):
            if k in wp:
                n_dec += 1
                if wp[k] != gp[k]:
                    fails.append((f"decision {m}.{k}", order["order_id"], wp[k], gp[k]))
    if want["flags"] != got["flags"]:
        n_flag += 1
        fails.append(("flags", order["order_id"]))
print(f"orders compared: {len(ref['orders'])} | max relative feature diff {max_feat:.2e} | max relative prediction diff {max_pred:.2e} | decisions compared {n_dec}")
print(f"single-order scoring: median {np.median(lat) * 1000:.0f} ms, p95 {np.percentile(lat, 95) * 1000:.0f} ms")

seg_bad = 0
for snap, rows in ref["segments"].items():
    df = st.sellers[snap]
    for sid, (cid, name) in rows.items():
        r = df.loc[sid]
        gc = None if pd.isna(r["cluster_id"]) else int(r["cluster_id"])
        gn = r["segment"] if isinstance(r["segment"], str) else None
        if gc != cid or gn != name:
            seg_bad += 1
print(f"seller assignments compared: {sum(len(v) for v in ref['segments'].values())} | mismatches {seg_bad}")
fails += [("seller assignment mismatches", seg_bad)] if seg_bad else []

cfg = MonitoringConfig(**ref["monitoring_custom"]["config"])
rg = regrade_report(st.monitoring_base, cfg)
want = ref["monitoring_custom"]
mon_ok = (rg["summary"] == want["summary"] and {f["feature"]: f["status"] for f in rg["features"]} == want["feature_status"]
          and {p["model_id"]: p["status"] for p in rg["predictions"]} == want["prediction_status"])
print("monitoring regrade (custom thresholds) equals full recomputation:", mon_ok)
if not mon_ok:
    fails.append(("monitoring regrade differs",))

# response sizes through the real ASGI app
from fastapi.testclient import TestClient  # noqa: E402  (test tooling only; not part of the deployed bundle)
app = create_app(settings)
sizes = {}
with TestClient(app) as c:
    oid = ref["orders"][0]["order_id"]
    for name, path in [("meta", "/api/v1/meta"), ("examples page", "/api/v1/orders/examples?limit=100"), ("monitoring report", "/api/v1/monitoring/report"), ("sellers segments", "/api/v1/sellers/segments"),
                       ("registry", "/api/v1/registry"), ("sellers page", "/api/v1/sellers?limit=200"), ("example detail", f"/api/v1/orders/examples/{oid}")]:
        r = c.get(path)
        sizes[name] = (r.status_code, len(r.content))
    big = c.post("/api/v1/orders/predict/batch", json={"orders": ref["orders"][:settings.max_batch_orders]})
    sizes[f"batch of {settings.max_batch_orders}"] = (big.status_code, len(big.content))
    over = c.post("/api/v1/orders/predict/batch", json={"orders": ref["orders"][:settings.max_batch_orders + 1]})
    sizes["batch over the cap"] = (over.status_code, len(over.content))
for k, (s, n) in sizes.items():
    print(f"  {k:22s} HTTP {s}  {n / 1024:8.1f} KB")
if any(n > 4.5 * 1024 * 1024 for _, n in sizes.values()):
    fails.append(("a response exceeds Vercel's 4.5 MB limit",))
if sizes[f"batch of {settings.max_batch_orders}"][0] != 200 or sizes["batch over the cap"][0] != 413:
    fails.append(("public batch cap not enforced", sizes))
print(f"peak RSS after serving requests: {vm_hwm_mb():.0f} MB")
print("RESULT:", "PASS" if not fails else f"FAIL {fails[:5]}")
sys.exit(1 if fails else 0)
