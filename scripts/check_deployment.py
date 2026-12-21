"""Check a LIVE deployment end to end with the standard library only (no installs): readiness, the six pages' endpoints, genuine predictions against the
reference produced on the original pipeline, seller eligibility, public batch cap, cache headers, response sizes.

  python scripts/check_deployment.py https://<host> [--reference build/validation/parity_reference.json] [--orders 40]

Use it on the backend URL AND on the frontend URL (the frontend must proxy /api to the backend). Exit code 0 = all checks passed.
"""
import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


BYPASS = None


def _ssl_context():
    """Verified TLS. Python.org builds on macOS ship no CA bundle: fall back to the system bundle (never to unverified HTTPS)."""
    ctx = ssl.create_default_context()
    if not ctx.get_ca_certs():
        for cafile in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt", os.environ.get("SSL_CERT_FILE", "")):
            if cafile and os.path.exists(cafile):
                return ssl.create_default_context(cafile=cafile)
    return ctx


CTX = _ssl_context()


def call(base, path, body=None, timeout=90):
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if BYPASS:
        headers["x-vercel-protection-bypass"] = BYPASS          # lets this check through Vercel Authentication while the deployment is still protected
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=headers)
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
            raw = r.read()
            return r.status, json.loads(raw), dict(r.headers), len(raw), time.perf_counter() - t
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw), dict(e.headers), len(raw), time.perf_counter() - t
        except ValueError:
            return e.code, {"raw": raw[:200].decode("utf-8", "replace")}, dict(e.headers), len(raw), time.perf_counter() - t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--reference", default=str(Path(__file__).resolve().parents[1] / "build" / "validation" / "parity_reference.json"))
    ap.add_argument("--bypass-file", help="file holding the project's Protection Bypass for Automation secret (only needed while protected)")
    ap.add_argument("--orders", type=int, default=12, help="orders to score (the public limiter allows about 60 weighted requests a minute per client)")
    a = ap.parse_args()
    global BYPASS
    if a.bypass_file:
        BYPASS = Path(a.bypass_file).read_text().strip() or None
    base = a.base.rstrip("/")
    ref = json.loads(Path(a.reference).read_text())
    fails, rows = [], []

    def check(name, ok, detail=""):
        rows.append((name, ok, detail))
        if not ok:
            fails.append(name)

    t0 = time.perf_counter()
    s, d, h, n, dt = call(base, "/ready", timeout=120)
    check("ready (first request may be a cold start)", s == 200 and d.get("status") == "ready", f"HTTP {s}, {dt:.1f}s, mode {d.get('checks', {}).get('mode')}")
    s, d, h, n, dt = call(base, "/api/v1/meta")
    check("meta: all experimental, snapshot cutoff 2018-06-01", s == 200 and d.get("all_experimental") is True and (d.get("data_snapshot") or {}).get("historical_cutoff") == "2018-06-01", f"{n / 1024:.1f} KB")
    check("meta: limitations and catalogue served", len(d.get("limitations", [])) >= 9 and len(d.get("tools", [])) == 4)
    s, d, *_ = call(base, "/api/v1/models")
    check("models: 4, verified, none production-ready", s == 200 and len(d) == 4 and all(m["artifact_verified"] and not m["production_ready"] for m in d))
    s, d, h, n, dt = call(base, "/api/v1/orders/examples?limit=100")
    check("example orders listed (development window only)", s == 200 and d["total"] == 79780 and all(i["purchase_ts"] < "2018-06-01" for i in d["items"]), f"{n / 1024:.1f} KB")
    hl = {k.lower(): v for k, v in h.items()}
    s2, _, h2, *_ = call(base, "/api/v1/orders/examples?limit=100")
    hl2 = {k.lower(): v for k, v in h2.items()}
    cache_ok = "s-maxage" in hl.get("cache-control", "") or "x-vercel-cache" in hl2        # Vercel consumes s-maxage and reports the CDN result in x-vercel-cache
    check("CDN caching of read-only responses", cache_ok, f"cache-control: {hl2.get('cache-control')}; x-vercel-cache: {hl.get('x-vercel-cache')} then {hl2.get('x-vercel-cache')}")

    worst_rel, bad, lat = 0.0, [], []
    for order, want in list(zip(ref["orders"], ref["results"]))[:a.orders]:
        s, got, h, n, dt = call(base, "/api/v1/orders/predict", order)
        lat.append(dt)
        if s != 200:
            bad.append((order["order_id"], s))
            continue
        for m, wp in want["predictions"].items():
            gp = got["predictions"][m]
            for k in ("predicted_days", "probability"):
                if k in wp:
                    worst_rel = max(worst_rel, abs(wp[k] - gp[k]) / (abs(wp[k]) + 1e-12))
            for k in ("alert", "negative_prediction"):
                if k in wp and wp[k] != gp[k]:
                    bad.append((order["order_id"], m, k))
        for k, v in want["features"].items():
            g = got["features"][k]
            if isinstance(v, (int, float)) and isinstance(g, (int, float)):
                if abs(v - g) > 1e-9 * (abs(v) + 1):
                    bad.append((order["order_id"], k))
            elif v != g:
                bad.append((order["order_id"], k))
    check(f"genuine predictions equal the original pipeline ({a.orders} orders; features, scores, decisions)", not bad and worst_rel < 1e-9, f"max relative score diff {worst_rel:.1e}; median latency {sorted(lat)[len(lat) // 2] * 1000:.0f} ms; mismatches {bad[:3]}")
    s, d, *_ = call(base, "/api/v1/sellers/segments")
    check("seller groups: 498 eligible sellers, 3 groups", s == 200 and d["eligible_sellers"] == 498 and len(d["clusters"]) == 3)
    row = {"seller_id": "x", "delivered_orders": 29, **{f: 1.0 for f in d["feature_names"]}}
    s, e, *_ = call(base, "/api/v1/sellers/segment", {"sellers": [row]})
    check("seller below the 30-order minimum is refused (422)", s == 422 and e["error"]["type"] == "seller_not_eligible")
    s, d, h, n, dt = call(base, "/api/v1/monitoring/report")
    check("monitoring report (default thresholds)", s == 200 and d["summary"]["n_features"] == 29 and d["windows"]["reference"]["label"] == "Jan–Feb 2018", f"{n / 1024:.1f} KB")
    s, r2, h, n, dt = call(base, "/api/v1/monitoring/report?psi_warn=0.3&psi_alert=1&ks_warn=0.25&ks_alert=0.4")
    check("monitoring re-graded with custom thresholds", s == 200 and r2["summary"] == ref["monitoring_custom"]["summary"])
    s, d, *_ = call(base, "/api/v1/registry")
    check("registry page data", s == 200 and d.get("available") is True and len(d["models"]) == 4)
    cap = [o for o in ref["orders"]][:21]
    s, d, *_ = call(base, "/api/v1/orders/predict/batch", {"orders": cap[:20]})
    check("batch of 20 accepted", s == 200 and d["count"] == 20)
    s, d, *_ = call(base, "/api/v1/orders/predict/batch", {"orders": cap})
    check("batch of 21 refused (413)", s == 413)
    s, d, *_ = call(base, "/api/v1/orders/predict", {**ref["orders"][0], "order_status": "delivered"})
    check("outcome-stage fields are rejected (422)", s == 422)
    s, d, *_ = call(base, "/api/v1/orders/predict", {**ref["orders"][0], "order_purchase_timestamp": "2018-07-15T09:00:00"})
    check("reserved-window order refused (422)", s == 422 and d["error"]["type"] == "outside_history_horizon")
    s, d, *_ = call(base, "/openapi.json")
    paths = " ".join(d.get("paths", {})) if s == 200 else ""
    check("no MLflow / training / registration endpoints", s == 200 and not any(b in paths for b in ("mlflow", "train", "register/", "promote")))
    w = max(len(r[0]) for r in rows)
    for name, ok, detail in rows:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<{w}}  {detail}")
    print(f"\n{len(rows) - len(fails)}/{len(rows)} checks passed in {time.perf_counter() - t0:.0f}s against {base}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
