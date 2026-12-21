"""Re-grade a stored monitoring report with different thresholds WITHOUT the underlying data.

The report keeps every statistic (PSI, KS statistic, missing-rate change, alert rates, mean shift). Thresholds only decide the status labels, so a
different threshold set can be applied to the stored numbers. `tests/test_deploy_snapshot.py` proves the result equals a full recomputation.
"""
from __future__ import annotations

import copy

from src.monitoring.config import MonitoringConfig, grade, worst


def _regrade_feature(f: dict, cfg: MonitoringConfig) -> dict:
    if f.get("status") == "insufficient_data" or f.get("psi") is None:
        return f
    mis = grade(abs(f.get("missing_rate_change") or 0.0) if f["kind"] == "numeric" else abs((f.get("current_missing_rate") or 0.0) - (f.get("reference_missing_rate") or 0.0)),
                cfg.missing_change_warn, cfg.missing_change_alert)
    s_psi = grade(f["psi"], cfg.psi_warn, cfg.psi_alert)
    if f["kind"] == "numeric":
        s_ks = grade(f.get("ks_statistic"), cfg.ks_warn, cfg.ks_alert)
        parts = (("psi", s_psi), ("ks", s_ks), ("missing_rate", mis))
        f.update(status_psi=s_psi, status_ks=s_ks, status_missing=mis)
    else:
        s_new = grade(f.get("new_level_share_of_current"), cfg.new_level_share_warn, cfg.new_level_share_alert)
        parts = (("psi", s_psi), ("new_levels", s_new), ("missing_rate", mis))
        f.update(status_psi=s_psi, status_new_levels=s_new, status_missing=mis)
    f["status"] = worst(*[s for _, s in parts])
    f["reasons"] = [f"{n} {s}" for n, s in parts if s != "ok"]
    return f


def regrade_report(base: dict, cfg: MonitoringConfig) -> dict:
    r = copy.deepcopy(base)
    r["config"] = cfg.as_dict()
    for f in r["features"]:
        _regrade_feature(f, cfg)
    for p in r["predictions"]:
        _regrade_feature(p["score_distribution"], cfg)
        dist = p["score_distribution"]
        extra = []
        if p.get("alert_rate"):
            a = p["alert_rate"]
            a["status"] = grade(abs(a["absolute_change"]), cfg.alert_rate_change_warn, cfg.alert_rate_change_alert)
            extra.append(a["status"])
        if p.get("mean_shift_days"):
            m = p["mean_shift_days"]
            m["status"] = grade(abs(m["shift"]), cfg.mean_shift_days_warn, cfg.mean_shift_days_alert)
            extra.append(m["status"])
        base_status = [dist["status"]] if dist["status"] != "insufficient_data" else []
        p["status"] = "insufficient_data" if dist["status"] == "insufficient_data" else worst(*(base_status + extra))
    feats = r["features"]
    counts = {s: sum(1 for f in feats if f["status"] == s) for s in ("ok", "warn", "alert", "insufficient_data")}
    ranked = sorted((f for f in feats if f.get("psi") is not None), key=lambda f: -f["psi"])
    statuses = [f["status"] for f in feats if f["status"] != "insufficient_data"] + [p["status"] for p in r["predictions"] if p["status"] != "insufficient_data"]
    top_n = len(r["summary"]["top_psi"]) or 5
    r["summary"] = {"overall_status": worst(*statuses), "feature_status_counts": counts, "n_features": len(feats),
                    "top_psi": [{"feature": f["feature"], "psi": f["psi"], "ks_statistic": f.get("ks_statistic"), "status": f["status"]} for f in ranked[:top_n]],
                    "prediction_status": {p["model_id"]: p["status"] for p in r["predictions"]}}
    return r
