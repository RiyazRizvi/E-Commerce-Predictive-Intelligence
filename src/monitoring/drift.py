"""Distribution comparison of a reference window and a current window: PSI, KS, categorical distance, missing-value rate.

`psi_numeric` is the notebook-10 implementation unchanged in arithmetic: reference-quantile bins, missing values as their own
group, 0.5 smoothing. Nothing here fits or changes a model; it only describes how two samples differ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from src.monitoring.config import MonitoringConfig, grade, worst


def _psi_from_counts(ref_counts, cur_counts) -> float:
    ref_pct = (np.asarray(ref_counts, float) + 0.5) / (np.asarray(ref_counts, float) + 0.5).sum()
    cur_pct = (np.asarray(cur_counts, float) + 0.5) / (np.asarray(cur_counts, float) + 0.5).sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Population Stability Index with reference-quantile bins and a separate missing group (identical to notebook 10)."""
    boundaries = np.unique(ref.dropna().quantile(np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.r_[-np.inf, boundaries, np.inf]
    ref_counts = np.r_[np.histogram(ref.dropna(), bins=edges)[0], ref.isna().sum()]
    cur_counts = np.r_[np.histogram(cur.dropna(), bins=edges)[0], cur.isna().sum()]
    return _psi_from_counts(ref_counts, cur_counts)


def numeric_bins(ref: pd.Series, cur: pd.Series, bins: int = 10) -> list[dict]:
    """The PSI bins as plotting data: reference-quantile bins (open-ended at both ends) plus a missing group, with each window's share.

    Same edges and counts as `psi_numeric`; `lower` / `upper` are None for the open ends, shares are of each window's rows (missing included).
    """
    boundaries = np.unique(ref.dropna().quantile(np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.r_[-np.inf, boundaries, np.inf]
    rc, cc = np.histogram(ref.dropna(), bins=edges)[0], np.histogram(cur.dropna(), bins=edges)[0]
    n_ref, n_cur = max(len(ref), 1), max(len(cur), 1)
    out = [{"lower": None if np.isinf(edges[i]) else float(edges[i]), "upper": None if np.isinf(edges[i + 1]) else float(edges[i + 1]),
            "reference_count": int(rc[i]), "current_count": int(cc[i]), "reference_share": float(rc[i] / n_ref), "current_share": float(cc[i] / n_cur)}
           for i in range(len(rc))]
    out.append({"lower": None, "upper": None, "missing": True, "reference_count": int(ref.isna().sum()), "current_count": int(cur.isna().sum()),
                "reference_share": float(ref.isna().sum() / n_ref), "current_share": float(cur.isna().sum() / n_cur)})
    return out


def ks_numeric(ref: pd.Series, cur: pd.Series) -> tuple[float | None, float | None]:
    a, b = ref.dropna(), cur.dropna()
    if len(a) == 0 or len(b) == 0:
        return None, None
    r = ks_2samp(a, b)
    return float(r.statistic), float(r.pvalue)


def numeric_drift(ref: pd.Series, cur: pd.Series, cfg: MonitoringConfig = MonitoringConfig()) -> dict:
    ref, cur = pd.Series(ref), pd.Series(cur)
    out = {"kind": "numeric", "n_reference": int(len(ref)), "n_current": int(len(cur))}
    if min(len(ref), len(cur)) < cfg.min_samples:
        return {**out, "status": "insufficient_data", "reasons": [f"fewer than {cfg.min_samples} rows in a window"]}
    ks, p = ks_numeric(ref, cur)
    psi = psi_numeric(ref, cur, cfg.psi_bins)
    mref, mcur = float(ref.isna().mean()), float(cur.isna().mean())
    s_psi, s_ks = grade(psi, cfg.psi_warn, cfg.psi_alert), grade(ks, cfg.ks_warn, cfg.ks_alert)
    s_mis = grade(abs(mcur - mref), cfg.missing_change_warn, cfg.missing_change_alert)
    reasons = [f"{n} {s}" for n, s in (("psi", s_psi), ("ks", s_ks), ("missing_rate", s_mis)) if s != "ok"]
    return {**out, "psi": psi, "ks_statistic": ks, "ks_p_value": p,
            "reference_mean": _f(ref.mean()), "current_mean": _f(cur.mean()), "reference_median": _f(ref.median()), "current_median": _f(cur.median()),
            "reference_missing_rate": mref, "current_missing_rate": mcur, "missing_rate_change": mcur - mref,
            "status_psi": s_psi, "status_ks": s_ks, "status_missing": s_mis, "status": worst(s_psi, s_ks, s_mis), "reasons": reasons,
            "bins": numeric_bins(ref, cur, cfg.psi_bins)}


def categorical_drift(ref: pd.Series, cur: pd.Series, cfg: MonitoringConfig = MonitoringConfig()) -> dict:
    """Compare category frequencies (missing = its own level): PSI over levels, total variation, Jensen-Shannon, and never-seen levels."""
    ref, cur = pd.Series(ref), pd.Series(cur)
    out = {"kind": "categorical", "n_reference": int(len(ref)), "n_current": int(len(cur))}
    if min(len(ref), len(cur)) < cfg.min_samples:
        return {**out, "status": "insufficient_data", "reasons": [f"fewer than {cfg.min_samples} rows in a window"]}
    r, c = ref.astype(object).where(ref.notna(), "<missing>"), cur.astype(object).where(cur.notna(), "<missing>")
    levels = sorted(set(r) | set(c), key=str)
    rc = r.value_counts().reindex(levels, fill_value=0).to_numpy()
    cc = c.value_counts().reindex(levels, fill_value=0).to_numpy()
    psi = _psi_from_counts(rc, cc)
    rp, cp = rc / rc.sum(), cc / cc.sum()
    tv = float(0.5 * np.abs(rp - cp).sum())
    js = float(jensenshannon(rp, cp, base=2)) if len(levels) > 1 else 0.0
    seen = set(r)
    new = [l for l in levels if l not in seen]
    new_share = float(c.isin(new).mean()) if new else 0.0
    mref, mcur = float(ref.isna().mean()), float(cur.isna().mean())
    s_psi = grade(psi, cfg.psi_warn, cfg.psi_alert)
    s_new = grade(new_share, cfg.new_level_share_warn, cfg.new_level_share_alert)
    s_mis = grade(abs(mcur - mref), cfg.missing_change_warn, cfg.missing_change_alert)
    top = sorted(zip(levels, rp, cp), key=lambda t: -abs(t[2] - t[1]))[:5]
    reasons = [f"{n} {s}" for n, s in (("psi", s_psi), ("new_levels", s_new), ("missing_rate", s_mis)) if s != "ok"]
    return {**out, "n_levels": len(levels), "psi": psi, "total_variation": tv, "js_distance": js, "new_levels": [str(l) for l in new],
            "new_level_share_of_current": new_share, "reference_missing_rate": mref, "current_missing_rate": mcur,
            "levels": [{"level": str(l), "reference_share": float(a), "current_share": float(b)}
                       for l, a, b in sorted(zip(levels, rp, cp), key=lambda t: -(t[1] + t[2]))[:20]],
            "top_changes": [{"level": str(l), "reference_share": float(a), "current_share": float(b)} for l, a, b in top],
            "status_psi": s_psi, "status_new_levels": s_new, "status_missing": s_mis, "status": worst(s_psi, s_new, s_mis), "reasons": reasons}


def _f(x):
    return None if x is None or x != x else float(x)


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, kinds: dict[str, str], cfg: MonitoringConfig = MonitoringConfig()) -> list[dict]:
    """One record per feature. kinds: name -> numeric | binary | categorical (binary and categorical use the categorical comparison)."""
    rows = []
    for name, kind in kinds.items():
        fn = numeric_drift if kind == "numeric" else categorical_drift
        rows.append({"feature": name, "declared_kind": kind, **fn(reference[name], current[name], cfg)})
    return rows
