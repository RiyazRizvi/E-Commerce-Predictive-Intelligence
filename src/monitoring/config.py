"""Monitoring thresholds. Heuristics, not statistical guarantees: change them in one place and record why.

PSI 0.10 / 0.25 are the conventional "some shift" / "major shift" cut-offs. KS is judged by its STATISTIC, not its p-value: with
thousands of rows the p-value is ~0 for any shift, so it carries no ranking information (the notebook shows p = 0 for most features).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MonitoringConfig:
    psi_warn: float = 0.10
    psi_alert: float = 0.25
    ks_warn: float = 0.10
    ks_alert: float = 0.20
    missing_change_warn: float = 0.05          # absolute change in the missing-value rate
    missing_change_alert: float = 0.10
    new_level_share_warn: float = 0.01         # share of current rows whose category was never seen in the reference
    new_level_share_alert: float = 0.05
    alert_rate_change_warn: float = 0.05       # absolute change in the classification alert rate
    alert_rate_change_alert: float = 0.10
    mean_shift_days_warn: float = 1.0          # regression: shift of the mean predicted days
    mean_shift_days_alert: float = 2.0
    min_samples: int = 200                     # below this a comparison is reported as insufficient_data, not judged
    psi_bins: int = 10

    def as_dict(self) -> dict:
        return asdict(self)


STATUS_ORDER = ("ok", "warn", "alert")


def grade(value: float | None, warn: float, alert: float) -> str:
    if value is None or value != value:
        return "ok"
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def worst(*statuses: str) -> str:
    return max(statuses, key=lambda s: STATUS_ORDER.index(s)) if statuses else "ok"
