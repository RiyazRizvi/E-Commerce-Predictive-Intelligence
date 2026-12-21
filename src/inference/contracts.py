"""Input contracts and validation for inference.

A contract is built from the model's sidecar metadata (feature names, kinds) and enriched with rules taken from the project's
own feature definitions: the documented missing-value reasons (`src.features.schema.MISSINGNESS`), the non-negative log1p
candidates, binary flags, closed value sets and missing-indicator consistency. Validation NEVER repairs values; the only
changes it makes to the returned frame are lossless: column selection/order, bool -> int, pandas extension dtypes ->
numpy equivalents and categorical -> object. The fitted preprocessing then imputes exactly as it did in training.

Why the strictness: `clip_log1p` silently turns negatives into 0, SimpleImputer silently fills any NaN, and sklearn coerces
numeric strings, so an unvalidated bad value would produce a plausible-looking wrong prediction.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features.schema import FEATURE_INDEX, MISSINGNESS
from src.features.seller_profile import PROFILE_FEATURES
from src.inference.errors import SchemaValidationError

WEEKDAYS = frozenset({"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"})
# value ranges that the project's definitions guarantee (checked on the whole development population by the tests)
RANGE_RULES: dict[str, tuple[float | None, float | None]] = {
    "purchase_hour": (0, 23),
    "hist_seller_late_rate": (0, 1), "hist_seller_low_rate": (0, 1), "sys_trailing_late_rate": (0, 1), "state_trailing_late_rate": (0, 1),
    "sys_trailing_log_days": (0, None),
}
CLOSED_SETS: dict[str, frozenset] = {"purchase_weekday": WEEKDAYS}
# value columns that must be missing exactly when their indicator flag is 1 (flag -> columns), as built in src/features/history.py
MISSING_IFF_FLAG: dict[str, tuple[str, ...]] = {
    "hist_seller_delivery_missing": ("hist_seller_mean_days", "hist_seller_late_rate"),
    "hist_seller_review_missing": ("hist_seller_low_rate",),
    "sys_missing": ("sys_trailing_late_rate", "sys_trailing_log_days"),
    "state_missing": ("state_trailing_late_rate",),
    "distance_missing": ("distance_primary_km",),
}
# value columns that must be missing only if the flag is 1 (a flag can also be 1 for partial information)
MISSING_IMPLIES_FLAG: dict[str, tuple[str, ...]] = {"weight_incomplete": ("weight_total_g", "volume_total_cm3", "longest_side_max_cm")}

SELLER_ELIGIBILITY_COLUMN = "delivered_orders"
_SELLER_SHARES = {"top_category_share", "late_rate", "low_score_rate", "late_handoff_share"}
_SELLER_MISSING_OK = {"median_distance_km"}          # the only profile feature with documented missing values among eligible sellers


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str                                  # numeric | binary | categorical
    allow_missing: bool = False
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: frozenset | None = None


@dataclass(frozen=True)
class InputContract:
    model_id: str
    specs: tuple[FeatureSpec, ...]
    eligibility_column: str | None = None      # clustering only

    @property
    def feature_names(self) -> list[str]:
        return [s.name for s in self.specs]

    @classmethod
    def from_metadata(cls, model_id: str, metadata: dict) -> "InputContract":
        feats = metadata["input_contract"]["features"]
        if metadata["task_type"] == "clustering_unsupervised":
            specs = []
            for f in feats:
                n = f["name"]
                if n not in PROFILE_FEATURES:
                    raise ValueError(f"{model_id}: {n!r} is not a seller profile feature")
                specs.append(FeatureSpec(n, "numeric", allow_missing=n in _SELLER_MISSING_OK, min_value=0.0,
                                         max_value=1.0 if n in _SELLER_SHARES else None))
            return cls(model_id, tuple(specs), eligibility_column=SELLER_ELIGIBILITY_COLUMN)
        specs = []
        for f in feats:
            n, kind = f["name"], f["kind"]
            if n not in FEATURE_INDEX or FEATURE_INDEX[n].kind != kind:
                raise ValueError(f"{model_id}: {n!r} ({kind}) is not a registered {kind} feature")
            lo, hi = RANGE_RULES.get(n, (None, None))
            if FEATURE_INDEX[n].log1p:
                lo = 0 if lo is None else lo                     # log1p candidates are non-negative by definition
            if kind == "binary":
                lo, hi = 0, 1
            specs.append(FeatureSpec(n, kind, allow_missing=n in MISSINGNESS, min_value=lo, max_value=hi, allowed_values=CLOSED_SETS.get(n)))
        return cls(model_id, tuple(specs))


@dataclass
class ValidationReport:
    n_rows: int
    extra_columns_ignored: list[str] = field(default_factory=list)
    unseen_categories: dict[str, list] = field(default_factory=dict)      # informational: handled by the fitted encoder, not an error
    missing_values: dict[str, int] = field(default_factory=dict)          # columns with allowed missing values and their counts

    def as_dict(self) -> dict:
        return {"n_rows": self.n_rows, "extra_columns_ignored": self.extra_columns_ignored,
                "unseen_categories": self.unseen_categories, "missing_values": self.missing_values}


def _sample_ids(index: pd.Index, mask: np.ndarray, k: int = 5) -> list:
    return [x for x in index[mask][:k].tolist()]


def check_frame_structure(X, *, what: str = "input") -> None:
    """Structural checks shared by every model: a non-empty DataFrame with unique record ids and unique column names."""
    if not isinstance(X, pd.DataFrame):
        raise SchemaValidationError(f"{what} must be a pandas DataFrame, got {type(X).__name__}", [{"problem": "not a DataFrame"}])
    if len(X) == 0:
        raise SchemaValidationError(f"{what} has no rows", [{"problem": "empty frame"}])
    if X.columns.has_duplicates:
        raise SchemaValidationError(f"{what} has duplicate column names", [{"problem": "duplicate columns", "columns": X.columns[X.columns.duplicated()].tolist()}])
    if X.index.has_duplicates:
        raise SchemaValidationError(f"{what} has duplicate record ids; predictions could not be joined back unambiguously",
                                    [{"problem": "duplicate record ids", "examples": X.index[X.index.duplicated()].unique()[:5].tolist()}])
    if X.index.isna().any():
        raise SchemaValidationError(f"{what} has missing record ids", [{"problem": "missing record ids"}])


def validate_features(X: pd.DataFrame, contract: InputContract, *, allow_extra_columns: bool = True,
                      categorical_levels: dict[str, tuple] | None = None) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate `X` against `contract`; return (frame with exactly the contract columns in contract order, report).

    Raises SchemaValidationError listing every problem (missing columns, wrong dtypes, non-finite values, disallowed missing
    values, out-of-range values, unknown closed-set values, inconsistent missing-indicator flags).
    """
    check_frame_structure(X)
    issues: list[dict] = []
    names = contract.feature_names
    missing_cols = [n for n in names if n not in X.columns]
    if missing_cols:
        raise SchemaValidationError(f"missing required columns: {missing_cols}", [{"problem": "missing column", "column": c} for c in missing_cols])
    extra = [c for c in X.columns if c not in set(names)]
    if extra and not allow_extra_columns:
        raise SchemaValidationError(f"unexpected extra columns: {extra}", [{"problem": "extra column", "column": c} for c in extra])

    out = pd.DataFrame(index=X.index)
    report = ValidationReport(n_rows=len(X), extra_columns_ignored=extra)
    for spec in contract.specs:
        s = X[spec.name]
        col_issues: list[str] = []
        if spec.kind in ("numeric", "binary"):
            if pd.api.types.is_bool_dtype(s) and spec.kind == "binary":
                s = s.astype("int64")
            elif not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or pd.api.types.is_complex_dtype(s):
                issues.append({"column": spec.name, "problem": f"non-numeric dtype {s.dtype}"}); continue
            if isinstance(s.dtype, pd.api.extensions.ExtensionDtype):
                s = s.astype("float64")                     # nullable Int64/Float64 -> numpy float64 (NA -> NaN), value-preserving
            v = s.to_numpy(dtype=float, na_value=np.nan)
            isnan, isinf = np.isnan(v), np.isinf(v)
            if isinf.any():
                issues.append({"column": spec.name, "problem": "infinite values", "count": int(isinf.sum()), "examples": _sample_ids(X.index, isinf)})
            if isnan.any():
                if spec.allow_missing:
                    report.missing_values[spec.name] = int(isnan.sum())
                else:
                    issues.append({"column": spec.name, "problem": "missing values not allowed", "count": int(isnan.sum()), "examples": _sample_ids(X.index, isnan)})
            finite = ~(isnan | isinf)
            if spec.kind == "binary":
                bad = finite & ~np.isin(v, (0.0, 1.0))
                if bad.any():
                    issues.append({"column": spec.name, "problem": "binary flag must be 0 or 1", "count": int(bad.sum()), "examples": _sample_ids(X.index, bad)})
            else:
                if spec.min_value is not None and (finite & (v < spec.min_value)).any():
                    bad = finite & (v < spec.min_value)
                    issues.append({"column": spec.name, "problem": f"below minimum {spec.min_value}", "count": int(bad.sum()), "examples": _sample_ids(X.index, bad)})
                if spec.max_value is not None and (finite & (v > spec.max_value)).any():
                    bad = finite & (v > spec.max_value)
                    issues.append({"column": spec.name, "problem": f"above maximum {spec.max_value}", "count": int(bad.sum()), "examples": _sample_ids(X.index, bad)})
            out[spec.name] = s
        else:  # categorical
            if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype)):
                issues.append({"column": spec.name, "problem": f"non-string dtype {s.dtype}"}); continue
            s = s.astype(object)
            null = s.isna().to_numpy()
            s = s.where(~null, np.nan)
            if null.any():
                if spec.allow_missing:
                    report.missing_values[spec.name] = int(null.sum())
                else:
                    issues.append({"column": spec.name, "problem": "missing values not allowed", "count": int(null.sum()), "examples": _sample_ids(X.index, null)})
            notstr = np.array([(not isinstance(x, str)) and not (isinstance(x, float) and np.isnan(x)) for x in s.to_numpy()])
            if notstr.any():
                issues.append({"column": spec.name, "problem": "categorical values must be strings", "count": int(notstr.sum()), "examples": _sample_ids(X.index, notstr)})
            elif spec.allowed_values is not None:
                bad = (~null) & ~s.isin(spec.allowed_values).to_numpy()
                if bad.any():
                    issues.append({"column": spec.name, "problem": f"value not in {sorted(spec.allowed_values)}", "count": int(bad.sum()), "examples": _sample_ids(X.index, bad)})
            elif categorical_levels and spec.name in categorical_levels:
                seen = set(categorical_levels[spec.name])
                unseen = sorted({x for x in s.dropna().unique() if x not in seen})
                if unseen:
                    report.unseen_categories[spec.name] = unseen
            out[spec.name] = s

    # missing-indicator consistency: the pipeline imputes silently, so a NaN without its flag (or a flag without NaN) is a feature-building bug
    present = set(out.columns)
    for flag, cols in MISSING_IFF_FLAG.items():
        if flag not in present:
            continue
        f = out[flag].to_numpy(dtype=float, na_value=np.nan) == 1
        for c in cols:
            if c in present:
                n = out[c].isna().to_numpy()
                bad = n != f
                if bad.any():
                    issues.append({"column": c, "problem": f"missing exactly when {flag} == 1 (inconsistent)", "count": int(bad.sum()), "examples": _sample_ids(X.index, bad)})
    for flag, cols in MISSING_IMPLIES_FLAG.items():
        if flag not in present:
            continue
        f = out[flag].to_numpy(dtype=float, na_value=np.nan) == 1
        for c in cols:
            if c in present:
                bad = out[c].isna().to_numpy() & ~f
                if bad.any():
                    issues.append({"column": c, "problem": f"missing but {flag} != 1", "count": int(bad.sum()), "examples": _sample_ids(X.index, bad)})
    if issues:
        summary = "; ".join(f"{i.get('column', '')}: {i['problem']}" + (f" ({i['count']} rows)" if "count" in i else "") for i in issues[:8])
        raise SchemaValidationError(f"{len(issues)} input problem(s): {summary}" + (" ..." if len(issues) > 8 else ""), issues)
    return out[names], report


def validate_seller_eligibility(X: pd.DataFrame, column: str, minimum: int) -> np.ndarray:
    """Boolean array (aligned with X): True for sellers whose `column` (delivered single-seller orders) is >= `minimum`.

    The eligibility column itself is validated strictly: present, numeric, finite, whole numbers >= 0, no missing values.
    """
    if column not in X.columns:
        raise SchemaValidationError(f"seller eligibility cannot be verified: column {column!r} is missing", [{"problem": "missing column", "column": column}])
    s = X[column]
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        raise SchemaValidationError(f"{column} must be numeric, got {s.dtype}", [{"column": column, "problem": f"non-numeric dtype {s.dtype}"}])
    v = s.to_numpy(dtype=float, na_value=np.nan)
    bad = ~np.isfinite(v) | (v < 0) | (v != np.floor(np.where(np.isfinite(v), v, 0)))
    if bad.any():
        raise SchemaValidationError(f"{column} must be finite whole numbers >= 0 ({int(bad.sum())} invalid rows)",
                                    [{"column": column, "problem": "invalid eligibility count", "count": int(bad.sum()), "examples": _sample_ids(X.index, bad)}])
    return v >= minimum
