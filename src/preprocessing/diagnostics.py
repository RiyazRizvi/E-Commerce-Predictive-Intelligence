"""Descriptive diagnostics for preprocessing decisions (computed on development / training rows only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def missingness_report(df: pd.DataFrame, cols: list[str], reasons: dict[str, str] | None = None,
                       treatments: dict[str, str] | None = None, indicators: dict[str, str] | None = None) -> pd.DataFrame:
    reasons, treatments, indicators = reasons or {}, treatments or {}, indicators or {}
    t = pd.DataFrame({"missing": df[cols].isna().sum(), "missing_pct": (df[cols].isna().mean() * 100).round(2)})
    t["reason"] = [reasons.get(c, "") for c in t.index]
    t["treatment"] = [treatments.get(c, "") for c in t.index]
    t["indicator useful?"] = [indicators.get(c, "") for c in t.index]
    return t


def outlier_report(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Tukey-fence counts and tail summary. Flagging only: nothing is removed or capped by this function."""
    rows = []
    for c in cols:
        x = df[c].dropna().astype(float)
        q1, q3 = x.quantile([0.25, 0.75])
        hi = q3 + 1.5 * (q3 - q1)
        rows.append({"feature": c, "n": len(x), "median": x.median(), "p99": x.quantile(0.99), "max": x.max(),
                     "above_tukey_fence": int((x > hi).sum()), "share_above_%": round(100 * float((x > hi).mean()), 2),
                     "skew": x.skew(), "skew_log1p": np.log1p(x).skew() if x.min() >= 0 else np.nan})   # log1p is undefined for negatives (e.g. longitude)
    return pd.DataFrame(rows).set_index("feature")


def correlation_pairs(df: pd.DataFrame, cols: list[str], threshold: float = 0.8, method: str = "spearman") -> pd.DataFrame:
    c = df[cols].corr(method=method)
    rows = [(a, b, c.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:] if abs(c.loc[a, b]) >= threshold]
    return (pd.DataFrame(rows, columns=["feature_a", "feature_b", f"{method}_rho"])
            .assign(abs_rho=lambda t: t[f"{method}_rho"].abs()).sort_values("abs_rho", ascending=False).drop(columns="abs_rho"))


def near_constant(df: pd.DataFrame, cols: list[str], threshold: float = 0.99) -> pd.DataFrame:
    rows = []
    for c in cols:
        vc = df[c].value_counts(dropna=True, normalize=True)
        rows.append({"feature": c, "n_unique": int(df[c].nunique()), "top_value_share": float(vc.iloc[0]) if len(vc) else np.nan})
    t = pd.DataFrame(rows).set_index("feature")
    return t[(t["n_unique"] <= 1) | (t["top_value_share"] >= threshold)].sort_values("top_value_share", ascending=False)


def vif_table(df: pd.DataFrame, cols: list[str], log_cols: list[str] = ()) -> pd.DataFrame:
    """Variance Inflation Factor by auxiliary regression: regress each column on all the others (with an intercept).

    Design: training-median imputation, optional log1p on `log_cols`, no categorical dummies (numeric/binary design).
    VIF = 1 / (1 - R^2). Constant columns are dropped and reported (they have no variance to explain).
    """
    X = df[cols].astype(float).copy()
    X = X.fillna(X.median())
    for c in log_cols:
        if c in X:
            X[c] = np.log1p(X[c].clip(lower=0))
    const = [c for c in X if X[c].nunique() <= 1]
    X = X.drop(columns=const)
    rows = []
    for c in X:
        others = X.drop(columns=c)
        r2 = LinearRegression().fit(others, X[c]).score(others, X[c])
        rows.append({"feature": c, "r2_vs_others": r2, "vif": np.inf if r2 >= 1 - 1e-12 else 1.0 / (1.0 - r2)})
    t = pd.DataFrame(rows).set_index("feature").sort_values("vif", ascending=False)
    t.attrs["dropped_constant"] = const
    return t


def vif_via_correlation_inverse(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Cross-check: VIF_j equals the j-th diagonal element of the inverse correlation matrix."""
    X = df[cols].astype(float)
    return pd.Series(np.diag(np.linalg.inv(np.corrcoef(X.to_numpy(), rowvar=False))), index=cols)
