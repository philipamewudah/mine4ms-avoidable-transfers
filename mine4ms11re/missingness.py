"""
Pre-imputation missingness audit of the structured matrix (descriptive; never used to select features by outcome).

For every emitted column: how many cells are missing / non-finite, how the fold preprocessor will impute it, whether a '<col>__miss' flag will be
added, and - as an informative-missingness check - the missing share among avoidable (Y=1) vs not-avoidable (Y=0) events with a Fisher exact test.
Nominal p-values only; the audit never drops or keeps a column by itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


def to_float(col: pd.Series, xform: str = "") -> np.ndarray:
    """Numeric view of a column with +/-inf treated as missing."""
    v = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
    v = np.where(np.isfinite(v), v, np.nan)
    return np.log1p(np.clip(v, 0, None)) if xform == "log1p" else v


def impute_rule(kind: str, fill, xform: str = "") -> str:
    if kind == "te":
        return "smoothed target encoding (unseen/unknown -> prior)"
    if kind == "bin":
        return "training mode"
    if fill == "median" or fill is None or isinstance(fill, str) and fill != "zero":
        return "training median"
    if fill == "zero":
        return "0"
    return f"dictionary constant {fill}"


def audit_structured(X: pd.DataFrame, colmeta: pd.DataFrame, y: np.ndarray, min_missing: float = 0.01) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    rows = []
    for _, r in colmeta.iterrows():
        c, kind = r["column"], r["kind"]
        if kind == "te":
            miss = (X[c].astype(str).str.lower() == "unknown").to_numpy()
            n_inf = 0
        else:
            raw = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float)
            n_inf = int(np.isinf(raw).sum())
            miss = ~np.isfinite(raw)
        n = len(miss)
        m1, m0 = miss[y == 1], miss[y == 0]
        if miss.any() and (~miss).any():
            tab = [[int(m1.sum()), int((~m1).sum())], [int(m0.sum()), int((~m0).sum())]]
            orr, p = fisher_exact(tab)
        else:
            orr, p = np.nan, np.nan
        share = float(miss.mean())
        rows.append(dict(column=c, feature=r.get("feature", ""), tier=r.get("tier", ""), kind=kind, n=n, n_missing=int(miss.sum()),
                         pct_missing=round(100 * share, 2), n_nonfinite_inf=n_inf,
                         pct_missing_avoidable=round(100 * float(m1.mean()), 2) if len(m1) else np.nan,
                         pct_missing_not_avoidable=round(100 * float(m0.mean()), 2) if len(m0) else np.nan,
                         fisher_odds_ratio=orr, fisher_p_nominal=p,
                         imputation=impute_rule(kind, r.get("fill"), r.get("xform", "")),
                         missing_flag_added=bool(kind != "te" and share >= min_missing),
                         note=("all missing" if share >= 1.0 else ("constant" if n and share == 0 and kind != "te" and np.nanstd(pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float)) < 1e-9 else ""))))
    return pd.DataFrame(rows).sort_values("pct_missing", ascending=False).reset_index(drop=True)


def row_missingness(X: pd.DataFrame, colmeta: pd.DataFrame) -> pd.DataFrame:
    """Distribution of the number of missing structured cells per event (0 .. all)."""
    cols = [c for c, k in zip(colmeta["column"], colmeta["kind"]) if k != "te"]
    M = ~np.isfinite(X[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float))
    k = M.sum(1)
    d = pd.Series(k).describe(percentiles=[.5, .9, .99]).rename("n_missing_cells_per_event").to_frame().T
    d["n_columns"] = len(cols)
    return d
