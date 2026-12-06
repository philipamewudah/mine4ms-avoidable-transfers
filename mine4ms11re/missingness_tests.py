"""
Formal missing-data diagnostics for the structured matrix (descriptive; they never change the imputation or select features).

What can and cannot be tested - this matters for how the output is read:
  * MCAR  (missing completely at random)  : TESTABLE. Little's (1988) chi-square test on the continuous columns (EM estimates of mean / covariance).
  * MAR   (missing at random)             : NOT directly testable. What is testable is whether missingness is *explained by the observed data*
                                            (then it is not MCAR and MAR is plausible). Per column we fit a logistic model of the missing indicator on the other
                                            observed structured columns: likelihood-ratio test against the intercept-only model and grouped cross-validated AUROC.
  * MNAR  (missing not at random)         : NOT testable from the observed data (the missing values are by definition unseen). The standard response is a
                                            sensitivity analysis: (a) an LR test of whether the OUTCOME still predicts the missing indicator after the observed covariates
                                            (a warning sign, not proof), and (b) a delta-adjusted / tipping-point analysis that shifts the imputed values by
                                            +/- delta (SD units for continuous, probability points for binary) and tracks the change in cross-validated AUROC.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .classifiers import grouped_folds
from .missingness import to_float
from .preprocess import FoldPreprocessor

NUM_KINDS = ("cont", "ord", "count")


# ---------------------------------------------------------------------------------------------------------------
# Little's MCAR test
# ---------------------------------------------------------------------------------------------------------------
def _em_mvn(Y: np.ndarray, max_iter: int = 300, tol: float = 1e-7, ridge: float = 1e-6) -> Tuple[np.ndarray, np.ndarray, int]:
    n, p = Y.shape
    obs = ~np.isnan(Y)
    mu = np.nanmean(Y, axis=0)
    S = np.diag(np.nanvar(Y, axis=0) + ridge)
    patterns = {}
    for i in range(n):
        patterns.setdefault(obs[i].tobytes(), []).append(i)
    for it in range(max_iter):
        T1 = np.zeros(p)
        T2 = np.zeros((p, p))
        for key, idx in patterns.items():
            o = np.frombuffer(key, dtype=bool)
            m = ~o
            idx = np.asarray(idx)
            Xh = np.tile(mu, (len(idx), 1))
            Xh[:, o] = Y[np.ix_(idx, np.where(o)[0])]
            C = np.zeros((p, p))
            if m.any() and o.any():
                Soo = S[np.ix_(o, o)]
                Smo = S[np.ix_(m, o)]
                B = np.linalg.solve(Soo, Smo.T).T                      # S_mo S_oo^-1
                Xh[:, m] = mu[m] + (Y[np.ix_(idx, np.where(o)[0])] - mu[o]) @ B.T
                C[np.ix_(m, m)] = S[np.ix_(m, m)] - B @ Smo.T
            elif m.any():
                Xh[:, m] = mu[m]
                C[np.ix_(m, m)] = S[np.ix_(m, m)]
            T1 += Xh.sum(0)
            T2 += Xh.T @ Xh + len(idx) * C
        mu_new = T1 / n
        S_new = T2 / n - np.outer(mu_new, mu_new) + ridge * np.eye(p)
        delta = max(np.abs(mu_new - mu).max(), np.abs(S_new - S).max())
        mu, S = mu_new, S_new
        if delta < tol:
            break
    return mu, S, it + 1


def little_mcar(X: pd.DataFrame, colmeta: pd.DataFrame, min_missing: float = 0.01, max_vars: int = 12, min_pattern_n: int = 5) -> Dict[str, object]:
    """Little's MCAR test on the continuous/ordinal/count columns that have >= `min_missing` missing (the `max_vars` most-missing ones)."""
    cand = []
    for _, r in colmeta.iterrows():
        if r["kind"] not in NUM_KINDS:
            continue
        v = to_float(X[r["column"]], r["xform"])
        mf = float(np.isnan(v).mean())
        if min_missing <= mf < 0.99 and np.nanstd(v) > 1e-9:
            cand.append((mf, r["column"], v))
    cand = sorted(cand, key=lambda t: -t[0])[:max_vars]
    if len(cand) < 2:
        return dict(tested=False, reason="fewer than 2 continuous columns with >= %.0f%% missing" % (100 * min_missing), variables=[c[1] for c in cand])
    names = [c[1] for c in cand]
    Y = np.column_stack([c[2] for c in cand])
    Y = (Y - np.nanmean(Y, 0)) / np.nanstd(Y, 0)
    keep = (~np.isnan(Y)).any(1)
    Y = Y[keep]
    mu, S, iters = _em_mvn(Y)
    obs = ~np.isnan(Y)
    groups: Dict[bytes, List[int]] = {}
    for i in range(len(Y)):
        groups.setdefault(obs[i].tobytes(), []).append(i)
    d2, dfsum, used, dropped_rows = 0.0, 0, 0, 0
    for key, idx in groups.items():
        o = np.frombuffer(key, dtype=bool)
        if len(idx) < min_pattern_n:
            dropped_rows += len(idx)
            continue
        ybar = Y[np.ix_(idx, np.where(o)[0])].mean(0)
        diff = ybar - mu[o]
        d2 += len(idx) * float(diff @ np.linalg.solve(S[np.ix_(o, o)], diff))
        dfsum += int(o.sum())
        used += 1
    df = dfsum - len(names)
    if df <= 0 or used < 2:
        return dict(tested=False, reason="too few usable missingness patterns", variables=names, n_patterns=len(groups))
    return dict(tested=True, statistic=float(d2), df=int(df), p_value=float(chi2.sf(d2, df)), n_variables=len(names), variables=names,
                n_patterns_total=len(groups), n_patterns_used=used, rows_in_dropped_small_patterns=int(dropped_rows), n_rows=int(len(Y)), em_iterations=int(iters))


# ---------------------------------------------------------------------------------------------------------------
# per-column: is missingness explained by the observed covariates? (MAR plausibility) and by the outcome? (MNAR warning sign)
# ---------------------------------------------------------------------------------------------------------------
def _simple_impute(X: pd.DataFrame, colmeta: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for _, r in colmeta.iterrows():
        c = r["column"]
        if r["kind"] == "te":
            out[c] = pd.to_numeric(X[c].astype(str).map(X[c].astype(str).value_counts(normalize=True)), errors="coerce").fillna(0.0)
            continue
        v = pd.Series(to_float(X[c], r["xform"]), index=X.index)
        fill = v.mode().iloc[0] if (r["kind"] == "bin" and v.notna().any()) else v.median()
        out[c] = v.fillna(0.0 if not np.isfinite(fill) else fill)
    D = pd.DataFrame(out)
    sd = D.std().replace(0, np.nan)
    return ((D - D.mean()) / sd).dropna(axis=1, how="all").fillna(0.0)


def _decorrelate(Z: pd.DataFrame, thr: float = 0.9) -> pd.DataFrame:
    C = Z.corr().abs().to_numpy()
    keep: List[int] = []
    for j in range(C.shape[0]):
        if all(C[j, k] < thr for k in keep):
            keep.append(j)
    return Z.iloc[:, keep]


def _loglik(Z: np.ndarray, m: np.ndarray, C: float | None) -> Tuple[float, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(penalty=None if C is None else "l2", C=1.0 if C is None else C, max_iter=2000, solver="lbfgs")
        clf.fit(Z, m)
    p = np.clip(clf.predict_proba(Z)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(m * np.log(p) + (1 - m) * np.log(1 - p))), p


def missingness_mar_diagnostics(X: pd.DataFrame, colmeta: pd.DataFrame, y: np.ndarray, groups: np.ndarray, min_missing: float = 0.01,
                                min_missing_n: int = 20, seed: int = 42) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    Zall = _simple_impute(X, colmeta)
    rows = []
    for _, r in colmeta.iterrows():
        c = r["column"]
        if r["kind"] == "te":
            continue
        m = (~np.isfinite(pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float))).astype(int)
        n_m = int(m.sum())
        if n_m < min_missing_n or n_m > len(m) - min_missing_n or m.mean() < min_missing:
            continue
        sib = [k for k in Zall.columns if k.split("=")[0] == c.split("=")[0]]            # drop one-hot siblings of the same feature
        Z = _decorrelate(Zall.drop(columns=[k for k in sib if k in Zall.columns]))
        Z = Z.loc[:, Z.std() > 1e-9]
        if Z.shape[1] == 0:
            continue
        # keep the model well-conditioned: at most n_m/10 predictors (events-per-variable rule), ranked by |corr| with the indicator
        k_max = int(max(1, min(Z.shape[1], min(n_m, len(m) - n_m) // 10)))
        order = np.argsort(-np.abs([np.corrcoef(Z.iloc[:, j], m)[0, 1] if Z.iloc[:, j].std() > 0 else 0 for j in range(Z.shape[1])]))[:k_max]
        # NOTE: ranking uses the missing indicator itself, so the LR-test p-value is anti-conservative; the cross-validated AUROC below re-selects inside no fold
        # and is therefore the more reliable number. Both are reported and labelled.
        Zs = Z.iloc[:, order].to_numpy()
        ll0, _ = _loglik(np.zeros((len(m), 1)), m, None)
        ll1, _ = _loglik(Zs, m, None)
        lr = max(2 * (ll1 - ll0), 0.0)
        p_cov = float(chi2.sf(lr, Zs.shape[1]))
        Zy = np.column_stack([Zs, y])
        ll2, _ = _loglik(Zy, m, None)
        lr_y = max(2 * (ll2 - ll1), 0.0)
        p_y = float(chi2.sf(lr_y, 1))
        # grouped CV AUROC: predictors chosen on the training fold only
        auc, auc_y = [], []
        for tr, va in grouped_folds(m, groups, 5, seed):
            if m[tr].sum() < 5 or m[va].sum() < 1 or (1 - m[va]).sum() < 1:
                continue
            cors = np.array([abs(np.corrcoef(Z.iloc[tr, j], m[tr])[0, 1]) if Z.iloc[tr, j].std() > 0 else 0 for j in range(Z.shape[1])])
            sel = np.argsort(-np.nan_to_num(cors))[:k_max]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mdl = LogisticRegression(C=0.5, max_iter=2000).fit(Z.iloc[tr, sel].to_numpy(), m[tr])
                auc.append(roc_auc_score(m[va], mdl.decision_function(Z.iloc[va, sel].to_numpy())))
                mdl2 = LogisticRegression(C=0.5, max_iter=2000).fit(np.column_stack([Z.iloc[tr, sel].to_numpy(), y[tr]]), m[tr])
                auc_y.append(roc_auc_score(m[va], mdl2.decision_function(np.column_stack([Z.iloc[va, sel].to_numpy(), y[va]]))))
        a, ay = (float(np.mean(auc)) if auc else np.nan), (float(np.mean(auc_y)) if auc_y else np.nan)
        rows.append(dict(column=c, pct_missing=round(100 * float(m.mean()), 2), n_missing=n_m, n_predictors=int(Zs.shape[1]),
                         LR_chi2_covariates=lr, p_covariates_nominal=p_cov, cv_auroc_missing_from_covariates=a,
                         LR_chi2_outcome_given_covariates=lr_y, p_outcome_nominal=p_y, cv_auroc_with_outcome=ay,
                         reading=("missingness explained by observed covariates (not MCAR; MAR plausible)" if (np.isfinite(a) and a >= 0.60 and p_cov < 0.05)
                                  else "little evidence of dependence on observed covariates")
                                 + ("; outcome adds information (possible MNAR - run the delta sensitivity)" if p_y < 0.05 else "")))
    return pd.DataFrame(rows).sort_values("pct_missing", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------------------------------------------
# MNAR sensitivity: delta-adjusted (tipping point) analysis
# ---------------------------------------------------------------------------------------------------------------
def delta_sensitivity(X: pd.DataFrame, colmeta: pd.DataFrame, y: np.ndarray, groups: np.ndarray, deltas=(-1.0, -0.5, 0.0, 0.5, 1.0),
                      min_pct: float = 5.0, max_columns: int = 10, seed: int = 42) -> pd.DataFrame:
    """Shift the IMPUTED cells of one column (or of all columns jointly) by delta and re-score the structured logistic model.
    Continuous: delta is in training-SD units (the preprocessor z-scores). Binary: delta/2 probability points, clipped to [0, 1]."""
    y = np.asarray(y).astype(int)
    folds = grouped_folds(y, groups, 5, seed)
    prep = []
    for tr, va in folds:
        pre = FoldPreprocessor(colmeta, seed=seed)
        A = pre.fit_transform_train(X.iloc[tr], y[tr], groups[tr]).astype(np.float64)
        B = pre.transform(X.iloc[va]).astype(np.float64)
        prep.append((tr, va, pre, A, B))
    names = prep[0][2].names_
    kinds = dict(zip(colmeta["column"], colmeta["kind"]))
    miss_pct = {c: 100 * float((~np.isfinite(pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float))).mean()) for c in colmeta["column"] if kinds[c] != "te"}
    targets = [c for c, pc in sorted(miss_pct.items(), key=lambda t: -t[1]) if pc >= min_pct][:max_columns]

    def score(shifted: List[str], d: float) -> float:
        oof = np.zeros(len(y))
        for tr, va, pre, A, B in prep:
            nm = pre.names_
            A2, B2 = A.copy(), B.copy()
            for c in shifted:
                if c not in nm or c + "__miss" not in nm:
                    continue
                j, jm = nm.index(c), nm.index(c + "__miss")
                for M, flagcol in ((A2, A), (B2, B)):
                    f = flagcol[:, jm] > 0.5
                    if kinds[c] == "bin":
                        M[f, j] = np.clip(M[f, j] + 0.5 * d, 0.0, 1.0)
                    else:
                        M[f, j] = M[f, j] + d
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mdl = LogisticRegression(C=0.3, max_iter=3000).fit(A2, y[tr])
            oof[va] = mdl.decision_function(B2)
        return float(roc_auc_score(y, oof))

    rows = []
    base = None
    for scope, cols in [("ALL (joint)", targets)] + [(c, [c]) for c in targets]:
        for d in deltas:
            a = score(cols, d)
            if d == 0.0 and scope == "ALL (joint)":
                base = a
            rows.append(dict(scope=scope, n_columns_shifted=len(cols), delta=d, oof_AUROC=a))
    out = pd.DataFrame(rows)
    b0 = out[out.delta == 0.0].set_index("scope")["oof_AUROC"]
    out["dAUROC_vs_delta0"] = out["oof_AUROC"] - out["scope"].map(b0)
    out["pct_missing"] = out["scope"].map(lambda s: np.nan if s.startswith("ALL") else round(miss_pct[s], 2))
    return out
