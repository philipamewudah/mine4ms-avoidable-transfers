"""
Metrics: discrimination, calibration, decision-curve net benefit, and resident-clustered (paired) bootstrap.
Everything is computed from out-of-fold predictions; nothing is typed in.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def auroc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def auprc(y, p) -> float:
    return float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        s = idx == b
        if s.any():
            tot += s.mean() * abs(y[s].mean() - p[s].mean())
    return float(tot)


def calibration_slope_intercept(y, p) -> Dict[str, float]:
    """Slope of logit(p) (calibration slope) and calibration-in-the-large (intercept with slope fixed at 1)."""
    if len(np.unique(y)) < 2:
        return {"cal_slope": float("nan"), "cal_intercept": float("nan")}
    z = _logit(p).reshape(-1, 1)
    slope = float(LogisticRegression(C=1e6, max_iter=1000).fit(z, y).coef_[0, 0])
    # intercept with offset: Newton on a single parameter
    a = 0.0
    zz = z.ravel()
    for _ in range(30):
        q = 1 / (1 + np.exp(-(zz + a)))
        a -= np.sum(q - y) / max(np.sum(q * (1 - q)), 1e-9)
    return {"cal_slope": slope, "cal_intercept": float(a)}


def summarize(y, p) -> Dict[str, float]:
    out = {"AUROC": auroc(y, p), "AUPRC": auprc(y, p), "Brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
           "ECE10": ece(y, p)}
    out.update(calibration_slope_intercept(y, p))
    return out


def net_benefit(y, p, thresholds: Sequence[float]) -> np.ndarray:
    n = len(y)
    nb = []
    for t in thresholds:
        pred = p >= t
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        nb.append(tp / n - fp / n * (t / (1 - t)))
    return np.array(nb)


def treat_all_net_benefit(y, thresholds: Sequence[float]) -> np.ndarray:
    prev = float(np.mean(y))
    return np.array([prev - (1 - prev) * t / (1 - t) for t in thresholds])


# ---------------------------------------------------------------------------------------------------
# resident-clustered bootstrap (weighted, tie-aware AUROC)
# ---------------------------------------------------------------------------------------------------
def _weighted_auc(y: np.ndarray, inv: np.ndarray, n_groups: int, W: np.ndarray) -> np.ndarray:
    """W: (B, N) integer resample weights. `inv`: rank-group index of each score (ascending, ties share an index)."""
    out = np.empty(W.shape[0])
    for b in range(W.shape[0]):
        wp = np.bincount(inv, weights=W[b] * y, minlength=n_groups)
        wn = np.bincount(inv, weights=W[b] * (1 - y), minlength=n_groups)
        cum_neg = np.cumsum(wn) - wn
        num = np.sum(wp * (cum_neg + 0.5 * wn))
        den = wp.sum() * wn.sum()
        out[b] = num / den if den > 0 else np.nan
    return out


def cluster_bootstrap_weights(groups: np.ndarray, B: int, seed: int) -> np.ndarray:
    uniq, gidx = np.unique(groups, return_inverse=True)
    rng = np.random.RandomState(seed)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=B)
    return counts[:, gidx].astype(np.float64)


def bootstrap_auroc_samples(y: np.ndarray, p: np.ndarray, W: np.ndarray) -> np.ndarray:
    _, inv = np.unique(p, return_inverse=True)
    return _weighted_auc(y.astype(float), inv, inv.max() + 1, W)


def ci_from_samples(s: np.ndarray, alpha: float = 0.05) -> Sequence[float]:
    s = s[np.isfinite(s)]
    return float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))


def paired_delta_stats(y: np.ndarray, p_a: np.ndarray, p_ref: np.ndarray, W: np.ndarray) -> Dict[str, float]:
    """AUROC(a) - AUROC(ref): point estimate, 95% cluster-bootstrap CI and two-sided bootstrap p-value."""
    d_hat = auroc(y, p_a) - auroc(y, p_ref)
    ds = bootstrap_auroc_samples(y, p_a, W) - bootstrap_auroc_samples(y, p_ref, W)
    ds = ds[np.isfinite(ds)]
    lo, hi = ci_from_samples(ds)
    p = 2 * min(np.mean(ds <= 0), np.mean(ds >= 0)) if len(ds) else float("nan")
    return {"dAUROC": float(d_hat), "dAUROC_lo": lo, "dAUROC_hi": hi, "p_boot": float(min(max(p, 1.0 / (len(ds) + 1)), 1.0))}


def holm_adjust(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


# ---------------------------------------------------------------------------------------------------
# matched-evaluation helpers
# ---------------------------------------------------------------------------------------------------
def _event_logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_logloss_delta(y: np.ndarray, p_a: np.ndarray, p_ref: np.ndarray, W: np.ndarray) -> Dict[str, float]:
    """Mean per-event log-loss IMPROVEMENT of `a` over `ref` (positive = a better), 95% resident-cluster bootstrap CI and
    two-sided bootstrap p-value. Proper scoring rule: more sensitive than AUROC and it rewards correct calibration."""
    d = _event_logloss(y, p_ref) - _event_logloss(y, p_a)
    est = float(d.mean())
    boot = (W @ d) / W.sum(axis=1)
    lo, hi = ci_from_samples(boot)
    p = 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))
    return {"dLogLoss": est, "dLogLoss_lo": lo, "dLogLoss_hi": hi, "p_logloss": float(min(max(p, 1.0 / (len(boot) + 1)), 1.0))}


def per_fold_auroc(y: np.ndarray, p: np.ndarray, fold: np.ndarray) -> np.ndarray:
    out = []
    for k in np.unique(fold):
        m = fold == k
        out.append(auroc(y[m], p[m]) if len(np.unique(y[m])) == 2 and m.sum() >= 5 else np.nan)
    return np.array(out, dtype=float)


# ---------------------------------------------------------------------------------------------------
# facility-level inference (v9re): with few facilities the unit of generalisation is the facility, not the resident
# ---------------------------------------------------------------------------------------------------
def cluster_bootstrap_weights_2stage(facility: np.ndarray, resident: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Two-stage cluster bootstrap: draw facilities with replacement, then residents with replacement WITHIN each drawn facility copy.
    Event weight = (times the facility was drawn) x (times its resident was drawn within that facility). Returns (B, N) float weights."""
    facility, resident = np.asarray(facility).astype(str), np.asarray(resident).astype(str)
    fu, fidx = np.unique(facility, return_inverse=True)
    rng = np.random.RandomState(seed)
    # residents per facility (a resident seen in several facilities is a separate cluster per facility)
    key = pd_key(fidx, resident)
    ku, kidx = np.unique(key, return_inverse=True)
    k_fac = np.array([int(k.split("|", 1)[0]) for k in ku])
    members = [np.where(k_fac == j)[0] for j in range(len(fu))]
    W = np.zeros((B, len(facility)))
    for b in range(B):
        fcount = rng.multinomial(len(fu), np.full(len(fu), 1.0 / len(fu)))
        rc = np.zeros(len(ku))
        for j in np.where(fcount > 0)[0]:
            m = members[j]
            if len(m) == 0:
                continue
            # each of the fcount[j] copies of facility j resamples its residents independently
            rc[m] += rng.multinomial(len(m), np.full(len(m), 1.0 / len(m)), size=int(fcount[j])).sum(0)
        W[b] = rc[kidx]
    return W


def pd_key(fidx: np.ndarray, resident: np.ndarray) -> np.ndarray:
    return np.array([f"{f}|{r}" for f, r in zip(fidx, resident)])


def _hanley_se(auc: float, n1: int, n0: int) -> float:
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0)
    return float(np.sqrt(max(var, 1e-12)))


def facility_meta_auroc(y: np.ndarray, p: np.ndarray, facility: np.ndarray, min_events: int = 10, min_class: int = 3) -> Dict[str, float]:
    """Per-facility AUROC pooled by DerSimonian-Laird random effects: the expected AUROC of the model at a NEW facility, with I^2 for heterogeneity.
    Unlike the pooled AUROC it does not reward ranking facilities against each other (between-site base rates)."""
    y, p, facility = np.asarray(y).astype(int), np.asarray(p, float), np.asarray(facility).astype(str)
    est, se = [], []
    for f in np.unique(facility):
        m = facility == f
        n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
        if m.sum() < min_events or n1 < min_class or n0 < min_class:
            continue
        a = float(auroc(y[m], p[m]))
        est.append(a)
        se.append(_hanley_se(min(max(a, 0.01), 0.99), n1, n0))
    k = len(est)
    if k < 2:
        return {"AUROC_fac_pooled": float("nan"), "AUROC_fac_lo": float("nan"), "AUROC_fac_hi": float("nan"), "AUROC_fac_I2": float("nan"), "AUROC_fac_k": k}
    est, se = np.array(est), np.array(se)
    w = 1 / se ** 2
    mu_fe = np.sum(w * est) / w.sum()
    Q = float(np.sum(w * (est - mu_fe) ** 2))
    c = w.sum() - np.sum(w ** 2) / w.sum()
    tau2 = max((Q - (k - 1)) / c, 0.0)
    ws = 1 / (se ** 2 + tau2)
    mu = float(np.sum(ws * est) / ws.sum())
    s = float(np.sqrt(1 / ws.sum()))
    i2 = max((Q - (k - 1)) / Q, 0.0) if Q > 0 else 0.0
    return {"AUROC_fac_pooled": mu, "AUROC_fac_lo": mu - 1.96 * s, "AUROC_fac_hi": mu + 1.96 * s, "AUROC_fac_I2": float(i2), "AUROC_fac_k": k}


def facility_calibration(y: np.ndarray, p: np.ndarray, facility: np.ndarray, min_events: int = 10) -> Dict[str, float]:
    """Calibration-in-the-large by facility: mean(p) - mean(y). SD across facilities = how much a NEW site's base rate is mis-predicted."""
    y, p, facility = np.asarray(y, float), np.asarray(p, float), np.asarray(facility).astype(str)
    d = [float(p[facility == f].mean() - y[facility == f].mean()) for f in np.unique(facility) if (facility == f).sum() >= min_events]
    if not d:
        return {"CITL_fac_sd": float("nan"), "CITL_fac_mae": float("nan")}
    d = np.array(d)
    return {"CITL_fac_sd": float(np.std(d, ddof=1)) if len(d) > 1 else float("nan"), "CITL_fac_mae": float(np.mean(np.abs(d)))}
