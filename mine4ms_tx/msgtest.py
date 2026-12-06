"""
Incremental-value test of the care-team messages (pre-specified plan: docs/MESSAGE_VALUE_TEST_PLAN.md, dated 2026-11-17).

For each message window w (primary 7 days + every `window_compare` entry, all reported):
  cohort      events with >= 1 linked message from T0 - w days to the day before the transfer day
  base score  cross-fitted conditional logit (fixed part + facility effect) of the logistic GLMM on structured fields + survey-note features
              (note-vector PCA + 4M concepts from the NOTES only), fitted on ALL events with 5 resident-grouped folds, so no event is scored
              by a model that saw it; tau from the structured GLMM on all events
  base model  logit P(y) = a + b * base_score
  full model  base model + 11 message features (standardised within the cohort):
                msg_4M_<M>       confidence-weighted count of AFFIRMED 4M concepts in the messages, per M (4)
                msg_process_<p>  max sentence similarity of the messages to each of the 7 process concepts (v11 process view) (7)
  primary     joint Wald test of the 11 message coefficients, cluster-robust covariance (clusters = residents), df = 11; nominal p
  secondary   per-feature odds ratio per 1 SD, 95% CI and p (cluster-robust); likelihood-ratio test (naive, ignores clustering) as a check
Plain (unpenalised) maximum likelihood (Newton with step-halving); a tiny ridge (1e-6) is used only if the information matrix is singular or the
outcome is quasi-separated, and both are reported.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

M_NAMES = ["what_matters", "medication", "mentation", "mobility"]


# ------------------------------------------------------------------------------------------------------ logistic regression + sandwich
def _loglik(X, y, b, ridge=0.0) -> float:
    eta = X @ b
    return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * ridge * b @ b)      # numerically stable, no clipping


def fit_logistic(X: np.ndarray, y: np.ndarray, ridge: float = 0.0, max_iter: int = 200) -> Dict[str, Any]:
    """Newton-Raphson ML logistic regression with step-halving (the log-likelihood never decreases). X includes the intercept column."""
    n, p = X.shape
    b = np.zeros(p)
    ll = _loglik(X, y, b, ridge)
    conv = False
    for _ in range(max_iter):
        mu = 1 / (1 + np.exp(-np.clip(X @ b, -500, 500)))
        g = X.T @ (y - mu) - ridge * b
        H = (X * (mu * (1 - mu))[:, None]).T @ X + ridge * np.eye(p)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        while t > 1e-10:
            nb = b + t * step
            nll = _loglik(X, y, nb, ridge)
            if nll >= ll - 1e-12:
                break
            t /= 2
        b, gain = nb, nll - ll
        ll = nll
        if abs(gain) < 1e-10 and np.max(np.abs(t * step)) < 1e-6:
            conv = True
            break
    mu = 1 / (1 + np.exp(-np.clip(X @ b, -500, 500)))
    H = (X * (mu * (1 - mu))[:, None]).T @ X + ridge * np.eye(p)
    sep = bool(np.mean((mu < 1e-6) | (mu > 1 - 1e-6)) > 0.05)            # quasi-separation: ML estimates are unreliable
    return {"beta": b, "mu": mu, "H": H, "loglik": _loglik(X, y, b, 0.0), "converged": conv, "ridge": ridge, "separation": sep}


def fit_logistic_safe(X, y) -> Dict[str, Any]:
    r = fit_logistic(X, y)
    if (not r["converged"]) or not np.all(np.isfinite(r["beta"])) or np.linalg.cond(r["H"]) > 1e12 or r["separation"]:
        r = fit_logistic(X, y, ridge=1e-6)
    return r


def cluster_robust_cov(X: np.ndarray, y: np.ndarray, fit: Dict[str, Any], clusters: np.ndarray) -> np.ndarray:
    """Sandwich covariance with resident clusters and the usual G/(G-1) small-sample factor."""
    Hinv = np.linalg.inv(fit["H"])
    U = X * (y - fit["mu"])[:, None]
    labs, inv = np.unique(clusters, return_inverse=True)
    S = np.zeros((len(labs), X.shape[1]))
    np.add.at(S, inv, U)
    G = len(labs)
    meat = S.T @ S * (G / max(G - 1, 1))
    return Hinv @ meat @ Hinv


# ------------------------------------------------------------------------------------------------------ features
def message_features(hits, event_messages, process_scores: np.ndarray, idx: np.ndarray) -> pd.DataFrame:
    """11 message features for events idx (unstandardised)."""
    out = np.zeros((len(idx), 4))
    for r, i in enumerate(idx):
        for h in hits[i]:
            if h.source == "message" and h.assertion == 0:
                out[r, h.m] += h.conf
    df = pd.DataFrame(out, columns=[f"msg_4M_{m}" for m in M_NAMES])
    from mine4ms11re.process_concepts import PROCESS_IDS

    for k, pid in enumerate(PROCESS_IDS):
        df[f"msg_process_{pid}"] = process_scores[idx, k]
    return df


def process_scores_for(event_messages, store) -> np.ndarray:
    """Max sentence similarity of each event's messages (joined) to the 7 process concepts (v11 process view)."""
    from mine4ms11re.process_concepts import PROCESS_IDS, process_anchor_embeddings, sentence_max_sim

    n = len(event_messages)
    out = np.zeros((n, len(PROCESS_IDS)), np.float32)
    idx = [i for i, ms in enumerate(event_messages) if ms]
    if idx:
        anchors = process_anchor_embeddings(store)
        out[idx] = sentence_max_sim([" ".join(m["text"] for m in event_messages[i]) for i in idx], store, anchors)
    return out


# ------------------------------------------------------------------------------------------------------ test
def incremental_value_test(y: np.ndarray, base_score: np.ndarray, F: pd.DataFrame, clusters: np.ndarray) -> Tuple[Dict[str, Any], pd.DataFrame]:
    y = np.asarray(y, float)
    keep_cols = [c for c in F.columns if F[c].std() > 1e-9]                  # a feature constant in the cohort cannot be tested
    Z = (F[keep_cols] - F[keep_cols].mean()) / F[keep_cols].std()
    X0 = np.column_stack([np.ones(len(y)), base_score])
    X1 = np.column_stack([X0, Z.to_numpy()])
    f0, f1 = fit_logistic_safe(X0, y), fit_logistic_safe(X1, y)
    V = cluster_robust_cov(X1, y, f1, clusters)
    k = len(keep_cols)
    b = f1["beta"][2:]
    Vm = V[2:, 2:]
    wald = float(b @ np.linalg.pinv(Vm) @ b)
    lr = 2 * (f1["loglik"] - f0["loglik"])
    se = np.sqrt(np.diag(Vm))
    z = b / se
    feats = pd.DataFrame({"feature": keep_cols, "beta_per_SD": b, "OR_per_SD": np.exp(b), "OR_lo": np.exp(b - 1.96 * se), "OR_hi": np.exp(b + 1.96 * se),
                          "p": 2 * stats.norm.sf(np.abs(z)), "cohort_mean_raw": F[keep_cols].mean().to_numpy()})
    summ = {"n_events": int(len(y)), "n_avoidable": int(y.sum()), "n_residents": int(len(np.unique(clusters))), "df": k,
            "features_dropped_constant": [c for c in F.columns if c not in keep_cols],
            "wald_chi2": wald, "p_joint_wald_cluster_robust": float(stats.chi2.sf(wald, k)),
            "lr_chi2": float(lr), "p_joint_lr_naive": float(stats.chi2.sf(lr, k)),
            "base_score_OR": float(np.exp(f1["beta"][1])), "converged": bool(f0["converged"] and f1["converged"]), "ridge_used": float(f1["ridge"]),
            "quasi_separation": bool(f0["separation"] or f1["separation"]), "loglik_base": f0["loglik"], "loglik_full": f1["loglik"],
            "events_per_parameter": float(min(y.sum(), len(y) - y.sum()) / (k + 2))}
    if summ["quasi_separation"]:                         # ML estimates and both tests are not interpretable under (quasi-)separation
        summ["p_joint_wald_cluster_robust"] = summ["p_joint_lr_naive"] = float("nan")
        feats["p"] = np.nan
        summ["note"] = "quasi-separation: tests not interpretable"
    elif summ["events_per_parameter"] < 10:
        summ["note"] = "fewer than 10 events per parameter: unstable"
    else:
        summ["note"] = ""
    return summ, feats


def crossfit_base_score(exp, n_folds: int = 5) -> np.ndarray:
    """Cross-fitted conditional logit (fixed + facility BLUP; resident unseen) of the GLMM on structured + survey-note features, ALL events."""
    from mine4ms11re.classifiers import fit_variance_components
    from mine4ms11re.groups import TaskSplitter
    from mine4ms11re.learners import Inputs, Learner
    from mine4ms11re.preprocess import FoldPreprocessor

    from .experiment import text_features

    d, c = exp.d, exp.cfg
    ev = d.event_inputs(c.primary_taxonomy, c.primary_encoder, bool(c.hindsight_mask)).without_messages()
    clf = exp._clf("resident")
    out = np.zeros(d.n)
    for tr, te in GroupKFold(n_splits=n_folds).split(np.zeros(d.n), d.y, d.resident):
        pre = FoldPreprocessor(d.block.columns, seed=int(c.seed))
        pre.fit(d.block.X.iloc[tr], d.y[tr], d.resident[tr])
        X = pre.transform(d.block.X)
        X[tr] = pre.transform(d.block.X.iloc[tr], train=True)
        H, hn = text_features(ev, tr, seed=int(c.seed))
        H = H[:, [j for j, nm in enumerate(hn) if not nm.startswith(("msg_", "has_messages"))]]
        g_in, _lvl = TaskSplitter.inner_groups("new_resident", d.resident, d.facility, tr)
        vc = fit_variance_components(X[tr], d.y[tr], exp.gd.take(tr), g_in, clf)
        m = Learner("lr", clf, use_text=True, re=True).fit(Inputs(X[tr], H[tr]), d.y[tr], g_in, exp.gd.take(tr), (vc["tau_f"], vc["tau_r"]))
        out[te] = m.logit(Inputs(X[te], H[te]), exp.gd.take(te))
    return out
