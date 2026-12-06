"""
Random-effects (RE) learners.  Model for every arm:      logit P(y_i = 1) = f(x_i) + u_facility(i) + v_resident(i),      u ~ N(0, tau_f^2),  v ~ N(0, tau_r^2)

  MixedLR      f linear.  Penalised-logistic GLMM (MAP / Laplace mode): group indicator columns scaled by tau/sqrt(C) give each RE level its own prior
               variance inside an ordinary sklearn LogisticRegression (a column scaled by s has prior variance C*s^2).
  BackfitTrees f = ExtraTrees (PQL working response) or XGBoost (base_margin offset).  Back-fitting (GMERT / GPBoost style):
                   repeat T times:  cross-fitted fixed margins m  ->  BLUPs (u, v) from an offset-logistic ridge given m  ->  refit f with the BLUPs as offset.
               Cross-fitting (inner folds grouped like the outer task) is essential: in-sample trees absorb the group effects and the RE collapses to 0.
  GPBoostRE    f = boosted trees, RE estimated by the Laplace-approximated marginal likelihood (GPBoost: tree boosting + grouped random effects).

Common interface
  fit(X, y, gd, g_inner)                    gd = GroupData (facility, resident) of the training events; g_inner = grouping for inner CV
  fixed_logit(X)                            f(x) only (conditional scale, NO random effects)
  blup(gd) -> (offset, fac_known, res_known)   BLUP for groups seen in training, 0 for unseen groups
  cond_logit(X, gd)                         f(x) + BLUPs of known groups
Prediction for a NEW group uses RE = 0.  The extra uncertainty is handled either by the analytic logistic-normal attenuation (MixedLR / nets) or by Platt
scaling fitted on out-of-fold logits whose held-out groups are unseen (trees, GPBoost), which learns the same attenuation empirically.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .groups import GroupData

LOGIT_C2 = (16.0 * np.sqrt(3.0) / (15.0 * np.pi)) ** 2          # 0.346: logit(P_marg) ~= logit(P_cond) / sqrt(1 + c2 * tau^2)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def grouped_folds(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int):
    n_groups = len(np.unique(groups))
    n_splits = int(max(2, min(n_splits, n_groups)))
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros((len(y), 1)), y, groups))


# ------------------------------------------------------------------------------------------------------------------------------------
# group index
# ------------------------------------------------------------------------------------------------------------------------------------
class GroupIndex:
    """Integer codes of the facility / resident levels seen in TRAINING; unseen levels encode to -1."""

    def fit(self, gd: GroupData) -> "GroupIndex":
        self.fac_levels, fi = np.unique(np.asarray(gd.fac).astype(str), return_inverse=True)
        self.res_levels, ri = np.unique(np.asarray(gd.res).astype(str), return_inverse=True)
        self._fmap = {k: i for i, k in enumerate(self.fac_levels)}
        self._rmap = {k: i for i, k in enumerate(self.res_levels)}
        self.fi_train, self.ri_train = fi, ri
        return self

    @property
    def nf(self) -> int:
        return len(self.fac_levels)

    @property
    def nr(self) -> int:
        return len(self.res_levels)

    def encode(self, gd: GroupData) -> Tuple[np.ndarray, np.ndarray]:
        fi = np.array([self._fmap.get(str(k), -1) for k in gd.fac], dtype=int)
        ri = np.array([self._rmap.get(str(k), -1) for k in gd.res], dtype=int)
        return fi, ri


def _indicator(codes: np.ndarray, n_levels: int, scale: float = 1.0) -> sp.csr_matrix:
    ok = codes >= 0
    rows = np.where(ok)[0]
    return sp.csr_matrix((np.full(len(rows), scale), (rows, codes[ok])), shape=(len(codes), n_levels))


def fit_offset_blup(offset: np.ndarray, y: np.ndarray, fi: np.ndarray, ri: np.ndarray, nf: int, nr: int, tau_f: float, tau_r: float,
                    n_iter: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Posterior mode (BLUP) of u, v in  logit p = offset + u[fi] + v[ri]  with N(0, tau^2) priors (Newton / IRLS). Level with tau = 0 is switched off."""
    uf = nf if tau_f > 0 else 0
    ur = nr if tau_r > 0 else 0
    if uf + ur == 0:
        return np.zeros(nf), np.zeros(nr)
    blocks, prec = [], []
    if uf:
        blocks.append(_indicator(fi, nf)); prec.append(np.full(nf, 1.0 / tau_f ** 2))
    if ur:
        blocks.append(_indicator(ri, nr)); prec.append(np.full(nr, 1.0 / tau_r ** 2))
    Z = sp.hstack(blocks).tocsr()
    P = np.concatenate(prec)
    w = np.zeros(Z.shape[1])
    for _ in range(n_iter):
        p = sigmoid(offset + Z @ w)
        W = np.clip(p * (1 - p), 1e-4, None)
        g = Z.T @ (y - p) - P * w
        H = (Z.T @ sp.diags(W) @ Z + sp.diags(P)).tocsc()
        step = spla.spsolve(H, g)
        w = w + step
        if np.max(np.abs(step)) < 1e-6:
            break
    u = w[:uf] if uf else np.zeros(nf)
    v = w[uf:] if ur else np.zeros(nr)
    return (u if uf else np.zeros(nf)), (v if ur else np.zeros(nr))


def _blup_offset(u, v, fi, ri) -> np.ndarray:
    off = np.zeros(len(fi))
    if len(u):
        m = fi >= 0
        off[m] += u[fi[m]]
    if len(v):
        m = ri >= 0
        off[m] += v[ri[m]]
    return off


# ------------------------------------------------------------------------------------------------------------------------------------
# base class
# ------------------------------------------------------------------------------------------------------------------------------------
class _REBase:
    tau_f: float = 0.0
    tau_r: float = 0.0

    def blup(self, gd: Optional[GroupData]):
        n = len(gd) if gd is not None else 0
        if gd is None or not hasattr(self, "gi_"):
            return np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
        fi, ri = self.gi_.encode(gd)
        off = _blup_offset(self.u_, self.v_, fi, ri)
        return off, (fi >= 0) & (self.tau_f > 0), (ri >= 0) & (self.tau_r > 0)

    def cond_logit(self, X, gd: Optional[GroupData]) -> np.ndarray:
        f = self.fixed_logit(X)
        return f if gd is None else f + self.blup(gd)[0]

    def unknown_variance(self, gd: Optional[GroupData]) -> np.ndarray:
        """Variance of the random effects that are NOT known for each row (drives the logistic-normal attenuation)."""
        n = len(gd) if gd is not None else 0
        if gd is None:
            return np.zeros(n)
        _, fk, rk = self.blup(gd)
        return (self.tau_f ** 2) * (~fk) + (self.tau_r ** 2) * (~rk)

    def attenuation(self, gd: Optional[GroupData]):
        if gd is None:
            return 1.0
        return 1.0 / np.sqrt(1.0 + LOGIT_C2 * self.unknown_variance(gd))


# ------------------------------------------------------------------------------------------------------------------------------------
# 1. penalised-logistic GLMM
# ------------------------------------------------------------------------------------------------------------------------------------
class MixedLR(_REBase):
    """argmin  sum_i logloss_i + ||beta||^2/(2C) + ||u||^2/(2 tau_f^2) + ||v||^2/(2 tau_r^2).   tau = 0 switches a level off (-> v9's LR)."""

    def __init__(self, C: float = 0.1, tau_f: float = 0.0, tau_r: float = 0.0, max_iter: int = 3000):
        self.C, self.tau_f, self.tau_r, self.max_iter = float(C), float(tau_f), float(tau_r), max_iter

    def fit(self, X, y, gd: Optional[GroupData] = None, g_inner=None) -> "MixedLR":
        X = np.asarray(X, float)
        y = np.asarray(y).astype(int)
        p = X.shape[1]
        self.prior_ = float(logit(np.array([y.mean()]))[0])
        use_f, use_r = self.tau_f > 0 and gd is not None, self.tau_r > 0 and gd is not None
        if not use_f:
            self.tau_f = 0.0
        if not use_r:
            self.tau_r = 0.0
        self.u_, self.v_ = np.zeros(0), np.zeros(0)
        if len(np.unique(y)) < 2:
            self.m_, self.beta_, self.b0_ = None, np.zeros(p), self.prior_
            if gd is not None:
                self.gi_ = GroupIndex().fit(gd)
                self.u_, self.v_ = np.zeros(self.gi_.nf), np.zeros(self.gi_.nr)
            return self
        blocks = [sp.csr_matrix(X)]
        if gd is not None:
            self.gi_ = GroupIndex().fit(gd)
            if use_f:
                blocks.append(_indicator(self.gi_.fi_train, self.gi_.nf, self.tau_f / np.sqrt(self.C)))
            if use_r:
                blocks.append(_indicator(self.gi_.ri_train, self.gi_.nr, self.tau_r / np.sqrt(self.C)))
        Z = sp.hstack(blocks).tocsr()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m_ = LogisticRegression(C=self.C, max_iter=self.max_iter).fit(Z, y)
        w = self.m_.coef_.ravel()
        self.beta_, self.b0_ = w[:p], float(self.m_.intercept_[0])
        k = p
        if gd is not None:
            nf, nr = self.gi_.nf, self.gi_.nr
            self.u_ = w[k:k + nf] * (self.tau_f / np.sqrt(self.C)) if use_f else np.zeros(nf)
            k += nf if use_f else 0
            self.v_ = w[k:k + nr] * (self.tau_r / np.sqrt(self.C)) if use_r else np.zeros(nr)
        return self

    def fixed_logit(self, X) -> np.ndarray:
        return np.asarray(X, float) @ self.beta_ + self.b0_

    def logit(self, X, gd: Optional[GroupData] = None) -> np.ndarray:
        """Final-scale logit for evaluation: conditional logit (fixed + known BLUPs) x logistic-normal attenuation for the unknown levels."""
        return self.cond_logit(X, gd) * self.attenuation(gd)

    def proba(self, X, gd=None) -> np.ndarray:
        return sigmoid(self.logit(X, gd))

    def realised_sd(self) -> Dict[str, float]:
        return {"u_rms": float(np.sqrt(np.mean(self.u_ ** 2))) if len(self.u_) else 0.0, "v_rms": float(np.sqrt(np.mean(self.v_ ** 2))) if len(self.v_) else 0.0}


def _logloss_sum(y, z) -> float:
    p = np.clip(sigmoid(z), 1e-6, 1 - 1e-6)
    return float(-np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def tune_C(X, y, gd, g_inner, tau_f, tau_r, c_grid: Sequence[float], seed: int, folds: int = 3) -> float:
    spl = grouped_folds(y, g_inner, folds, seed)
    best = (np.inf, c_grid[0])
    for C in c_grid:
        ll = 0.0
        for a, b in spl:
            m = MixedLR(C=C, tau_f=tau_f, tau_r=tau_r).fit(X[a], y[a], gd.take(a) if gd is not None else None)
            ll += _logloss_sum(y[b], m.logit(X[b], gd.take(b) if gd is not None else None))
        if ll < best[0]:
            best = (ll, C)
    return float(best[1])


def em_variance_components(X, y, gd: GroupData, C: float, levels: Sequence[str], n_iter: int = 10, tau0: float = 0.5, tau_max: float = 3.0,
                           tau_min: float = 0.05) -> Dict[str, float]:
    """Empirical-Bayes (Laplace-EM) estimate of tau_f, tau_r:  tau_k^2 <- mean_j( u_j^2 + 1/H_jj ),  H_jj = sum_{i in j} p_i(1-p_i) + 1/tau_k^2.
    Stable with few clusters (does not depend on a noisy grouped-CV comparison); levels estimated below tau_min are switched off."""
    X = np.asarray(X, float)
    y = np.asarray(y).astype(int)
    tf = tau0 if "facility" in levels else 0.0
    tr = tau0 if "resident" in levels else 0.0
    for _ in range(n_iter):
        m = MixedLR(C=C, tau_f=tf, tau_r=tr).fit(X, y, gd)
        if m.m_ is None:
            break
        p = sigmoid(m.cond_logit(X, gd))
        W = np.clip(p * (1 - p), 1e-4, None)
        new_f, new_r = tf, tr
        if tf > 0 and len(m.u_):
            H = np.bincount(m.gi_.fi_train, weights=W, minlength=m.gi_.nf) + 1.0 / tf ** 2
            new_f = float(np.sqrt(np.mean(m.u_ ** 2 + 1.0 / H)))
        if tr > 0 and len(m.v_):
            H = np.bincount(m.gi_.ri_train, weights=W, minlength=m.gi_.nr) + 1.0 / tr ** 2
            new_r = float(np.sqrt(np.mean(m.v_ ** 2 + 1.0 / H)))
        new_f, new_r = min(new_f, tau_max), min(new_r, tau_max)
        done = abs(new_f - tf) < 1e-3 and abs(new_r - tr) < 1e-3
        tf, tr = new_f, new_r
        if done:
            break
    return {"tau_f": float(tf) if tf >= tau_min else 0.0, "tau_r": float(tr) if tr >= tau_min else 0.0}


def estimate_variance_components(X, y, gd: GroupData, g_inner, c_grid: Sequence[float], tau_grid: Sequence[float], levels: Sequence[str],
                                 seed: int, folds: int = 3, method: str = "em") -> Dict[str, float]:
    """Choose (C, tau_f, tau_r) of the structured model by inner CV log-loss, where held-out folds are grouped like the OUTER task
    (random effects of held-out groups = 0, with attenuation).  The result is reused by every arm of the fold, so arms share one RE prior."""
    y = np.asarray(y).astype(int)
    spl = grouped_folds(y, g_inner, folds, seed)
    C0 = tune_C(X, y, None, g_inner, 0.0, 0.0, c_grid, seed, folds)             # C from the plain model first (cheap), then the taus
    if method == "em":
        out = em_variance_components(X, y, gd, C0, levels)
        return {"C": C0, **out, "inner_logloss": float("nan"), "method": "em"}
    tf_grid = tuple(tau_grid) if "facility" in levels else (0.0,)
    tr_grid = tuple(tau_grid) if "resident" in levels else (0.0,)
    best = (np.inf, 0.0, 0.0)
    for tf in tf_grid:
        for tr in tr_grid:
            ll = 0.0
            for a, b in spl:
                m = MixedLR(C=C0, tau_f=tf, tau_r=tr).fit(X[a], y[a], gd.take(a))
                ll += _logloss_sum(y[b], m.logit(X[b], gd.take(b)))
            if ll < best[0] - 1e-9:                      # strict improvement: ties keep the smaller (earlier) tau
                best = (ll, tf, tr)
    return {"C": C0, "tau_f": float(best[1]), "tau_r": float(best[2]), "inner_logloss": best[0] / len(y), "method": "cv"}


# ------------------------------------------------------------------------------------------------------------------------------------
# 2. back-fitted trees
# ------------------------------------------------------------------------------------------------------------------------------------
class BackfitTrees(_REBase):
    """kind = 'ET' (working-response regression forest) or 'XGB' (base_margin offset). Hyper-parameters `params` come from the plain inner-CV grid."""

    def __init__(self, kind: str, params: Dict[str, Any], tau_f: float, tau_r: float, make_model, n_iter: int = 3, seed: int = 42, inner_folds: int = 3):
        self.kind, self.params, self.tau_f, self.tau_r = kind, params, float(tau_f), float(tau_r)
        self._make, self.n_iter, self.seed, self.inner_folds = make_model, n_iter, seed, inner_folds

    # -- one fixed-part fit on rows `idx` with offset b and previous margins m_prev -----------------------------------------------------
    def _fit_fixed(self, X, y, b, m_prev):
        if len(np.unique(y)) < 2:
            return ("const", float(logit(np.array([y.mean()]))[0]))
        if self.kind == "XGB":
            mdl = self._make(self.params)
            mdl.fit(X, y, base_margin=b)
            return ("xgb", mdl)
        p = sigmoid(m_prev + b)
        W = np.clip(p * (1 - p), 0.05, 0.25)
        z = np.clip(m_prev + (y - p) / W, -8, 8)
        mdl = self._make(self.params)
        mdl.fit(X, z, sample_weight=W)
        return ("et", mdl)

    @staticmethod
    def _margin(fitted, X) -> np.ndarray:
        kind, mdl = fitted
        if kind == "const":
            return np.full(len(X), mdl)
        if kind == "xgb":
            return np.asarray(mdl.predict(X, output_margin=True, base_margin=np.zeros(len(X))), float)
        return np.clip(mdl.predict(X), -6, 6)

    def fit(self, X, y, gd: Optional[GroupData] = None, g_inner=None) -> "BackfitTrees":
        X = np.asarray(X, np.float32)
        y = np.asarray(y).astype(int)
        n = len(y)
        self.prior_ = float(logit(np.array([y.mean()]))[0])
        use_re = gd is not None and (self.tau_f > 0 or self.tau_r > 0)
        if gd is not None:
            self.gi_ = GroupIndex().fit(gd)
            fi, ri = self.gi_.fi_train, self.gi_.ri_train
            nf, nr = self.gi_.nf, self.gi_.nr
        folds = grouped_folds(y, g_inner if g_inner is not None else np.arange(n), self.inner_folds, self.seed + 3)
        b = np.zeros(n)
        m_cf = np.full(n, self.prior_)
        self.u_, self.v_ = (np.zeros(nf), np.zeros(nr)) if gd is not None else (np.zeros(0), np.zeros(0))
        iters = self.n_iter if use_re else 1
        for _ in range(iters):
            m_new = np.zeros(n)
            for a, v in folds:
                fitted = self._fit_fixed(X[a], y[a], b[a], m_cf[a])
                m_new[v] = self._margin(fitted, X[v])
            m_cf = m_new
            if use_re:
                self.u_, self.v_ = fit_offset_blup(m_cf, y, fi, ri, nf, nr, self.tau_f, self.tau_r)
                b = _blup_offset(self.u_, self.v_, fi, ri)
        self.model_ = self._fit_fixed(X, y, b, m_cf)
        self.fixed_oof_, self.blup_train_ = m_cf, b
        return self

    def fixed_logit(self, X) -> np.ndarray:
        return self._margin(self.model_, np.asarray(X, np.float32))


# ------------------------------------------------------------------------------------------------------------------------------------
# 3. GPBoost
# ------------------------------------------------------------------------------------------------------------------------------------
GPB_GRID = [dict(max_depth=d, num_leaves=2 ** d) for d in (2, 3, 4)]


class GPBoostRE(_REBase):
    """Tree boosting with grouped random effects (gpboost). Variance components are ML estimates (Laplace); rounds / depth chosen by inner grouped CV.
    Unseen groups: random-effect mean 0 (gpboost predicts zero for new levels), exactly like the other learners."""

    def __init__(self, levels: Sequence[str] = ("facility", "resident"), seed: int = 42, max_rounds: int = 300, learning_rate: float = 0.05,
                 grid: Optional[List[Dict[str, Any]]] = None, tune: bool = True, inner_folds: int = 3, n_jobs: int = 4):
        self.levels, self.seed, self.max_rounds, self.lr = tuple(levels), seed, max_rounds, learning_rate
        self.grid, self.tune, self.inner_folds, self.n_jobs = grid or GPB_GRID, tune, inner_folds, n_jobs
        self.tau_f = self.tau_r = 0.0

    def _G(self, gd: GroupData) -> np.ndarray:
        cols = []
        if "facility" in self.levels:
            cols.append(np.asarray(gd.fac).astype(str))
        if "resident" in self.levels:
            cols.append(np.asarray(gd.res).astype(str))
        return np.column_stack(cols)

    def _params(self, g: Dict[str, Any]) -> Dict[str, Any]:
        return dict(learning_rate=self.lr, min_data_in_leaf=20, lambda_l2=5.0, verbose=-1, feature_fraction=0.8, num_threads=self.n_jobs, seed=self.seed, **g)

    def fit(self, X, y, gd: GroupData, g_inner=None) -> "GPBoostRE":
        """`tune=False` uses grid[0] and `max_rounds` as the fixed number of rounds (inner-fold refits)."""
        import gpboost as gpb

        X = np.asarray(X, np.float64)
        y = np.asarray(y).astype(float)
        n = len(y)
        self.prior_ = float(logit(np.array([y.mean()]))[0])
        self.const_ = len(np.unique(y)) < 2
        self.gi_ = GroupIndex().fit(gd)                      # only used for the known / unknown bookkeeping
        self.u_, self.v_ = np.zeros(self.gi_.nf), np.zeros(self.gi_.nr)
        if self.const_:
            return self
        G = self._G(gd)
        best = (np.inf, self.grid[0], self.max_rounds if not self.tune else 100)
        grid = self.grid if self.tune else []
        spl = grouped_folds(y.astype(int), g_inner if g_inner is not None else np.arange(n), self.inner_folds, self.seed + 3) if self.tune else None
        for g in grid:
            gp = gpb.GPModel(group_data=G, likelihood="bernoulli_logit")
            try:
                cv = gpb.cv(params=self._params(g), train_set=gpb.Dataset(X, y), gp_model=gp, num_boost_round=self.max_rounds, folds=spl,
                            metric="binary_logloss", early_stopping_rounds=15, use_gp_model_for_validation=True, verbose_eval=False, seed=self.seed)
                key = next(k for k in cv if k.endswith("-mean"))
                curve = np.asarray(cv[key], float)
                i = int(np.argmin(curve))
                score, rounds = float(curve[i]), i + 1
            except Exception as e:                          # degenerate inner folds etc.
                score, rounds = np.inf, 100
            if score < best[0]:
                best = (score, g, rounds)
        _, self.g_, self.rounds_ = best
        self.gp_ = gpb.GPModel(group_data=G, likelihood="bernoulli_logit")
        self.bst_ = gpb.train(params=self._params(self.g_), train_set=gpb.Dataset(X, y), gp_model=self.gp_, num_boost_round=int(self.rounds_))
        cp = np.asarray(self.gp_.get_cov_pars()).ravel()
        k = 0
        if "facility" in self.levels:
            self.tau_f = float(np.sqrt(max(cp[k], 0.0))); k += 1
        if "resident" in self.levels:
            self.tau_r = float(np.sqrt(max(cp[k], 0.0)))
        return self

    def _pred(self, X, gd: Optional[GroupData]):
        X = np.asarray(X, np.float64)
        if self.const_:
            return np.full(len(X), self.prior_), np.zeros(len(X))
        out = self.bst_.predict(data=X, group_data_pred=self._G(gd), pred_latent=True)
        return np.asarray(out["fixed_effect"], float), np.asarray(out["random_effect_mean"], float)

    def fixed_logit(self, X) -> np.ndarray:
        if self.const_:
            return np.full(len(X), self.prior_)
        # fixed effect does not depend on the groups; pass dummy unseen groups
        n = len(X)
        dummy = GroupData(np.array(["__unseen__"] * n, dtype=object), np.array(["__unseen__"] * n, dtype=object))
        return self._pred(X, dummy)[0]

    def cond_logit(self, X, gd: Optional[GroupData]) -> np.ndarray:
        f, re = self._pred(X, gd)
        return f + re

    def blup(self, gd: Optional[GroupData]):
        n = len(gd) if gd is not None else 0
        if gd is None or self.const_:
            return np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
        fk = np.isin(np.asarray(gd.fac).astype(str), self.gi_.fac_levels) & ("facility" in self.levels)
        rk = np.isin(np.asarray(gd.res).astype(str), self.gi_.res_levels) & ("resident" in self.levels)
        return np.zeros(n), fk, rk                           # (offset not separable from fixed; use cond_logit)
