"""
Tabular classifiers with RANDOM EFFECTS behind one interface:  LR (penalised-logistic GLMM), ET (back-fitted regression forest),
XGB (back-fitted, base_margin offset), GPB (GPBoost: boosting + grouped random effects).

  fit_bundle(kind, X, y, g_inner, cfg, params, want_oof, gd, tau)  ->  Bundle

  g_inner : grouping for ALL inner CV (C, tree grid, back-fitting folds, Platt/out-of-fold logits); chosen to match the OUTER task (groups.TaskSplitter.inner_groups)
  gd      : GroupData (facility, resident) of the training events.  gd=None (or tau=(0,0)) reproduces the v9 models without random effects.
  tau     : (tau_f, tau_r) prior SDs of the facility / resident effects, estimated ONCE per outer fold on the structured model and shared by every arm.

Prediction for each evaluation event uses the BLUP of every group seen in training and 0 for unseen groups.
  LR   : conditional logit x analytic logistic-normal attenuation for the unknown levels
  trees: Platt scaling fitted on cross-fitted training logits (held-out groups unseen, `known_levels` of the task known) -> learns the attenuation
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression

from .groups import GroupData
from .re_models import (BackfitTrees, GPBoostRE, MixedLR, estimate_variance_components, grouped_folds, logit, sigmoid, tune_C)

CLASSIFIER_KINDS = ("LR", "ET", "XGB", "GPB")
C_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
ET_GRID = [dict(min_samples_leaf=l) for l in (3, 8, 20)]
XGB_GRID = [dict(max_depth=d, n_estimators=n) for d in (2, 3, 4) for n in (150, 300)]
TAU_GRID = (0.0, 0.3, 0.6, 1.0, 1.5)


@dataclass
class ClfConfig:
    seed: int = 42
    n_jobs: int = 4
    et_trees: int = 300
    calibrate: bool = True
    calib_folds: int = 3
    oof_folds: int = 5
    tune: str = "none"                       # 'none' | 'small'  (small grid by inner grouped CV for ET / XGB)
    re_levels: Tuple[str, ...] = ("facility", "resident")      # random-effect levels switched on (empty tuple = v9 behaviour)
    known_levels: Tuple[str, ...] = ()       # levels whose BLUP is available at test time for the current task (new_resident: facility)
    tau_grid: Tuple[float, ...] = TAU_GRID
    backfit_iter: int = 3
    tau_method: str = "em"                   # "em" (Laplace-EM empirical Bayes, default) | "cv" (grid by inner grouped CV)
    gpb_max_rounds: int = 300
    c_grid: Tuple[float, ...] = C_GRID        # ridge grid for the logistic arms (chosen by inner CV that is grouped like the outer task)


def _make_model(kind: str, cfg: ClfConfig):
    if kind == "ET":
        return lambda p: ExtraTreesRegressor(n_estimators=cfg.et_trees, min_samples_leaf=p.get("min_samples_leaf", 5), max_features="sqrt",
                                              n_jobs=cfg.n_jobs, random_state=cfg.seed)
    if kind == "XGB":
        from xgboost import XGBClassifier

        return lambda p: XGBClassifier(n_estimators=p.get("n_estimators", 250), max_depth=p.get("max_depth", 3), learning_rate=0.05, subsample=0.8,
                                       colsample_bytree=0.7, min_child_weight=3, reg_lambda=5.0, tree_method="hist", n_jobs=cfg.n_jobs,
                                       random_state=cfg.seed, eval_metric="logloss", verbosity=0)
    raise ValueError(kind)


# plain (RE-free) hyper-parameter search, used only to pick tree settings; the RE machinery then runs with those settings
def _plain_fit(kind, X, y, params, cfg):
    if len(np.unique(y)) < 2:
        return None
    if kind == "ET":
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(n_estimators=cfg.et_trees, min_samples_leaf=params.get("min_samples_leaf", 5), max_features="sqrt", n_jobs=cfg.n_jobs,
                                    random_state=cfg.seed).fit(X, y)
    return _make_model("XGB", cfg)(params).fit(X, y)


def tuned_params(kind: str, X, y, g, cfg: ClfConfig) -> Dict[str, Any]:
    if kind == "LR":
        return {"C": tune_C(np.asarray(X, float), y, None, g, 0.0, 0.0, cfg.c_grid, cfg.seed + 3)}
    if cfg.tune != "small" or kind not in ("ET", "XGB"):
        return {}
    grid = ET_GRID if kind == "ET" else XGB_GRID
    folds = grouped_folds(y, g, 3, cfg.seed + 3)
    losses = []
    for p in grid:
        tot = 0.0
        for a, b in folds:
            m = _plain_fit(kind, X[a], y[a], p, cfg)
            pr = np.full(len(b), y[a].mean()) if m is None else m.predict_proba(X[b])[:, 1]
            pr = np.clip(pr, 1e-6, 1 - 1e-6)
            tot += -np.sum(y[b] * np.log(pr) + (1 - y[b]) * np.log(1 - pr))
        losses.append(tot)
    return dict(grid[int(np.argmin(losses))])


def fit_variance_components(X, y, gd: Optional[GroupData], g_inner, cfg: ClfConfig) -> Dict[str, float]:
    """Per outer fold, on the structured model: C, tau_f, tau_r by inner CV with held-out groups unseen. Returns zeros when RE is off."""
    if gd is None or not cfg.re_levels:
        return {"C": float("nan"), "tau_f": 0.0, "tau_r": 0.0, "inner_logloss": float("nan")}
    return estimate_variance_components(np.asarray(X, float), np.asarray(y).astype(int), gd, g_inner, cfg.c_grid, cfg.tau_grid, cfg.re_levels, cfg.seed + 3, method=cfg.tau_method)


@dataclass
class Bundle:
    kind: str
    model: Any
    params: Dict[str, Any]
    a: float = 1.0                       # Platt slope / intercept (identity for LR)
    b: float = 0.0
    prior_logit: float = 0.0
    constant: bool = False
    fixed_oof: Optional[np.ndarray] = None     # cross-fitted f(x) on the training rows (conditional scale, no random effects)
    blup_train: Optional[np.ndarray] = None    # in-sample BLUP offset of the training rows
    oof_logit: Optional[np.ndarray] = None     # cross-fitted FINAL-scale training logits (held-out groups unseen)
    info: Dict[str, Any] = field(default_factory=dict)

    # -- evaluation-time quantities -----------------------------------------------------------------------------------------------------
    def fixed_logit(self, X) -> np.ndarray:
        if self.constant or self.model is None:
            return np.full(len(X), self.prior_logit)
        return self.model.fixed_logit(X)

    def cond_logit(self, X, gd: Optional[GroupData] = None) -> np.ndarray:
        if self.constant or self.model is None:
            return np.full(len(X), self.prior_logit)
        return self.model.cond_logit(X, gd)

    def logit(self, X, gd: Optional[GroupData] = None) -> np.ndarray:
        if self.constant or self.model is None:
            return np.full(len(X), self.prior_logit)
        if self.kind == "LR":
            return self.model.logit(X, gd)
        return self.a * self.model.cond_logit(X, gd) + self.b

    def proba(self, X, gd: Optional[GroupData] = None) -> np.ndarray:
        return sigmoid(self.logit(X, gd))

    def net_offset_train(self) -> np.ndarray:
        """Offset for the neural arms on the TRAINING rows: cross-fitted fixed part + in-sample BLUP, on the scale the correction is added to."""
        cond = self.fixed_oof + self.blup_train
        return cond if self.kind == "LR" or self.constant else self.a * cond + self.b

    def correction_scale(self, gd: Optional[GroupData], n: int) -> np.ndarray:
        """Multiplier applied to anything ADDED to the conditional logit (neural correction): the LR attenuation, 1 for Platt-calibrated learners."""
        if self.kind == "LR" and not self.constant and self.model is not None and gd is not None:
            return self.model.attenuation(gd)
        return np.ones(n)


def _platt(oof: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    cal = LogisticRegression(C=1e3, max_iter=1000).fit(oof.reshape(-1, 1), y)
    return float(cal.coef_[0, 0]), float(cal.intercept_[0])


def fit_bundle(kind: str, X: np.ndarray, y: np.ndarray, g: np.ndarray, cfg: ClfConfig, params: Optional[Dict[str, Any]] = None, want_oof: bool = False,
               gd: Optional[GroupData] = None, tau: Optional[Tuple[float, float]] = None) -> Bundle:
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    if not np.isfinite(X).all():
        raise ValueError(f"fit_bundle({kind}): {int((~np.isfinite(X)).sum())} non-finite cells in {int((~np.isfinite(X)).any(0).sum())} columns; impute before modelling")
    prior = float(logit(np.array([y.mean()]))[0])
    if len(np.unique(y)) < 2 or X.shape[1] == 0:
        return Bundle(kind, None, {}, prior_logit=prior, constant=True, fixed_oof=np.full(len(y), prior), blup_train=np.zeros(len(y)),
                      oof_logit=np.full(len(y), prior))
    tf, tr = (tau if (tau is not None and gd is not None) else (0.0, 0.0))
    levels = tuple(l for l in cfg.re_levels if gd is not None)
    n = len(y)
    kn = set(cfg.known_levels)

    # ------------------------------------------------------------------------------------------------------------------------------ LR
    if kind == "LR":
        p = dict(params) if params else {}
        if "C" not in p:
            p["C"] = tune_C(X.astype(float), y, gd, g, tf, tr, cfg.c_grid, cfg.seed + 3)
        model = MixedLR(C=p["C"], tau_f=tf, tau_r=tr).fit(X.astype(float), y, gd)
        b = Bundle(kind, model, p, prior_logit=prior, blup_train=model.blup(gd)[0] if gd is not None else np.zeros(n),
                   info={"tau_f": model.tau_f, "tau_r": model.tau_r, **model.realised_sd()})
        if want_oof:
            fx, fin = np.zeros(n), np.zeros(n)
            for a_, b_ in grouped_folds(y, g, cfg.oof_folds, cfg.seed + 11):
                m = MixedLR(C=p["C"], tau_f=tf, tau_r=tr).fit(X[a_].astype(float), y[a_], gd.take(a_) if gd is not None else None)
                gb = gd.take(b_) if gd is not None else None
                fx[b_], fin[b_] = m.fixed_logit(X[b_].astype(float)), m.logit(X[b_].astype(float), gb)
            b.fixed_oof, b.oof_logit = fx, fin
        return b

    # ------------------------------------------------------------------------------------------------------------------------------ GPBoost
    if kind == "GPB":
        if gd is None or not levels:
            raise ValueError("GPB needs random effects (re_levels non-empty and group data); remove it from `classifiers` when re_mode = none")
        from .re_models import GPB_GRID

        model = GPBoostRE(levels=levels, seed=cfg.seed, max_rounds=cfg.gpb_max_rounds, tune=True, n_jobs=cfg.n_jobs,
                          grid=(GPB_GRID if cfg.tune == "small" else [GPB_GRID[1]])).fit(X, y, gd, g)
        fx, cond = np.zeros(n), np.zeros(n)
        for a_, b_ in grouped_folds(y, g, cfg.calib_folds, cfg.seed + 11):
            m = GPBoostRE(levels=levels, seed=cfg.seed, max_rounds=model.rounds_, tune=False, grid=[model.g_], n_jobs=cfg.n_jobs).fit(X[a_], y[a_], gd.take(a_), None)
            fx[b_], cond[b_] = m.fixed_logit(X[b_]), m.cond_logit(X[b_], gd.take(b_))
        a, bb = _platt(cond, y) if cfg.calibrate else (1.0, 0.0)
        f_in, re_in = model._pred(X, gd)
        return Bundle(kind, model, {"depth": model.g_["max_depth"], "rounds": model.rounds_}, a=a, b=bb, prior_logit=prior, fixed_oof=fx, blup_train=re_in,
                      oof_logit=a * cond + bb, info={"tau_f": model.tau_f, "tau_r": model.tau_r})

    # ------------------------------------------------------------------------------------------------------------------------------ ET / XGB
    p = dict(params) if params else tuned_params(kind, X, y, g, cfg)
    model = BackfitTrees(kind, p, tf, tr, _make_model(kind, cfg), n_iter=cfg.backfit_iter, seed=cfg.seed).fit(X, y, gd, g)
    cond = model.fixed_oof_.copy()
    if gd is not None and hasattr(model, "gi_"):
        fi, ri = model.gi_.fi_train, model.gi_.ri_train
        if "facility" in kn and len(model.u_):
            cond = cond + model.u_[fi]
        if "resident" in kn and len(model.v_):
            cond = cond + model.v_[ri]
    a, bb = _platt(cond, y) if cfg.calibrate else (1.0, 0.0)
    return Bundle(kind, model, p, a=a, b=bb, prior_logit=prior, fixed_oof=model.fixed_oof_, blup_train=model.blup_train_, oof_logit=a * cond + bb,
                  info={"tau_f": tf, "tau_r": tr})
