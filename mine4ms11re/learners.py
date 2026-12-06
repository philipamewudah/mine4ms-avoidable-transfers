"""
Learners of framework v3-RE.  Every learner is fit on the TRAINING fold only and models  logit P(y) = f(x) + u_facility + v_resident.

  Learner("LR")   the CORE model: ridge logistic regression with facility / resident random effects (MAP/Laplace GLMM, `re_models.MixedLR`).
                  use_text=False gives the structured-only baseline; re=False the same model WITHOUT random effects (control arms `__noRE`).
  Learner("XGB")  back-fitted XGBoost (random-effect BLUPs enter as base_margin offsets) - robustness check.
  Learner("GPB")  GPBoost (gradient boosting + grouped random effects, bernoulli_logit) - robustness check.

Variance components (tau_f, tau_r) are estimated once per outer fold on the structured model and shared by every arm (see pipeline).
Predictions for groups not seen in training use random effect 0 with the logistic-normal attenuation (LR) or Platt scaling of the cross-fitted
logits (trees), so unseen-site probabilities are calibrated for the marginal population.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .classifiers import Bundle, ClfConfig, fit_bundle
from .config import KIND
from .groups import GroupData


@dataclass
class Inputs:
    Xs: np.ndarray                                   # preprocessed structured matrix
    H: Optional[np.ndarray] = None                   # concatenated text blocks (all corpora); None for structured-only

    def __len__(self) -> int:
        return len(self.Xs)


class Learner:
    def __init__(self, learner: str, clf_cfg: ClfConfig, use_text: bool = True, name: Optional[str] = None, re: bool = True):
        self.learner, self.kind = learner, KIND[learner]
        self.use_text, self.re, self.name = use_text, re, name or learner
        self.cfg = clf_cfg if re else replace(clf_cfg, re_levels=(), known_levels=())

    def X(self, inp: Inputs) -> np.ndarray:
        if self.use_text and inp.H is not None and inp.H.shape[1]:
            return np.hstack([inp.Xs, inp.H]).astype(np.float64 if self.kind == "LR" else np.float32)
        return inp.Xs.astype(np.float64 if self.kind == "LR" else np.float32)

    def fit(self, tr: Inputs, y: np.ndarray, g_inner: np.ndarray, gd: Optional[GroupData], tau: Tuple[float, float]) -> "Learner":
        tau = tau if self.re else (0.0, 0.0)
        self.bundle: Bundle = fit_bundle(self.kind, self.X(tr), y, g_inner, self.cfg, params=None, want_oof=False, gd=gd if self.re else None, tau=tau)
        return self

    def logit(self, te: Inputs, gd: Optional[GroupData]) -> np.ndarray:
        """Final-scale logit for evaluation (conditional on the random effects that are known, attenuated for those that are not)."""
        return self.bundle.logit(self.X(te), gd if self.re else None)

    def fixed_logit(self, te: Inputs) -> np.ndarray:
        return self.bundle.fixed_logit(self.X(te))

    def params(self) -> Dict[str, Any]:
        d = dict(self.bundle.params)
        d.update({k: v for k, v in self.bundle.info.items() if isinstance(v, (int, float))})
        return d

    @property
    def model(self):
        return self.bundle.model
