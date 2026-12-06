"""Configuration of framework v3-RE: YAML profile -> `Config`.

Random effects: every learner is fitted as  logit P(y) = f(x) + u_facility + v_resident  (re_mode both | facility | resident | none).
Schemes are named after the deployment task they mimic (see groups.TaskSplitter):
  crossed    facility AND resident unseen            (PRIMARY: a new site, new patients)
  facility   facility unseen (residents of the held-out sites are unseen by construction)
  resident   resident unseen, facility seen          (the old v11 `cv`)
  temporal   train early / test late; residents never on both sides, facilities seen
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .paths import BASE_DIR

CONFIG_PATH = BASE_DIR / "config" / "framework_v3.yaml"
LEARNER_ARMS = {"lr": "TXT_LR", "xgb": "XGB_T", "gpb": "GPB_T"}
STRUCT_ARMS = {"lr": "S_LR", "xgb": "S_XGB", "gpb": "S_GPB"}
KIND = {"lr": "LR", "xgb": "XGB", "gpb": "GPB"}
SCHEME_TASK = {"crossed": "both_crossed", "facility": "new_facility", "resident": "new_resident", "temporal": "new_resident"}
SCHEMES = tuple(SCHEME_TASK)
NO_RE = "__noRE"                                   # suffix of the control arms fitted without random effects


@dataclass
class Config:
    seed: int = 42
    # --- text ---------------------------------------------------------------------------------------------
    corpora: List[str] = field(default_factory=lambda: ["nursing_shift_notes", "sbar_condition_change"])
    views: List[str] = field(default_factory=lambda: ["tfidf", "embedding", "concept", "process"])
    tfidf_dim: int = 32
    concept_k: int = 34
    concept_encoder: str = "clinical_modernbert"
    embedding_encoder: str = "bioclinical_modernbert"
    embedding_dim: int = 16
    process_encoder: str = "clinical_modernbert"
    # --- random effects -----------------------------------------------------------------------------------
    re_mode: str = "both"                           # both | facility | resident | none (none = v11 without random effects; gpb is dropped)
    facility_te: bool = False                       # legacy fixed target-encoded facility feature (the facility random effect replaces it)
    no_re_controls: bool = True                     # also fit the key arms without random effects on the same splits (<arm>__noRE)
    tau_method: str = "em"                          # em (Laplace-EM empirical Bayes) | cv (grid by inner grouped CV)
    tau_grid: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 1.0, 1.5])
    backfit_iter: int = 3
    gpb_max_rounds: int = 300
    # --- learners -----------------------------------------------------------------------------------------
    learners: List[str] = field(default_factory=lambda: ["lr", "xgb", "gpb"])   # lr = the core model; xgb, gpb = robustness checks
    inner_folds: int = 3
    c_grid: List[float] = field(default_factory=lambda: [0.01, 0.03, 0.1, 0.3])
    tune_trees: str = "small"
    n_jobs: int = 4
    # --- evaluation ---------------------------------------------------------------------------------------
    schemes: List[str] = field(default_factory=lambda: ["crossed", "facility", "resident", "temporal"])
    primary_scheme: str = "crossed"
    n_outer_folds: int = 5
    repeats: int = 5
    facility_folds: int = 5
    facility_repeats: int = 3
    temporal_test_fraction: float = 0.3
    bootstrap_B: int = 1000
    cluster_bootstrap: str = "two_stage"            # two_stage (facility -> resident) | resident
    controls: bool = True
    shuffle_scope: str = "within_facility"          # within_facility | global   (negative-control permutation of the text)
    recal_frac: float = 0.3
    recal_min_events: int = 30
    ablation: bool = True
    ablation_repeats: int = 1
    ablation_sets: Dict[str, List[str]] = field(default_factory=lambda: {"tfidf": ["tfidf"], "embedding": ["embedding"], "concept": ["concept"], "process": ["process"]})
    primary_arm: str = "TXT_LR"
    primary_ref: str = "S_LR"
    # --- interpretation / variable importance -------------------------------------------------------------
    interpret: bool = True
    perm_repeats: int = 5                           # permutations per feature/block on each held-out fold
    perm_features: bool = True                      # per-feature (not only per-block) importance for the logistic and XGBoost arms
    shap: bool = True                               # TreeSHAP for the XGBoost arm (fixed-effect part)
    explain_events: int = 200                       # out-of-fold local explanations kept for the highest-risk events per split
    importance_top: int = 25
    # --- environment --------------------------------------------------------------------------------------
    allow_synthetic_encoder: bool = False
    embedding_cache_dir: Optional[str] = None
    device: Optional[str] = None

    def __post_init__(self):
        bad = [l for l in self.learners if l not in LEARNER_ARMS]
        if bad:
            raise ValueError(f"unknown learners {bad}; choose from {list(LEARNER_ARMS)}")
        if not self.learners:
            raise ValueError("at least one learner is required")
        if self.re_mode not in ("both", "facility", "resident", "none"):
            raise ValueError(f"re_mode must be both|facility|resident|none, got {self.re_mode}")
        badS = [s for s in self.schemes if s not in SCHEMES]
        if badS:
            raise ValueError(f"unknown schemes {badS}; choose from {list(SCHEMES)}")
        if self.re_mode == "none":
            self.learners = [l for l in self.learners if l != "gpb"]
            self.no_re_controls = False
            if not self.learners:
                raise ValueError("re_mode none leaves no learner (gpb needs random effects)")
        for name, vs in self.ablation_sets.items():
            if any(v not in self.views for v in vs):
                raise ValueError(f"ablation set '{name}' uses views not in `views`: {vs}")

    @property
    def re_levels(self):
        return {"both": ("facility", "resident"), "facility": ("facility",), "resident": ("resident",), "none": ()}[self.re_mode]

    @property
    def view_cfg(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in ("tfidf_dim", "concept_k", "concept_encoder", "embedding_encoder", "embedding_dim", "process_encoder")}

    @property
    def members(self) -> List[str]:
        return [LEARNER_ARMS[l] for l in self.learners]

    def fingerprint(self) -> str:
        d = asdict(self)
        for k in ("repeats", "facility_repeats", "schemes", "bootstrap_B", "n_jobs", "ablation_repeats", "device", "embedding_cache_dir", "perm_repeats",
                  "importance_top", "explain_events"):
            d.pop(k, None)
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_config(profile: str = "full", path: Path = CONFIG_PATH, **overrides) -> Config:
    y = yaml.safe_load(Path(path).read_text())
    d = dict(y["common"])
    if profile not in y["profiles"]:
        raise KeyError(f"unknown profile '{profile}'; available: {list(y['profiles'])}")
    d.update(y["profiles"][profile] or {})
    d.update(overrides)
    return Config(**d)
