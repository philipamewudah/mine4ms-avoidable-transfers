"""
Group structure and task-matched validation splits.

Events are nested (or, if a resident moves, crossed) in two random-effect levels:   event < resident,  event < facility.

Prediction TASKS (what the model is asked to do relative to its training data)
  both_crossed  PRIMARY.  A facility AND a resident are held out together: test = events whose facility is in the held-out facility set AND whose
                resident is in the held-out resident set; train = events whose facility AND resident are both outside those sets.  Events that fall in
                a mixed cell (held-out facility but training resident, or the reverse) are discarded for that fold, so neither a facility effect nor a
                resident effect can leak.  Residents seen in exactly one facility inherit that facility's fold (`align_nested`), so nothing is
                discarded for a nested design and the split equals leave-facility-out; only residents who appear in several facilities lose events.
  new_facility  grouped by facility (+ purge of test residents from training).
  new_resident  grouped by resident (known facilities).  This is the old v9 `cv`; it is secondary because it lets the facility effect leak in.

Inner CV (tuning C / tau / epochs / Platt / stacker) is grouped like the OUTER task (`inner_groups`), so hyper-parameters are tuned for the target.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

TASKS = ("both_crossed", "new_facility", "new_resident")


@dataclass
class GroupData:
    """Facility and resident labels of a set of events (strings)."""
    fac: np.ndarray
    res: np.ndarray

    def take(self, idx) -> "GroupData":
        return GroupData(self.fac[idx], self.res[idx])

    def __len__(self) -> int:
        return len(self.fac)


def clean_facility(raw) -> np.ndarray:
    s = pd.Series(raw).astype(str).str.strip().str.lower()
    return np.where(s.isin(["", "nan", "none", "unknown"]), "unknown", s).astype(object)


def audit_group_structure(resident: np.ndarray, facility: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    df = pd.DataFrame({"r": resident, "f": facility, "y": y})
    per_f = df.groupby("f").agg(events=("y", "size"), residents=("r", "nunique"), prevalence=("y", "mean"))
    fac_per_res = df.groupby("r")["f"].nunique()
    ev_per_res = df.groupby("r").size()
    p = float(df.y.mean())
    fb = df.groupby("f")["y"].agg(["mean", "size"])
    var_between = max(float(np.average((fb["mean"] - p) ** 2, weights=fb["size"]) - p * (1 - p) / fb["size"].mean()), 0.0)
    movers = int((fac_per_res > 1).sum())
    return {"n_events": int(len(df)), "n_residents": int(df.r.nunique()), "n_facilities": int(df.f.nunique()),
            "residents_in_more_than_one_facility": movers,
            "events_of_movers": int(df.r.isin(fac_per_res[fac_per_res > 1].index).sum()),
            "design": "crossed" if movers else "nested",
            "events_per_resident_mean": float(ev_per_res.mean()), "residents_with_repeat_events": int((ev_per_res > 1).sum()),
            "approx_facility_ICC_prob_scale": var_between / max(p * (1 - p), 1e-9), "facility_table": per_f.sort_values("events")}


def _balanced_folds(keys: np.ndarray, weights: np.ndarray, pos: np.ndarray, k: int, rng) -> Dict[object, int]:
    """Greedy balancing of groups into k folds by (events, positives), randomised by `rng` so repeats differ."""
    order = rng.permutation(len(keys))
    order = order[np.argsort(-weights[order], kind="stable")]
    load, loadp, out = np.zeros(k), np.zeros(k), {}
    for i in order:
        j = int(np.lexsort((rng.rand(k), loadp, load))[0])
        out[keys[i]] = j
        load[j] += weights[i]
        loadp[j] += pos[i]
    return out


def _sgkf(y, groups, k, seed):
    k = int(max(2, min(k, len(np.unique(groups)))))
    return list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros((len(y), 1)), y, groups))


class TaskSplitter:
    def __init__(self, y, resident, facility, n_folds: int = 5, seed: int = 42, align_nested: bool = True):
        self.y, self.r, self.f = np.asarray(y).astype(int), np.asarray(resident).astype(str), np.asarray(facility).astype(str)
        self.k, self.seed, self.align = int(n_folds), int(seed), align_nested

    # ------------------------------------------------------------------------------------------------------
    def folds(self, task: str, repeat: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
        s = self.seed + repeat
        if task == "new_resident":
            return _sgkf(self.y, self.r, self.k, s)
        if task == "new_facility":
            out = _sgkf(self.y, self.f, min(self.k, len(np.unique(self.f))), s)
            return [(tr[~np.isin(self.r[tr], np.unique(self.r[te]))], te) for tr, te in out]
        if task == "both_crossed":
            return self._crossed(s)
        raise ValueError(f"unknown task {task}; choose from {TASKS}")

    def _crossed(self, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        rng = np.random.RandomState(seed)
        fu, fidx = np.unique(self.f, return_inverse=True)
        k = min(self.k, len(fu))
        if k < 2:
            raise ValueError("crossed validation needs at least 2 facilities")
        n_f = np.bincount(fidx, minlength=len(fu)).astype(float)
        p_f = np.bincount(fidx, weights=self.y, minlength=len(fu))
        f_fold = _balanced_folds(fu, n_f, p_f, k, rng)
        fi = np.array([f_fold[v] for v in self.f])
        ru, ridx = np.unique(self.r, return_inverse=True)
        # a resident's facilities
        nfac = pd.DataFrame({"r": ridx, "f": fidx}).groupby("r")["f"].nunique().to_numpy()
        first_fold = pd.DataFrame({"r": ridx, "fo": fi}).groupby("r")["fo"].first().to_numpy()
        r_fold = rng.permutation(len(ru)) % k
        if self.align:
            r_fold = np.where(nfac == 1, first_fold, r_fold)
        ri = r_fold[ridx]
        return [(np.where((fi != j) & (ri != j))[0], np.where((fi == j) & (ri == j))[0]) for j in range(k)]

    # ------------------------------------------------------------------------------------------------------
    @staticmethod
    def inner_groups(task: str, resident, facility, train_idx, min_fac: int = 4) -> Tuple[np.ndarray, str]:
        """Grouping vector for inner CV on the TRAINING events, matched to the outer task. Returns (groups, level). Falls back to
        residents when the training fold has fewer than `min_fac` facilities (level reports which was used)."""
        r, f = np.asarray(resident).astype(str)[train_idx], np.asarray(facility).astype(str)[train_idx]
        if task in ("both_crossed", "new_facility") and len(np.unique(f)) >= min_fac:
            return f, "facility"
        return r, "resident"


def assert_no_leak(tr: np.ndarray, te: np.ndarray, resident, facility, task: str) -> None:
    r, f = np.asarray(resident).astype(str), np.asarray(facility).astype(str)
    if set(r[tr]) & set(r[te]) and task != "new_resident":
        raise AssertionError("resident appears on both sides")
    if task in ("both_crossed", "new_facility") and set(f[tr]) & set(f[te]):
        raise AssertionError("facility appears on both sides")
    if task == "new_resident" and set(r[tr]) & set(r[te]):
        raise AssertionError("resident appears on both sides")
