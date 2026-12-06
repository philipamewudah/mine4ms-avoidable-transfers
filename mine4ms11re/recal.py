"""Site recalibration (leave-facility-out scheme).

A model trained on other facilities is usually mis-calibrated at a new one (different base rate of "avoidable").  Ranking is unaffected by a
constant shift, so this only changes calibration, Brier/log-loss and the net-benefit curve, not AUROC or top-k PPV.

For every held-out facility: sort its events by time (t0; event index when undated), fit ONE intercept offset b on the first `frac` of them
(slope fixed at 1, tiny ridge so the fit stays finite), and score the REMAINING events with sigmoid(logit + b) versus the uncorrected
probability on the same remaining events.  The fit events are excluded from both sides of the comparison.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

from . import metrics as M


def fit_offset(logit: np.ndarray, y: np.ndarray, ridge: float = 1e-3, iters: int = 50) -> float:
    b = 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(logit + b)))
        g = np.sum(q - y) + ridge * b
        h = max(np.sum(q * (1 - q)) + ridge, 1e-9)
        step = g / h
        b -= step
        if abs(step) < 1e-8:
            break
    return float(b)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def site_recalibration(events: pd.DataFrame, probs: Dict[str, np.ndarray], frac: float = 0.3, min_events: int = 30) -> pd.DataFrame:
    """events: frame with `facility`, `t0` (string/NaT ok) and `y` aligned to the rows of `probs[arm]` (arrays of the same length).
    Returns one row per (facility, arm)."""
    ev = events.reset_index(drop=True)
    t = pd.to_datetime(ev["t0"], errors="coerce")
    rows = []
    for fac, idx in ev.groupby("facility").groups.items():
        idx = np.array(sorted(idx))
        order = idx[np.argsort(np.where(t.iloc[idx].isna(), pd.Timestamp.max, t.iloc[idx]).astype("datetime64[ns]").astype(np.int64), kind="stable")]
        n_fit = int(round(frac * len(order)))
        if n_fit < min_events or len(order) - n_fit < min_events:
            continue
        fit, ev_idx = order[:n_fit], order[n_fit:]
        y_fit, y_ev = ev["y"].to_numpy()[fit], ev["y"].to_numpy()[ev_idx]
        if len(np.unique(y_fit)) < 2:
            continue
        for arm, p in probs.items():
            p = np.asarray(p, dtype=float)
            b = fit_offset(_logit(p[fit]), y_fit)
            p_after = 1 / (1 + np.exp(-(_logit(p[ev_idx]) + b)))
            p_before = np.clip(p[ev_idx], 1e-6, 1 - 1e-6)
            rows.append({"facility": fac, "arm": arm, "n_fit": int(len(fit)), "n_eval": int(len(ev_idx)), "offset": b,
                         "base_rate_eval": float(y_ev.mean()), "mean_p_before": float(p_before.mean()), "mean_p_after": float(p_after.mean()),
                         "logloss_before": float(M._event_logloss(y_ev, p_before).mean()), "logloss_after": float(M._event_logloss(y_ev, p_after).mean()),
                         "brier_before": float(np.mean((p_before - y_ev) ** 2)), "brier_after": float(np.mean((p_after - y_ev) ** 2)),
                         "ece_before": M.ece(y_ev, p_before), "ece_after": M.ece(y_ev, p_after),
                         "auroc": M.auroc(y_ev, p_before)})
    return pd.DataFrame(rows)


def pooled(table: pd.DataFrame) -> pd.DataFrame:
    """Event-weighted means over facilities, per arm."""
    if table.empty:
        return table
    cols = [c for c in table.columns if c.endswith("_before") or c.endswith("_after") or c in ("offset", "auroc")]
    out = []
    for arm, d in table.groupby("arm"):
        w = d["n_eval"].to_numpy(float)
        out.append({"arm": arm, "n_facilities": len(d), "n_eval": int(w.sum()), **{c: float(np.average(d[c], weights=w)) for c in cols}})
    return pd.DataFrame(out)
