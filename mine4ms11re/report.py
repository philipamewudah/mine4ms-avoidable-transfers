"""
Results of a framework-v3 run: arm tables, paired comparisons, decision metrics, scheme consistency.

Conventions
  * every number comes from out-of-fold (or held-out) predictions in `predictions/chunks`; nothing is typed in;
  * repeated splits: the point estimate is the mean over repeats; bootstrap samples are computed per repeat and averaged over repeats, so the CI
    reflects cluster and split uncertainty. Clusters: two-stage (facility, then resident within facility) by default - with ~16 facilities a
    resident-only bootstrap would understate the uncertainty of a claim about NEW facilities;
  * events scored in EVERY repeat of a scheme are used (crossed validation discards events whose resident/facility cell is mixed);
  * p-values use p_z = 2*Phi(-|d|/SE_boot) (a raw bootstrap p cannot go below 1/(B+1), which would make Holm useless); Holm/BH within a family;
  * the pre-specified primary comparison is `cfg.primary_arm` vs `cfg.primary_ref` in the `primary_scheme` (crossed); everything else is exploratory.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import metrics as M

BASE_ARMS = ["S_LR", "S_XGB", "S_GPB"]
TEXT_ARMS = ["TXT_LR", "XGB_T", "GPB_T"]
NO_RE = "__noRE"
SCHEME_ORDER = ("crossed", "facility", "resident", "temporal")
SCHEME_LABEL = {"crossed": "New facility AND new residents (primary)", "facility": "New facility", "resident": "New residents, known facility",
                "temporal": "Train early / test late"}
THRESHOLDS = np.round(np.arange(0.20, 0.81, 0.05), 2)


# ------------------------------------------------------------------------------------------------------
# loading
# ------------------------------------------------------------------------------------------------------
class Run:
    def __init__(self, run_dir: Path, B: Optional[int] = None):
        self.dir = Path(run_dir)
        if not (self.dir / "events.csv").exists():
            runs = sorted(p.name for p in self.dir.parent.glob("*") if (p / "events.csv").exists()) if self.dir.parent.exists() else []
            raise FileNotFoundError(f"{self.dir} is not a finished run folder (no events.csv). Runs found next to it: {runs or 'none'}")
        ev = pd.read_csv(self.dir / "events.csv", dtype={"resident": str, "facility": str}, keep_default_na=False, na_values=[])
        self.y = ev["y"].to_numpy().astype(int)
        self.groups = ev["resident"].to_numpy()
        self.facility = ev["facility"].to_numpy()
        self.n = len(self.y)
        self.meta = json.loads((self.dir / "run_meta.json").read_text())
        self.cfg = self.meta["config"]
        self.B = int(B or self.cfg.get("bootstrap_B", 1000))
        if self.cfg.get("cluster_bootstrap", "two_stage") == "two_stage":
            self.W = M.cluster_bootstrap_weights_2stage(self.facility, self.groups, self.B, int(self.cfg["seed"]) + 7)
        else:
            self.W = M.cluster_bootstrap_weights(self.groups, self.B, int(self.cfg["seed"]) + 7)
        self._chunks: Dict[str, List[Tuple[int, int, pd.DataFrame]]] = {}
        for f in sorted((self.dir / "predictions" / "chunks").glob("*.csv.gz")):
            scheme, r, k = f.name[:-7].split("__")
            self._chunks.setdefault(scheme, []).append((int(r[1:]), int(k[1:]), pd.read_csv(f)))

    @property
    def schemes(self) -> List[str]:
        return [s for s in SCHEME_ORDER if s in self._chunks]

    def mask(self, scheme: str) -> np.ndarray:
        """Events scored in every repeat of the scheme."""
        per = {}
        for r, _, d in self._chunks[scheme]:
            per.setdefault(r, np.zeros(self.n, dtype=bool))[d["event_idx"].to_numpy()] = True
        return np.logical_and.reduce(list(per.values()))

    def preds(self, scheme: str) -> Dict[str, Dict[int, np.ndarray]]:
        """arm -> {repeat -> full-length array (NaN outside the evaluated rows)}; arms must cover every evaluated row of the repeat."""
        out: Dict[str, Dict[int, np.ndarray]] = {}
        reps = sorted({r for r, _, _ in self._chunks[scheme]})
        for r in reps:
            ch = [d for rr, _, d in self._chunks[scheme] if rr == r]
            rows = np.concatenate([d["event_idx"].to_numpy() for d in ch])
            arms = set.intersection(*[set(d.columns) for d in ch]) - {"event_idx"}
            for a in arms:
                arr = np.full(self.n, np.nan)
                for d in ch:
                    arr[d["event_idx"].to_numpy()] = d[a].to_numpy()
                out.setdefault(a, {})[r] = arr
            self._rows = rows
        return out

    def fold_chunks(self, scheme: str):
        return self._chunks[scheme]


# ------------------------------------------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------------------------------------------
def _top_frac(y: np.ndarray, p: np.ndarray, frac: float) -> Dict[str, float]:
    k = max(1, int(round(frac * len(p))))
    sel = np.zeros(len(p), dtype=bool)
    sel[np.argsort(-p, kind="stable")[:k]] = True
    ppv = float(y[sel].mean())
    return {"ppv": ppv, "sens": float(y[sel].sum() / max(y.sum(), 1)), "lift": ppv / max(float(y.mean()), 1e-9), "sel": sel}


class Evaluator:
    def __init__(self, run: Run, scheme: str):
        self.run, self.scheme = run, scheme
        self.m = run.mask(scheme)
        self.y = run.y[self.m]
        self.W = run.W[:, self.m]
        self.fac = run.facility[self.m]
        self.P = {a: {r: v[self.m] for r, v in rr.items()} for a, rr in run.preds(scheme).items()}
        self.P = {a: {r: v for r, v in rr.items() if np.isfinite(v).all()} for a, rr in self.P.items()}
        self.P = {a: rr for a, rr in self.P.items() if rr}
        self._boot: Dict[str, Dict[int, np.ndarray]] = {}

    def arms(self) -> List[str]:
        return list(self.P)

    def _clip(self, p):
        return np.clip(p, 1e-6, 1 - 1e-6)

    def boot(self, arm: str, r: int) -> np.ndarray:
        d = self._boot.setdefault(arm, {})
        if r not in d:
            d[r] = M.bootstrap_auroc_samples(self.y, self.P[arm][r], self.W)
        return d[r]

    def arm_row(self, arm: str) -> Dict[str, float]:
        reps = sorted(self.P[arm])
        au = [M.auroc(self.y, self.P[arm][r]) for r in reps]
        samp = np.mean([self.boot(arm, r) for r in reps], axis=0)
        lo, hi = M.ci_from_samples(samp)
        sm = [M.summarize(self.y, self._clip(self.P[arm][r])) for r in reps]
        td = [_top_frac(self.y, self.P[arm][r], 0.10) for r in reps]
        tq = [_top_frac(self.y, self.P[arm][r], 0.20) for r in reps]
        return {"arm": arm, "scheme": self.scheme, "n_events": int(self.m.sum()), "n_repeats": len(reps), "AUROC": float(np.mean(au)),
                "AUROC_lo": lo, "AUROC_hi": hi, "AUROC_boot_bias": float(np.mean(samp) - np.mean(au)), "AUROC_sd_over_repeats": float(np.std(au)) if len(au) > 1 else np.nan,
                "AUPRC": float(np.mean([s["AUPRC"] for s in sm])), "Brier": float(np.mean([s["Brier"] for s in sm])),
                "ECE10": float(np.mean([s["ECE10"] for s in sm])), "cal_slope": float(np.mean([s["cal_slope"] for s in sm])),
                "cal_intercept": float(np.mean([s["cal_intercept"] for s in sm])),
                "top10_PPV": float(np.mean([t["ppv"] for t in td])), "top10_sens": float(np.mean([t["sens"] for t in td])),
                "top10_lift": float(np.mean([t["lift"] for t in td])), "top20_PPV": float(np.mean([t["ppv"] for t in tq])),
                "top20_lift": float(np.mean([t["lift"] for t in tq])),
                **self._site_metrics(arm)}

    def _site_metrics(self, arm: str) -> Dict[str, float]:
        """Per-facility view: AUROC pooled over facilities (DerSimonian-Laird, with I^2) and the spread of calibration-in-the-large across facilities."""
        r = min(self.P[arm])
        out = M.facility_meta_auroc(self.y, self.P[arm][r], self.fac)
        out.update(M.facility_calibration(self.y, self.P[arm][r], self.fac))
        return out

    def delta(self, a: str, b: str) -> Optional[Dict[str, float]]:
        if a not in self.P or b not in self.P:
            return None
        reps = sorted(set(self.P[a]) & set(self.P[b]))
        if not reps:
            return None
        est = float(np.mean([M.auroc(self.y, self.P[a][r]) - M.auroc(self.y, self.P[b][r]) for r in reps]))
        ds = np.mean([self.boot(a, r) - self.boot(b, r) for r in reps], axis=0)
        ds = ds[np.isfinite(ds)]
        lo, hi = M.ci_from_samples(ds)
        se = float(ds.std(ddof=1)) if len(ds) > 1 else np.nan
        p_boot = float(min(max(2 * min(np.mean(ds <= 0), np.mean(ds >= 0)), 1.0 / (len(ds) + 1)), 1.0))
        p_z = float(2 * norm.sf(abs(est) / se)) if se and se > 0 else np.nan
        # proper scoring rules, event-level, averaged over repeats
        ll = np.mean([M._event_logloss(self.y, self._clip(self.P[b][r])) - M._event_logloss(self.y, self._clip(self.P[a][r])) for r in reps], axis=0)
        br = np.mean([(self.P[b][r] - self.y) ** 2 - (self.P[a][r] - self.y) ** 2 for r in reps], axis=0)
        out = {"a": a, "b": b, "scheme": self.scheme, "n_repeats": len(reps), "dAUROC": est, "dAUROC_lo": lo, "dAUROC_hi": hi, "se_boot": se,
               "p_boot": p_boot, "p_z": p_z}
        for nm, d in (("dLogLoss", ll), ("dBrier", br)):
            bs = (self.W @ d) / self.W.sum(axis=1)
            l2, h2 = M.ci_from_samples(bs)
            out.update({nm: float(d.mean()), f"{nm}_lo": l2, f"{nm}_hi": h2})
        # top-decile PPV difference (same events, selection by each model's own ranking)
        pa = np.mean([_top_frac(self.y, self.P[a][r], 0.10)["ppv"] for r in reps])
        pb = np.mean([_top_frac(self.y, self.P[b][r], 0.10)["ppv"] for r in reps])
        out["dTop10_PPV"] = float(pa - pb)
        return out

    def net_benefit(self, arm: str) -> np.ndarray:
        return np.mean([M.net_benefit(self.y, self.P[arm][r], THRESHOLDS) for r in sorted(self.P[arm])], axis=0)


# ------------------------------------------------------------------------------------------------------
# comparison families
# ------------------------------------------------------------------------------------------------------
def comparison_pairs(arms: Sequence[str], primary: Tuple[str, str]) -> List[Tuple[str, str, str]]:
    have = set(arms)
    fam: List[Tuple[str, str, str]] = [("primary", primary[0], primary[1])]
    fam += [("text vs structured baseline", a, b) for a, b in [("TXT_LR", "S_LR"), ("XGB_T", "S_XGB"), ("GPB_T", "S_GPB")]]
    fam += [("text vs shuffled text", a, a + "__shuf") for a in ("TXT_LR", "XGB_T", "GPB_T")]
    fam += [("random effects vs none (same splits)", a, a + NO_RE) for a in ("TXT_LR", "S_LR", "XGB_T", "S_XGB")]
    fam += [("text vs structured, both without random effects", "TXT_LR" + NO_RE, "S_LR" + NO_RE), ("text vs structured, both without random effects", "XGB_T" + NO_RE, "S_XGB" + NO_RE)]
    fam += [("robustness: XGBoost / GPBoost vs the core model", "XGB_T", "TXT_LR"), ("robustness: XGBoost / GPBoost vs the core model", "GPB_T", "TXT_LR")]
    drop = sorted(a for a in have if a.startswith("DROP_") and not a.endswith("__shuf"))
    fam += [("drop-one: full model vs model without a view", "TXT_LR", a) for a in drop]
    abl = sorted(a for a in have if a.startswith("ABL_") and not a.endswith("__shuf") and a != "ABL_presence")
    fam += [("views vs structured baseline", a, "S_LR") for a in abl] + [("views vs structured baseline", "ABL_presence", "S_LR")]
    fam += [("view content effect (vs presence flags)", a, "ABL_presence") for a in abl]
    fam += [("view vs its shuffled control", a, a + "__shuf") for a in abl]
    fam += [("combining views vs a single view", "TXT_LR", a) for a in abl]
    return [(f, a, b) for f, a, b in fam if a in have and b in have]


def holm_bh(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    holm, bh = np.full(len(p), np.nan), np.full(len(p), np.nan)
    if ok.any():
        holm[ok] = M.holm_adjust(p[ok])
        q = p[ok]
        o = np.argsort(q)
        m = len(q)
        adj = np.empty(m)
        prev = 1.0
        for rank in range(m - 1, -1, -1):
            prev = min(prev, q[o[rank]] * m / (rank + 1))
            adj[o[rank]] = prev
        bh[ok] = adj
    return holm, bh


def comparison_table(ev: Evaluator, primary: Tuple[str, str]) -> pd.DataFrame:
    rows = []
    for fam, a, b in comparison_pairs(ev.arms(), primary):
        d = ev.delta(a, b)
        if d:
            rows.append({"family": fam, **d})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["p_holm"], df["p_bh"] = np.nan, np.nan
    for fam, idx in df.groupby("family").groups.items():
        h, b = holm_bh(df.loc[idx, "p_z"].to_numpy())
        df.loc[idx, "p_holm"], df.loc[idx, "p_bh"] = h, b
    df["is_primary"] = df.family == "primary"
    return df


def fold_deltas(run: Run, scheme: str, a: str, b: str) -> pd.DataFrame:
    rows = []
    for r, k, d in run.fold_chunks(scheme):
        if a in d and b in d:
            idx = d["event_idx"].to_numpy()
            y = run.y[idx]
            if len(np.unique(y)) == 2:
                rows.append({"repeat": r, "fold": k, "n": len(idx), "AUROC_a": M.auroc(y, d[a]), "AUROC_b": M.auroc(y, d[b])})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["dAUROC"] = out.AUROC_a - out.AUROC_b
    return out


def md_table(df: pd.DataFrame, floatfmt: int = 3) -> str:
    if df.empty:
        return "_(none)_\n"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else (f"{v:.{floatfmt}f}" if abs(v) >= 0.001 or v == 0 else f"{v:.1e}"))
    esc = lambda v: str(v).replace("|", "\\|")
    return "| " + " | ".join(esc(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n" + "\n".join(
        "| " + " | ".join(esc(v) for v in r) + " |" for r in d.itertuples(index=False)) + "\n"
