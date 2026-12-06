"""
Run folder -> REPORT.md + tables/ + figures/ (preprint-ready numbers; every p-value is NOMINAL and every comparison other than the primary one
is exploratory).

Aggregation: in each scheme the probabilities of an event are averaged over the repeats in which the arm was fitted; paired comparisons use
only the repeats both arms share. Confidence intervals: two-stage cluster bootstrap (facilities, then residents within facility).
Facility-level AUROC: per-facility AUROC pooled by DerSimonian-Laird (expected AUROC at a new site, with I^2).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from mine4ms11re import metrics as M

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]   # validated categorical order (dataviz reference)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
M_LABEL = {"what_matters": "What Matters", "medication": "Medication", "mentation": "Mentation", "mobility": "Mobility"}
REF_ARMS = ("S_LR", "TXT_LR", "TXT_LR_v11")
ARM_DESC = {
    "S_LR": "structured fields only, penalised logistic GLMM (facility + resident random effects) - BASELINE",
    "TXT_LR": "structured + text as a flat vector (note PCA, message PCA, 4M concept bag), logistic GLMM",
    "TXT_LR_v11": "PREVIOUS BEST ARCHITECTURE on the SAME data as TX: structured fields + v11 text views (TF-IDF, BioClinical-ModernBERT SVD, 7 process concepts) of the transformer's masked note fields and linked messages + the transformer's own 4M concepts as a flat vector, logistic GLMM",
    "S_XGB": "structured only, XGBoost back-fitted with random effects", "TXT_XGB": "structured + flat text vector, XGBoost with random effects",
    "TX": "PRIMARY transformer: expert taxonomy as delivered, primary encoder, hindsight-masked notes, messages when linked, random effects",
    "TX_RES": "transformer as a residual on the cross-fitted GLMM logit", "TX_taxCorrected": "transformer with the corrected taxonomy (proposed edits)",
    "TX__noRE": "transformer without random effects", "TX_noDomainHeads": "ablation: 8 unrestricted heads in the early layers",
    "TX_randomGraph": "control: ontology bias from a random tree (same nodes per M, same number of links)",
    "TX_noOntologyBias": "ablation: no ontology attention bias", "TX_noConcepts": "ablation: no 4M concept tokens",
    "TX_structOnly": "ablation: structured field tokens only", "TX_noMessages": "ablation: no message tokens", "TX_rawNotes": "ablation: raw (unmasked) notes",
    "TX_small": "small-data variant (d=64, 1+1 layers)", "TX__shuf": "control: all text shuffled within facility",
    "TX_onehotFields": "ablation: one token per one-hot column instead of one token per field (lookup)",
    "TX@win<w> / TXT_LR@win<w>": "TX / flat-text logistic baseline with messages from a <w>-day window instead of the primary window",
}


def sig(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


class Report:
    def __init__(self, run_dir: Path, B: Optional[int] = None):
        self.dir = Path(run_dir)
        self.meta = json.loads((self.dir / "run_meta.json").read_text())
        self.cfg = self.meta["config"]
        self.B = int(B or self.cfg.get("bootstrap_B", 1000))
        self.ev = pd.read_csv(self.dir / "events.csv.gz")
        rows = []
        for f in sorted(glob.glob(str(self.dir / "predictions" / "*.csv.gz"))):
            sch, r, fo = Path(f).name.replace(".csv.gz", "").split("__")
            d = pd.read_csv(f)
            arms = [c for c in d.columns if c not in ("event_idx", "y")]
            long = d.melt(id_vars=["event_idx", "y"], value_vars=arms, var_name="arm", value_name="logit")
            rows.append(long.assign(scheme=sch, repeat=int(r[1:]), fold=int(fo[1:])))
        if not rows:
            raise FileNotFoundError(f"no predictions in {self.dir / 'predictions'}")
        self.P = pd.concat(rows, ignore_index=True).dropna(subset=["logit"])
        self.out = self.dir / "report"
        (self.out / "tables").mkdir(parents=True, exist_ok=True)
        (self.out / "figures").mkdir(parents=True, exist_ok=True)
        self._W: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------------------------------------
    def prob(self, scheme: str, arm: str, repeats: Optional[Sequence[int]] = None) -> pd.Series:
        d = self.P[(self.P.scheme == scheme) & (self.P.arm == arm)]
        if repeats is not None:
            d = d[d.repeat.isin(list(repeats))]
        d = d.assign(p=sig(d.logit))
        nrep = d.repeat.nunique()
        g = d.groupby("event_idx")["p"].agg(["mean", "count"])
        return g.loc[g["count"] == nrep, "mean"]

    def weights(self, idx: np.ndarray, key: str) -> np.ndarray:
        if key not in self._W:
            e = self.ev.set_index("event_idx").loc[idx]
            self._W[key] = M.cluster_bootstrap_weights_2stage(e["facility"].to_numpy(), e["resident"].to_numpy(), self.B, 11)
        return self._W[key]

    def arm_metrics(self, scheme: str, arm: str, subset: Optional[np.ndarray] = None) -> Dict[str, float]:
        p = self.prob(scheme, arm)
        if subset is not None:
            p = p[p.index.isin(subset)]
        idx = p.index.to_numpy()
        e = self.ev.set_index("event_idx").loc[idx]
        y = e["y"].to_numpy()
        out = {"scheme": scheme, "arm": arm, "n_events": len(idx), "n_repeats": int(self.P[(self.P.scheme == scheme) & (self.P.arm == arm)].repeat.nunique())}
        if len(np.unique(y)) < 2:
            return out
        out.update(M.summarize(y, p.to_numpy()))
        s = M.bootstrap_auroc_samples(y, p.to_numpy(), self.weights(idx, f"{scheme}|{arm}|{len(idx)}|{hash(idx.tobytes())}"))
        out["AUROC_lo"], out["AUROC_hi"] = M.ci_from_samples(s)
        out.update(M.facility_meta_auroc(y, p.to_numpy(), e["facility"].to_numpy()))
        out.update(M.facility_calibration(y, p.to_numpy(), e["facility"].to_numpy()))
        return out

    def paired(self, scheme: str, arm: str, ref: str, subset: Optional[np.ndarray] = None) -> Dict[str, float]:
        ra = set(self.P[(self.P.scheme == scheme) & (self.P.arm == arm)].repeat)
        rb = set(self.P[(self.P.scheme == scheme) & (self.P.arm == ref)].repeat)
        reps = sorted(ra & rb)
        if not reps:
            return {}
        pa, pb = self.prob(scheme, arm, reps), self.prob(scheme, ref, reps)
        idx = np.intersect1d(pa.index, pb.index)
        if subset is not None:
            idx = np.intersect1d(idx, subset)
        y = self.ev.set_index("event_idx").loc[idx, "y"].to_numpy()
        if len(np.unique(y)) < 2:
            return {}
        W = self.weights(idx, f"pair|{scheme}|{len(idx)}|{hash(idx.tobytes())}")
        d = M.paired_delta_stats(y, pa.loc[idx].to_numpy(), pb.loc[idx].to_numpy(), W)
        ll = M.paired_logloss_delta(y, pa.loc[idx].to_numpy(), pb.loc[idx].to_numpy(), W)
        return {"scheme": scheme, "arm": arm, "ref": ref, "n_events": len(idx), "repeats": ",".join(map(str, reps)), **d,
                **{k: v for k, v in ll.items()}}

    # ------------------------------------------------------------------------------------------------
    def tables(self) -> Dict[str, pd.DataFrame]:
        T: Dict[str, pd.DataFrame] = {}
        schemes = list(dict.fromkeys(self.P.scheme))
        T["metrics"] = pd.DataFrame([self.arm_metrics(s, a) for s in schemes for a in self.P[self.P.scheme == s].arm.unique()])
        T["paired"] = pd.DataFrame([r for s in schemes for a in self.P[self.P.scheme == s].arm.unique() for ref in REF_ARMS
                                    if a != ref for r in [self.paired(s, a, ref)] if r])
        prim = self.cfg["primary_scheme"]
        abl = [a for a in self.P[self.P.scheme == prim].arm.unique() if a.startswith("TX") and a != "TX"]
        T["ablation_vs_TX"] = pd.DataFrame([r for a in abl for r in [self.paired(prim, a, "TX")] if r])
        msg = self.ev.loc[self.ev.has_messages.astype(bool), "event_idx"].to_numpy()
        if len(msg) >= 20:
            T["message_cohort_metrics"] = pd.DataFrame([self.arm_metrics(prim, a, msg) for a in self.P[self.P.scheme == prim].arm.unique()])
            T["message_cohort_paired"] = pd.DataFrame([r for a, ref in [("TX", "S_LR"), ("TX", "TXT_LR"), ("TX", "TX_noMessages"), ("TXT_LR", "S_LR"),
                                                                        ("TX_RES", "S_LR")]
                                                       for r in [self.paired(prim, a, ref, msg)] if r])
        T["message_windows"] = self.window_table(prim)
        T["net_benefit"] = self.net_benefit(prim)
        T["learning_curves"] = self.learning_curves()
        T.update(self.explain_tables())
        T["fold_diagnostics"] = self.fold_diag()
        for k, v in T.items():
            if v is not None and len(v):
                v.to_csv(self.out / "tables" / f"{k}.csv", index=False)
        return T

    def window_table(self, scheme: str) -> pd.DataFrame:
        """One row per message window: cohort size; TX@window on ALL events (vs TX at the primary window); and inside that window's own
        message cohort: TX@window vs S_LR, vs TX_noMessages, and the flat-text baseline TXT_LR@window vs S_LR."""
        wcols = sorted(int(c.split("_w")[-1]) for c in self.ev.columns if c.startswith("has_messages_w"))
        arms = set(self.P[self.P.scheme == scheme].arm)
        prim_w = int(self.cfg.get("msg_window_days", 7))
        rows = []
        for w in wcols:
            tx = "TX" if w == prim_w else f"TX@win{w}"
            txt = "TXT_LR" if w == prim_w else f"TXT_LR@win{w}"
            if tx not in arms:
                continue
            coh = self.ev.loc[self.ev[f"has_messages_w{w}"].astype(bool), "event_idx"].to_numpy()
            r = {"window_days": w, "primary": w == prim_w, "events_with_messages": int(len(coh)), "arm": tx}
            if w != prim_w:
                a = self.paired(scheme, tx, "TX")
                r.update({"all_events_dAUROC_vs_primary": a.get("dAUROC"), "all_lo": a.get("dAUROC_lo"), "all_hi": a.get("dAUROC_hi"), "all_p": a.get("p_boot")})
            if len(coh) >= 20:
                m = self.arm_metrics(scheme, tx, coh)
                r["cohort_AUROC"] = m.get("AUROC")
                for ref, lab in (("S_LR", "vs_S_LR"), ("TX_noMessages", "vs_noMessages")):
                    if ref in arms:
                        d = self.paired(scheme, tx, ref, coh)
                        r.update({f"cohort_dAUROC_{lab}": d.get("dAUROC"), f"cohort_{lab}_lo": d.get("dAUROC_lo"), f"cohort_{lab}_hi": d.get("dAUROC_hi"),
                                  f"cohort_{lab}_p": d.get("p_boot")})
                if txt in arms:
                    d = self.paired(scheme, txt, "S_LR", coh)
                    r.update({"cohort_dAUROC_TXT_LR_vs_S_LR": d.get("dAUROC"), "cohort_TXT_LR_p": d.get("p_boot")})
            rows.append(r)
        return pd.DataFrame(rows)

    def net_benefit(self, scheme: str) -> pd.DataFrame:
        th = self.cfg.get("net_benefit_thresholds", [0.1, 0.2, 0.3, 0.4, 0.5])
        rows = []
        for a in [x for x in ("S_LR", "TXT_LR", "TXT_LR_v11", "TX", "TX_RES") if x in set(self.P[self.P.scheme == scheme].arm)]:
            p = self.prob(scheme, a)
            y = self.ev.set_index("event_idx").loc[p.index, "y"].to_numpy()
            for t, nb in zip(th, M.net_benefit(y, p.to_numpy(), th)):
                rows.append({"arm": a, "threshold": t, "net_benefit": nb})
            if a == "S_LR":
                for t, nb in zip(th, M.treat_all_net_benefit(y, th)):
                    rows.append({"arm": "treat_all", "threshold": t, "net_benefit": nb})
        return pd.DataFrame(rows)

    def learning_curves(self) -> pd.DataFrame:
        files = sorted(glob.glob(str(self.dir / "learning_curves" / "*.csv.gz")))
        if not files:
            return pd.DataFrame()
        d = pd.concat([pd.read_csv(f) for f in files])
        prim = self.cfg["primary_scheme"]
        arms = [c for c in d.columns if c not in ("event_idx", "y", "fraction", "n_train")]
        rows = []
        for fr, g in d.groupby("fraction"):
            for a in arms:
                rows.append({"fraction": fr, "arm": a, "AUROC": M.auroc(g.y.to_numpy(), g[a].to_numpy()), "n_train_mean": g.n_train.mean()})
        full = self.P[(self.P.scheme == prim) & (self.P.repeat == 0)]
        for a in arms:
            f = full[full.arm == a]
            if len(f):
                rows.append({"fraction": 1.0, "arm": a, "AUROC": M.auroc(f.y.to_numpy(), f.logit.to_numpy()), "n_train_mean": np.nan})
        return pd.DataFrame(rows).sort_values(["arm", "fraction"])

    def explain_tables(self) -> Dict[str, pd.DataFrame]:
        ex = self.dir / "explain"
        T: Dict[str, pd.DataFrame] = {}
        def per_m(files):
            o = pd.concat([pd.read_csv(f) for f in files])
            return pd.DataFrame([{"M": M_LABEL[m], "mean_delta_logit": o["delta_" + m].mean(), "mean_abs_delta_logit": o["delta_" + m].abs().mean(),
                                  "share_of_events_|delta|>0.1": (o["delta_" + m].abs() > 0.1).mean()} for m in M_LABEL if "delta_" + m in o])
        hf = glob.glob(str(ex / "*__per_m_head_attribution.csv.gz"))
        if hf and sum(len(pd.read_csv(f)) for f in hf):
            T["per_m_attribution"] = per_m(hf)
        of = glob.glob(str(ex / "*__per_m_occlusion.csv.gz"))
        if of:
            T["per_m_occlusion"] = per_m(of)
        att = [pd.read_csv(f) for f in glob.glob(str(ex / "*__sum_attention.csv"))]
        if att:
            a = pd.concat(att)
            T["sum_attention"] = a.groupby(["stage", "head_kind"]).mean(numeric_only=True).drop(columns=["layer", "head"]).reset_index()
        rw = [pd.read_csv(f) for f in glob.glob(str(ex / "*__relation_weights.csv"))]
        if rw:
            r = pd.concat(rw)
            T["relation_weights"] = r.groupby(["stage", "relation"])["bias"].agg(["mean", "std", "min", "max"]).reset_index()
        lv = [pd.read_csv(f).assign(fold=Path(f).name.split("__")[2]) for f in glob.glob(str(ex / "*__field_agreement.csv"))]
        if lv:
            from scipy.stats import spearmanr

            rows = []
            for d in lv:
                r = {"fold": d["fold"].iloc[0]}
                for ref in ("abs_beta_LR", "mean_abs_shap_XGB"):
                    if ref in d:
                        dd = d[[ref, "mean_abs_ig_TX"]].dropna()
                        if len(dd) > 3:
                            r[f"spearman_IG_vs_{ref}"] = spearmanr(dd[ref], dd["mean_abs_ig_TX"]).correlation
                            r["n_features"] = len(dd)
                rows.append(r)
            T["lr_ig_agreement"] = pd.DataFrame(rows)
            allf = pd.concat(lv).groupby("feature").mean(numeric_only=True).reset_index()
            T["field_importance_comparison"] = allf.sort_values("mean_abs_ig_TX", ascending=False)
        return T

    def fold_diag(self) -> pd.DataFrame:
        rows = []
        for f in sorted(glob.glob(str(self.dir / "diagnostics" / "*__r*__f*.json"))):
            d = json.loads(Path(f).read_text())
            vc = d.get("variance_components", {})
            tx = d.get("arms", {}).get("TX", {})
            rows.append({"split": Path(f).stem, "n_train": d["n_train"], "n_test": d["n_test"], "n_test_facilities": d["n_test_facilities"],
                         "tau_f": vc.get("tau_f"), "tau_r": vc.get("tau_r"), "C": vc.get("C"), "TX_best_epochs": ";".join(str(s["best_epoch"]) for s in tx.get("seeds", [])),
                         "TX_params": tx.get("n_params"), "TX_platt_a": tx.get("platt_a"), "TX_val_logloss": tx.get("val_logloss_ensemble"),
                         "val_logloss_base_rate": tx.get("val_logloss_base_rate"), "seconds": d.get("seconds")})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------------------------------------
    def figures(self, T: Dict[str, pd.DataFrame]) -> List[str]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                             "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
        figs = []
        prim = self.cfg["primary_scheme"]
        m = T["metrics"]
        mm = m[(m.scheme == prim) & m.AUROC.notna()].sort_values("AUROC") if "AUROC" in m else pd.DataFrame()
        if len(mm):
            fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(mm) + 1.2))
            yv = np.arange(len(mm))
            col = [PAL[1] if a in ("TX", "TX_RES") else (PAL[0] if a in REF_ARMS else INK2) for a in mm.arm]
            ax.errorbar(mm.AUROC, yv, xerr=[mm.AUROC - mm.AUROC_lo, mm.AUROC_hi - mm.AUROC], fmt="none", ecolor=GRID, elinewidth=2, capsize=0)
            ax.scatter(mm.AUROC, yv, s=36, c=col, zorder=3, edgecolors="#fcfcfb", linewidths=1.5)
            ax.set_yticks(yv, mm.arm)
            ax.set_xlabel(f"AUROC, {prim} scheme (95% two-stage cluster bootstrap CI)")
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_title("Discrimination by arm (orange = transformer TX / TX_RES, blue = baselines)", loc="left", fontsize=9, color=INK)
            fig.tight_layout()
            fig.savefig(self.out / "figures" / "F1_auroc_by_arm.png", dpi=200)
            plt.close(fig)
            figs.append("F1_auroc_by_arm.png")
        lc = T.get("learning_curves")
        if lc is not None and len(lc):
            fig, ax = plt.subplots(figsize=(5.6, 3.6))
            for i, (a, g) in enumerate(lc.groupby("arm", sort=False)):
                g = g.sort_values("fraction")
                ax.plot(g.fraction, g.AUROC, lw=2, color=PAL[i % len(PAL)], marker="o", ms=5, label=a)
                ax.annotate(a, (g.fraction.iloc[-1], g.AUROC.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
            ax.set_xlabel("share of training residents")
            ax.set_ylabel("AUROC (repeat 0, pooled folds)")
            ax.grid(color=GRID, lw=0.6)
            ax.legend(frameon=False, fontsize=8, loc="lower right")
            ax.set_title("Learning curves", loc="left", fontsize=9, color=INK)
            fig.tight_layout()
            fig.savefig(self.out / "figures" / "F2_learning_curves.png", dpi=200)
            plt.close(fig)
            figs.append("F2_learning_curves.png")
        pm = T.get("per_m_attribution")
        if pm is not None and len(pm):
            fig, ax = plt.subplots(figsize=(5.2, 2.8))
            ax.barh(pm.M, pm.mean_abs_delta_logit, color=[PAL[i] for i in range(len(pm))], height=0.6)
            for i, v in enumerate(pm.mean_abs_delta_logit):
                ax.text(v, i, f"  {v:.2f}", va="center", fontsize=8, color=INK)
            ax.set_xlabel("mean |change in logit| when the M's domain head is switched off")
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_title("Per-M attribution (held-out events, primary transformer)", loc="left", fontsize=9, color=INK)
            fig.tight_layout()
            fig.savefig(self.out / "figures" / "F3_per_m_attribution.png", dpi=200)
            plt.close(fig)
            figs.append("F3_per_m_attribution.png")
        rw = T.get("relation_weights")
        if rw is not None and len(rw):
            piv = rw.pivot(index="stage", columns="relation", values="mean")
            from .ontology import REL_TYPES

            piv = piv[[r for r in REL_TYPES if r in piv.columns]]
            from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

            cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
            lim = max(float(np.abs(piv.values).max()), 1e-3)
            fig, ax = plt.subplots(figsize=(6.4, 1.8))
            im = ax.imshow(piv.values, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
            ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30, ha="right")
            ax.set_yticks(range(piv.shape[0]), piv.index)
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color=INK)
            fig.colorbar(im, ax=ax, fraction=0.03)
            ax.set_title("Learned ontology attention bias b(relation), mean over heads and folds", loc="left", fontsize=9, color=INK)
            fig.tight_layout()
            fig.savefig(self.out / "figures" / "F4_relation_bias.png", dpi=200)
            plt.close(fig)
            figs.append("F4_relation_bias.png")
        # calibration
        arms = [a for a in ("S_LR", "TX") if a in set(self.P[self.P.scheme == prim].arm)]
        if arms:
            fig, ax = plt.subplots(figsize=(3.8, 3.6))
            ax.plot([0, 1], [0, 1], color=GRID, lw=1)
            for i, a in enumerate(arms):
                p = self.prob(prim, a)
                y = self.ev.set_index("event_idx").loc[p.index, "y"].to_numpy()
                q = pd.qcut(p.to_numpy(), 10, labels=False, duplicates="drop")
                g = pd.DataFrame({"p": p.to_numpy(), "y": y, "q": q}).groupby("q").mean()
                ax.plot(g.p, g.y, marker="o", ms=5, lw=2, color=PAL[[0, 1][i]], label=a)
            ax.set_xlabel("predicted probability (deciles)")
            ax.set_ylabel("observed share avoidable")
            ax.legend(frameon=False, fontsize=8)
            ax.grid(color=GRID, lw=0.6)
            ax.set_title("Calibration", loc="left", fontsize=9, color=INK)
            fig.tight_layout()
            fig.savefig(self.out / "figures" / "F5_calibration.png", dpi=200)
            plt.close(fig)
            figs.append("F5_calibration.png")
        return figs

    # ------------------------------------------------------------------------------------------------
    @staticmethod
    def _md(df: Optional[pd.DataFrame], cols: Optional[List[str]] = None, nd: int = 3) -> str:
        if df is None or not len(df):
            return "_not available in this run_\n"
        d = df[[c for c in (cols or list(df.columns)) if c in df.columns]].copy()
        for c in d.columns:
            if pd.api.types.is_float_dtype(d[c]):
                d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
        return d.to_markdown(index=False) + "\n"

    def write(self) -> Path:
        T = self.tables()
        figs = self.figures(T)
        c, data = self.cfg, self.meta["data"]
        prim = c["primary_scheme"]
        standin = self.meta.get("concept_extractor_is_standin")
        synth = data.get("survey_meta", {}).get("is_synthetic_fixture")
        L = ["# MINE4Ms Aim 3 - avoidable-transfer prediction transformer: preliminary results", ""]
        if synth:
            L += ["> **SYNTHETIC TEST FIXTURE - these numbers test the software only and must never be reported.**", ""]
        if standin:
            L += ["> **4M concepts came from the LEXICON STAND-IN, not the Aim 1 NER model.** Label every concept-based result accordingly.", ""]
        L += ["Preliminary results supporting the Aim 3 architecture. The Aim 2 ontology does not exist yet: concepts are mapped to the expert 4M "
              "taxonomy by an interim mapper and the ontology bias uses taxonomy relations only. All p-values are nominal; the single pre-specified "
              f"comparison is **TX vs S_LR in the `{prim}` scheme**, everything else is exploratory.", "",
              f"Run `{self.dir.name}` | config fingerprint `{self.meta['fingerprint']}` | profile `{c.get('profile')}` | created {self.meta['created']}", "",
              "## 1. Data", "",
              f"* Transfer events {data['n_events']} (avoidable {data['prevalence']:.1%}), residents {data['n_residents']}, facilities {data['n_facilities']}; "
              f"structured columns {data['structured_columns']} ({data['structured_set']}).",
              f"* Note fields: {', '.join(data['note_fields'])}; hindsight lexicon `{data['hindsight_lexicon']}` (see `diagnostics/note_fields_hindsight_summary.csv`).",
              ]
        ms = data.get("messages")
        if ms:
            L += [f"* Messages: {ms['n_messages']} messages from {ms['n_message_residents']} message residents; resident linkage steps {ms['resident_link_steps']}; "
                  f"assignment {ms['message_assignment']}; {ms['n_events_with_messages']} events ({ms['share_events_with_messages']:.1%}) have messages in the "
                  f"{ms['window_days']}-day window before the transfer day ({ms['cutoff']})."]
        else:
            L += ["* Messages: no message file - message tokens were off."]
        for k, t in data["taxonomies"].items():
            L += [f"* Taxonomy `{k}`: {t['n_nodes']} nodes, {t['n_links']} links, depth {t['max_depth']}, per M {t['nodes_per_m']}, edits {t['n_edits']}."]
        cs = self.dir / "diagnostics" / "concept_extraction_stats.json"
        if cs.exists():
            for k, v in json.loads(cs.read_text()).items():
                L += [f"* Concepts `{k}`: {v['n_hits']} hits in {v['events_with_hits']} events; per M {v['hits_per_m']}; assertion {v['assertion']}; "
                      f"mapping {v['map_method']}; extractor `{v['extractor']}`."]
        L += ["", "Group structure: " + json.dumps(self.meta.get("group_structure", {}), default=str)[:600], ""]
        L += ["## 2. Primary comparison", ""]
        pp = T["paired"]
        prow = pp[(pp.scheme == prim) & (pp.arm == "TX") & (pp.ref == "S_LR")] if len(pp) else pp
        L += [self._md(prow, ["scheme", "arm", "ref", "n_events", "repeats", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_boot"]), ""]
        key = [("TX_RES", "S_LR"), ("TX", "TXT_LR_v11"), ("TX_RES", "TXT_LR_v11"), ("TXT_LR", "S_LR"), ("TXT_LR_v11", "S_LR")]
        krow = pd.DataFrame([self.paired(prim, a, r) for a, r in key if {a, r} <= set(self.P[self.P.scheme == prim].arm)])
        L += ["Key secondary comparisons (exploratory): the GLMM-anchored transformer, and both against the previous best model (TXT_LR_v11).", "",
              self._md(krow, ["arm", "ref", "n_events", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_boot", "dLogLoss", "p_logloss"]), ""]
        L += ["## 3. Discrimination and calibration by arm and scheme", "",
              "AUROC with 95% two-stage cluster-bootstrap CI; AUROC_fac_pooled = per-facility AUROC pooled by DerSimonian-Laird (I^2 = between-site heterogeneity); "
              "CITL_fac_sd = spread of calibration-in-the-large across facilities.", ""]
        L += [self._md(T["metrics"], ["scheme", "arm", "n_events", "n_repeats", "AUROC", "AUROC_lo", "AUROC_hi", "AUPRC", "Brier", "cal_slope", "cal_intercept",
                                      "AUROC_fac_pooled", "AUROC_fac_I2", "CITL_fac_sd"]), ""]
        L += ["### Paired differences against the baselines (nominal)", "", self._md(pp, ["scheme", "arm", "ref", "n_events", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_boot"]), ""]
        L += ["## 4. Message (common) cohort - events with linked pre-transfer messages", "",
              self._md(T.get("message_cohort_metrics"), ["arm", "n_events", "AUROC", "AUROC_lo", "AUROC_hi", "Brier", "cal_slope"]),
              self._md(T.get("message_cohort_paired"), ["arm", "ref", "n_events", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_boot"]), ""]
        L += ["### Message window comparison", "",
              "Each window is a separate linkage (messages from T0 minus the window up to the day before the transfer day) and a separate fit. "
              "`all_events_*` compares TX at that window with TX at the primary window on every event; `cohort_*` is inside that window's own "
              "message cohort (cohorts differ in size between windows, so compare deltas, not raw AUROCs).", "",
              self._md(T.get("message_windows")), ""]
        L += ["## 5. Ablations and controls (primary scheme; difference from TX on the same events)", "",
              "Key control: `TX_randomGraph` (same nodes, same number of links per M, random parents). Taxonomy control: `TX` (expert file as "
              "delivered) vs `TX_taxCorrected` (config/taxonomy_corrections.csv). Encoder comparison: `TX@<encoder>`.", "",
              self._md(T["ablation_vs_TX"], ["arm", "n_events", "repeats", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_boot"]), ""]
        L += ["## 6. Learning curves", "", self._md(T.get("learning_curves")), ""]
        L += ["## 7. Net benefit (primary scheme)", "", self._md(T.get("net_benefit")), ""]
        L += ["## 8. Explanations (held-out events, primary transformer)", "",
              "### Per-M attribution from the domain heads (domain head of one M switched off in the early layers)", self._md(T.get("per_m_attribution")),
              "### Per-M attribution by input removal (all tokens of one M removed)", self._md(T.get("per_m_occlusion")),
              "### Where the [SUM] token attends (share of attention mass)", self._md(T.get("sum_attention")),
              "### Learned ontology bias by relation type", self._md(T.get("relation_weights")),
              "### Agreement with Step 1 regression and SHAP (Spearman, per structured feature: transformer mean |IG| vs LR |beta| and XGBoost mean |SHAP|)",
              self._md(T.get("lr_ig_agreement")), "Per-feature values: `tables/field_importance_comparison.csv`.",
              "Event-level evidence (top tokens with source spans) is in `explain/*ig_top_evidence_LOCAL_ONLY.csv.gz` (contains note text: keep local).", ""]
        L += ["## 9. Fold diagnostics", "", self._md(T["fold_diagnostics"]), ""]
        L += ["## Arms", ""] + [f"* `{a}`: {d}" for a, d in ARM_DESC.items()] + ["* `TX@<encoder>`: TX with another frozen encoder", ""]
        L += ["## Figures", ""] + [f"![{f}](figures/{f})" for f in figs] + [""]
        L += ["## Limits to state with these results",
              "* Preliminary, single-dataset, exploratory; nominal p-values; few facilities make facility-level CIs wide.",
              "* Concepts come from the Aim 1 recogniser mapped by an INTERIM nearest-node mapper to the expert taxonomy; the Aim 2 ontology (cross-domain "
              "relations) is not available, so only taxonomy relations feed the attention bias.",
              "* The corrected taxonomy is a set of proposed edits, not an expert-validated ontology.",
              "* Notes are retrospective survey narratives; strict hindsight masking removes only explicit post-transfer statements.",
              "* Message linkage covers a subset of events; message results are for that cohort."]
        p = self.out / "REPORT.md"
        p.write_text("\n".join(L))
        return p
