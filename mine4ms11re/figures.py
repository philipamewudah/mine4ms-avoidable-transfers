"""Figures for a framework-v3 run (matplotlib; one idea per figure; colour encodes the role of an arm, not its rank)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metrics as M
from .report import THRESHOLDS, Evaluator, _top_frac

BLUE, ORANGE, AQUA, VIOLET, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8f98"
LABELS = {"S_LR": "Structured LR (baseline)", "S_XGB": "Structured XGBoost", "TXT_LR": "Core model: LR + text views", "XGB_T": "XGBoost + text (robustness)",
          "S_GPB": "Structured GPBoost", "GPB_T": "GPBoost + text (robustness)",
          "ABL_tfidf": "TF-IDF view only", "ABL_concept": "4M concept view only", "ABL_process": "Process concept view only",
          "ABL_embedding": "Embedding view only", "ABL_presence": "Presence flags only",
          "DROP_tfidf": "Core model without TF-IDF", "DROP_concept": "Core model without 4M concepts", "DROP_process": "Core model without process concepts",
          "DROP_embedding": "Core model without embedding"}


def _label(a: str) -> str:
    base = a.replace("__shuf", "").replace("__noRE", "")
    return LABELS.get(base, base) + (" [shuffled text]" if a.endswith("__shuf") else "") + (" [no random effects]" if a.endswith("__noRE") else "")


def _color(a: str) -> str:
    if a.endswith("__shuf") or a.endswith("__noRE"):
        return GRAY
    if a.startswith("S_"):
        return BLUE
    if a == "TXT_LR":
        return VIOLET
    if a.startswith("ABL_") or a.startswith("DROP_"):
        return AQUA
    return ORANGE


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e6e8ec", lw=0.6)
    ax.set_axisbelow(True)


def _save(fig, out: Path, name: str, fmt: str, dpi: int) -> str:
    p = out / f"{name}.{fmt}"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return p.name


def make_figures(ev: Dict[str, Evaluator], comp: pd.DataFrame, arm_tab: pd.DataFrame, primary: tuple, out: Path, fmt: str = "png", dpi: int = 160,
                 primary_scheme: str = "crossed") -> List[str]:
    out.mkdir(parents=True, exist_ok=True)
    made = []
    cv = ev.get(primary_scheme) or next(iter(ev.values()))
    # 1 ---- AUROC by arm ----------------------------------------------------------------------------------------------------
    order = [a for a in ["S_LR", "S_LR__noRE", "S_XGB", "S_GPB", "TXT_LR", "TXT_LR__noRE", "XGB_T", "GPB_T", "TXT_LR__shuf"] if a in cv.arms()]
    t = arm_tab[(arm_tab.scheme == cv.scheme) & arm_tab.arm.isin(order)].set_index("arm").loc[order]
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(order) + 1.4), constrained_layout=True)
    y = np.arange(len(order))[::-1]
    for yi, a in zip(y, order):
        r = t.loc[a]
        ax.errorbar(r.AUROC, yi, xerr=[[r.AUROC - r.AUROC_lo], [r.AUROC_hi - r.AUROC]], fmt="o", color=_color(a), ms=6, capsize=2.5, lw=1.4)
        for sch, mk in (("facility", "s"), ("resident", "^"), ("temporal", "D")):
            if sch in ev and a in ev[sch].arms():
                ax.plot(ev[sch].arm_row(a)["AUROC"], yi, mk, mfc="white", mec=_color(a), ms=5, mew=1.2)
    ax.set_yticks(y, [_label(a) for a in order], fontsize=9)
    ax.set_xlabel("AUROC (dot = primary scheme with 95% two-stage cluster CI; open square = new facility; triangle = new residents; diamond = temporal)", fontsize=8)
    _style(ax)
    ax.set_title("Discrimination by model", loc="left", fontsize=11, fontweight="bold")
    made.append(_save(fig, out, "01_auroc_by_arm", fmt, dpi))
    # 2 ---- ablation / content-effect forest ------------------------------------------------------------------------------------
    c = comp[(comp.scheme == cv.scheme) & (comp.b == "S_LR") & comp.a.isin([a for a in cv.arms() if a.startswith("ABL_") or a == "TXT_LR"])].copy()
    c2 = comp[(comp.scheme == cv.scheme) & (comp.b == "S_LR") & comp.a.str.endswith("__shuf") & comp.a.str.startswith("ABL_")]
    c = pd.concat([c, c2]).drop_duplicates(["a", "b"])
    if len(c):
        c = c.sort_values("dAUROC")
        fig, ax = plt.subplots(figsize=(7.6, 0.4 * len(c) + 1.4), constrained_layout=True)
        yy = np.arange(len(c))
        for yi, (_, r) in zip(yy, c.iterrows()):
            ax.errorbar(r.dAUROC, yi, xerr=[[r.dAUROC - r.dAUROC_lo], [r.dAUROC_hi - r.dAUROC]], fmt="o", color=_color(r.a), ms=6, capsize=2.5)
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_yticks(yy, [_label(a) for a in c.a], fontsize=9)
        ax.set_xlabel("Change in AUROC versus the structured LR (core model with that text view)", fontsize=9)
        _style(ax)
        ax.set_title("Which text view carries the gain?", loc="left", fontsize=11, fontweight="bold")
        made.append(_save(fig, out, "02_view_ablation", fmt, dpi))
    # 3 ---- scheme consistency of the primary comparison ----------------------------------------------------------------------------
    rows = [(s, e.delta(primary[0], primary[1])) for s, e in ev.items()]
    rows = [(s, d) for s, d in rows if d]
    if rows:
        fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(rows) + 1.3), constrained_layout=True)
        for yi, (s, d) in zip(np.arange(len(rows))[::-1], rows):
            ax.errorbar(d["dAUROC"], yi, xerr=[[d["dAUROC"] - d["dAUROC_lo"]], [d["dAUROC_hi"] - d["dAUROC"]]], fmt="o", color=VIOLET, ms=7, capsize=3)
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_yticks(np.arange(len(rows))[::-1], [{"crossed": "New facility + new residents", "facility": "New facility", "resident": "New residents, known facility", "temporal": "Train early / test late"}[s] for s, _ in rows])
        ax.set_xlabel(f"Change in AUROC: {_label(primary[0])} minus {_label(primary[1])}", fontsize=9)
        _style(ax)
        ax.set_title("Does the gain hold in harder validation?", loc="left", fontsize=11, fontweight="bold")
        made.append(_save(fig, out, "03_primary_by_scheme", fmt, dpi))
    # 4 ---- decision curve ----------------------------------------------------------------------------------------------------
    arms = [a for a in (primary[0], primary[1], primary[0] + "__shuf") if a in cv.arms()]
    if arms:
        fig, ax = plt.subplots(figsize=(6.6, 4.4), constrained_layout=True)
        for a in arms:
            ax.plot(THRESHOLDS, cv.net_benefit(a), color=_color(a), lw=2, label=_label(a), ls="--" if a.endswith("__shuf") else "-")
        ax.plot(THRESHOLDS, M.treat_all_net_benefit(cv.y, THRESHOLDS), color="#555", lw=1, ls=":", label="Treat everyone")
        ax.axhline(0, color="#999", lw=0.8)
        ax.set_xlabel("Risk threshold for acting (e.g. flagging for review)", fontsize=9)
        ax.set_ylabel("Net benefit", fontsize=9)
        ax.legend(fontsize=8, frameon=False)
        _style(ax)
        ax.set_title("Decision curve", loc="left", fontsize=11, fontweight="bold")
        made.append(_save(fig, out, "04_decision_curve", fmt, dpi))
    # 5 ---- top-decile / top-quintile PPV -------------------------------------------------------------------------------------------
    arms = [a for a in ("S_LR", "TXT_LR", "TXT_LR__shuf", "XGB_T") if a in cv.arms()]
    if arms:
        fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.8), constrained_layout=True, sharey=True)
        for ax, frac, ttl in zip(axs, (0.10, 0.20), ("Top 10% highest predicted risk", "Top 20% highest predicted risk")):
            for xi, a in enumerate(arms):
                reps = sorted(cv.P[a])
                v = np.array([_top_frac(cv.y, cv.P[a][r], frac)["ppv"] for r in reps])
                ax.bar(xi, v.mean(), color=_color(a), alpha=0.9 if not a.endswith("__shuf") else 0.5)
                ax.text(xi, v.mean() + 0.005, f"{v.mean():.2f}", ha="center", fontsize=8)
            ax.axhline(cv.y.mean(), color="#444", lw=0.8, ls=":")
            ax.set_xticks(range(len(arms)), [_label(a).replace(" [shuffled text]", "\n[shuffled]").replace(" (baseline)", "").replace(" (robustness)", "") for a in arms], fontsize=7, rotation=20, ha="right")
            ax.set_title(ttl, fontsize=9)
            _style(ax)
        axs[0].set_ylabel("Share that were avoidable (PPV); dotted = base rate", fontsize=8)
        made.append(_save(fig, out, "05_top_risk_ppv", fmt, dpi))
    # 6 ---- calibration and ROC of the primary pair ------------------------------------------------------------------------------------
    pair = [a for a in (primary[1], primary[0]) if a in cv.arms()]
    if pair:
        fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.2), constrained_layout=True)
        for a in pair:
            p = np.mean([cv.P[a][r] for r in sorted(cv.P[a])], axis=0)
            edges = np.quantile(p, np.linspace(0, 1, 11))
            idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
            xs = [p[idx == b].mean() for b in range(10)]
            ys = [cv.y[idx == b].mean() for b in range(10)]
            axs[0].plot(xs, ys, "o-", color=_color(a), label=_label(a), ms=4)
            from sklearn.metrics import roc_curve

            fpr, tpr, _ = roc_curve(cv.y, p)
            axs[1].plot(fpr, tpr, color=_color(a), lw=2, label=_label(a))
        axs[0].plot([0, 1], [0, 1], color="#999", lw=0.8)
        axs[0].set_xlabel("Predicted risk (deciles)", fontsize=9)
        axs[0].set_ylabel("Observed share avoidable", fontsize=9)
        axs[0].set_title("Calibration", fontsize=10, loc="left")
        axs[1].plot([0, 1], [0, 1], color="#999", lw=0.8)
        axs[1].set_xlabel("1 - specificity", fontsize=9)
        axs[1].set_ylabel("Sensitivity", fontsize=9)
        axs[1].set_title("ROC", fontsize=10, loc="left")
        axs[1].legend(fontsize=8, frameon=False, loc="lower right")
        for ax in axs:
            ax.grid(color="#e6e8ec", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        made.append(_save(fig, out, "06_calibration_roc", fmt, dpi))
    # 7 ---- drop-one: what does each view add to the full model? ---------------------------------------------------------------------
    d = comp[(comp.scheme == cv.scheme) & (comp.family == "drop-one: full model vs model without a view")].sort_values("dAUROC")
    if len(d):
        fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(d) + 1.3), constrained_layout=True)
        yy = np.arange(len(d))
        for yi, (_, r) in zip(yy, d.iterrows()):
            ax.errorbar(r.dAUROC, yi, xerr=[[r.dAUROC - r.dAUROC_lo], [r.dAUROC_hi - r.dAUROC]], fmt="o", color=AQUA, ms=6, capsize=2.5)
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_yticks(yy, [_label(a).replace("Core model without", "Without") for a in d.b], fontsize=9)
        ax.set_xlabel("AUROC lost when the view is removed from the core model (positive = the view helps)", fontsize=9)
        _style(ax)
        ax.set_title("What does each view add to the full model?", loc="left", fontsize=11, fontweight="bold")
        made.append(_save(fig, out, "07_drop_one", fmt, dpi))
    return made


def site_figure(site: pd.DataFrame, out: Path, fmt: str = "png", dpi: int = 160) -> Optional[str]:
    """Per-facility log-loss before / after the intercept refit (core model)."""
    if site is None or site.empty:
        return None
    out.mkdir(parents=True, exist_ok=True)
    arm = "TXT_LR" if "TXT_LR" in set(site.arm) else site.arm.iloc[0]
    d = site[site.arm == arm].sort_values("logloss_before")
    fig, ax = plt.subplots(figsize=(7.0, 0.4 * len(d) + 1.5), constrained_layout=True)
    yy = np.arange(len(d))
    ax.hlines(yy, d.logloss_after, d.logloss_before, color="#c9ccd2", lw=2)
    ax.plot(d.logloss_before, yy, "o", color=ORANGE, label="Before recalibration")
    ax.plot(d.logloss_after, yy, "o", color=BLUE, label="After (intercept refit on first events)")
    ax.set_yticks(yy, [f"{f} (n={int(n)})" for f, n in zip(d.facility, d.n_eval)], fontsize=8)
    ax.set_xlabel("Log-loss on the remaining events (lower is better)", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    ax.set_title("Site recalibration, held-out facilities", loc="left", fontsize=11, fontweight="bold")
    return _save(fig, out, "08_site_recalibration", fmt, dpi)


# ======================================================================================================
# interpretation figures
# ======================================================================================================
def _short(u: str, n: int = 38) -> str:
    return u if len(u) <= n else u[: n - 1] + "…"


def interpretation_figures(tabs: Dict[str, pd.DataFrame], out: Path, fmt: str = "png", dpi: int = 160, top: int = 20) -> List[str]:
    out.mkdir(parents=True, exist_ok=True)
    made: List[str] = []
    # I1 ---- variance budget -----------------------------------------------------------------------------------------------
    vd = tabs.get("variance_decomposition")
    if vd is not None and len(vd):
        d = vd.copy()
        d["group"] = np.where(d.component.str.startswith("S:"), "Structured domains", np.where(d.component.str.startswith("T:"), "Text views",
                      np.where(d.component == "fixed_covariance", "Shared between blocks", np.where(d.kind == "random", "Random effects", "Logistic residual"))))
        keys = [k for k in ("scheme", "repeat", "fold") if k in d.columns]
        g = d.groupby(keys + ["group"])["share"].sum().groupby("group").mean().reindex(["Structured domains", "Text views", "Shared between blocks", "Random effects", "Logistic residual"]).dropna()
        fig, ax = plt.subplots(figsize=(7.4, 1.6), constrained_layout=True)
        left = 0.0
        for (k, v), c in zip(g.items(), [BLUE, VIOLET, AQUA, ORANGE, GRAY]):
            ax.barh(0, v, left=left, color=c, label=f"{k} {100 * v:.0f}%")
            left += v
        ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_xlabel("Share of latent-score variance (mean over outer folds, primary scheme)", fontsize=8)
        ax.legend(ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.55))
        _style(ax)
        ax.set_title("Where the risk score's variance comes from", loc="left", fontsize=11, fontweight="bold")
        made.append(_save(fig, out, "I1_variance_budget", fmt, dpi))
    # I2 ---- block importance, global vs within-facility ----------------------------------------------------------------------
    agg = tabs.get("importance_blocks")
    if agg is not None and len(agg):
        d = agg[agg.model == "TXT_LR"].pivot_table(index="unit", columns="mode", values="dAUROC").dropna()
        if len(d):
            d = d.sort_values("global").tail(top)
            fig, ax = plt.subplots(figsize=(7.4, 0.32 * len(d) + 1.4), constrained_layout=True)
            y = np.arange(len(d))
            ax.barh(y + 0.19, d["global"], 0.38, color=VIOLET, label="permute across all held-out events")
            ax.barh(y - 0.19, d["within_facility"], 0.38, color=AQUA, label="permute within facility")
            ax.set_yticks(y, [_short(u) for u in d.index], fontsize=8)
            ax.set_xlabel("Loss of AUROC when the block is scrambled (held-out folds)", fontsize=8)
            ax.legend(fontsize=7, frameon=False, loc="lower right"); _style(ax)
            ax.set_title("Block importance: signal vs site", loc="left", fontsize=11, fontweight="bold")
            made.append(_save(fig, out, "I2_block_importance", fmt, dpi))
    # I3 ---- top features with spread across folds ----------------------------------------------------------------------------
    fa = tabs.get("importance_features")
    if fa is not None and len(fa):
        d = fa[(fa.model == "TXT_LR") & (fa["mode"] == "within_facility")].sort_values("dAUROC", ascending=False).head(top).iloc[::-1]
        if len(d):
            fig, ax = plt.subplots(figsize=(7.4, 0.3 * len(d) + 1.4), constrained_layout=True)
            ax.errorbar(d.dAUROC, np.arange(len(d)), xerr=1.96 * d.dAUROC_se.fillna(0), fmt="o", color=VIOLET, ms=5, capsize=2)
            ax.axvline(0, color="#444", lw=0.8)
            ax.set_yticks(np.arange(len(d)), [_short(u, 44) for u in d.unit], fontsize=7.5)
            ax.set_xlabel("Loss of AUROC, within-facility permutation (mean ± 1.96 SE over outer folds)", fontsize=8); _style(ax)
            ax.set_title("Most important individual columns", loc="left", fontsize=11, fontweight="bold")
            made.append(_save(fig, out, "I3_feature_importance", fmt, dpi))
    # I4 ---- coefficient forest -------------------------------------------------------------------------------------------------
    ct = tabs.get("coefficients_full")
    if ct is not None and len(ct):
        d = ct.dropna(subset=["se"]).head(top).iloc[::-1]
        if len(d):
            fig, ax = plt.subplots(figsize=(7.4, 0.3 * len(d) + 1.4), constrained_layout=True)
            ax.errorbar(d.odds_ratio_per_sd, np.arange(len(d)), xerr=[d.odds_ratio_per_sd - d.or_lo, d.or_hi - d.odds_ratio_per_sd], fmt="o", color=BLUE, ms=5, capsize=2)
            ax.axvline(1, color="#444", lw=0.8); ax.set_xscale("log")
            ax.set_yticks(np.arange(len(d)), [_short(u, 44) for u in d.name], fontsize=7.5)
            ax.set_xlabel("Odds ratio per SD, all-data fit (Laplace 95% CI, conditional on the variance components)", fontsize=8); _style(ax)
            ax.set_title("Fixed effects of the core model", loc="left", fontsize=11, fontweight="bold")
            made.append(_save(fig, out, "I4_coefficient_forest", fmt, dpi))
    # I5 ---- facility effects ----------------------------------------------------------------------------------------------------
    fe = tabs.get("facility_effects")
    if fe is not None and len(fe) > 1:
        d = fe.sort_values("blup")
        fig, ax = plt.subplots(figsize=(6.6, 0.28 * len(d) + 1.4), constrained_layout=True)
        ax.errorbar(d.blup, np.arange(len(d)), xerr=[d.blup - d.lo, d.hi - d.blup], fmt="o", color=ORANGE, ms=5, capsize=2)
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_yticks(np.arange(len(d)), [f"{f}  (n={int(n)})" for f, n in zip(d.facility, d.n_events)], fontsize=8)
        ax.set_xlabel("Facility effect on the log-odds, after adjusting for case-mix and text (BLUP ± 1.96 SE)", fontsize=8); _style(ax)
        ax.set_title("Which sites run high or low?", loc="left", fontsize=11, fontweight="bold")
        made.append(_save(fig, out, "I5_facility_effects", fmt, dpi))
    # I6 ---- site confounding ----------------------------------------------------------------------------------------------------
    sc = tabs.get("site_confounding")
    if sc is not None and len(sc):
        d = sc[(sc.model == "TXT_LR") & (sc.unit_kind == "feature")].dropna(subset=["site_share"]).sort_values("global", ascending=False).head(top).iloc[::-1]
        if len(d):
            fig, ax = plt.subplots(figsize=(7.4, 0.3 * len(d) + 1.4), constrained_layout=True)
            ax.barh(np.arange(len(d)), d.site_share, color=ORANGE)
            ax.set_yticks(np.arange(len(d)), [_short(u, 44) for u in d.unit], fontsize=7.5)
            ax.set_xlim(0, 1); ax.set_xlabel("Share of the column's importance that comes from between-facility differences", fontsize=8); _style(ax)
            ax.set_title("Site proxies among the top columns", loc="left", fontsize=11, fontweight="bold")
            made.append(_save(fig, out, "I6_site_proxies", fmt, dpi))
    # I7 ---- SHAP -----------------------------------------------------------------------------------------------------------------
    sh = tabs.get("shap")
    if sh is not None and len(sh):
        d = sh.sort_values("mean_abs_shap", ascending=False).head(top).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.4, 0.3 * len(d) + 1.4), constrained_layout=True)
        ax.barh(np.arange(len(d)), d.mean_abs_shap, color=ORANGE)
        ax.set_yticks(np.arange(len(d)), [_short(u, 44) for u in d.name], fontsize=7.5)
        ax.set_xlabel("Mean |SHAP| on the fixed-effect log-odds (XGBoost, held-out folds)", fontsize=8); _style(ax)
        ax.set_title("XGBoost robustness check: what drives it", loc="left", fontsize=11, fontweight="bold")
        made.append(_save(fig, out, "I7_xgb_shap", fmt, dpi))
    return made
