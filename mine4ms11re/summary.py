"""Builds results/runs/<run>/report/: tables (CSV), figures and REPORT.md (decision metrics first)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import interpret as I
from . import recal
from .figures import interpretation_figures, make_figures, site_figure
from .report import SCHEME_LABEL, Evaluator, Run, comparison_table, fold_deltas, md_table

ORDER = ["S_LR", "S_LR__noRE", "S_XGB", "S_XGB__noRE", "S_GPB", "TXT_LR", "TXT_LR__noRE", "XGB_T", "XGB_T__noRE", "GPB_T"]


def _site_table(run: Run, ev: Dict[str, Evaluator]) -> pd.DataFrame:
    if "facility" not in ev:
        return pd.DataFrame()
    e = ev["facility"]
    events = pd.read_csv(run.dir / "events.csv", dtype={"resident": str, "facility": str}, keep_default_na=False, na_values=[])
    arms = [a for a in ("S_LR", "TXT_LR", "XGB_T", "GPB_T", "TXT_LR__noRE") if a in e.P]
    if not arms:
        return pd.DataFrame()
    rep = {a: min(e.P[a]) for a in arms}
    sub = events[e.m].reset_index(drop=True)
    probs = {a: e.P[a][rep[a]] for a in arms}
    return recal.site_recalibration(sub, probs, float(run.cfg.get("recal_frac", 0.3)), int(run.cfg.get("recal_min_events", 30)))


def load_interpretation(run_dir: Path) -> Dict[str, pd.DataFrame]:
    """Concatenate the per-split interpretation chunks (and read the all-data tables)."""
    d = Path(run_dir) / "interpretation"
    out: Dict[str, pd.DataFrame] = {}
    for kind in ("perm", "coef", "vardec", "blup", "shap", "local", "vc"):
        fs = sorted((d / "chunks").glob(f"*__{kind}.csv.gz"))
        if fs:
            out[kind] = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    for name, f in (("coefficients_full", "core_model_coefficients.csv"), ("coefficients_full_noRE", "core_model_coefficients_noRE.csv"),
                    ("facility_effects", "facility_effects.csv"), ("tfidf_terms", "tfidf_term_effects.csv"), ("shap_full", "shap_xgb_full.csv"),
                    ("variance_decomposition_full", "variance_decomposition_full.csv"), ("vc_full", "variance_components_full.csv")):
        if (d / f).exists():
            out[name] = pd.read_csv(d / f)
    return out


def audit_section(run_dir: Path, out: Path, fmt: str = "png"):
    """'Feature audit' section for REPORT.md from <run>/feature_audit (written by Experiment.audit_features)."""
    import shutil
    d = Path(run_dir) / "feature_audit"
    if not d.exists():
        return [], []
    def rd(n):
        f = d / f"{n}.csv"
        return pd.read_csv(f) if f.exists() else pd.DataFrame()
    L = ["## 6. Feature audit: from the raw export to the model input", "",
         "Everything below was computed on the full analysis set BEFORE any modelling (counts and rates only; no raw values). "
         "Inside the cross-validation the pre-processor is refit on each training fold, so these tables describe the data, not the fold-level fits.", ""]
    fn = rd("funnel")
    if len(fn):
        L += ["### Column funnel", "", md_table(fn)]
    mech = rd("missingness_mechanism")
    if len(mech):
        L += ["### Missingness mechanism", "",
              "MCAR is testable (Little's test, below). MAR is judged by whether the observed columns predict the missing indicator (grouped-CV AUROC). "
              "MNAR cannot be tested from the data: a column is flagged 'possible MNAR' only when missingness carries outcome signal that is not explained by the "
              "observed columns, and the tipping-point table shows how much a shifted missing-value mean would have to matter. Near-deterministic indicators "
              "(AUROC >= 0.90) are most often skip logic.", ""]
        if "reading" in mech:
            L += [md_table(mech["reading"].value_counts().rename_axis("reading").reset_index(name="n_columns"))]
        L += [md_table(mech.head(25))]
    lj = d / "little_mcar.json"
    if lj.exists():
        import json
        L += ["Little's MCAR test: `" + json.dumps(json.loads(lj.read_text()), default=str)[:400] + "`", ""]
    for name, title in (("imputation_effects", "Imputation: effect on each filled column"), ("imputation_sensitivity", "Imputation strategy sensitivity (same grouped folds)"),
                        ("mnar_delta_sensitivity", "MNAR tipping-point sensitivity"), ("text_presence", "Free-text presence")):
        t = rd(name)
        if len(t):
            L += [f"### {title}", "", md_table(t.head(30))]
    L += ["Full tables: `feature_audit/*.csv` (`feature_lineage.csv` has one row per feature from raw blank share to pre-processor fate).", ""]
    figs = []
    fd = d / "figures"
    if fd.exists():
        (out / "figures" / "audit").mkdir(parents=True, exist_ok=True)
        for f in sorted(fd.glob(f"*.{fmt}")) or sorted(fd.glob("*.png")):
            shutil.copy(f, out / "figures" / "audit" / f.name)
            figs.append(f"audit/{f.name}")
            L += [f"![{f.stem}](figures/audit/{f.name})", ""]
    return L, figs


def interpretation_report(run: Run, raw: Dict[str, pd.DataFrame], out: Path, primary_scheme: str, fmt: str, dpi: int):
    """Writes report/interpretation/*.csv and returns (markdown lines, figure names)."""
    idir = out / "interpretation"
    idir.mkdir(exist_ok=True)
    L: List[str] = []
    tabs: Dict[str, pd.DataFrame] = {}
    top = int(run.cfg.get("importance_top", 25))
    perm = raw.get("perm", pd.DataFrame())
    agg = I.aggregate_importance(perm) if len(perm) else perm
    if len(agg):
        agg.to_csv(idir / "importance_all.csv", index=False)
        tabs["importance_blocks"] = agg[(agg.unit_kind == "block") & (agg.scheme == primary_scheme)]
        tabs["importance_features"] = agg[(agg.unit_kind == "feature") & (agg.scheme == primary_scheme)]
        sc = I.site_confounding(agg[agg.scheme == primary_scheme])
        tabs["site_confounding"] = sc
        sc.to_csv(idir / "site_confounding.csv", index=False)
    # SVD components (tfidf / embedding views) are re-estimated in every fold: their sign and rotation are arbitrary, so per-column coefficients and
    # per-column importances are NOT comparable across folds.  They are reported only as blocks (and, for TF-IDF, as back-projected words).
    unstable = lambda s_: s_.map(lambda n: I.view_of(str(n)) in ("tfidf", "embedding") if "|" in str(n) else False)
    if len(agg):
        fcols = agg.unit_kind == "feature"
        agg = agg[~(fcols & unstable(agg.unit))]
        tabs["importance_features"] = agg[(agg.unit_kind == "feature") & (agg.scheme == primary_scheme)]
        sc = I.site_confounding(agg[agg.scheme == primary_scheme]); tabs["site_confounding"] = sc; sc.to_csv(idir / "site_confounding.csv", index=False)
    coef = raw.get("coef", pd.DataFrame())
    if len(coef):
        coef = coef[~unstable(coef.name)]
    stab = I.coefficient_stability(coef[coef.model == "TXT_LR"]) if len(coef) else coef
    if len(stab):
        stab.to_csv(idir / "coefficient_stability.csv", index=False)
    if "coefficients_full" in raw:
        tabs["coefficients_full"] = raw["coefficients_full"][~unstable(raw["coefficients_full"].name)]
    if "facility_effects" in raw:
        tabs["facility_effects"] = raw["facility_effects"]
    if "shap" in raw:
        tabs["shap"] = raw["shap"][~unstable(raw["shap"].name)].groupby(["name", "block", "view"], as_index=False).agg(mean_abs_shap=("mean_abs_shap", "mean"))
    vd = raw.get("vardec", pd.DataFrame())
    if len(vd):
        tabs["variance_decomposition"] = vd[vd.scheme == primary_scheme] if (vd.scheme == primary_scheme).any() else vd
    figs = interpretation_figures(tabs, idir / "figures", fmt, dpi, top=min(top, 20))

    L += ["## 6. Interpretation and variable importance", "",
          "All importance numbers come from **held-out folds** of the schemes above (nothing is read off the training fit), except the all-data tables "
          "(`interpretation/` in the run folder), which describe the final model and carry no performance claim. The primary scheme is "
          f"**{SCHEME_LABEL.get(primary_scheme, primary_scheme)}**.", ""]
    # 6.1 variance components ------------------------------------------------------------------------------------------------------------
    vc = raw.get("vc", pd.DataFrame())
    if len(vc):
        v = vc[vc.scheme == primary_scheme] if (vc.scheme == primary_scheme).any() else vc
        L += ["### 6.1 How much is the site, how much is the resident (variance components)", "",
              f"Estimated on the structured model in each outer fold (Laplace-EM), shared by every arm. Mean over {len(v)} folds "
              f"(SD in brackets). tau is on the log-odds scale; with only {int(v.n_train_facilities.mean())} training facilities per fold, "
              "tau_f is poorly determined and should be read as a rough size, not a precise number.", "",
              md_table(pd.DataFrame([{"tau_facility": f"{v.tau_f.mean():.2f} ({v.tau_f.std():.2f})", "tau_resident": f"{v.tau_r.mean():.2f} ({v.tau_r.std():.2f})",
                                      "C (ridge)": f"{v.C.mean():.2f}"}]))]
    vdf = raw.get("variance_decomposition_full")
    if vdf is not None and len(vdf):
        r0 = vdf.iloc[0]
        L += ["Latent-score variance budget of the final (all-data) core model:", "",
              f"* fixed part (case-mix + text) explains R2_marginal = **{r0.R2_marginal:.2f}**; with the random effects R2_conditional = **{r0.R2_conditional:.2f}**;",
              f"* intraclass correlation: facility **{r0.ICC_facility:.2f}**, resident **{r0.ICC_resident:.2f}** (latent scale, includes the pi^2/3 residual).", "",
              md_table(vdf[["component", "kind", "variance", "share"]].round(4))]
    # 6.2 blocks ----------------------------------------------------------------------------------------------------------------------------
    ib = tabs.get("importance_blocks")
    if ib is not None and len(ib):
        t = ib[ib.model == "TXT_LR"].pivot_table(index="unit", columns="mode", values="dAUROC").reset_index()
        if {"global", "within_facility"} <= set(t.columns):
            t["site_share"] = np.where(t["global"] > 1e-4, (1 - t.within_facility / t["global"]).clip(0, 1), np.nan)
            t = t.sort_values("within_facility", ascending=False)
            t.to_csv(idir / "block_importance_core.csv", index=False)
            L += ["### 6.2 Which kinds of information carry the prediction (blocks)", "",
                  "Loss of AUROC when a whole block (a structured domain, or one text view of one note) is scrambled in the held-out fold. `global` permutes across "
                  "all held-out events; `within_facility` only inside each facility, so what remains is information that distinguishes events *within* a site. "
                  "`site_share` = the part of the global importance that disappears under the within-facility permutation (between-site signal).", "",
                  md_table(t.head(15))]
    # 6.3 features -------------------------------------------------------------------------------------------------------------------------
    ifa = tabs.get("importance_features")
    if ifa is not None and len(ifa):
        w = ifa[(ifa.model == "TXT_LR") & (ifa["mode"] == "within_facility")].sort_values("dAUROC", ascending=False).head(top)
        g = ifa[(ifa.model == "TXT_LR") & (ifa["mode"] == "global")].set_index("unit")["dAUROC"]
        t = pd.DataFrame({"column": w.unit.to_numpy(), "dAUROC_within": w.dAUROC.to_numpy(), "se": w.dAUROC_se.to_numpy(), "dAUROC_global": g.reindex(w.unit).to_numpy(),
                          "share_folds_positive": w.share_positive.to_numpy()})
        if len(stab):
            ss = stab[stab.scheme == primary_scheme].set_index("name") if (stab.scheme == primary_scheme).any() else stab.set_index("name")
            t["coef_mean"] = ss["coef_mean"].reindex(t.column).to_numpy()
            t["sign_consistency"] = ss["sign_consistency"].reindex(t.column).to_numpy()
        cf = raw.get("coefficients_full")
        if cf is not None:
            c2 = cf.set_index("name")
            t["OR_per_SD"] = c2["odds_ratio_per_sd"].reindex(t.column).to_numpy()
            t["OR_lo"], t["OR_hi"] = c2["or_lo"].reindex(t.column).to_numpy(), c2["or_hi"].reindex(t.column).to_numpy()
        t.to_csv(idir / "top_features_core.csv", index=False)
        L += [f"### 6.3 The {len(t)} most important columns (core model)", "",
              "`dAUROC_within` is the loss of AUROC when the column is scrambled inside each facility (mean over outer folds; `se` over folds); `sign_consistency` is the "
              "share of outer fits in which the coefficient has its majority sign; `OR_per_SD` is from the all-data fit with Laplace 95% limits (conditional on the variance "
              "components). Correlated columns share credit: a column can look unimportant because a neighbour carries the same signal.", "", md_table(t)]
    # 6.4 effect of the random effects on what the model uses ----------------------------------------------------------------------
    if len(agg) and (agg.model == "TXT_LR__noRE").any():
        rows = []
        for sch, g in agg[agg.unit_kind == "feature"].groupby("scheme"):
            a = g[(g.model == "TXT_LR") & (g["mode"] == "global")].set_index("unit")["dAUROC"]
            b = g[(g.model == "TXT_LR__noRE") & (g["mode"] == "global")].set_index("unit")["dAUROC"]
            rows.append({"scheme": sch, "n_columns": int(len(a.index.intersection(b.index))), "rank_corr_RE_vs_noRE": I.rank_agreement(a, b)})
        L += ["### 6.4 Does adding random effects change what the model relies on?", "",
              "Rank correlation of the global column importance between the model with and without random effects (same splits):", "", md_table(pd.DataFrame(rows))]
        g = agg[(agg.scheme == primary_scheme) & (agg.unit_kind == "feature") & (agg["mode"] == "global")]
        a = g[g.model == "TXT_LR"].set_index("unit")["dAUROC"]
        b = g[g.model == "TXT_LR__noRE"].set_index("unit")["dAUROC"]
        d = pd.DataFrame({"importance_noRE": b, "importance_RE": a}).dropna()
        d["lost_to_RE"] = d.importance_noRE - d.importance_RE
        d = d.sort_values("lost_to_RE", ascending=False)
        d.to_csv(idir / "importance_RE_vs_noRE.csv")
        L += ["Columns whose importance falls most once site and resident effects are modelled (candidate **site proxies** in the plain model):", "",
              md_table(d.head(10).reset_index().rename(columns={"unit": "column"}))]
    # 6.5 facility effects ------------------------------------------------------------------------------------------------------------------
    fe = raw.get("facility_effects")
    if fe is not None and len(fe):
        L += ["### 6.5 Facility effects (all-data fit)", "",
              "Facility effect on the log-odds of an avoidable transfer after adjusting for case-mix and text (BLUP; shrunk toward 0; SE conditional on tau). "
              "Large positive/negative values flag sites whose reviewers label differently or whose population differs in ways the features do not capture; "
              "they are NOT used for a new facility (effect 0 there).", "", md_table(fe[["facility", "n_events", "base_rate", "blup", "se", "lo", "hi"]])]
    # 6.6 text -----------------------------------------------------------------------------------------------------------------------------------------
    cf = raw.get("coefficients_full")
    if cf is not None:
        tx = cf[(cf.view.isin(["concept", "process"]))].sort_values("abs_coef", ascending=False).head(12)
        if len(tx):
            L += ["### 6.6 Named text signals (4M concepts and process concepts)", "", md_table(tx[["name", "view", "coef", "se", "odds_ratio_per_sd", "or_lo", "or_hi"]])]
    tt = raw.get("tfidf_terms")
    if tt is not None and len(tt):
        pos, neg = tt[tt.effect > 0].head(10), tt[tt.effect < 0].head(10)
        L += ["TF-IDF view back-projected to words (effect on the log-odds of one unit of tf-idf weight; `corpus` = which note):", "",
              md_table(pos[["corpus", "term", "effect"]]), md_table(neg[["corpus", "term", "effect"]])]
        tt.to_csv(idir / "tfidf_terms.csv", index=False)
    # 6.7 SHAP -----------------------------------------------------------------------------------------------------------------------------------------
    sh = tabs.get("shap")
    if sh is not None and len(sh):
        sh = sh.sort_values("mean_abs_shap", ascending=False)
        sh.to_csv(idir / "shap_xgb.csv", index=False)
        extra = ""
        if ifa is not None and len(ifa):
            a = ifa[(ifa.model == "TXT_LR") & (ifa["mode"] == "global")].set_index("unit")["dAUROC"]
            extra = f" Rank correlation of XGBoost mean|SHAP| with the core model's permutation importance: {I.rank_agreement(sh.set_index('name')['mean_abs_shap'], a):.2f}."
        L += ["### 6.7 XGBoost robustness check (TreeSHAP)", "", "Mean |SHAP| on the fixed-effect log-odds over the held-out folds." + extra, "", md_table(sh.head(12))]
    # 6.8 local ---------------------------------------------------------------------------------------------------------------------------------------------
    loc = raw.get("local")
    if loc is not None and len(loc):
        top_loc = loc[loc.scheme == primary_scheme].sort_values("logit_final", ascending=False).head(50) if (loc.scheme == primary_scheme).any() else loc.head(50)
        top_loc.to_csv(idir / "local_explanations_top.csv", index=False)
        L += ["### 6.8 Event-level explanations", "",
              "`interpretation/local_explanations_top.csv` lists, for the highest-risk held-out events, the additive contribution of every block to the log-odds, "
              "the facility and resident random-effect offsets (0 for unseen groups) and the strongest columns pushing the score up and down. The contributions come "
              "from the fold model that did NOT see the event.", ""]
    L += ["### How to read the importance numbers", "",
          "* Importance is *predictive reliance*, not causation, and it is shared among correlated columns.",
          "* A column that is important under global but not under within-facility permutation separates sites, not events: treat it as a site proxy.",
          "* The narratives are retrospective and may carry hindsight; high text importance is evidence about the label process as much as about clinical signal.",
          "* Standard errors for coefficients and facility effects are conditional on the estimated variance components (Laplace approximation); importance spreads are "
          "over outer folds that share training data, so they are optimistic as confidence limits.", ""]
    return L, [f"interpretation/figures/{f}" for f in figs]


def build_report(run_dir: Path, B: Optional[int] = None, fmt: str = "png", dpi: int = 160) -> Path:
    run = Run(run_dir, B)
    out = run.dir / "report"
    out.mkdir(exist_ok=True)
    cfg = run.cfg
    primary = (cfg["primary_arm"], cfg["primary_ref"])
    pscheme = cfg.get("primary_scheme", "crossed")
    ev: Dict[str, Evaluator] = {s: Evaluator(run, s) for s in run.schemes}
    arm_tab = pd.concat([pd.DataFrame([e.arm_row(a) for a in e.arms()]) for e in ev.values()], ignore_index=True)
    arm_tab["_k"] = arm_tab.arm.map(lambda a: (a.endswith("__shuf"), a.startswith("ABL_"), a.startswith("DROP_"),
                                               ORDER.index(a.replace("__shuf", "")) if a.replace("__shuf", "") in ORDER else 99, a))
    arm_tab = arm_tab.sort_values(["scheme", "_k"]).drop(columns="_k").reset_index(drop=True)
    arm_tab.to_csv(out / "arm_metrics.csv", index=False)
    comp = pd.concat([comparison_table(e, primary) for e in ev.values()], ignore_index=True)
    comp.to_csv(out / "comparisons.csv", index=False)
    nb = []
    for s, e in ev.items():
        for a in e.arms():
            nb.append(pd.DataFrame({"scheme": s, "arm": a, "threshold": np.round(np.arange(0.20, 0.81, 0.05), 2), "net_benefit": e.net_benefit(a)}))
    pd.concat(nb).to_csv(out / "net_benefit.csv", index=False)
    fd = fold_deltas(run, pscheme, *primary) if pscheme in ev else pd.DataFrame()
    fd.to_csv(out / "primary_fold_deltas.csv", index=False)
    site = _site_table(run, ev)
    site.to_csv(out / "site_recalibration.csv", index=False)
    pooled = recal.pooled(site)
    pooled.to_csv(out / "site_recalibration_pooled.csv", index=False)
    figs = make_figures(ev, comp, arm_tab, primary, out / "figures", fmt, dpi, primary_scheme=pscheme)
    sf = site_figure(site, out / "figures", fmt, dpi)
    if sf:
        figs.append(sf)

    L = [f"# Framework v3 results - run `{run.dir.name}`", "",
         f"{run.n} events, {len(set(run.groups))} residents, base rate {run.y.mean():.3f}. Raw notes; views: {', '.join(cfg['views'])}. "
         f"Random effects: {cfg.get('re_mode', 'both')} (facility and resident); schemes: {', '.join(SCHEME_LABEL[x] for x in run.schemes)}. "
         f"Repeats: {cfg['repeats']} x {cfg['n_outer_folds']}-fold; {cfg.get('cluster_bootstrap', 'two_stage')} cluster bootstrap, B = {run.B}.", ""]
    # ---- 1. decision metrics first ------------------------------------------------------------------------------------------
    L += ["## 1. Decision metrics (what a reviewer queue would see)", "",
          "Top-k% PPV is the share of the highest-risk events that were really avoidable; lift is relative to the base rate. "
          "Net benefit is in `net_benefit.csv` and `figures/04_decision_curve`.", ""]
    keep = ["arm", "top10_PPV", "top10_lift", "top20_PPV", "top20_lift", "Brier", "cal_slope", "cal_intercept"]
    for s in ev:
        t = arm_tab[(arm_tab.scheme == s) & ~arm_tab.arm.str.startswith(("ABL_", "DROP_"))]
        L += [f"### {s}", "", md_table(t[keep])]
    # ---- 2. discrimination -------------------------------------------------------------------------------------------------------
    L += ["## 2. Discrimination", ""]
    for s in ev:
        t = arm_tab[arm_tab.scheme == s]
        L += [f"### {s}", "", md_table(t[["arm", "AUROC", "AUROC_lo", "AUROC_hi", "AUROC_boot_bias", "AUPRC"]])]
    L += ["`AUROC_boot_bias` = mean bootstrap AUROC minus the point estimate; a clearly non-zero value means the percentile CI is shifted "
          "and the interval should be read with that offset in mind.", ""]
    # ---- 3. primary ----------------------------------------------------------------------------------------------------------------
    L += ["## 3. Pre-specified primary comparison", ""]
    pr = comp[comp.is_primary & (comp.scheme == pscheme)] if len(comp) else pd.DataFrame()
    if len(pr):
        r = pr.iloc[0]
        L.append(f"**{r.a} vs {r.b}** ({SCHEME_LABEL[pscheme]}): change in AUROC **{r.dAUROC:+.4f}** (95% CI {r.dAUROC_lo:+.4f} to {r.dAUROC_hi:+.4f}), "
                 f"p = {r.p_z:.3g}; log-loss improvement {r.dLogLoss:+.4f} ({r.dLogLoss_lo:+.4f} to {r.dLogLoss_hi:+.4f}); top-10% PPV difference {r.dTop10_PPV:+.3f}.")
    if len(fd):
        L.append(f"\nFold-level consistency: positive in {(fd.dAUROC > 0).sum()} of {len(fd)} outer folds (range {fd.dAUROC.min():+.3f} to {fd.dAUROC.max():+.3f}).")
    other = comp[(comp.scheme != pscheme) & (comp.family == "primary")] if len(comp) else comp
    if len(other):
        L += ["", "In the harder validation schemes:", "", md_table(other[["scheme", "a", "b", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_z", "dTop10_PPV"]])]
    # ---- 4. site recalibration -----------------------------------------------------------------------------------------------------
    L += ["", "## 4. Site recalibration (leave-facility-out)", "",
          f"For each held-out facility the intercept is refit on its earliest {int(100 * float(cfg.get('recal_frac', 0.3)))}% of events (slope fixed) "
          "and the remaining events are scored with and without the shift. Ranking metrics (AUROC, top-k PPV) cannot change. "
          "If log-loss gets WORSE after the refit, the facility is too small for its own intercept to be estimated reliably: keep the pooled intercept there.", ""]
    if len(pooled):
        L += [md_table(pooled[["arm", "n_facilities", "n_eval", "offset", "logloss_before", "logloss_after", "brier_before", "brier_after", "ece_before", "ece_after"]])]
    else:
        L += ["_(no facility scheme, or no facility had enough events)_", ""]
    # ---- 5. what the views add --------------------------------------------------------------------------------------------------------
    L += [f"## 5. What the views add, and what random effects change (exploratory, {pscheme} scheme)", ""]
    cc = comp[comp.scheme == pscheme] if len(comp) else comp
    for fam, g in (cc.groupby("family", sort=False) if len(cc) else []):
        if fam == "primary":
            continue
        L += [f"### {fam}", "", md_table(g[["a", "b", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_z", "p_holm", "dLogLoss", "dTop10_PPV"]])]
    L += ["Holm/BH adjustments are within the named family and use p_z = 2*Phi(-|d|/SE_boot).", ""]
    if cfg.get("interpret", True):
        raw_i = load_interpretation(run.dir)
        if raw_i:
            il, ifigs = interpretation_report(run, raw_i, out, pscheme, fmt, dpi)
            L += il
            figs = list(figs) + ifigs
    al, afigs = audit_section(run.dir, out, fmt)
    if al:
        L += al
        figs = list(figs) + afigs
    L += ["## Figures", ""] + [f"* `figures/{f}`" if not f.startswith("interpretation/") else f"* `{f}`" for f in figs]
    L += ["", "## Reading this report honestly", "",
          "* ONE pre-specified primary comparison; everything else is exploratory.",
          "* Predictions for facilities/residents that were not in training use random effect 0 (marginal prediction); the `__noRE` arms show what modelling the "
          "site and resident effects changes on the same splits. With a small number of facilities the facility variance is imprecise and unseen-site predictions "
          "carry that uncertainty (see the two-stage bootstrap intervals and the per-facility AUROC columns in `arm_metrics.csv`).",
          "* Gains are measured against the structured baseline with the same learner (S_LR) and against shuffled-text controls.",
          "* Notes are raw survey narratives written around the transfer; they can carry hindsight. The label ceiling (how reliably teams judged 'avoidable') is unknown, "
          "so absolute AUROC should not be read as a clinical ceiling.",
          "* Baseline chronic-pain narratives (Q11/Q13) are not used: too few events have them (about 9%) and they hold no process phrases.",
          "* Models trained on survey narratives are not EHR models; the structured side maps to SNF EHR data, the text side needs the facility's own pre-transfer notes and a re-validation."]
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out / "REPORT.md"
