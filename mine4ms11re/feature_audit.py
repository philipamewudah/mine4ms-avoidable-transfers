"""
Feature audit: from the raw export to the model input (descriptive; nothing here selects features or changes a model).

Stages (each is a table in `feature_audit/` and a figure in `feature_audit/figures/`)
  1  column_inventory.csv      every column of the raw export: what it is, how often it is blank on the analysed events, whether a feature or a
                               narrative reads it, or why it is never read
  2  funnel.csv                counts from raw columns -> read -> emitted features -> columns after pre-processing -> model inputs (structured + text)
  3  feature_lineage.csv       one row per dictionary feature (all tiers): source columns, raw blank share, how the value is derived, derived missing
                               share, hidden missingness (blank coded as 0), imputation rule, missing flag, fate in the pre-processor
  4  final_matrix.csv          columns the pre-processor hands to a model (fit on all events for display; in a run it is refit in every training fold)
  5  missingness_mechanism.csv per column with missing values: dependence on outcome, facility and the other observed columns -> a reading
                               MCAR (testable: Little's test), MAR (plausible if explained by observed data; not testable), MNAR (not testable; outcome
                               signal + delta sensitivity are the warning and the stress test)
  6  imputation_effects.csv    what imputation did to each column (variance shrinkage, shift)
     imputation_sensitivity.csv out-of-fold AUROC of the structured model under alternative imputation strategies
     mnar_delta_sensitivity.csv shift the imputed cells by +/- delta and re-score
  7  text_presence.csv         narrative fields: how often present, by facility and by outcome (documentation habits are a missingness mechanism too)

Names and dates of birth are never read here; the inventory holds column names and counts only.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .classifiers import grouped_folds
from .features import FEATURES, StructuredBlock
from .missingness import audit_structured, impute_rule, to_float
from .missingness_tests import delta_sensitivity, little_mcar, missingness_mar_diagnostics
from .narratives import CORPORA, PLACEHOLDER_CORPORA, build_corpora, corpus_stats
from .preprocess import FoldPreprocessor
from .survey import SurveyData, is_missing

BLUE, ORANGE, AQUA, VIOLET, GRAY, RED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8f98", "#d64545"
VERDICT_COLOR = {"no evidence against MCAR": GRAY, "MAR-compatible": BLUE, "possible MNAR": ORANGE}


# ---------------------------------------------------------------------------------------------------------------------
def _fmt(x, nd=2):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def column_inventory(sv: SurveyData) -> pd.DataFrame:
    inv = sv.inventory.copy() if sv.inventory is not None else pd.DataFrame(columns=["column", "status", "pct_blank", "n_nonblank", "n_unique"])
    feat_cols: Dict[str, List[str]] = {}
    for f in FEATURES:
        for c in f.cols:
            feat_cols.setdefault(c, []).append(f.name)
    text_cols = {c: k.key for k in CORPORA for c in k.cols}
    reads, why = [], []
    for _, r in inv.iterrows():
        c, st = r["column"], r["status"]
        used_f, used_t = feat_cols.get(c, []), text_cols.get(c)
        if used_f or used_t:
            reads.append("features" if used_f and not used_t else "narrative" if used_t and not used_f else "features + narrative")
            why.append(", ".join(used_f[:4]) + (" ..." if len(used_f) > 4 else "") + (f"narrative: {used_t}" if used_t else ""))
        elif st == "predictor-table candidate":
            reads.append("not read")
            why.append("no dictionary feature or narrative uses it")
        else:
            reads.append("not read")
            why.append(st)
    inv["read_by"], inv["detail"] = reads, why
    absent = sorted({c for f in FEATURES for c in f.cols} - set(inv["column"]))
    if absent:
        inv = pd.concat([inv, pd.DataFrame([dict(column=c, status="expected by the registry but ABSENT from the export", pct_blank=np.nan, n_nonblank=np.nan,
                                                  n_unique=np.nan, read_by="absent", detail="treated as not selected") for c in absent])], ignore_index=True)
    return inv


def feature_lineage(sv: SurveyData, blk: StructuredBlock, pre: FoldPreprocessor, y: np.ndarray) -> pd.DataFrame:
    df, X = sv.df, blk.X
    rep = {r["column"]: r for r in pre.report_}
    rows = []
    for f in FEATURES:
        srcs = list(f.cols)
        present = [c for c in srcs if c in df.columns]
        blanks = np.column_stack([is_missing(df[c]).to_numpy() for c in present]) if present else np.zeros((len(df), 0), bool)
        any_blank = blanks.all(axis=1) if blanks.shape[1] else np.ones(len(df), bool)            # every source blank
        per_src = "; ".join(f"{c}: {100 * is_missing(df[c]).mean():.1f}%" for c in present)
        row = dict(feature=f.name, domain=f.domain, tier=f.tier, kind=f.kind, survey_items=f.survey_items, source_columns=", ".join(srcs),
                   n_sources=len(srcs), n_sources_present=len(present), raw_blank_by_source=per_src,
                   raw_all_sources_blank_pct=round(100 * float(any_blank.mean()), 2) if srcs else np.nan, derivation=f.survey_rule, note=f.note)
        if f.tier == "C" or f.fn is None:
            row.update(status="not emitted: EHR-only (no survey source)")
        elif f.collapse_to:
            row.update(status=f"not emitted: identical to {f.collapse_to} in a one-time snapshot")
        elif srcs and not present:
            row.update(status="emitted but every source column is absent from the export")
        else:
            cols = blk.columns[blk.columns["feature"] == f.name]
            row["status"] = "emitted"
            row["emitted_columns"] = ", ".join(cols["column"].tolist()[:6]) + (" ..." if len(cols) > 6 else "")
            row["n_emitted_columns"] = len(cols)
            tot_n = len(y)
            if f.kind in ("cat", "te"):
                unk = [c for c in cols["column"] if c.endswith("=unknown")]
                share = float(X[unk[0]].mean()) if unk else (float((X[cols["column"].iloc[0]].astype(str).str.lower() == "unknown").mean()) if (f.kind == "te" and len(cols)) else 0.0)
                row["derived_missing_pct"] = round(100 * share, 2)
                row["imputation"] = "unknown level" if f.kind == "cat" else impute_rule("te", None)
            else:
                c0 = cols["column"].iloc[0]
                v = X[c0].to_numpy(dtype=float)
                row["derived_missing_pct"] = round(100 * float(np.isnan(v).mean()), 2)
                row["imputation"] = impute_rule(f.kind, f.fill, f.xform)
                ok = ~np.isnan(v)
                if ok.any():
                    row["derived_mean_if_observed"] = round(float(v[ok].mean()), 4)
                    row["derived_sd_if_observed"] = round(float(v[ok].std()), 4)
                    row["derived_min"], row["derived_max"] = float(v[ok].min()), float(v[ok].max())
                if f.kind == "bin" and f.fill == "zero":
                    hidden = int((any_blank & (np.nan_to_num(v, nan=0.0) == 0)).sum())
                    row["hidden_missing_n"] = hidden                                         # blank in the survey, recorded as 0 (absence)
                    row["hidden_missing_pct"] = round(100 * hidden / tot_n, 2)
                if present and f.kind in ("cont", "ord", "count"):
                    raw_num = pd.to_numeric(df[present[0]].astype(str).str.extract(r"(-?\d+(?:\.\d+)?)", expand=False), errors="coerce")
                    row["n_set_missing_by_range_rule"] = int((raw_num.notna().to_numpy() & np.isnan(v)).sum()) if len(present) == 1 else np.nan
                pr = rep.get(c0)
                if pr is not None:
                    row["missing_flag_added"] = bool(pr["flag"])
                    row["preprocessor_fate"] = pr["dropped"] or "kept"
        rows.append(row)
    return pd.DataFrame(rows)


def final_matrix(pre: FoldPreprocessor, blk: StructuredBlock) -> pd.DataFrame:
    meta = blk.columns.set_index("column")
    rows = []
    kept = {}
    for sp in pre.spec_:
        c = sp["column"]
        kept[c] = sp
    for r in pre.report_:
        c = r["column"]
        sp = kept.get(c)
        outs = []
        if sp is not None:
            if sp["kind"] == "te":
                outs = [c + "__te"]
            elif sp["kind"] == "flagonly":
                outs = [c + "__miss"]
            else:
                outs = [c] + ([c + "__miss"] if sp.get("flag") else [])
        rows.append(dict(column=c, feature=meta.loc[c, "feature"] if c in meta.index else "", domain=meta.loc[c, "domain"] if c in meta.index else "", kind=r["kind"],
                         n_missing=r["n_missing"], imputation=r["rule"], fill_value=r["fill"], missing_flag=bool(r["flag"]), dropped_reason=r["dropped"],
                         model_inputs=", ".join(outs), n_model_inputs=len(outs)))
    return pd.DataFrame(rows)


def funnel(sv: SurveyData, inv: pd.DataFrame, lineage: pd.DataFrame, final: pd.DataFrame, cfg=None) -> pd.DataFrame:
    m = sv.meta
    st = inv["status"].value_counts().to_dict()
    n_raw_cols = int(len(inv[inv["status"] != "expected by the registry but ABSENT from the export"]))
    read = inv[inv["read_by"].isin(["features", "narrative", "features + narrative"])]
    text_dims = []
    if cfg is not None:
        vc = getattr(cfg, "view_cfg", {}) or {}
        text_dims = [f"{k}" for k in getattr(cfg, "views", [])]
    rows = [
        ("rows in the CSV", m.get("rows_in_csv"), "events"),
        ("after removing Qualtrics artefact rows", m.get("rows_after_artefact_removal"), "events"),
        ("with a parseable label (analysed events)", m.get("n_events"), "events"),
        ("distinct residents (linkage rule: %s)" % m.get("resident_linkage", {}).get("rule", "id"), m.get("n_residents"), "residents"),
        ("facilities", m.get("n_facilities"), "facilities"),
        ("columns in the raw export", n_raw_cols, "columns"),
        ("  analyst-derived or Text-iQ columns dropped on load", st.get("analyst-derived column (dropped on load)", 0) + st.get("Text-iQ topic column (dropped)", 0), "columns"),
        ("  Section 4-5, label and T0 anchor (never predictors)", st.get("Section 4-5 (excluded by design)", 0) + st.get("label (Q65)", 0) + st.get("transfer date: anchor T0 only", 0), "columns"),
        ("  resident identity / linkage and survey metadata", st.get("resident identity / linkage", 0) + st.get("survey metadata", 0), "columns"),
        ("columns read by a feature or a narrative", int(len(read)), "columns"),
        ("dictionary features in the registry", int(len(lineage)), "features"),
        ("  EHR-only or collapsed (not emitted)", int((~lineage["status"].eq("emitted")).sum()), "features"),
        ("features emitted from the survey", int(lineage["status"].eq("emitted").sum()), "features"),
        ("columns emitted (categoricals expanded)", int(len(final)), "columns"),
        ("  dropped by the pre-processor (constant or >=95% missing)", int((final["dropped_reason"].astype(str) != "").sum()), "columns"),
        ("  value columns kept", int(((final["dropped_reason"].astype(str) == "") & final["model_inputs"].astype(str).ne("")).sum()), "columns"),
        ("  missing-value flags added", int(final["model_inputs"].astype(str).str.contains("__miss").sum()), "columns"),
        ("structured model inputs (values + flags)", int(final["n_model_inputs"].sum()), "inputs"),
    ]
    return pd.DataFrame(rows, columns=["stage", "count", "unit"])


# ---------------------------------------------------------------------------------------------------------------------
def facility_dependence(X: pd.DataFrame, colmeta: pd.DataFrame, facility: np.ndarray, min_n: int = 20) -> pd.DataFrame:
    rows = []
    fac = pd.Series(facility).astype(str)
    for _, r in colmeta.iterrows():
        c = r["column"]
        if r["kind"] == "te":
            continue
        m = ~np.isfinite(pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float))
        if m.sum() < min_n or (~m).sum() < min_n:
            continue
        tab = pd.crosstab(fac, m)
        tab = tab[tab.sum(axis=1) >= 5]
        if tab.shape[0] < 2 or tab.shape[1] < 2:
            continue
        chi, p, dof, _ = chi2_contingency(tab.to_numpy())
        v = float(np.sqrt(chi / (tab.to_numpy().sum() * (min(tab.shape) - 1))))
        share = (tab[True] / tab.sum(axis=1)) if True in tab.columns else pd.Series(0.0, index=tab.index)
        rows.append(dict(column=c, p_facility_nominal=float(p), cramers_v_facility=v, facility_missing_min=float(share.min()), facility_missing_max=float(share.max())))
    return pd.DataFrame(rows)


def mechanism_table(blk: StructuredBlock, y, groups, facility, mar: pd.DataFrame, aud: pd.DataFrame, fac_dep: pd.DataFrame) -> pd.DataFrame:
    t = aud[["column", "feature", "tier", "kind", "n_missing", "pct_missing", "pct_missing_avoidable", "pct_missing_not_avoidable", "fisher_p_nominal"]].copy()
    t = t[t["n_missing"] > 0]
    if len(mar):
        t = t.merge(mar[["column", "p_covariates_nominal", "cv_auroc_missing_from_covariates", "p_outcome_nominal", "cv_auroc_with_outcome"]], on="column", how="left")
    if len(fac_dep):
        t = t.merge(fac_dep, on="column", how="left")
    for col in ("p_covariates_nominal", "cv_auroc_missing_from_covariates", "p_outcome_nominal", "p_facility_nominal", "cramers_v_facility"):
        if col not in t:
            t[col] = np.nan

    def read(r):
        if r["n_missing"] < 20:
            return "too few missing cells to assess"
        fac = np.isfinite(r["p_facility_nominal"]) and r["p_facility_nominal"] < 0.05 and r["cramers_v_facility"] >= 0.10
        cov = np.isfinite(r["p_covariates_nominal"]) and r["p_covariates_nominal"] < 0.05 and np.isfinite(r["cv_auroc_missing_from_covariates"]) and r["cv_auroc_missing_from_covariates"] >= 0.60
        out = (np.isfinite(r["p_outcome_nominal"]) and r["p_outcome_nominal"] < 0.05) or (np.isfinite(r["fisher_p_nominal"]) and r["fisher_p_nominal"] < 0.05)
        if np.isfinite(r["cv_auroc_missing_from_covariates"]) and r["cv_auroc_missing_from_covariates"] >= 0.90:
            return "MAR-compatible"                      # near-deterministic from other items: skip logic or a conditional item, not a random loss
        if out:
            return "possible MNAR"
        if fac or cov:
            return "MAR-compatible"
        return "no evidence against MCAR"
    t["reading"] = t.apply(read, axis=1)
    t["structural_likely"] = t["cv_auroc_missing_from_covariates"] >= 0.90
    t["depends_on"] = t.apply(lambda r: ", ".join(k for k, ok in (("facility", np.isfinite(r["p_facility_nominal"]) and r["p_facility_nominal"] < 0.05),
                                                                  ("other observed columns", np.isfinite(r["p_covariates_nominal"]) and r["p_covariates_nominal"] < 0.05),
                                                                  ("outcome", (np.isfinite(r["p_outcome_nominal"]) and r["p_outcome_nominal"] < 0.05) or (np.isfinite(r["fisher_p_nominal"]) and r["fisher_p_nominal"] < 0.05))) if ok), axis=1)
    return t.sort_values("pct_missing", ascending=False).reset_index(drop=True)


def imputation_effects(blk: StructuredBlock, pre: FoldPreprocessor) -> pd.DataFrame:
    X, rows = blk.X, []
    kinds = blk.columns.set_index("column")
    for sp in pre.spec_:
        c = sp["column"]
        if sp["kind"] not in ("num", "bin"):
            continue
        k = kinds.loc[c]
        v = to_float(X[c], k["xform"] if sp["kind"] == "num" else "")
        miss = np.isnan(v)
        if not miss.any():
            continue
        fill = sp["fill"]
        vv = np.where(miss, fill, v)
        rows.append(dict(column=c, feature=k["feature"], kind=k["kind"], n_imputed=int(miss.sum()), pct_imputed=round(100 * miss.mean(), 2),
                         rule=impute_rule(k["kind"], k["fill"], k["xform"]), fill_value=float(fill),
                         mean_observed=float(np.nanmean(v)), mean_after=float(vv.mean()),
                         sd_observed=float(np.nanstd(v)), sd_after=float(vv.std()),
                         sd_ratio_after_over_observed=float(vv.std() / np.nanstd(v)) if np.nanstd(v) > 0 else np.nan,
                         missing_flag=bool(sp.get("flag"))))
    return pd.DataFrame(rows).sort_values("pct_imputed", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def imputation_sensitivity(blk: StructuredBlock, y, groups, seed: int = 42, max_missing_pct: float = 20.0) -> pd.DataFrame:
    """Same splits, same logistic model, four ways of handling missing cells. Descriptive: differences are small relative to their noise unless large."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    y = np.asarray(y).astype(int)
    X, cm = blk.X, blk.columns
    folds = grouped_folds(y, groups, 5, seed)
    nonte = cm[cm["kind"] != "te"].reset_index(drop=True)
    miss_pct = {c: 100 * float((~np.isfinite(pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float))).mean()) for c in nonte["column"]}
    low = nonte[nonte["column"].map(lambda c: miss_pct[c] <= max_missing_pct)].reset_index(drop=True)

    def lr_oof(make) -> tuple:
        oof, fa = np.zeros(len(y)), []
        for tr, va in folds:
            A, B = make(tr, va)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mdl = LogisticRegression(C=0.3, max_iter=3000).fit(A, y[tr])
            oof[va] = mdl.decision_function(B)
            fa.append(roc_auc_score(y[va], oof[va]))
        return float(roc_auc_score(y, oof)), float(np.std(fa))

    def current(tr, va, meta=nonte, flags=True):
        p = FoldPreprocessor(meta, min_missing=0.01 if flags else 2.0, seed=seed)
        return p.fit_transform_train(X.iloc[tr], y[tr], groups[tr]), p.transform(X.iloc[va])

    def iterative(tr, va):
        M = np.column_stack([to_float(X[c], x) for c, x in zip(nonte["column"], nonte["xform"])])
        keep = np.isfinite(M[tr]).any(0) & (np.nanstd(M[tr], 0) > 1e-9)
        imp = IterativeImputer(max_iter=5, random_state=seed, initial_strategy="median", skip_complete=True)
        A, B = imp.fit_transform(M[tr][:, keep]), imp.transform(M[va][:, keep])
        mu, sd = A.mean(0), A.std(0) + 1e-9
        return (A - mu) / sd, (B - mu) / sd

    res = []
    for name, fn, desc in [
        ("current: median/mode + missing flags", current, "the pre-registered handling"),
        ("median/mode, no missing flags", lambda tr, va: current(tr, va, flags=False), "tests whether the flags carry signal"),
        (f"drop columns with >{max_missing_pct:.0f}% missing", lambda tr, va: current(tr, va, meta=low), "less imputation"),
        ("iterative (regression) imputation, no flags", iterative, "values predicted from the other columns, one imputation")]:
        a, sd = lr_oof(fn)
        res.append(dict(strategy=name, oof_AUROC=a, sd_over_folds=sd, note=desc))
    out = pd.DataFrame(res)
    out["dAUROC_vs_current"] = out["oof_AUROC"] - out["oof_AUROC"].iloc[0]
    return out


# ---------------------------------------------------------------------------------------------------------------------
def text_presence(sv: SurveyData, y, facility) -> pd.DataFrame:
    texts = build_corpora(sv.df)
    stats = corpus_stats(texts, np.asarray(y).astype(int)).set_index("corpus")
    fac = pd.Series(facility).astype(str)
    rows = []
    for k in CORPORA:
        pres = np.array([bool(t) for t in texts[k.key]])
        raw_blank = np.logical_and.reduce([is_missing(sv.df[c]).to_numpy() if c in sv.df.columns else np.ones(len(sv.df), bool) for c in k.cols])
        tab = pd.crosstab(fac, pres)
        tab = tab[tab.sum(axis=1) >= 5]
        p = float(chi2_contingency(tab.to_numpy())[1]) if tab.shape[0] > 1 and tab.shape[1] > 1 else np.nan
        sh = (tab[True] / tab.sum(axis=1)) if True in tab.columns else pd.Series(0.0, index=tab.index)
        rows.append(dict(corpus=k.key, survey_items=k.survey_items, n_present=int(pres.sum()), pct_present=round(100 * pres.mean(), 2),
                         pct_blank_in_raw=round(100 * raw_blank.mean(), 2), pct_set_empty_by_cleaning=round(100 * float(((~raw_blank) & ~pres).mean()), 2),
                         median_words_if_present=stats.loc[k.key, "median_words_if_present"], avoidable_if_present=stats.loc[k.key, "prevalence_if_present"],
                         avoidable_if_absent=stats.loc[k.key, "prevalence_if_absent"], p_facility_nominal=p,
                         facility_present_min=float(sh.min()) if len(sh) else np.nan, facility_present_max=float(sh.max()) if len(sh) else np.nan,
                         handling="empty string + presence flag; no note gives exact zeros in every text view", note=k.note,
                         modelled=k.key in ("nursing_shift_notes", "sbar_condition_change")))
    for name, why in PLACEHOLDER_CORPORA:
        rows.append(dict(corpus=name, survey_items="-", note=why, modelled=False, handling="no survey source"))
    return pd.DataFrame(rows)


def facility_missing_matrix(blk: StructuredBlock, facility, columns: List[str]) -> pd.DataFrame:
    fac = pd.Series(facility).astype(str).reset_index(drop=True)
    M = pd.DataFrame({c: ~np.isfinite(pd.to_numeric(blk.X[c], errors="coerce").to_numpy(dtype=float)) for c in columns})
    M["facility"] = fac
    return M.groupby("facility").mean()


# ---------------------------------------------------------------------------------------------------------------------
def _style(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color="#e6e8ec", lw=0.6)
    ax.set_axisbelow(True)


def _short(s: str, n: int = 34) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "..."


def audit_figures(tabs: Dict[str, pd.DataFrame], out: Path, fmt: str = "png", dpi: int = 160) -> List[str]:
    out.mkdir(parents=True, exist_ok=True)
    made = []

    def save(fig, name):
        p = out / f"{name}.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        made.append(p.name)

    # A1 funnel -----------------------------------------------------------------------------------------------------------
    fu = tabs["funnel"]
    f2 = fu[fu["unit"].isin(["columns", "features", "inputs"])].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.4, 0.38 * len(f2) + 1.0))
    ys = np.arange(len(f2))[::-1]
    sub = f2["stage"].str.startswith("  ")
    ax.barh(ys, f2["count"], color=[GRAY if s else BLUE for s in sub], height=0.62)
    for y_, c in zip(ys, f2["count"]):
        ax.text(c + max(f2["count"]) * 0.01, y_, f"{int(c)}", va="center", fontsize=8.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([s.strip() for s in f2["stage"]], fontsize=8.5)
    ax.set_title("From the raw export to the model input", loc="left", fontsize=11)
    _style(ax)
    save(fig, "A1_funnel")

    # A2 missingness by feature ---------------------------------------------------------------------------------------------
    mt = tabs["missingness_mechanism"]
    top = mt.sort_values("pct_missing", ascending=False).head(25).iloc[::-1]
    if len(top):
        fig, ax = plt.subplots(figsize=(8.4, 0.3 * len(top) + 1.2))
        ax.barh(range(len(top)), top["pct_missing"], color=[VERDICT_COLOR.get(r, GRAY) for r in top["reading"]], height=0.66)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([_short(c) for c in top["column"]], fontsize=8)
        ax.set_xlabel("% of events with the value missing after derivation")
        ax.set_title("Where the structured data are missing, and what the missingness looks like", loc="left", fontsize=11)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=v, label=k) for k, v in VERDICT_COLOR.items()], frameon=False, fontsize=8, loc="lower right")
        _style(ax)
        save(fig, "A2_missingness_by_feature")

    # A3 hidden missingness (blank coded as 0) ---------------------------------------------------------------------------------
    ln = tabs["feature_lineage"]
    hid = ln[(ln.get("hidden_missing_pct", pd.Series(dtype=float)) > 0)].sort_values("hidden_missing_pct", ascending=False).head(20).iloc[::-1] if "hidden_missing_pct" in ln else pd.DataFrame()
    if len(hid):
        fig, ax = plt.subplots(figsize=(8.4, 0.3 * len(hid) + 1.2))
        ax.barh(range(len(hid)), hid["hidden_missing_pct"], color=VIOLET, height=0.66)
        ax.set_yticks(range(len(hid)))
        ax.set_yticklabels([_short(c) for c in hid["feature"]], fontsize=8)
        ax.set_xlabel("% of events where every source item is blank but the feature is recorded as 0")
        ax.set_title("Hidden missingness: blank answers read as 'absent'", loc="left", fontsize=11)
        _style(ax)
        save(fig, "A3_hidden_missingness")

    # A4 site pattern heatmap -------------------------------------------------------------------------------------------------
    hm = tabs.get("facility_missing")
    if hm is not None and len(hm) and hm.shape[1]:
        fig, ax = plt.subplots(figsize=(0.45 * hm.shape[1] + 3.2, 0.32 * hm.shape[0] + 1.6))
        im = ax.imshow(100 * hm.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=max(1, 100 * float(np.nanmax(hm.to_numpy()))))
        ax.set_xticks(range(hm.shape[1]))
        ax.set_xticklabels([_short(c, 22) for c in hm.columns], rotation=60, ha="right", fontsize=7.5)
        ax.set_yticks(range(hm.shape[0]))
        ax.set_yticklabels([_short(c, 26) for c in hm.index], fontsize=7.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label("% missing", fontsize=8)
        ax.set_title("Missingness by facility (columns with the most missing cells)", loc="left", fontsize=11)
        save(fig, "A4_missingness_by_facility")

    # A5 mechanism scatter -----------------------------------------------------------------------------------------------------
    ms = mt[mt["n_missing"] >= 20]
    if len(ms):
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        for k, v in VERDICT_COLOR.items():
            d = ms[ms["reading"] == k]
            ax.scatter(d["pct_missing"], d["cv_auroc_missing_from_covariates"], s=32, color=v, label=f"{k} ({len(d)})", alpha=0.85)
        ax.axhline(0.6, color="#c9ccd1", lw=0.8, ls="--")
        ax.axhline(0.5, color="#e1e3e6", lw=0.8)
        ax.set_xlabel("% of events missing")
        ax.set_ylabel("AUROC of predicting the missing cells\nfrom the other observed columns (grouped CV)")
        ax.set_title("Is missingness explained by observed data?", loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=8)
        _style(ax, "y")
        save(fig, "A5_missingness_mechanism")

    # A6 imputation effect on variance --------------------------------------------------------------------------------------------
    ie = tabs.get("imputation_effects")
    if ie is not None and len(ie):
        d = ie[ie["kind"] != "bin"].sort_values("pct_imputed", ascending=False).head(20).iloc[::-1]
        if len(d):
            fig, ax = plt.subplots(figsize=(8.4, 0.3 * len(d) + 1.2))
            ax.barh(range(len(d)), d["sd_ratio_after_over_observed"], color=AQUA, height=0.66)
            ax.axvline(1.0, color="#9aa0a6", lw=0.8)
            ax.set_yticks(range(len(d)))
            ax.set_yticklabels([f"{_short(c, 28)}  ({p:.0f}% imputed)" for c, p in zip(d["column"], d["pct_imputed"])], fontsize=8)
            ax.set_xlabel("spread after imputation / spread of the observed values (1 = unchanged)")
            ax.set_title("Single imputation shrinks the spread of a column", loc="left", fontsize=11)
            _style(ax)
            save(fig, "A6_imputation_variance")

    # A7 imputation strategies + MNAR delta curve -------------------------------------------------------------------------------
    isn, ds = tabs.get("imputation_sensitivity"), tabs.get("mnar_delta_sensitivity")
    if isn is not None and len(isn):
        fig, axs = plt.subplots(1, 2 if ds is not None and len(ds) else 1, figsize=(11.2 if ds is not None and len(ds) else 6.2, 3.8))
        axs = np.atleast_1d(axs)
        ax = axs[0]
        ys = np.arange(len(isn))[::-1]
        ax.scatter(isn["oof_AUROC"], ys, s=46, color=[BLUE] + [GRAY] * (len(isn) - 1), zorder=3)
        for y_, a, d in zip(ys, isn["oof_AUROC"], isn["dAUROC_vs_current"]):
            ax.text(a, y_ + 0.22, f"{a:.3f}" + ("" if d == 0 else f" ({d:+.3f})"), ha="center", fontsize=8)
        ax.set_yticks(ys)
        ax.set_yticklabels([_short(s_, 44) for s_ in isn["strategy"]], fontsize=8)
        lo, hi = float(isn["oof_AUROC"].min()), float(isn["oof_AUROC"].max())
        ax.set_xlim(lo - 0.03, hi + 0.03)
        ax.set_ylim(-0.6, len(isn) - 0.2)
        ax.set_xlabel("out-of-fold AUROC (difference from the current handling in brackets)")
        ax.set_title("Alternative imputation strategies", loc="left", fontsize=10.5)
        _style(ax)
        if len(axs) > 1:
            ax = axs[1]
            j = ds[ds.scope == "ALL (joint)"].sort_values("delta")
            ax.plot(j["delta"], j["oof_AUROC"], marker="o", color=ORANGE, label="all imputed cells together")
            for sc, d in ds[ds.scope != "ALL (joint)"].groupby("scope"):
                d = d.sort_values("delta")
                ax.plot(d["delta"], d["oof_AUROC"], color="#c9ccd1", lw=0.8)
            base = float(j.loc[j["delta"] == 0.0, "oof_AUROC"].iloc[0]) if (j["delta"] == 0.0).any() else float(j["oof_AUROC"].mean())
            ax.set_ylim(base - 0.03, base + 0.03)
            ax.set_xlabel("shift applied to imputed cells (SD units; binary: delta/2 probability)")
            ax.set_ylabel("out-of-fold AUROC")
            ax.set_title("MNAR stress test (delta adjustment)", loc="left", fontsize=10.5)
            ax.legend(frameon=False, fontsize=8)
            _style(ax, "y")
        save(fig, "A7_imputation_sensitivity")

    # A8 text presence by facility ---------------------------------------------------------------------------------------------------
    tp = tabs.get("text_presence_by_facility")
    if tp is not None and len(tp):
        fig, ax = plt.subplots(figsize=(8.4, 0.3 * len(tp) + 1.4))
        w = 0.4
        ys = np.arange(len(tp))[::-1]
        cols = [c for c in tp.columns if c in ("nursing_shift_notes", "sbar_condition_change")]
        for i, (c, colr) in enumerate(zip(cols, (BLUE, ORANGE))):
            ax.barh(ys + (i - 0.5) * w, 100 * tp[c], height=w, color=colr, label={"nursing_shift_notes": "Q28 shift notes", "sbar_condition_change": "Q33 SBAR"}[c])
        ax.set_yticks(ys)
        ax.set_yticklabels([_short(f, 30) for f in tp.index], fontsize=8)
        ax.set_xlabel("% of events with the note present after cleaning")
        ax.set_title("Documentation habits differ by facility", loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=8)
        _style(ax)
        save(fig, "A8_text_presence_by_facility")
    return made


# ---------------------------------------------------------------------------------------------------------------------
def run_feature_audit(sv: SurveyData, blk: StructuredBlock, y, groups, facility, out_dir: Path, cfg=None, sensitivity: bool = True, mechanism: bool = True,
                      fmt: str = "png", dpi: int = 160) -> Dict[str, pd.DataFrame]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y).astype(int)
    groups, facility = np.asarray(groups).astype(str), np.asarray(facility).astype(str)
    pre = FoldPreprocessor(blk.columns).fit(blk.X, y, groups)
    tabs: Dict[str, pd.DataFrame] = {}
    tabs["column_inventory"] = column_inventory(sv)
    tabs["feature_lineage"] = feature_lineage(sv, blk, pre, y)
    tabs["final_matrix"] = final_matrix(pre, blk)
    tabs["funnel"] = funnel(sv, tabs["column_inventory"], tabs["feature_lineage"], tabs["final_matrix"], cfg)
    aud = audit_structured(blk.X, blk.columns, y)
    tabs["structured_missingness"] = aud
    tabs["imputation_effects"] = imputation_effects(blk, pre)
    tabs["text_presence"] = text_presence(sv, y, facility)
    texts = build_corpora(sv.df)
    fac = pd.Series(facility).astype(str)
    tp = pd.DataFrame({k.key: pd.Series([bool(t) for t in texts[k.key]]).groupby(fac.values).mean() for k in CORPORA if k.key in ("nursing_shift_notes", "sbar_condition_change")})
    tabs["text_presence_by_facility"] = tp.sort_values(tp.columns[0]) if len(tp) else tp
    little = {"tested": False, "reason": "mechanism tests skipped"}
    if mechanism:
        little = little_mcar(blk.X, blk.columns)
        mar = missingness_mar_diagnostics(blk.X, blk.columns, y, groups)
        fd = facility_dependence(blk.X, blk.columns, facility)
        tabs["missingness_mechanism"] = mechanism_table(blk, y, groups, facility, mar, aud, fd)
        top_cols = tabs["missingness_mechanism"].head(18)["column"].tolist()
        tabs["facility_missing"] = facility_missing_matrix(blk, facility, top_cols) if top_cols else pd.DataFrame()
    else:
        t = aud[aud["n_missing"] > 0].copy()
        t["reading"] = "not assessed"
        tabs["missingness_mechanism"] = t
    if sensitivity:
        tabs["imputation_sensitivity"] = imputation_sensitivity(blk, y, groups)
        tabs["mnar_delta_sensitivity"] = delta_sensitivity(blk.X, blk.columns, y, groups)
    for k, v in tabs.items():
        if k in ("text_presence_by_facility", "facility_missing"):
            v.to_csv(out_dir / f"{k}.csv")
        else:
            v.to_csv(out_dir / f"{k}.csv", index=False)
    import json
    (out_dir / "little_mcar.json").write_text(json.dumps(little, indent=2, default=str))
    figs = audit_figures(tabs, out_dir / "figures", fmt, dpi)
    (out_dir / "figures_list.txt").write_text("\n".join(figs))
    return tabs
