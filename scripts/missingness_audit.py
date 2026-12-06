"""Missing-data audit for the structured predictors (descriptive; changes no model, imputation or prediction of the main run).

python scripts/missingness_audit.py --run aim3_v04          ->  results/manuscript/missingness/  (CSVs + MISSINGNESS_AUDIT.md)
python scripts/missingness_audit.py --run aim3_v04 --fast   ->  skip the two refitting sensitivity analyses

What is and is not testable
  MCAR : Little's (1988) test on the most-missing continuous / ordinal / count columns.                       (testable)
  MAR  : per column, does a model of the missing indicator on the other observed columns predict it?          (plausibility only)
  MNAR : not testable. Two checks: (a) does the OUTCOME still predict missingness after the observed columns   (warning sign)
         (b) delta-adjusted / tipping-point analysis: shift the imputed cells by +/- delta and re-score        (stress test)
Sensitivity analyses refit a plain logistic model on the same structured block with resident-grouped 5-fold CV; they show how far
the structured model's discrimination could move, not the GLMM's exact AUROC. Nothing here reads names, dates of birth or note text.
"""
import argparse
import json
import warnings

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from mine4ms_tx.config import BASE_DIR, Aim3Config, load_config
from mine4ms_tx.data import StudyData
from mine4ms11re.feature_audit import facility_dependence, imputation_effects, imputation_sensitivity, mechanism_table
from mine4ms11re.missingness import audit_structured
from mine4ms11re.missingness_tests import little_mcar, missingness_mar_diagnostics
from mine4ms11re.preprocess import FoldPreprocessor


def delta_no_flags(X, cm, y, groups, deltas=(-1.0, -0.5, 0.0, 0.5, 1.0), min_pct=5.0, max_columns=10, seed=42):
    """Tipping-point analysis WITHOUT the missing-value flags. With a flag in a linear model, shifting the imputed cells by a constant is
    absorbed by the flag's coefficient (x + d*flag), so the AUROC cannot move; dropping the flags makes the shift bite.
    Continuous: d in training-SD units (the pre-processor z-scores); binary: d/2 probability points, clipped to [0, 1]."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from mine4ms11re.classifiers import grouped_folds
    y = np.asarray(y).astype(int)
    kinds = dict(zip(cm["column"], cm["kind"]))
    prep = []
    for tr, va in grouped_folds(y, groups, 5, seed):
        pre = FoldPreprocessor(cm, seed=seed)
        A = pre.fit_transform_train(X.iloc[tr], y[tr], groups[tr]).astype(np.float64)
        B = pre.transform(X.iloc[va]).astype(np.float64)
        prep.append((tr, va, list(pre.names_), A, B))
    miss_pct = {c: 100 * float((~np.isfinite(pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float))).mean()) for c in cm["column"] if kinds[c] != "te"}
    targets = [c for c, pc in sorted(miss_pct.items(), key=lambda t: -t[1]) if pc >= min_pct][:max_columns]

    def score(cols, dd):
        oof = np.zeros(len(y))
        for tr, va, nm, A, B in prep:
            A2, B2 = A.copy(), B.copy()
            for c in cols:
                if c not in nm or c + "__miss" not in nm:
                    continue
                j, jm = nm.index(c), nm.index(c + "__miss")
                for M, F in ((A2, A), (B2, B)):
                    f = F[:, jm] > 0.5
                    M[f, j] = np.clip(M[f, j] + 0.5 * dd, 0.0, 1.0) if kinds[c] == "bin" else M[f, j] + dd
            keep = [k for k, n in enumerate(nm) if not n.endswith("__miss")]
            mdl = LogisticRegression(C=0.3, max_iter=3000).fit(A2[:, keep], y[tr])
            oof[va] = mdl.decision_function(B2[:, keep])
        return float(roc_auc_score(y, oof))

    rows = [dict(scope=scope, n_columns_shifted=len(cols), delta=dd, oof_AUROC=score(cols, dd))
            for scope, cols in [("ALL (joint)", targets)] + [(c, [c]) for c in targets] for dd in deltas]
    o = pd.DataFrame(rows)
    o["dAUROC_vs_delta0"] = o["oof_AUROC"] - o["scope"].map(o[o.delta == 0.0].set_index("scope")["oof_AUROC"])
    o["pct_missing"] = o["scope"].map(lambda sc: np.nan if sc.startswith("ALL") else round(miss_pct[sc], 2))
    return o


warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--run", default=None, help="main run whose configuration to use (default: --profile)")
ap.add_argument("--profile", default="full")
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
ap.add_argument("--fast", action="store_true", help="skip imputation and delta sensitivity (the slow parts)")
ap.add_argument("--delta-only", action="store_true", help="rerun only the delta (tipping-point) analysis -> mnar_delta_sensitivity.csv + DELTA_ONLY.md")
ap.add_argument("--out", default=None)
a = ap.parse_args()

cfg = load_config(a.profile)
if a.run:
    meta = json.loads((BASE_DIR / "results" / "runs" / a.run / "run_meta.json").read_text())
    cfg = Aim3Config(meta["config"]) if "config" in meta else cfg
d = StudyData(cfg, BASE_DIR / "results" / "cache", a.survey, a.messages)
out = BASE_DIR / "results" / "manuscript" / "missingness" if a.out is None else __import__("pathlib").Path(a.out)
out.mkdir(parents=True, exist_ok=True)

blk, y = d.block, np.asarray(d.y).astype(int)
groups, facility = np.asarray(d.resident).astype(str), np.asarray(d.facility).astype(str)
X, cm = blk.X, blk.columns
print(f"{len(y)} transfers, {X.shape[1]} structured columns")
if a.delta_only:
    ds = delta_no_flags(X, cm, y, groups)
    ds.to_csv(out / "mnar_delta_sensitivity.csv", index=False)
    per = ds[ds["scope"] != "ALL (joint)"]
    worst = per.loc[per["dAUROC_vs_delta0"].abs().groupby(per["scope"]).idxmax()][["scope", "pct_missing", "delta", "dAUROC_vs_delta0"]]
    Ld = ["# MNAR tipping-point (delta) sensitivity, structured model without missing-value flags", "",
          "Joint shift of the imputed cells of the most-missing columns:", "",
          ds[ds["scope"] == "ALL (joint)"][["delta", "oof_AUROC", "dAUROC_vs_delta0"]].to_markdown(index=False, floatfmt=".3f"), "",
          "Largest change per column:", "", worst.to_markdown(index=False, floatfmt=".3f"), "",
          f"Largest absolute change in AUROC across all shifts: {float(ds['dAUROC_vs_delta0'].abs().max()):.3f} (compare with the text gain, 0.035)."]
    (out / "DELTA_ONLY.md").write_text("\n".join(Ld))
    print(f"written: {out / 'DELTA_ONLY.md'}")
    raise SystemExit(0)

# 1 per-column missingness (overall, by outcome, Fisher test)
aud = audit_structured(X, cm, y)
aud.to_csv(out / "structured_missingness.csv", index=False)

# 2 mechanism tests
little = little_mcar(X, cm)
(out / "little_mcar.json").write_text(json.dumps(little, indent=2, default=str))
print("Little's MCAR:", {k: little.get(k) for k in ("tested", "statistic", "df", "p_value", "n_variables", "reason")})
mar = missingness_mar_diagnostics(X, cm, y, groups)
mar.to_csv(out / "mar_diagnostics.csv", index=False)
fd = facility_dependence(X, cm, facility)
mech = mechanism_table(blk, y, groups, facility, mar, aud, fd)
mech.to_csv(out / "missingness_mechanism.csv", index=False)

# 2b hidden missingness: checklist items left blank in the survey and read as "absent" (0) rather than missing
lin = pd.DataFrame()
try:
    from mine4ms11re.feature_audit import feature_lineage
    lin = feature_lineage(d.sv, blk, FoldPreprocessor(cm).fit(X, y, groups), y)
    keep = [c for c in ("feature", "kind", "raw_blank_pct", "derived_missing_pct", "hidden_missing_n", "hidden_missing_pct", "imputation", "missing_flag_added") if c in lin.columns]
    lin.to_csv(out / "feature_lineage.csv", index=False)
except Exception as e:  # the lineage table needs the v11 survey object; skip quietly if the layout differs
    print(f"[lineage] skipped: {type(e).__name__}: {e}")

# 3 what imputation did
pre = FoldPreprocessor(cm).fit(X, y, groups)
eff = imputation_effects(blk, pre)
eff.to_csv(out / "imputation_effects.csv", index=False)

# 4 sensitivity (refits)
isens = dsens = pd.DataFrame()
if not a.fast:
    print("imputation sensitivity ...")
    isens = imputation_sensitivity(blk, y, groups)
    isens["note"] = isens["note"].replace({"the pre-registered handling": "the handling used in the main analysis"})
    isens.to_csv(out / "imputation_sensitivity.csv", index=False)
    print("delta (tipping-point) sensitivity ...")
    dsens = delta_no_flags(X, cm, y, groups)
    dsens.to_csv(out / "mnar_delta_sensitivity.csv", index=False)

# 5 narrative fields: presence by outcome and facility (documentation habits are a missingness mechanism too)
pres = pd.DataFrame(d.notes.present(bool(cfg.hindsight_mask)), columns=d.notes.fields)
tp = pd.DataFrame({"field": pres.columns, "present_pct": 100 * pres.mean().values,
                   "present_pct_avoidable": 100 * pres[y == 1].mean().values, "present_pct_not_avoidable": 100 * pres[y == 0].mean().values})
fac_known = pd.Series(facility).replace({"nan": np.nan, "": np.nan, "None": np.nan})
byfac = pres.groupby(fac_known.values).mean() * 100
tp["facility_min_pct"], tp["facility_max_pct"] = byfac.min().values, byfac.max().values
tp.to_csv(out / "text_presence.csv", index=False)

# ---------------------------------------------------------------------------------------------------------------- report
fmt = lambda v, nd=3: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
L = ["# Missing-data audit of the structured predictors (descriptive; nominal p values)", "",
     f"Run configuration: `{a.run or a.profile}`. {len(y)} transfers, {X.shape[1]} structured columns, "
     f"{int((aud['n_missing'] > 0).sum())} with any missing value, {int((aud['pct_missing'] >= 1).sum())} with at least 1% missing.", ""]
L += ["## 1. Little's MCAR test", ""]
if little.get("tested"):
    L += [f"chi2 = {little['statistic']:.1f}, df = {little['df']}, p = {little['p_value']:.3g}, on {little['n_variables']} continuous/ordinal columns "
          f"({little['n_patterns_used']} of {little['n_patterns_total']} missingness patterns used; {little['n_rows']} transfers).",
          f"Columns: {', '.join(little['variables'])}.", "",
          "p < .05 rejects MCAR: missingness is related to the values or to other columns, so complete-case analysis would be biased; "
          "it does not distinguish MAR from MNAR.", ""]
else:
    L += [f"Not tested: {little.get('reason')}.", ""]

L += ["## 2. Mechanism reading per column (columns with >= 20 missing cells)", "",
      "Reading rules: `MAR-compatible` = missingness predicted by other observed columns or facility (cross-validated AUROC >= 0.60), or near-deterministic "
      "(AUROC >= 0.90: skip logic or conditional item); `possible MNAR` = the outcome still predicts missingness after the observed columns, or missingness "
      "differs by outcome (Fisher); `no evidence against MCAR` otherwise. MNAR cannot be confirmed from observed data, and the Fisher criterion "
      "also flags columns whose outcome difference is explained by other columns, so read `possible MNAR` as outcome-related missingness that deserves "
      "the delta check, not as a diagnosis.", ""]
show = mech[mech["n_missing"] >= 20][["column", "pct_missing", "pct_missing_avoidable", "pct_missing_not_avoidable", "cv_auroc_missing_from_covariates",
                                       "p_outcome_nominal", "depends_on", "reading"]]
L += [show.to_markdown(index=False, floatfmt=".3f") if len(show) else "(no column with >= 20 missing cells)", ""]
cnt = mech["reading"].value_counts()
L += ["Counts: " + "; ".join(f"{k}: {v}" for k, v in cnt.items()) + ".", ""]

L += ["## 3. What imputation did (largest share imputed)", "",
      eff.head(15)[["column", "pct_imputed", "rule", "sd_ratio_after_over_observed", "missing_flag"]].to_markdown(index=False, floatfmt=".2f") if len(eff) else "(nothing imputed)", ""]

if len(isens):
    L += ["## 4. Imputation sensitivity (structured logistic model, resident-grouped 5-fold CV)", "", isens.to_markdown(index=False, floatfmt=".3f"), "",
          "The flags row tests whether missingness itself carries signal (dAUROC < 0 without flags = informative missingness). These refits use a plain "
          "ridge logistic model without random effects, so read the differences between rows, not the absolute AUROC.", ""]
if len(dsens):
    j = dsens[dsens["scope"] == "ALL (joint)"][["delta", "oof_AUROC", "dAUROC_vs_delta0"]]
    per = dsens[dsens["scope"] != "ALL (joint)"]
    worst = per.loc[per["dAUROC_vs_delta0"].abs().groupby(per["scope"]).idxmax()][["scope", "pct_missing", "delta", "dAUROC_vs_delta0"]]
    rng = float(dsens["dAUROC_vs_delta0"].abs().max())
    L += ["## 5. MNAR tipping-point (delta) sensitivity", "",
          "Imputed cells of the most-missing columns (>= 5% missing, up to 10) shifted by delta (continuous: SD units; binary: delta/2 probability points), "
          "jointly and one column at a time, in the structured model WITHOUT missing-value flags (with flags, a linear model absorbs the shift exactly); "
          "the model is refit and re-scored.", "", "Joint shift:", "", j.to_markdown(index=False, floatfmt=".3f"), "",
          "Largest change per column:", "", worst.to_markdown(index=False, floatfmt=".3f"), "",
          f"Largest absolute change in AUROC across all shifts: {rng:.3f}. "
          + ("Small relative to the text gain (0.035): conclusions are robust to plausible MNAR departures." if rng < 0.015 else
             "Not negligible relative to the text gain (0.035): report as a sensitivity result and limitation."),
          "(The 0.015 cut-off is a rule of thumb, about half the text gain, not a formal test.)", ""]

if len(lin) and "hidden_missing_pct" in lin.columns:
    h = lin[pd.to_numeric(lin["hidden_missing_pct"], errors="coerce") >= 5].sort_values("hidden_missing_pct", ascending=False)
    cols = [c for c in ("feature", "kind", "raw_blank_pct", "hidden_missing_pct") if c in h.columns]
    L += ["## 5b. Hidden missingness: blank checklist items read as absent", "",
          "Checkbox items left blank are coded 0 (absent) rather than missing, so they never reach the tests above. Features where at least 5% of transfers "
          "were blank and coded 0:", "", h[cols].head(25).to_markdown(index=False, floatfmt=".1f") if len(h) else "(none)", "",
          "This is the usual convention for checklists (unchecked = not present) but it assumes blank means absent; it is a limitation rather than "
          "something the tests can check.", ""]

L += ["## 6. Narrative fields: presence by outcome and facility", "", tp.to_markdown(index=False, floatfmt=".1f"), ""]

L += ["## Draft text for the manuscript (check numbers before use)", ""]
if little.get("tested"):
    mnar_cols = mech[(mech["reading"] == "possible MNAR") & (mech["n_missing"] >= 20)]["column"].tolist()
    L += [f"Methods: We examined the missing-data mechanism with Little's test for data missing completely at random, logistic models of each missing-value "
          f"indicator on the other observed predictors and on the outcome, and a delta-adjusted sensitivity analysis that shifted imputed values by up to "
          f"1 SD (Supplementary Methods).", "",
          f"Results: Little's test rejected MCAR (chi2 = {little['statistic']:.0f}, df = {little['df']}, p {'< .001' if little['p_value'] < 0.001 else '= ' + format(little['p_value'], '.3f')})"
          if little["p_value"] < 0.05 else f"Results: Little's test did not reject MCAR (p = {little['p_value']:.2f})",
          f"; {cnt.get('MAR-compatible', 0)} columns were compatible with MAR and {len(mnar_cols)} showed an outcome-related pattern consistent with possible MNAR"
          + (f" ({', '.join(mnar_cols[:6])}{'...' if len(mnar_cols) > 6 else ''})" if mnar_cols else "") + "."]
    if len(dsens):
        L += [f" Shifting the imputed values changed the AUROC of the structured model by at most {rng:.3f}."]
(out / "MISSINGNESS_AUDIT.md").write_text("\n".join(L))
print(f"written: {out / 'MISSINGNESS_AUDIT.md'}")
