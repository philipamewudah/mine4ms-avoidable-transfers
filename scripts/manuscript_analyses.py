"""Analyses for the proof-of-concept manuscript (added 2026-11-17; descriptive / exploratory).

  A  Interpretable predictors
     S_LR (structured only) and TXT_LR_v11 (structured + text), the penalised logistic GLMMs of the main run, fitted
       (i) once on ALL events  -> point estimates, and
       (ii) on every crossed training fold -> stability (median OR across folds, 2.5-97.5% range, sign agreement with the full fit).
     Odds ratios are from a ridge-penalised model: shrunk toward 1, no p-values; read them as direction and relative size.
     S_XGB: mean |SHAP| per feature on the held-out events of every fold (check on the LR ranking).
     TXT_LR_v11 text: interpretable columns only (4M concepts, process concepts, text-present flags); TF-IDF and embedding components
     are latent and reported only as a block share.
  B  Table 1: transfers by potentially avoidable vs not (structured fields before imputation), group structure, text coverage.
  C  Subgroup performance of the main run's held-out predictions (crossed scheme): dementia, stay type, age, race/ethnicity,
     linked messages. Sex is not in the structured set.

python scripts/manuscript_analyses.py --run aim3_v04 [--profile full] [--repeats 3] [--bootstrap 1000]
  -> results/manuscript/  MANUSCRIPT_ANALYSES.md + CSVs. Aggregates only: no text, no names, no facility identifiers."""
import argparse
import types

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from mine4ms11re.classifiers import fit_variance_components
from mine4ms11re.features import FEATURES
from mine4ms11re.groups import GroupData, TaskSplitter
from mine4ms11re.learners import Inputs, Learner
from mine4ms11re.preprocess import FoldPreprocessor
from mine4ms11re.views import FoldViews
from mine4ms_tx import explain as XP
from mine4ms_tx.config import BASE_DIR, SCHEME_TASK, load_config
from mine4ms_tx.data import StudyData
from mine4ms_tx.experiment import Experiment, make_splits


def _zscore(H: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """Z-score with training-event statistics (as Experiment._v11_H)."""
    H = H.astype(np.float64)
    mu, sd = H[tr].mean(0), H[tr].std(0)
    sd[sd < 1e-9] = 1.0
    return ((H - mu) / sd).astype(np.float32)


try:                                                     # the package's own version when this copy has it
    from mine4ms_tx.experiment import concept_block
except ImportError:
    def concept_block(ev, tr, min_node_share: float = 0.02, max_nodes: int = 40):
        """The transformer's 4M concepts as a flat vector: confidence-weighted counts per M x assertion (16) + presence of the most
        frequent affirmed nodes (>= min_node_share of training events)."""
        n = ev.n
        bag = np.zeros((n, 16))
        valid = ev.c_node >= 0
        for i, j in zip(*np.where(valid)):
            bag[i, ev.c_m[i, j] * 4 + ev.c_assert[i, j]] += ev.c_conf[i, j]
        blocks = [bag]
        names = [f"concepts_{m}_{a}" for m in ("wm", "med", "ment", "mob") for a in ("aff", "neg", "unc", "oth")]
        aff = valid & (ev.c_assert == 0)
        nodes, counts = np.unique(ev.c_node[tr][aff[tr]], return_counts=True)
        share = {nd: len({i for i in tr if ((ev.c_node[i] == nd) & aff[i]).any()}) / len(tr) for nd in nodes[np.argsort(-counts)][:max_nodes * 2]}
        keep = [nd for nd, s_ in sorted(share.items(), key=lambda x: -x[1]) if s_ >= min_node_share][:max_nodes]
        if keep:
            blocks.append(np.stack([((ev.c_node == nd) & aff).any(1) for nd in keep], 1).astype(float))
            names += [f"node_{nd}" for nd in keep]
        return np.hstack(blocks), names
from mine4ms_tx.field_4m import EXTENSION
from mine4ms_tx.ontology import M_ORDER
from mine4ms_tx.report import Report

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="aim3_v04", help="main run whose held-out predictions are used for the subgroup table")
ap.add_argument("--profile", default="full")
ap.add_argument("--repeats", type=int, default=None, help="crossed repeats for the stability fits (default: config)")
ap.add_argument("--bootstrap", type=int, default=None)
ap.add_argument("--min-subgroup", type=int, default=50)
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
a = ap.parse_args()

cfg = load_config(a.profile)
if a.repeats is not None:
    cfg["repeats"] = int(a.repeats)
scheme = cfg.primary_scheme
out = BASE_DIR / "results" / "manuscript"
out.mkdir(parents=True, exist_ok=True)
d = StudyData(cfg, BASE_DIR / "results" / "cache", a.survey, a.messages)
y, res, fac = d.y, d.resident, d.facility
cols = d.block.columns.reset_index(drop=True)
REG = {f.name: f for f in list(FEATURES) + list(EXTENSION)}
tax = d.tax[cfg.primary_taxonomy]
shim = types.SimpleNamespace(d=d, cfg=cfg, gd=GroupData(fac, res))
shim._clf = lambda s: Experiment._clf(shim, s)
M_LBL = {"wm": "What Matters", "med": "Medication", "ment": "Mentation", "mob": "Mobility"}
A_LBL = {"aff": "affirmed", "neg": "negated", "unc": "uncertain", "oth": "other person"}


def describe(col: str) -> dict:
    f = REG.get(XP.to_feature(col))
    lvl = col.split("=", 1)[1] if "=" in col else ""
    return {"feature": XP.to_feature(col), "level": lvl, "missing_flag": col.endswith("__miss"),
            "domain": f.domain if f else "", "survey_items": f.survey_items if f else "", "definition": f.survey_rule if f else ""}


def text_label(name: str) -> str:
    if name.startswith("concepts_"):
        _, m, s = name.split("_")
        return f"4M concepts (notes + messages): {M_LBL[m]}, {A_LBL[s]} (confidence-weighted count)"
    if name.startswith("node_"):
        nd = int(name[5:])
        return f"4M concept present (affirmed): {tax.labels[nd]} [{M_ORDER[tax.m_of[nd]].replace('_', ' ')}]"
    corp, v = name.split("|", 1)
    src = {"survey_notes": "notes", "care_team_messages": "messages"}.get(corp, corp)
    if v == "text_present":
        return f"{src}: text present"
    return f"{src}: process concept {v}"


def block_of(name: str) -> str:
    if name.startswith("text_"):
        return "text (unnamed, latent)"
    if name.startswith(("concepts_", "node_")):
        return "4M concepts"
    if "|" not in name:
        return "structured"
    v = name.split("|", 1)[1]
    return "text present" if v == "text_present" else ("TF-IDF (latent)" if v.startswith("tfidf_") else
                                                        "embedding (latent)" if v.startswith("embedding_") else "process concepts")


def fit_fold(tr, te=None):
    """Main-run fitting of S_LR, TXT_LR_v11 (and S_XGB when te is given) on training events tr."""
    clf = shim._clf(scheme)
    pre = FoldPreprocessor(d.block.columns, seed=int(cfg.seed))
    pre.fit(d.block.X.iloc[tr], y[tr], res[tr])
    X = pre.transform(d.block.X)
    X[tr] = pre.transform(d.block.X.iloc[tr], train=True)
    names = list(pre.names_)
    g_in, _ = TaskSplitter.inner_groups(SCHEME_TASK[scheme], res, fac, tr)
    gd_tr = shim.gd.take(tr)
    tau = tuple(float(fit_variance_components(X[tr], y[tr], gd_tr, g_in, clf)[k]) for k in ("tau_f", "tau_r"))
    # TXT_LR_v11 text matrix with column names (same construction as Experiment._v11_H)
    H = Experiment._v11_H(shim, tr)                       # the package's own TXT_LR_v11 text matrix
    inp = d.v11_inputs()
    hn = FoldViews(inp).column_names(list(inp.views))
    if H.shape[1] > len(hn):                              # + the transformer's 4M concept block
        ev = d.event_inputs(cfg.primary_taxonomy, cfg.primary_encoder, bool(cfg.hindsight_mask))
        if d.link is None:
            ev = ev.without_messages()
        hn = hn + concept_block(ev, tr)[1]
    if len(hn) != H.shape[1]:                             # names could not be matched: keep the fit, use generic names
        hn = [f"text_{k}" for k in range(H.shape[1])]
    res_ = {}
    for nm, use_text in (("S_LR", False), ("TXT_LR_v11", True)):
        m = Learner("lr", clf, use_text=use_text, name=nm, re=True).fit(Inputs(X[tr], H[tr] if use_text else None), y[tr], g_in, gd_tr, tau)
        nn = names + (hn if use_text else [])
        Z = np.hstack([X, H]) if use_text else X
        beta = np.asarray(m.bundle.model.beta_, float)
        sd = Z[tr].std(0)
        res_[nm] = pd.DataFrame({"column": nn, "beta": beta, "beta_per_sd": beta * sd})
    if te is not None:
        mx = Learner("xgb", clf, use_text=False, name="S_XGB", re=True).fit(Inputs(X[tr], None), y[tr], g_in, gd_tr, tau)
        res_["shap"] = XP.xgb_shap_importance(mx, X[te], names)
    d.release_gpu()
    return res_


# ============================================================================================ A  predictors
print("[A] full-data fits ...")
full = fit_fold(np.arange(d.n))
splits = make_splits(cfg, y, res, fac, d.t0, scheme)
print(f"[A] stability fits on {len(splits)} crossed training folds ...")
per = {"S_LR": [], "TXT_LR_v11": []}
shaps = []
for k, sp in enumerate(splits):
    r = fit_fold(sp["tr"], sp["te"])
    for nm in per:
        per[nm].append(r[nm].assign(split=k))
    shaps.append(r["shap"])
    print(f"   fold {k + 1}/{len(splits)}", flush=True)


def coef_table(nm: str) -> pd.DataFrame:
    F = full[nm].set_index("column")
    P = pd.concat(per[nm])
    g = P.groupby("column")
    t = pd.DataFrame({"OR": np.exp(F["beta"]), "OR_per_SD": np.exp(F["beta_per_sd"])})
    t["OR_per_SD_fold_median"] = np.exp(g["beta_per_sd"].median()).reindex(t.index)
    t["OR_per_SD_fold_p2.5"] = np.exp(g["beta_per_sd"].quantile(0.025)).reindex(t.index)
    t["OR_per_SD_fold_p97.5"] = np.exp(g["beta_per_sd"].quantile(0.975)).reindex(t.index)
    sign = P.merge(F["beta"].rename("b_full"), left_on="column", right_index=True)
    t["sign_agreement_pct"] = (100 * sign.assign(s=np.sign(sign.beta) == np.sign(sign.b_full)).groupby("column")["s"].mean()).reindex(t.index)
    t["folds_present"] = g.size().reindex(t.index).fillna(0).astype(int)
    t["abs_log_OR_per_SD"] = F["beta_per_sd"].abs()
    return t


S = coef_table("S_LR")
T = coef_table("TXT_LR_v11")
struct = S.index.tolist()
shap = pd.concat(shaps, axis=1).mean(axis=1)
PS = pd.DataFrame([describe(c) for c in struct], index=struct)
PS["kind"] = cols.set_index("column")["kind"].reindex([c[:-6] if c.endswith("__miss") else c for c in struct]).fillna("bin").to_numpy()
PS = PS.join(S.add_prefix("S_LR_")).join(T.loc[T.index.isin(struct)].add_prefix("TXT_LR_v11_")[
    ["TXT_LR_v11_OR_per_SD", "TXT_LR_v11_sign_agreement_pct"]])
PS["XGB_mean_abs_SHAP_feature"] = PS["feature"].map(shap)
PS["unit"] = np.where(PS["kind"].isin(["bin"]) | PS["missing_flag"], "present vs absent (OR)", "per SD (OR_per_SD)")
PS = PS.sort_values("S_LR_abs_log_OR_per_SD", ascending=False)
PS.reset_index(names="column").to_csv(out / "predictors_structured.csv", index=False)
feat_lr = PS.groupby("feature")["S_LR_abs_log_OR_per_SD"].sum()
rho = pd.concat([feat_lr, shap.rename("shap")], axis=1).dropna().corr(method="spearman").iloc[0, 1]

TT = T.loc[~T.index.isin(struct)].copy()
TT["block"] = [block_of(c) for c in TT.index]
blocks = TT.groupby("block")["abs_log_OR_per_SD"].sum()
blocks = pd.concat([pd.Series({"structured": T.loc[T.index.isin(struct), "abs_log_OR_per_SD"].sum()}), blocks])
BI = pd.DataFrame({"sum_abs_log_OR_per_SD": blocks, "share_pct": 100 * blocks / blocks.sum(),
                   "n_columns": [len(struct)] + [int((TT.block == b).sum()) for b in blocks.index[1:]]})
BI.to_csv(out / "text_block_share.csv", index_label="block")
TI = TT[~TT.block.str.contains("latent")].copy()
TI.insert(0, "description", [text_label(c) for c in TI.index])
TI = TI.sort_values("abs_log_OR_per_SD", ascending=False)
TI.reset_index(names="column").to_csv(out / "predictors_text_interpretable.csv", index=False)

# ============================================================================================ B  Table 1
print("[B] Table 1 ...")
Xr = d.block.X
g1, g0 = y == 1, y == 0


def smd_bin(p1, p0):
    s = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    return (p1 - p0) / s if s > 0 else np.nan


rows = []
for _, r in cols.iterrows():
    c, kind = r["column"], r["kind"]
    if kind == "te":
        continue
    v = pd.to_numeric(Xr[c], errors="coerce").to_numpy(float)
    ok = ~np.isnan(v)
    row = {"column": c, **describe(c), "kind": kind, "missing_pct": 100 * (~ok).mean()}
    if kind == "bin":
        for lab, g in (("all", np.ones_like(g1)), ("avoidable", g1), ("not_avoidable", g0)):
            n = int((v[g & ok] == 1).sum())
            row[lab] = f"{n} ({100 * n / max((g & ok).sum(), 1):.1f}%)"
        row["SMD"] = smd_bin(np.nanmean(v[g1]), np.nanmean(v[g0]))
    else:
        for lab, g in (("all", np.ones_like(g1)), ("avoidable", g1), ("not_avoidable", g0)):
            q = np.nanpercentile(v[g], [25, 50, 75]) if (g & ok).any() else [np.nan] * 3
            row[lab] = f"{q[1]:.1f} [{q[0]:.1f}, {q[2]:.1f}]"
        s = np.sqrt((np.nanvar(v[g1]) + np.nanvar(v[g0])) / 2)
        row["SMD"] = (np.nanmean(v[g1]) - np.nanmean(v[g0])) / s if s > 0 else np.nan
    rows.append(row)
# text coverage and 4M documentation in the notes
pres = d.notes.present(bool(cfg.hindsight_mask))
hits = d.concepts(cfg.primary_taxonomy, bool(cfg.hindsight_mask)).hits
cnt = np.zeros((d.n, 4))
for i, hs in enumerate(hits):
    for h in hs:
        if h.source == "note" and h.assertion == 0:
            cnt[i, h.m] += 1
extra = {"any survey note text": pres.any(1).astype(float), "linked messages (7-day window)":
         (d.link.has_messages if d.link is not None else np.zeros(d.n)).astype(float)}
for lab, v in extra.items():
    row = {"column": lab, "domain": "Text", "kind": "bin", "missing_pct": 0.0}
    for k, g in (("all", np.ones_like(g1)), ("avoidable", g1), ("not_avoidable", g0)):
        row[k] = f"{int(v[g].sum())} ({100 * v[g].mean():.1f}%)"
    row["SMD"] = smd_bin(v[g1].mean(), v[g0].mean())
    rows.append(row)
for j, m in enumerate(M_ORDER):
    v = cnt[:, j]
    row = {"column": f"affirmed 4M mentions in notes: {m.replace('_', ' ')}", "domain": "Text (4M)", "kind": "count", "missing_pct": 0.0}
    for k, g in (("all", np.ones_like(g1)), ("avoidable", g1), ("not_avoidable", g0)):
        row[k] = f"{v[g].mean():.2f} (any: {100 * (v[g] > 0).mean():.1f}%)"
    s = np.sqrt((v[g1].var() + v[g0].var()) / 2)
    row["SMD"] = (v[g1].mean() - v[g0].mean()) / s if s > 0 else np.nan
    rows.append(row)
T1 = pd.DataFrame(rows)
T1.to_csv(out / "table1.csv", index=False)
fac_tab = pd.DataFrame({"f": fac, "y": y}).groupby("f")["y"].agg(["size", "mean"])
fac20 = fac_tab[fac_tab["size"] >= 20]["mean"] * 100
ev_per_res = pd.Series(res).value_counts()
cohort = {"transfers": d.n, "potentially_avoidable": int(y.sum()), "potentially_avoidable_pct": round(100 * y.mean(), 1),
          "residents": int(len(ev_per_res)), "transfers_per_resident_mean": round(float(ev_per_res.mean()), 2),
          "residents_with_2plus_transfers": int((ev_per_res >= 2).sum()), "facilities": int(len(fac_tab)),
          "facility_avoidable_pct_median": round(float(fac20.median()), 1),
          "facility_avoidable_pct_range": f"{fac20.min():.1f}-{fac20.max():.1f} (facilities with >= 20 transfers: {len(fac20)})"}

# ============================================================================================ C  subgroups
print("[C] subgroups ...")
SG = pd.DataFrame()
run_dir = BASE_DIR / "results" / "runs" / a.run
if (run_dir / "predictions").exists():
    R = Report(run_dir, B=a.bootstrap)
    ev = R.ev.set_index("event_idx")
    if len(ev) != d.n or not np.array_equal(ev["y"].to_numpy(), y):
        raise SystemExit(f"{run_dir} was run on different events: subgroup table not computed")

    def col(c):
        return pd.to_numeric(Xr[c], errors="coerce").to_numpy(float) if c in Xr.columns else np.full(d.n, np.nan)

    groups = {}
    dem = col("cog_dementia_stage")
    groups.update({"Dementia: none recorded": dem == 0, "Dementia: any stage": dem > 0, "Dementia: unknown": np.isnan(dem)})
    for k, lab in (("1", "post-acute"), ("2", "long-stay"), ("3", "other")):
        groups[f"Stay type: {lab}"] = col(f"stay_goal_type={k}") == 1
    age = col("demo_age_years")
    groups.update({"Age: < 75": age < 75, "Age: 75-84": (age >= 75) & (age < 85), "Age: >= 85": age >= 85})
    for c in [c for c in Xr.columns if c.startswith("demo_race_ethnicity=")]:
        groups[f"Race/ethnicity: {c.split('=', 1)[1]}"] = col(c) == 1
    if d.link is not None:
        groups["Linked messages (7 d): yes"] = d.link.has_messages.astype(bool)
        groups["Linked messages (7 d): no"] = ~d.link.has_messages.astype(bool)
    rows = []
    for lab, mask in groups.items():
        idx = np.where(mask)[0]
        n1 = int(y[idx].sum())
        r0 = {"subgroup": lab, "n_events": len(idx), "avoidable_pct": round(100 * y[idx].mean(), 1) if len(idx) else np.nan}
        if len(idx) < a.min_subgroup or n1 < 10 or len(idx) - n1 < 10:
            rows.append({**r0, "note": f"too small (< {a.min_subgroup} events or < 10 per class): not estimated"})
            continue
        for arm in ("S_LR", "TXT_LR_v11", "TX"):
            try:
                mtr = R.arm_metrics(scheme, arm, idx)
            except Exception as e:                                     # noqa: BLE001
                mtr = {"note": f"{arm}: {e}"}
            for k in ("AUROC", "AUROC_lo", "AUROC_hi", "cal_slope", "cal_intercept"):
                r0[f"{arm}_{k}"] = mtr.get(k, np.nan)
        pr = R.paired(scheme, "TXT_LR_v11", "S_LR", idx)
        r0.update({"dAUROC_TXT_LR_v11_vs_S_LR": pr.get("dAUROC"), "d_lo": pr.get("dAUROC_lo"), "d_hi": pr.get("dAUROC_hi"), "d_p": pr.get("p_boot")})
        rows.append(r0)
    SG = pd.DataFrame(rows)
    if "note" in SG.columns:
        SG["note"] = SG["note"].fillna("")
    SG.to_csv(out / "subgroups.csv", index=False)
else:
    print(f"   {run_dir / 'predictions'} not found: subgroup table skipped (use --run <main run name>)")

# ============================================================================================ report
f3 = lambda x: "" if pd.isna(x) else f"{x:.2f}"
top = PS.head(20).reset_index(names="column")
L = ["# Manuscript analyses (descriptive / exploratory)", "",
     f"Scheme `{scheme}`; stability over {len(splits)} crossed training folds. Odds ratios come from ridge-penalised logistic GLMMs "
     "(shrunk toward 1; no p-values): read direction and relative size. OR for present vs absent (binary, missing flags); OR_per_SD for "
     "continuous/ordinal. Outcome = potentially avoidable transfer.", "",
     "## Cohort", "", pd.Series(cohort).to_frame("value").to_markdown(), "",
     "## Table 1 (transfers; structured fields before imputation)", "",
     T1[["column", "domain", "kind", "all", "avoidable", "not_avoidable", "SMD", "missing_pct"]].to_markdown(index=False, floatfmt=".2f"), "",
     "## A1. Structured predictors (top 20 by |log OR per SD|, S_LR)", "",
     f"Spearman (per feature) between S_LR |standardised coefficient| and S_XGB mean |SHAP|: {rho:.2f}. Full list: predictors_structured.csv", "",
     pd.DataFrame({"column": top["column"], "domain": top["domain"], "unit": top["unit"],
                   "S_LR OR": top["S_LR_OR"].map(f3), "S_LR OR/SD": top["S_LR_OR_per_SD"].map(f3),
                   "fold range OR/SD": [f"{f3(a_)}-{f3(b_)}" for a_, b_ in zip(top["S_LR_OR_per_SD_fold_p2.5"], top["S_LR_OR_per_SD_fold_p97.5"])],
                   "sign agree %": top["S_LR_sign_agreement_pct"].map(lambda x: f"{x:.0f}"),
                   "TXT_LR_v11 OR/SD": top["TXT_LR_v11_OR_per_SD"].map(f3),
                   "XGB |SHAP|": top["XGB_mean_abs_SHAP_feature"].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")}).to_markdown(index=False), "",
     "## A2. Share of the TXT_LR_v11 standardised coefficients by block", "", BI.to_markdown(floatfmt=".2f"), "",
     "## A3. Interpretable text predictors in TXT_LR_v11 (top 25 by |log OR per SD|; full list predictors_text_interpretable.csv)", "",
     TI.head(25)[["description", "OR_per_SD", "OR_per_SD_fold_p2.5", "OR_per_SD_fold_p97.5", "sign_agreement_pct", "folds_present"]].to_markdown(
         floatfmt=".2f"), ""]
if len(SG):
    show = [c for c in ["subgroup", "n_events", "avoidable_pct", "S_LR_AUROC", "S_LR_AUROC_lo", "S_LR_AUROC_hi", "TXT_LR_v11_AUROC",
                        "TXT_LR_v11_AUROC_lo", "TXT_LR_v11_AUROC_hi", "TXT_LR_v11_cal_slope", "dAUROC_TXT_LR_v11_vs_S_LR", "d_p", "note"] if c in SG.columns]
    L += [f"## C. Subgroup performance (held-out predictions of run `{a.run}`, scheme `{scheme}`; two-stage cluster bootstrap)", "",
          "Subgroups are descriptive; CIs are wide in small groups and no subgroup comparison is pre-specified. Sex is not in the structured set.", "",
          SG[show].to_markdown(index=False, floatfmt=".3f"), ""]
(out / "MANUSCRIPT_ANALYSES.md").write_text("\n".join(L))
print(f"written: {out / 'MANUSCRIPT_ANALYSES.md'}")
