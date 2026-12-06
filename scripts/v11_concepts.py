"""Does the FRAMING of the 4M concepts matter? The v11 34-signal Age-Friendly 4M view, ADDED TO THE MAIN RUN
(added 2026-11-17; exploratory, post hoc).

Two ways of turning narratives into 4M information:
  NER-mapped concepts (TXT_LR_conceptsOnly, TXT_LR_v11_4M)   the Aim 1 recogniser -> expert taxonomy -> counts per M x assertion + node presence
  v11 34 signals      (this script)                          similarity of the whole note / message document to 34 clinically framed
                                                             4M signals (e.g. "Preference to treat in place", "Fall event without injury,
                                                             vital signs stable"), each anchored by a name, a description and prototypes
New arms (penalised logistic GLMM; same splits / preprocessing / random effects / C selection as the main run):
  TXT_LR_c34Only     structured + 34 signals (notes and messages) + text-present flags
  TXT_LR_v11_c34     structured + TF-IDF + embedding views (TXT_LR_v11) + 34 signals

The new columns are written INTO the main run's prediction files (backup first), so `python scripts/report_aim3.py --run <run>` includes them.
Summary: results/runs/<run>/v11_concepts/V11_CONCEPTS.md (framing comparisons + odds ratios of the 34 signals).

python scripts/v11_concepts.py --run aim3_v04 [--profile full] [--schemes crossed] [--force] [--bootstrap 1000]"""
import argparse
import shutil
import time
import types

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from mine4ms11re._signal_bank import SIGNAL_BANK
from mine4ms11re.classifiers import fit_variance_components
from mine4ms11re.groups import GroupData, TaskSplitter
from mine4ms11re.learners import Inputs, Learner
from mine4ms11re.preprocess import FoldPreprocessor
from mine4ms11re.views import FoldViews, ViewInputs
from mine4ms_tx.config import BASE_DIR, SCHEME_TASK, load_config
from mine4ms_tx.data import StudyData
from mine4ms_tx.experiment import Experiment, make_splits
from mine4ms_tx.report import Report

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="main run name (results/runs/<run>)")
ap.add_argument("--profile", default="full")
ap.add_argument("--schemes", nargs="*", default=None, help="default: the primary scheme only (crossed)")
ap.add_argument("--force", action="store_true", help="refit arms already present in the prediction files")
ap.add_argument("--bootstrap", type=int, default=None)
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
a = ap.parse_args()

NEW = ["TXT_LR_c34Only", "TXT_LR_v11_c34"]
cfg = load_config(a.profile)
run = BASE_DIR / "results" / "runs" / a.run
pdir = run / "predictions"
if not pdir.exists():
    raise SystemExit(f"{pdir} not found")
schemes = a.schemes or [cfg.primary_scheme]
d = StudyData(cfg, BASE_DIR / "results" / "cache", a.survey, a.messages)
y, res, fac = d.y, d.resident, d.facility
shim = types.SimpleNamespace(d=d, cfg=cfg, gd=GroupData(fac, res))
shim._clf = lambda s: Experiment._clf(shim, s)

# ---- the 34-signal view over the SAME corpora as TXT_LR_v11 (masked note fields + linked messages)
vcfg = dict(cfg.v11_views)
missing = [k for k in ("concept_encoder", "concept_k", "tfidf_dim", "embedding_encoder", "embedding_dim") if k not in vcfg]
if missing:
    raise SystemExit(f"config v11_views lacks {missing}: add them back (only `views` needs to stay [tfidf, embedding])")
vcfg["concept_k"] = 34
if hasattr(d, "v11_texts") and vcfg.get("source", "aim3") == "aim3":
    texts = d.v11_texts()
else:
    nt = d.notes.texts(bool(cfg.hindsight_mask))
    texts = {"survey_notes": [" ".join(f"[{f}] {nt[f][i]}" for f in d.notes.fields if nt[f][i]) for i in range(d.n)]}
    if d.event_messages is not None:
        texts["care_team_messages"] = [" ".join(m["text"] for m in ms) for ms in d.event_messages]
dev = None if cfg.train.get("device") == "auto" else cfg.train.get("device")
print(f"[34 signals] embedding corpora {list(texts)} with {vcfg['concept_encoder']} (cached embeddings are reused)")
VC = ViewInputs(texts, ["concept"], vcfg, allow_synthetic_encoder=bool(cfg.allow_synthetic),
                embedding_cache_dir=str(BASE_DIR / "results" / "cache" / "embeddings"), device=dev)
for cell in (VC._store.__closure__ or []):                   # unload the encoder from the GPU (anchors are computed)
    if isinstance(cell.cell_contents, dict):
        for st in cell.cell_contents.values():
            st._model, st._tok = None, None
d.release_gpu()
SIG = {s["signal_id"]: (s["name"], dom) for dom, lst in SIGNAL_BANK.items() for s in lst}

backup = run / f"predictions_backup_before_v11_concepts_{time.strftime('%Y%m%d_%H%M%S')}"
backed_up = False
coefs = []
for scheme in schemes:
    splits = make_splits(cfg, y, res, fac, d.t0, scheme)
    print(f"[34 signals] {scheme}: {len(splits)} splits")
    for sp in splits:
        tag = f"{scheme}__r{sp['repeat']}__f{sp['fold']}"
        f = pdir / f"{tag}.csv.gz"
        if not f.exists():
            print(f"   {tag}: no main-run predictions (skipped)")
            continue
        P = pd.read_csv(f)
        tr, te = sp["tr"], sp["te"]
        if not np.array_equal(np.sort(P["event_idx"].to_numpy()), np.sort(te)):
            raise SystemExit(f"{tag}: the main run's test events differ from this split: was the run made with another profile/config?")
        todo = [x for x in NEW if a.force or x not in P.columns]
        if not todo:
            print(f"   {tag}: done (skipped)")
            continue
        t = time.time()
        clf = shim._clf(scheme)
        pre = FoldPreprocessor(d.block.columns, seed=int(cfg.seed))
        pre.fit(d.block.X.iloc[tr], y[tr], res[tr])
        X = pre.transform(d.block.X)
        X[tr] = pre.transform(d.block.X.iloc[tr], train=True)
        g_in, _ = TaskSplitter.inner_groups(SCHEME_TASK[scheme], res, fac, tr)
        gd_tr, gd_te = shim.gd.take(tr), shim.gd.take(te)
        vc = fit_variance_components(X[tr], y[tr], gd_tr, g_in, clf)
        tau = (float(vc["tau_f"]), float(vc["tau_r"]))
        fv = FoldViews(VC).fit(tr)
        Hc, cn = fv.matrix(np.arange(d.n), ["concept"]), fv.column_names(["concept"])
        texts_H = {"TXT_LR_c34Only": Hc, "TXT_LR_v11_c34": np.hstack([Experiment._v11_H(shim, tr), Hc])}
        for nm in todo:
            H = texts_H[nm]
            m = Learner("lr", clf, use_text=True, name=nm, re=True).fit(Inputs(X[tr], H[tr]), y[tr], g_in, gd_tr, tau)
            P = P.set_index("event_idx")
            P.loc[te, nm] = m.logit(Inputs(X[te], H[te]), gd_te)
            P = P.reset_index()
            beta = np.asarray(m.bundle.model.beta_, float)[X.shape[1]:][-Hc.shape[1]:]
            sd = Hc[tr].std(0)
            coefs.append(pd.DataFrame({"model": nm, "scheme": scheme, "split": tag, "column": cn, "beta_per_sd": beta * sd}))
        if not backed_up:
            shutil.copytree(pdir, backup)
            backed_up = True
            print(f"   backup of the main-run predictions: {backup}")
        P.to_csv(f, index=False)
        print(f"   {tag}: {', '.join(todo)} in {time.time() - t:.0f}s", flush=True)

# ---------------------------------------------------------------------------------------------- summary
out = run / "v11_concepts"
out.mkdir(exist_ok=True)
R = Report(run, B=a.bootstrap)
msg = R.ev.loc[R.ev.has_messages.astype(bool), "event_idx"].to_numpy()
L = ["# Framing of the 4M information: NER-mapped concepts vs the v11 34 signals (exploratory, post hoc; nominal p-values)", "",
     "NER-mapped = Aim 1 recogniser -> expert taxonomy -> counts per M x assertion + concept presence (TXT_LR_conceptsOnly / TXT_LR_v11_4M). "
     "34 signals = similarity of the whole note / message document to 34 clinically framed 4M signals (TXT_LR_c34Only / TXT_LR_v11_c34). "
     "dLogLoss > 0 = arm better than ref.", ""]
for scheme in schemes:
    have = set(R.P[R.P.scheme == scheme].arm)
    arms = [x for x in ["S_LR", "TXT_LR_conceptsOnly", "TXT_LR_c34Only", "TXT_LR_v11", "TXT_LR_v11_4M", "TXT_LR_v11_c34", "TX"] if x in have]
    Mt = pd.DataFrame([R.arm_metrics(scheme, x) for x in arms])
    pairs = [("TXT_LR_c34Only", "S_LR", "34 signals alone vs structured only"),
             ("TXT_LR_conceptsOnly", "S_LR", "NER-mapped concepts alone vs structured only"),
             ("TXT_LR_c34Only", "TXT_LR_conceptsOnly", "framing: 34 signals vs NER-mapped concepts (each without narrative language)"),
             ("TXT_LR_v11_c34", "TXT_LR_v11", "34 signals added to narrative language"),
             ("TXT_LR_v11_4M", "TXT_LR_v11", "NER-mapped concepts added to narrative language"),
             ("TXT_LR_v11_c34", "TXT_LR_v11_4M", "framing on top of narrative language: 34 signals vs NER-mapped"),
             ("TXT_LR_c34Only", "TX", "34-signal flat model vs transformer")]
    Pt = pd.DataFrame([{"question": q, **r} for x, ref, q in pairs if x in have and ref in have for r in [R.paired(scheme, x, ref)] if r])
    Pm = pd.DataFrame([{"question": q, **r} for x, ref, q in pairs if x in have and ref in have for r in [R.paired(scheme, x, ref, msg)] if r]) \
        if len(msg) >= 20 else pd.DataFrame()
    Mt.to_csv(out / f"metrics_{scheme}.csv", index=False)
    Pt.to_csv(out / f"paired_{scheme}.csv", index=False)
    mcols = [c for c in ["arm", "n_events", "n_repeats", "AUROC", "AUROC_lo", "AUROC_hi", "Brier", "cal_slope", "cal_intercept"] if c in Mt.columns]
    pcols = [c for c in ["question", "arm", "ref", "n_events", "repeats", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_boot", "dLogLoss", "p_logloss"]
             if c in Pt.columns]
    L += [f"## Scheme `{scheme}`", "", Mt[mcols].to_markdown(index=False, floatfmt=".3f"), "", Pt[pcols].to_markdown(index=False, floatfmt=".3f"), ""]
    if len(Pm):
        L += [f"Message cohort ({len(msg)} events; imprecise):", "", Pm[[c for c in pcols if c in Pm.columns]].to_markdown(index=False, floatfmt=".3f"), ""]
if coefs:
    Cf = pd.concat(coefs)
    rows = []
    for (mdl, col), g in Cf.groupby(["model", "column"]):
        b = g["beta_per_sd"].to_numpy()
        med = np.median(b)
        corpus, sig = col.split("|", 1)
        sid = sig.replace("concept_", "", 1)
        name, dom = SIG.get(sid, (sid, ""))
        rows.append({"model": mdl, "column": col, "source": {"survey_notes": "notes", "care_team_messages": "messages"}.get(corpus, corpus),
                     "M": dom.replace("_", " "), "signal": name, "OR_per_SD_median": np.exp(med),
                     "OR_per_SD_p2.5": np.exp(np.quantile(b, 0.025)), "OR_per_SD_p97.5": np.exp(np.quantile(b, 0.975)),
                     "same_sign_as_median_pct": 100 * np.mean(np.sign(b) == np.sign(med)), "folds_present": len(b)})
    CT = pd.DataFrame(rows)
    CT["abs"] = np.abs(np.log(CT["OR_per_SD_median"]))
    CT = CT.sort_values(["model", "abs"], ascending=[True, False]).drop(columns="abs")
    CT.to_csv(out / "signal_odds_ratios.csv", index=False)
    show = CT[CT.model == "TXT_LR_c34Only"].head(30)
    L += ["## The 34 signals in TXT_LR_c34Only (adjusted for the structured fields)", "",
          "Ridge-penalised (shrunk toward 1, no p-values); median over the folds' fits, 2.5-97.5% fold range, % of folds with the median's sign. "
          "Full list, both models: signal_odds_ratios.csv", "",
          show[["source", "M", "signal", "OR_per_SD_median", "OR_per_SD_p2.5", "OR_per_SD_p97.5", "same_sign_as_median_pct"]].to_markdown(
              index=False, floatfmt=".2f"), ""]
(out / "V11_CONCEPTS.md").write_text("\n".join(L))
print(f"written: {out / 'V11_CONCEPTS.md'}\nnext: python scripts/report_aim3.py --run {a.run}")
