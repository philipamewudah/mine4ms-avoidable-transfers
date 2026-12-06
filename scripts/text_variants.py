"""Text-representation variants of the logistic baseline, ADDED TO THE MAIN RUN (added 2026-11-17; exploratory, post hoc).

New arms (penalised logistic GLMM, same splits / preprocessing / random effects / C selection as the main run):
  TXT_LR_v11_4M          structured + TF-IDF + embedding views (TXT_LR_v11) + the transformer's 4M concept block
  TXT_LR_noConcepts      structured + note/message embedding PCA + has_messages        (TXT_LR without the 4M concepts)
  TXT_LR_conceptsOnly    structured + the transformer's 4M concept block + has_messages (TXT_LR without the embeddings)
TXT_LR = embeddings + has_messages + 4M concepts, so the two TXT_LR variants are clean block ablations of it.

The new columns are written INTO the main run's prediction files (a backup of predictions/ is made first), so
`python scripts/report_aim3.py --run <run>` then includes them in every table and figure. This script also writes its own
summary: the 4M-increment comparisons and the 4M concept odds ratios -> results/runs/<run>/text_variants/TEXT_VARIANTS.md

python scripts/text_variants.py --run aim3_v04 [--profile full] [--schemes crossed] [--force] [--bootstrap 1000]"""
import argparse
import shutil
import time
import types

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from mine4ms11re.classifiers import fit_variance_components
from mine4ms11re.groups import GroupData, TaskSplitter
from mine4ms11re.learners import Inputs, Learner
from mine4ms11re.preprocess import FoldPreprocessor
from mine4ms_tx.config import BASE_DIR, SCHEME_TASK, load_config
from mine4ms_tx.data import StudyData
from mine4ms_tx.experiment import Experiment, make_splits, text_features
from mine4ms_tx.ontology import M_ORDER
from mine4ms_tx.report import Report


def _zscore(H: np.ndarray, tr: np.ndarray) -> np.ndarray:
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


ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="main run name (results/runs/<run>)")
ap.add_argument("--profile", default="full")
ap.add_argument("--schemes", nargs="*", default=None, help="default: the primary scheme only (crossed)")
ap.add_argument("--force", action="store_true", help="refit arms already present in the prediction files")
ap.add_argument("--bootstrap", type=int, default=None)
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
a = ap.parse_args()

NEW = ["TXT_LR_v11_4M", "TXT_LR_noConcepts", "TXT_LR_conceptsOnly"]
cfg = load_config(a.profile)
run = BASE_DIR / "results" / "runs" / a.run
pdir = run / "predictions"
if not pdir.exists():
    raise SystemExit(f"{pdir} not found")
schemes = a.schemes or [cfg.primary_scheme]
d = StudyData(cfg, BASE_DIR / "results" / "cache", a.survey, a.messages)
y, res, fac = d.y, d.resident, d.facility
tax = d.tax[cfg.primary_taxonomy]
shim = types.SimpleNamespace(d=d, cfg=cfg, gd=GroupData(fac, res))
shim._clf = lambda s: Experiment._clf(shim, s)
ev0 = d.event_inputs(cfg.primary_taxonomy, cfg.primary_encoder, bool(cfg.hindsight_mask))
if d.link is None:
    ev0 = ev0.without_messages()

backup = run / f"predictions_backup_before_text_variants_{time.strftime('%Y%m%d_%H%M%S')}"
backed_up = False
coefs = []
for scheme in schemes:
    splits = make_splits(cfg, y, res, fac, d.t0, scheme)
    print(f"[text variants] {scheme}: {len(splits)} splits")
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
        Hf, hn = text_features(ev0, tr, seed=int(cfg.seed))
        hn = np.asarray(hn)
        is_c = np.array([n.startswith(("concepts_", "node_")) for n in hn])
        is_m = hn == "has_messages"
        C, cn = concept_block(ev0, tr)
        Cz = _zscore(C, tr)
        texts = {"TXT_LR_v11_4M": (np.hstack([Experiment._v11_H(shim, tr), Cz]), None),
                 "TXT_LR_noConcepts": (Hf[:, ~is_c], None),
                 "TXT_LR_conceptsOnly": (Hf[:, is_c | is_m], list(hn[is_c | is_m]))}
        for nm in todo:
            H, names = texts[nm]
            m = Learner("lr", clf, use_text=True, name=nm, re=True).fit(Inputs(X[tr], H[tr]), y[tr], g_in, gd_tr, tau)
            P = P.set_index("event_idx")
            P.loc[te, nm] = m.logit(Inputs(X[te], H[te]), gd_te)
            P = P.reset_index()
            # 4M concept coefficients (per SD) for the two models that carry the concept block
            beta = np.asarray(m.bundle.model.beta_, float)[X.shape[1]:]
            sd = H[tr].std(0)
            if nm == "TXT_LR_v11_4M":
                bc, sc, cnames = beta[-Cz.shape[1]:], sd[-Cz.shape[1]:], cn
            elif nm == "TXT_LR_conceptsOnly":
                bc, sc, cnames = beta, sd, names
            else:
                continue
            coefs.append(pd.DataFrame({"model": nm, "scheme": scheme, "split": tag, "column": cnames, "beta_per_sd": bc * sc}))
        if not backed_up:
            shutil.copytree(pdir, backup)
            backed_up = True
            print(f"   backup of the main-run predictions: {backup}")
        P.to_csv(f, index=False)
        d.release_gpu()
        print(f"   {tag}: {', '.join(todo)} in {time.time() - t:.0f}s", flush=True)

# ---------------------------------------------------------------------------------------------- summary
out = run / "text_variants"
out.mkdir(exist_ok=True)
R = Report(run, B=a.bootstrap)
M_LBL = {"wm": "What Matters", "med": "Medication", "ment": "Mentation", "mob": "Mobility"}
A_LBL = {"aff": "affirmed", "neg": "negated", "unc": "uncertain", "oth": "other person"}


def label(c: str) -> str:
    if c.startswith("concepts_"):
        _, m, s = c.split("_")
        return f"{M_LBL[m]}, {A_LBL[s]} mentions (confidence-weighted count)"
    if c.startswith("node_"):
        nd = int(c[5:])
        return f"concept present: {tax.labels[nd]} [{M_ORDER[tax.m_of[nd]].replace('_', ' ')}]"
    return c


msg = R.ev.loc[R.ev.has_messages.astype(bool), "event_idx"].to_numpy()
L = ["# Text-representation variants (exploratory, post hoc; nominal p-values)", "",
     "TXT_LR_v11 = structured + TF-IDF + embeddings; TXT_LR = structured + embeddings + has_messages + 4M concepts. "
     "dLogLoss > 0 = arm better than ref.", ""]
for scheme in schemes:
    arms = [x for x in ["S_LR", "TXT_LR_noConcepts", "TXT_LR_conceptsOnly", "TXT_LR", "TXT_LR_v11", "TXT_LR_v11_4M", "TX"]
            if x in set(R.P[R.P.scheme == scheme].arm)]
    Mt = pd.DataFrame([R.arm_metrics(scheme, x) for x in arms])
    pairs = [("TXT_LR_v11_4M", "TXT_LR_v11", "4M concepts added to narrative language (TF-IDF + embeddings)"),
             ("TXT_LR", "TXT_LR_noConcepts", "4M concepts added to narrative embeddings"),
             ("TXT_LR", "TXT_LR_conceptsOnly", "narrative embeddings added to 4M concepts"),
             ("TXT_LR_conceptsOnly", "S_LR", "4M concepts alone vs structured only"),
             ("TXT_LR_noConcepts", "S_LR", "narrative embeddings alone vs structured only"),
             ("TXT_LR_v11_4M", "S_LR", "language + 4M vs structured only"),
             ("TX", "TXT_LR_v11_4M", "transformer vs flat model with the same kinds of input"),
             ("TX", "TXT_LR", "transformer vs flat model with the same encoder and concepts")]
    Pt = pd.DataFrame([{"question": q, **r} for x, ref, q in pairs if x in arms and ref in arms for r in [R.paired(scheme, x, ref)] if r])
    Pm = pd.DataFrame([{"question": q, **r} for x, ref, q in pairs if x in arms and ref in arms for r in [R.paired(scheme, x, ref, msg)] if r]) \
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
        rows.append({"model": mdl, "column": col, "description": label(col), "OR_per_SD_median": np.exp(med),
                     "OR_per_SD_p2.5": np.exp(np.quantile(b, 0.025)), "OR_per_SD_p97.5": np.exp(np.quantile(b, 0.975)),
                     "same_sign_as_median_pct": 100 * np.mean(np.sign(b) == np.sign(med)), "folds_present": len(b)})
    CT = pd.DataFrame(rows)
    CT["abs"] = np.abs(np.log(CT["OR_per_SD_median"]))
    CT = CT.sort_values(["model", "abs"], ascending=[True, False]).drop(columns="abs")
    CT.to_csv(out / "concept_odds_ratios.csv", index=False)
    show = CT[CT.model == "TXT_LR_v11_4M"].head(25)
    L += ["## 4M concept odds ratios in TXT_LR_v11_4M (adjusted for structured fields and narrative language)", "",
          "Ridge-penalised (shrunk toward 1, no p-values); median over the folds' fits, 2.5-97.5% fold range, % of folds with the median's sign. "
          "Full list (both models): concept_odds_ratios.csv", "",
          show[["description", "OR_per_SD_median", "OR_per_SD_p2.5", "OR_per_SD_p97.5", "same_sign_as_median_pct", "folds_present"]].to_markdown(
              index=False, floatfmt=".2f"), ""]
(out / "TEXT_VARIANTS.md").write_text("\n".join(L))
print(f"written: {out / 'TEXT_VARIANTS.md'}\nnext: python scripts/report_aim3.py --run {a.run}")
