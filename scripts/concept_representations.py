"""Is the 4M signal in the 4M CONTENT, and does representing it with embeddings (instead of counts) recover it?
ADDED TO THE MAIN RUN (added 2026-11-17; exploratory, post hoc).

The earlier comparison mixed two things: WHAT content (whole document vs the 4M content the recogniser found) and HOW it is represented
(semantic similarity vs counts). Here every new arm uses the SAME representation as TXT_LR_c34Only - similarity to the 34 clinically
framed 4M signals, same encoder, same per-fold reducer - and only the CONTENT changes. The 4M content comes from the Aim 1 recogniser's
affirmed spans (the same hits the transformer and TXT_LR_conceptsOnly use), notes and messages separately:

  TXT_LR_4Mspan_c34     only the extracted 4M span texts                 (the mentions themselves, no context)
  TXT_LR_4Msent_c34     the sentences that contain a 4M span             (the 4M content with its local context)
  TXT_LR_4MbyM_c34      4M sentences grouped by M, each M's text compared with that M's own signals only (taxonomy-structured)
  TXT_LR_non4M_c34      the sentences WITHOUT any 4M span                 (everything the recogniser did not mark)

Full 2 x 2 on the same 4M sentences: FRAMING (taxonomy anchors vs the 34 signals) x REPRESENTATION (counts vs embedding similarity):
  TXT_LR_4Msent_taxcount   each 4M sentence assigned to its nearest TAXONOMY anchor, counts
  TXT_LR_4Msent_c34count   each 4M sentence assigned to its nearest of the 34 SIGNALS, counts
  TXT_LR_4Msent_taxsim     similarity of the 4M-sentence document to the TAXONOMY anchors
  TXT_LR_4Msent_c34        similarity of the 4M-sentence document to the 34 SIGNALS (above)
  TXT_LR_doc_taxsim        whole document vs TAXONOMY anchors (the taxonomy counterpart of TXT_LR_c34Only)
Taxonomy anchors (34): the depth-1 branches of each M root, subtrees with > 30 nodes split into their children; each anchor is the mean of the
normalised node-text embeddings of its subtree, with the same encoder as the 34 signals.

Key comparisons (written to results/runs/<run>/concept_representations/CONCEPT_REPRESENTATIONS.md):
  same content, counts vs embeddings   TXT_LR_4Msent_c34 / TXT_LR_4Mspan_c34 vs TXT_LR_conceptsOnly
  4M content vs whole document         TXT_LR_4Msent_c34 vs TXT_LR_c34Only
  4M content vs the rest               TXT_LR_4Msent_c34 vs TXT_LR_non4M_c34
  context                              TXT_LR_4Msent_c34 vs TXT_LR_4Mspan_c34
  taxonomy structure                   TXT_LR_4MbyM_c34 vs TXT_LR_4Msent_c34
New columns are written INTO the main run's prediction files (backup first); `python scripts/report_aim3.py --run <run>` then includes them.
Run scripts/text_variants.py and scripts/v11_concepts.py first (their arms are the references).

python scripts/concept_representations.py --run aim3_v04 [--profile full] [--force] [--bootstrap 1000]"""
import argparse
import re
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
from mine4ms_tx.ontology import M_ORDER
from mine4ms_tx.report import Report

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--profile", default="full")
ap.add_argument("--schemes", nargs="*", default=None, help="default: the primary scheme only (crossed)")
ap.add_argument("--force", action="store_true")
ap.add_argument("--bootstrap", type=int, default=None)
ap.add_argument("--max-sentence-chars", type=int, default=400, help="cap on the context taken around a span when no sentence break is near")
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
a = ap.parse_args()

NEW = ["TXT_LR_4Mspan_c34", "TXT_LR_4Msent_c34", "TXT_LR_4MbyM_c34", "TXT_LR_non4M_c34",
       "TXT_LR_4Msent_taxsim", "TXT_LR_4Msent_taxcount", "TXT_LR_4Msent_c34count", "TXT_LR_doc_taxsim"]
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
MASKED = bool(cfg.hindsight_mask)

# ------------------------------------------------------------------------------------------------ 4M content from the recogniser's hits
notes = d.notes.texts(MASKED)
msgs = d.link.event_messages if d.link is not None else None
hits = d.concepts(cfg.primary_taxonomy, MASKED).hits
BOUND = re.compile(r"[.!?;\n]")


def sentence(text: str, s: int, e: int) -> tuple:
    """(start, end) of the sentence around [s, e), capped at max_sentence_chars."""
    cap = a.max_sentence_chars // 2
    lo = max(0, s - cap)
    left = [m.end() for m in BOUND.finditer(text, lo, s)]
    st = left[-1] if left else lo
    m = BOUND.search(text, e, min(len(text), e + cap))
    en = m.end() if m else min(len(text), e + cap)
    return st, en


def split_sentences(text: str) -> list:
    out, st = [], 0
    for m in BOUND.finditer(text):
        out.append((st, m.end()))
        st = m.end()
    if st < len(text):
        out.append((st, len(text)))
    return out


src_texts = {"notes": [], "msgs": []}
n_bad = n_textdiff = 0
docs = {k: {"notes": [""] * d.n, "msgs": [""] * d.n} for k in ("span", "sent", "non4m")}
by_m = {(src, m): [""] * d.n for src in ("notes", "msgs") for m in range(4)}
cover = {"notes": [], "msgs": []}
sent_lists = {"notes": [[] for _ in range(d.n)], "msgs": [[] for _ in range(d.n)]}
for i in range(d.n):
    units = {"notes": [(f, notes[f][i]) for f in d.notes.fields if notes[f][i]],
             "msgs": [(j, m["text"]) for j, m in enumerate(msgs[i])] if msgs is not None else []}
    for src, lst in units.items():
        key_hits = [h for h in hits[i] if h.assertion == 0 and ((src == "notes" and h.source == "note") or (src == "msgs" and h.source == "message"))]
        spans, sents, sents_m, total, in4m = [], [], {m: [] for m in range(4)}, 0, 0
        for key, text in lst:
            hs = [h for h in key_hits if (h.field == key if src == "notes" else h.msg_index == key)]
            marked = set()
            for h in hs:
                if not (0 <= h.start < h.end <= len(text)):
                    n_bad += 1                                       # offsets outside this text: skip the hit
                    continue
                if text[h.start:h.end].strip().lower() != str(h.span_text).strip().lower():
                    n_textdiff += 1                                  # tokenizer spacing differs: the offsets are used
                spans.append(text[h.start:h.end])
                st, en = sentence(text, h.start, h.end)
                if (st, en) not in marked:
                    marked.add((st, en))
                    sents.append(text[st:en].strip())
                if text[st:en].strip() not in sents_m[h.m]:
                    sents_m[h.m].append(text[st:en].strip())
            rest = [text[st:en].strip() for st, en in split_sentences(text)
                    if not any(st < me and ms < en for ms, me in marked) and text[st:en].strip()]
            total += len(text)
            in4m += sum(en - st for st, en in marked)
            docs["non4m"][src][i] += (" " if docs["non4m"][src][i] else "") + " ".join(rest)
        docs["span"][src][i] = " ; ".join(spans)
        docs["sent"][src][i] = " ".join(sents)
        sent_lists[src][i] = sents
        for m in range(4):
            by_m[(src, m)][i] = " ".join(sents_m[m])
        if total:
            cover[src].append(in4m / total)
print(f"[4M content] spans with offsets outside their text (skipped): {n_bad}; span text differing from the offset text (used): {n_textdiff}")

# ------------------------------------------------------------------------------------------------ the 34-signal representation of each content
vcfg = dict(cfg.v11_views)
missing = [k for k in ("concept_encoder", "tfidf_dim", "embedding_encoder", "embedding_dim") if k not in vcfg]
if missing:
    raise SystemExit(f"config v11_views lacks {missing}")
vcfg["concept_k"] = 34
dev = None if cfg.train.get("device") == "auto" else cfg.train.get("device")
corpora = {f"{k}_{src}": docs[k][src] for k in ("span", "sent", "non4m") for src in ("notes", "msgs") if msgs is not None or src == "notes"}
corpora.update({f"byM{m}_{src}": by_m[(src, m)] for src in ("notes", "msgs") for m in range(4) if msgs is not None or src == "notes"})
corpora["doc_notes"] = [" ".join(f"[{f}] {notes[f][i]}" for f in d.notes.fields if notes[f][i]) for i in range(d.n)]
if msgs is not None:
    corpora["doc_msgs"] = [" ".join(m["text"] for m in ms) for ms in msgs]
print(f"[4M content] embedding {len(corpora)} corpora with {vcfg['concept_encoder']} (cached embeddings are reused)")
VC = ViewInputs(corpora, ["concept"], vcfg, allow_synthetic_encoder=bool(cfg.allow_synthetic),
                embedding_cache_dir=str(BASE_DIR / "results" / "cache" / "embeddings"), device=dev)
# taxonomy anchors: 34 branch-level anchors = depth-1 branches of each M root, with subtrees > 30 nodes split into their children;
# each anchor = mean of the (normalised) node-text embeddings of its subtree, same encoder as the 34 signals
tax = d.tax[cfg.primary_taxonomy]
store = VC._store(vcfg["concept_encoder"])
NV = np.asarray(store.get([tax.node_text(i) for i in range(tax.n)])[0], np.float64)
NV /= np.maximum(np.linalg.norm(NV, axis=1, keepdims=True), 1e-12)
subtree = lambda i: [j for j in range(tax.n) if j == i or i in tax.ancestors(j)]
TAX_ANCHORS = []
for i in range(tax.n):
    if tax.depth(i) == 1:
        TAX_ANCHORS += [k for k in range(tax.n) if tax.parent[k] == i] if len(subtree(i)) > 30 else [i]
TA = np.vstack([NV[subtree(i)].mean(0) for i in TAX_ANCHORS])
TA /= np.maximum(np.linalg.norm(TA, axis=1, keepdims=True), 1e-12)
TAX_NAMES = [f"{M_ORDER[tax.m_of[i]].replace('_', ' ')}: {tax.labels[i]}" for i in TAX_ANCHORS]
C34 = np.asarray(VC.anchors["C34"], np.float64)
print(f"[anchors] taxonomy: {len(TAX_ANCHORS)} branch anchors {dict(pd.Series([n.split(':')[0] for n in TAX_NAMES]).value_counts())}; 34 signals: {len(C34)}")
# sentence embeddings for the count representations
SRCS = [s_ for s_ in ("notes", "msgs") if msgs is not None or s_ == "notes"]
uniq = sorted({t_ for s_ in SRCS for lst in sent_lists[s_] for t_ in lst})
SE = np.asarray(store.get(uniq)[0], np.float64) if uniq else np.zeros((0, C34.shape[1]))
row = {t_: k for k, t_ in enumerate(uniq)}
SENT_IDX = {s_: [[row[t_] for t_ in lst] for lst in sent_lists[s_]] for s_ in SRCS}
print(f"[4M content] {len(uniq)} distinct 4M sentences embedded")
for cell in (VC._store.__closure__ or []):
    if isinstance(cell.cell_contents, dict):
        for st in cell.cell_contents.values():
            st._model, st._tok = None, None
d.release_gpu()


def _l2(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def anchor_sims(E, present, A, tr):
    """Document-level similarity to anchors, centred and standardised on the training events (as the 34-signal view)."""
    act = tr[present[tr] == 1.0]
    mu = E[act].astype(np.float64).mean(0) if len(act) else np.zeros(E.shape[1])
    S = _l2(E.astype(np.float64) - mu) @ _l2(A - mu).T
    m_, s_ = S[act].mean(0), np.maximum(S[act].std(0), 1e-6)
    return np.where(present[:, None] == 1.0, (S - m_) / s_, 0.0)


def anchor_counts(src, A, tr):
    """Each 4M sentence assigned to its nearest anchor (centred on the training events' sentences); log1p counts, standardised on tr."""
    idx_tr = [k for i in tr for k in SENT_IDX[src][i]]
    mu = SE[idx_tr].mean(0) if idx_tr else np.zeros(SE.shape[1])
    nearest = np.argmax(_l2(SE - mu) @ _l2(A - mu).T, axis=1) if len(SE) else np.zeros(0, int)
    C = np.zeros((d.n, len(A)))
    for i, ks in enumerate(SENT_IDX[src]):
        for k in ks:
            C[i, nearest[k]] += 1
    C = np.log1p(C)
    m_, s_ = C[tr].mean(0), C[tr].std(0)
    s_[s_ < 1e-9] = 1.0
    return (C - m_) / s_


SIG = {s["signal_id"]: (s["name"], dom) for dom, lst in SIGNAL_BANK.items() for s in lst}
ARM_CORPORA = {"TXT_LR_4Mspan_c34": ["span_notes", "span_msgs"], "TXT_LR_4Msent_c34": ["sent_notes", "sent_msgs"],
               "TXT_LR_non4M_c34": ["non4m_notes", "non4m_msgs"],
               "TXT_LR_4MbyM_c34": [f"byM{m}_{s}" for s in ("notes", "msgs") for m in range(4)]}
ARM_CORPORA = {k: [c for c in v if c in corpora] for k, v in ARM_CORPORA.items()}


def arm_matrix(fv, arm, tr):
    """[34 sims | presence] per corpus; for the by-M arm only the signals of the corpus's own M (+ presence)."""
    if arm in ("TXT_LR_4Msent_taxsim", "TXT_LR_doc_taxsim"):
        pre_ = "sent" if arm == "TXT_LR_4Msent_taxsim" else "doc"
        blocks = []
        for src in SRCS:
            c = f"{pre_}_{src}"
            pres = VC.text_present[c]
            blocks += [anchor_sims(VC.E[("concept", c)], pres, TA, tr), pres[:, None]]
        return np.hstack(blocks), None
    if arm in ("TXT_LR_4Msent_taxcount", "TXT_LR_4Msent_c34count"):
        A = TA if arm == "TXT_LR_4Msent_taxcount" else C34
        return np.hstack([b for src in SRCS for b in (anchor_counts(src, A, tr), VC.text_present[f"sent_{src}"][:, None])]), None
    blocks, names = [], []
    for c in ARM_CORPORA[arm]:
        M = fv.matrix(np.arange(d.n), ["concept"], [c])
        nm = fv.column_names(["concept"], [c])
        if arm == "TXT_LR_4MbyM_c34":
            mname = M_ORDER[int(c[3])]
            keep = [k for k, n in enumerate(nm) if n.endswith("text_present") or SIG.get(n.split("concept_", 1)[-1], ("", ""))[1] == mname]
            M, nm = M[:, keep], [nm[k] for k in keep]
        blocks.append(M)
        names += nm
    return np.hstack(blocks), names


backup = run / f"predictions_backup_before_concept_representations_{time.strftime('%Y%m%d_%H%M%S')}"
backed_up = False
for scheme in schemes:
    splits = make_splits(cfg, y, res, fac, d.t0, scheme)
    print(f"[4M content] {scheme}: {len(splits)} splits")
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
        P = P.set_index("event_idx")
        for nm in todo:
            H, _ = arm_matrix(fv, nm, tr)
            m = Learner("lr", clf, use_text=True, name=nm, re=True).fit(Inputs(X[tr], H[tr]), y[tr], g_in, gd_tr, tau)
            P.loc[te, nm] = m.logit(Inputs(X[te], H[te]), gd_te)
        P = P.reset_index()
        if not backed_up:
            shutil.copytree(pdir, backup)
            backed_up = True
            print(f"   backup of the main-run predictions: {backup}")
        P.to_csv(f, index=False)
        print(f"   {tag}: {', '.join(todo)} in {time.time() - t:.0f}s", flush=True)

# ------------------------------------------------------------------------------------------------ summary
out = run / "concept_representations"
out.mkdir(exist_ok=True)
R = Report(run, B=a.bootstrap)
msg = R.ev.loc[R.ev.has_messages.astype(bool), "event_idx"].to_numpy()
cov = pd.DataFrame([{"source": s, "events_with_text": len(cover[s]),
                     "events_with_any_4M_sentence": int(sum(bool(t) for t in docs["sent"][s])),
                     "share_of_text_in_4M_sentences_median_pct": 100 * float(np.median(cover[s])) if cover[s] else np.nan,
                     "share_of_text_in_4M_sentences_mean_pct": 100 * float(np.mean(cover[s])) if cover[s] else np.nan}
                    for s in ("notes", "msgs") if cover[s]])
cov.to_csv(out / "content_coverage.csv", index=False)
L = ["# Is the 4M signal in the 4M content? Same representation, different content (exploratory, post hoc; nominal p-values)", "",
     "Every *_c34 arm = similarity to the 34 clinically framed 4M signals (same encoder, same per-fold reducer); only the text it is computed on "
     "differs. 4M content = the Aim 1 recogniser's AFFIRMED spans in the hindsight-masked notes and the linked messages. "
     f"Spans with offsets outside their text (skipped): {n_bad}; differing only in tokenizer spacing (used): {n_textdiff}. dLogLoss > 0 = arm better than ref.", "",
     "## How much of the text is 4M content", "", cov.to_markdown(index=False, floatfmt=".1f"), ""]
for scheme in schemes:
    have = set(R.P[R.P.scheme == scheme].arm)
    arms = [x for x in ["S_LR", "TXT_LR_conceptsOnly", "TXT_LR_4Msent_taxcount", "TXT_LR_4Msent_c34count", "TXT_LR_4Msent_taxsim",
                        "TXT_LR_4Msent_c34", "TXT_LR_doc_taxsim", "TXT_LR_c34Only", "TXT_LR_4Mspan_c34", "TXT_LR_4MbyM_c34", "TXT_LR_non4M_c34",
                        "TXT_LR", "TXT_LR_v11", "TX"] if x in have]
    Mt = pd.DataFrame([R.arm_metrics(scheme, x) for x in arms])
    pairs = [("TXT_LR_4Msent_taxcount", "S_LR", "2x2 | taxonomy anchors, counts vs structured only"),
             ("TXT_LR_4Msent_c34count", "S_LR", "2x2 | 34 signals, counts vs structured only"),
             ("TXT_LR_4Msent_taxsim", "S_LR", "2x2 | taxonomy anchors, embedding vs structured only"),
             ("TXT_LR_4Msent_c34", "S_LR", "2x2 | 34 signals, embedding vs structured only"),
             ("TXT_LR_4Msent_taxsim", "TXT_LR_4Msent_taxcount", "representation within taxonomy: embedding vs counts"),
             ("TXT_LR_4Msent_c34", "TXT_LR_4Msent_c34count", "representation within 34 signals: embedding vs counts"),
             ("TXT_LR_4Msent_c34count", "TXT_LR_4Msent_taxcount", "framing with counts: 34 signals vs taxonomy"),
             ("TXT_LR_4Msent_c34", "TXT_LR_4Msent_taxsim", "framing with embedding: 34 signals vs taxonomy"),
             ("TXT_LR_c34Only", "TXT_LR_doc_taxsim", "framing on the whole document: 34 signals vs taxonomy"),
             ("TXT_LR_doc_taxsim", "S_LR", "whole document, taxonomy anchors vs structured only"),
             ("TXT_LR_4Msent_taxcount", "TXT_LR_conceptsOnly", "taxonomy counts: nearest-branch sentences vs the pipeline's mapped spans"),
             ("TXT_LR_4Mspan_c34", "S_LR", "4M spans (embedding) vs structured only"),
             ("TXT_LR_4Msent_c34", "S_LR", "4M sentences (embedding) vs structured only"),
             ("TXT_LR_4MbyM_c34", "S_LR", "4M sentences by M (embedding) vs structured only"),
             ("TXT_LR_non4M_c34", "S_LR", "non-4M sentences (embedding) vs structured only"),
             ("TXT_LR_4Mspan_c34", "TXT_LR_conceptsOnly", "SAME 4M spans: embedding vs counts"),
             ("TXT_LR_4Msent_c34", "TXT_LR_conceptsOnly", "4M content with context (embedding) vs counts"),
             ("TXT_LR_4Msent_c34", "TXT_LR_4Mspan_c34", "context: 4M sentences vs spans only"),
             ("TXT_LR_4MbyM_c34", "TXT_LR_4Msent_c34", "taxonomy structure: by-M, M-matched signals vs pooled"),
             ("TXT_LR_4Msent_c34", "TXT_LR_non4M_c34", "4M content vs everything else"),
             ("TXT_LR_4Msent_c34", "TXT_LR_c34Only", "4M content vs the whole document"),
             ("TXT_LR_4Msent_c34", "TX", "4M content (flat, embedding) vs transformer")]
    Pt = pd.DataFrame([{"question": q, **r} for x, ref, q in pairs if x in have and ref in have for r in [R.paired(scheme, x, ref)] if r])
    Pm = pd.DataFrame([{"question": q, **r} for x, ref, q in pairs if x in have and ref in have for r in [R.paired(scheme, x, ref, msg)] if r]) \
        if len(msg) >= 20 else pd.DataFrame()
    Mt.to_csv(out / f"metrics_{scheme}.csv", index=False)
    Pt.to_csv(out / f"paired_{scheme}.csv", index=False)
    mcols = [c for c in ["arm", "n_events", "n_repeats", "AUROC", "AUROC_lo", "AUROC_hi", "Brier", "cal_slope", "cal_intercept"] if c in Mt.columns]
    pcols = [c for c in ["question", "arm", "ref", "n_events", "repeats", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_boot", "dLogLoss", "p_logloss"]
             if c in Pt.columns]
    au = Mt.set_index("arm")["AUROC"] if "AUROC" in Mt.columns else pd.Series(dtype=float)
    g = lambda k: f"{au[k]:.3f}" if k in au.index else "-"
    grid = pd.DataFrame({"counts": [g("TXT_LR_4Msent_taxcount"), g("TXT_LR_4Msent_c34count")],
                         "embedding similarity": [g("TXT_LR_4Msent_taxsim"), g("TXT_LR_4Msent_c34")],
                         "embedding, whole document": [g("TXT_LR_doc_taxsim"), g("TXT_LR_c34Only")]},
                        index=[f"taxonomy ({len(TAX_ANCHORS)} branch anchors)", "34 clinical signals"])
    L += [f"## Scheme `{scheme}`", "", f"### 2 x 2 on the same 4M content (AUROC; S_LR = {g('S_LR')}, pipeline counts TXT_LR_conceptsOnly = "
          f"{g('TXT_LR_conceptsOnly')})", "", grid.to_markdown(), "",
          "### All arms", "", Mt[mcols].to_markdown(index=False, floatfmt=".3f"), "", Pt[pcols].to_markdown(index=False, floatfmt=".3f"), ""]
    if len(Pm):
        L += [f"Message cohort ({len(msg)} events; imprecise):", "", Pm[[c for c in pcols if c in Pm.columns]].to_markdown(index=False, floatfmt=".3f"), ""]
L += ["## Taxonomy anchors", "", "Depth-1 branches of each M root; subtrees with > 30 nodes split into their children. Anchor = mean of the normalised "
      "node-text embeddings of the subtree (same encoder as the 34 signals).", "",
      pd.DataFrame({"anchor": TAX_NAMES}).to_markdown(index=False), ""]
L += ["## Reading", "",
      "* Same content, same encoder, same reducer: the 2 x 2 isolates FRAMING (taxonomy vs 34 signals) from REPRESENTATION (counts vs embedding).",
      "* SAME 4M spans, embedding > counts: the recogniser finds informative content and the count representation loses it.",
      "* 4M sentences ~ whole document and > non-4M sentences: the predictive content of the narratives IS 4M content.",
      "* 4M sentences > spans: the context around a mention (what happened, how it was handled) carries the signal, not the mention itself.",
      "* by-M > pooled: organising the content by the taxonomy's Ms helps."]
(out / "CONCEPT_REPRESENTATIONS.md").write_text("\n".join(L))
print(f"written: {out / 'CONCEPT_REPRESENTATIONS.md'}\nnext: python scripts/report_aim3.py --run {a.run}")
