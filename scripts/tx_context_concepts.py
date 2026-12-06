"""Transformer with CONTEXTUAL concept tokens, ADDED TO THE MAIN RUN (added 2026-11-17; exploratory, post hoc).

Why: in the main TX a concept token's content is its taxonomy node embedding. With 90% of hits mapped only at the M level, most concept tokens
are the same M-root vector, i.e. the model effectively sees M-level counts - the representation that added nothing in the flat models.
The flat-model comparisons (scripts/concept_representations.py) showed that EMBEDDINGS of the 4M content carry signal where counts do not.

New arms (same splits, seeds, field tokens, training settings and everything else as TX; only the concept-token CONTENT changes):
  TX_ctxConcepts   concept token = taxonomy node embedding (as before) + projection of the CONTEXTUAL embedding of the mention's sentence
                   (primary encoder, the same fold-wise PCA as the note-field tokens) + M + assertion + source, x confidence
  TX_ctxOnly       the same without the node embedding: the content comes only from the sentence; the taxonomy keeps its role as the token's
                   TYPE (M, domain heads) and RELATIONS (ontology attention bias), not its content
Everything else in TX - domain heads, ontology bias, [SUM], random effects, Platt - is unchanged.

The new columns are written INTO the main run's prediction files (backup first), so `python scripts/report_aim3.py --run <run>` includes them.
Summary: results/runs/<run>/tx_context_concepts/TX_CONTEXT_CONCEPTS.md
The run's own configuration (results/runs/<run>/run_meta.json, including any --set overrides) is used, so the settings match the main run.

python scripts/tx_context_concepts.py --run aim3_v04 [--arms TX_ctxConcepts TX_ctxOnly] [--repeats 1] [--force] [--bootstrap 1000]
Time: about the time of one TX arm per split (GPU), per new arm."""
import argparse
import json
import re
import shutil
import time
from dataclasses import replace

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from mine4ms11re.classifiers import fit_variance_components
from mine4ms11re.groups import TaskSplitter
from mine4ms11re.preprocess import FoldPreprocessor
from mine4ms_tx import model as MODEL
from mine4ms_tx import train as TRAIN
from mine4ms_tx.config import BASE_DIR, SCHEME_TASK, Aim3Config, load_config
from mine4ms_tx.data import StudyData
from mine4ms_tx.experiment import Experiment, make_splits
from mine4ms_tx.report import Report
from mine4ms_tx.tokens import DeviceData

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--arms", nargs="*", default=["TX_ctxConcepts", "TX_ctxOnly"], choices=["TX_ctxConcepts", "TX_ctxOnly"])
ap.add_argument("--repeats", type=int, default=None, help="crossed repeats to fit (default: the run's; 1 = quicker first look)")
ap.add_argument("--schemes", nargs="*", default=None)
ap.add_argument("--force", action="store_true")
ap.add_argument("--bootstrap", type=int, default=None)
ap.add_argument("--max-sentence-chars", type=int, default=400)
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
a = ap.parse_args()

run = BASE_DIR / "results" / "runs" / a.run
pdir = run / "predictions"
if not pdir.exists():
    raise SystemExit(f"{pdir} not found")
meta = json.loads((run / "run_meta.json").read_text())
cfg = Aim3Config(meta["config"]) if "config" in meta else load_config("full")
schemes = a.schemes or [cfg.primary_scheme]
d = StudyData(cfg, BASE_DIR / "results" / "cache", a.survey, a.messages)
y = d.y
work = run / "tx_context_concepts" / "work"
work.mkdir(parents=True, exist_ok=True)
exp = Experiment(d, work, cfg)                    # its run_meta / diagnostics go to the work folder, the main run is not touched
spec = exp.spec_of("TX") if hasattr(exp, "spec_of") else exp.arm_specs(False, 0)["TX"]

# ------------------------------------------------------------------------------------------------ contextual vector of every concept slot
for attr in ("node_proj", "node_delta", "vec_proj"):
    if attr not in MODEL.AvoidableTransferTransformer.__init__.__code__.co_names:
        raise SystemExit(f"this copy of mine4ms_tx/model.py has no `{attr}`: send it over and the script will be adapted")
ev_tx = d.event_inputs(spec["tax"], spec["enc"], spec["masked"])
cache = work / f"concept_context_vectors_{spec['enc']}_{'masked' if spec['masked'] else 'raw'}.npy"
BOUND = re.compile(r"[.!?;\n]")


def sentence(text: str, s: int, e: int) -> str:
    cap = a.max_sentence_chars // 2
    lo = max(0, s - cap)
    left = [m.end() for m in BOUND.finditer(text, lo, s)]
    st = left[-1] if left else lo
    m = BOUND.search(text, e, min(len(text), e + cap))
    en = m.end() if m else min(len(text), e + cap)
    return text[st:en].strip()


if cache.exists() and not a.force:
    CV = np.load(cache)
    print(f"[context] loaded {cache.name}")
else:
    notes = d.notes.texts(spec["masked"])
    msgs = d.link.event_messages if d.link is not None else None
    slot_text, n_fallback = {}, 0
    for i in range(d.n):
        for s, h in enumerate(ev_tx.c_ref[i]):
            if h is None:
                continue
            try:
                text = notes[h.field][i] if h.source == "note" else msgs[i][h.msg_index]["text"]
                ok = 0 <= h.start < h.end <= len(text)
            except (KeyError, IndexError, TypeError):
                text, ok = "", False
            if ok:
                slot_text[(i, s)] = sentence(text, h.start, h.end)
            else:
                slot_text[(i, s)] = str(h.span_text)
                n_fallback += 1
    uniq = sorted(set(slot_text.values()))
    print(f"[context] {len(slot_text)} concept slots, {len(uniq)} distinct sentences ({n_fallback} fall back to the span text); embedding with {spec['enc']}")
    V = np.asarray(d.embedder(spec["enc"])(uniq), np.float32) if uniq else np.zeros((0, ev_tx.note_vec.shape[2]), np.float32)
    row = {t: k for k, t in enumerate(uniq)}
    CV = np.zeros((d.n, ev_tx.c_node.shape[1], V.shape[1] if len(V) else ev_tx.note_vec.shape[2]), np.float32)
    for (i, s), t in slot_text.items():
        CV[i, s] = V[row[t]]
    np.save(cache, CV)
    d.release_gpu()

# ------------------------------------------------------------------------------------------------ model / batching with contextual concept content
MODE = {"arm": None}


class _CtxNodeProj(nn.Module):
    """Stands in for `node_proj`: node-embedding projection (TX_ctxConcepts) or nothing (TX_ctxOnly), + projection of the slot's context vector."""

    def __init__(self, orig: nn.Module, ctx_proj: nn.Module, keep_node: bool, holder: list):
        super().__init__()
        self.orig, self.ctx_proj, self.keep_node, self._holder = orig, ctx_proj, keep_node, holder

    def forward(self, x):
        out = self.orig(x) if self.keep_node else 0.0
        cv = self._holder[0]
        if cv is not None and cv.shape[:2] == x.shape[:2]:
            out = out + self.ctx_proj(cv)
        return out


class CtxTX(MODEL.AvoidableTransferTransformer):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        keep = MODE["arm"] == "TX_ctxConcepts"
        self._cv = [None]
        self.node_proj = _CtxNodeProj(self.node_proj, nn.Linear(self.vec_proj.in_features, self.vec_proj.out_features), keep, self._cv)
        if not keep:
            nn.init.zeros_(self.node_delta.weight)
            self.node_delta.weight.requires_grad_(False)

    def forward(self, b, *args, **kw):
        self._cv[0] = b.get("c_vec")
        try:
            return super().forward(b, *args, **kw)
        finally:
            self._cv[0] = None


class CtxDeviceData(DeviceData):
    def __init__(self, ev, Fd, red, fac_idx, res_idx, offset, device):
        super().__init__(ev, Fd, red, fac_idx, res_idx, offset, device)
        cv = ev.info.get("c_vec")
        if cv is not None:
            self.t["c_vec"] = torch.as_tensor(red(cv) * (ev.c_node >= 0)[..., None], dtype=torch.float32, device=device)


ORIG = (TRAIN.AvoidableTransferTransformer, TRAIN.DeviceData)
_ev_orig = exp._ev
exp._ev = lambda sp_: (lambda e: replace(e, info={**e.info, "c_vec": CV}))(_ev_orig(sp_))

# ------------------------------------------------------------------------------------------------ fit on the main run's splits
if a.repeats is not None:
    cfg["repeats"] = int(a.repeats)
backup = run / f"predictions_backup_before_tx_context_concepts_{time.strftime('%Y%m%d_%H%M%S')}"
backed_up = False
diag = []
for scheme in schemes:
    splits = make_splits(cfg, y, d.resident, d.facility, d.t0, scheme)
    print(f"[TX context] {scheme}: {len(splits)} splits, arms {a.arms}")
    for sp in splits:
        tag = f"{scheme}__r{sp['repeat']}__f{sp['fold']}"
        f = pdir / f"{tag}.csv.gz"
        if not f.exists():
            print(f"   {tag}: no main-run predictions (skipped)")
            continue
        P = pd.read_csv(f)
        tr, te = sp["tr"], sp["te"]
        if not np.array_equal(np.sort(P["event_idx"].to_numpy()), np.sort(te)):
            raise SystemExit(f"{tag}: the main run's test events differ from this split")
        todo = [x for x in a.arms if a.force or x not in P.columns]
        if not todo:
            print(f"   {tag}: done (skipped)")
            continue
        pre = FoldPreprocessor(d.block.columns, seed=int(cfg.seed))
        pre.fit(d.block.X.iloc[tr], y[tr], d.resident[tr])
        X = pre.transform(d.block.X)
        X[tr] = pre.transform(d.block.X.iloc[tr], train=True)
        names = list(pre.names_)
        g_in, _ = TaskSplitter.inner_groups(SCHEME_TASK[scheme], d.resident, d.facility, tr)
        vc = fit_variance_components(X[tr], y[tr], exp.gd.take(tr), g_in, exp._clf(scheme))
        tau = (float(vc["tau_f"]), float(vc["tau_r"]))
        seed = int(cfg.seed) * 7 + sp["repeat"] * 101 + sp["fold"]          # the same seed as TX on this split
        P = P.set_index("event_idx")
        for nm in todo:
            MODE["arm"] = nm
            TRAIN.AvoidableTransferTransformer, TRAIN.DeviceData = CtxTX, CtxDeviceData
            try:
                r = exp.run_tx(nm, spec, X, names, tr, te, scheme, tau, None, seed, sp["repeat"])
            finally:
                TRAIN.AvoidableTransferTransformer, TRAIN.DeviceData = ORIG
            P.loc[te, nm] = r.test_logit
            diag.append({"split": tag, "arm": nm, **{k: v for k, v in r.info.items() if isinstance(v, (int, float, str))}})
            print(f"   {tag} {nm}: {r.info.get('seconds', '?')}s", flush=True)
        P = P.reset_index()
        if not backed_up:
            shutil.copytree(pdir, backup)
            backed_up = True
            print(f"   backup of the main-run predictions: {backup}")
        P.to_csv(f, index=False)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

# ------------------------------------------------------------------------------------------------ summary
out = run / "tx_context_concepts"
if diag:
    pd.DataFrame(diag).to_csv(out / f"fold_diagnostics_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)
R = Report(run, B=a.bootstrap)
msg = R.ev.loc[R.ev.has_messages.astype(bool), "event_idx"].to_numpy()
L = ["# Transformer with contextual concept tokens (exploratory, post hoc; nominal p-values)", "",
     "TX_ctxConcepts = TX + the contextual embedding of each mention's sentence in its concept token; TX_ctxOnly = the same without the node "
     "embedding (taxonomy as type and relations only). Same splits, seeds and settings as TX. dLogLoss > 0 = arm better than ref.", ""]
for scheme in schemes:
    have = set(R.P[R.P.scheme == scheme].arm)
    arms = [x for x in ["S_LR", "TX", "TX_ctxConcepts", "TX_ctxOnly", "TXT_LR", "TXT_LR_4Msent_c34", "TXT_LR_4Msent_taxsim", "TXT_LR_v11"]
            if x in have]
    Mt = pd.DataFrame([R.arm_metrics(scheme, x) for x in arms])
    pairs = [(x, ref) for x in ("TX_ctxConcepts", "TX_ctxOnly") for ref in ("TX", "S_LR", "TXT_LR", "TXT_LR_4Msent_taxsim", "TXT_LR_v11")]
    pairs += [("TX_ctxConcepts", "TX_ctxOnly")]
    Pt = pd.DataFrame([r for x, ref in pairs if x in have and ref in have for r in [R.paired(scheme, x, ref)] if r])
    Pm = pd.DataFrame([r for x, ref in pairs if x in have and ref in have for r in [R.paired(scheme, x, ref, msg)] if r]) if len(msg) >= 20 else pd.DataFrame()
    Mt.to_csv(out / f"metrics_{scheme}.csv", index=False)
    Pt.to_csv(out / f"paired_{scheme}.csv", index=False)
    mcols = [c for c in ["arm", "n_events", "n_repeats", "AUROC", "AUROC_lo", "AUROC_hi", "Brier", "cal_slope", "cal_intercept"] if c in Mt.columns]
    pcols = [c for c in ["arm", "ref", "n_events", "repeats", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_boot", "dLogLoss", "p_logloss"] if c in Pt.columns]
    L += [f"## Scheme `{scheme}`", "", Mt[mcols].to_markdown(index=False, floatfmt=".3f"), "", Pt[pcols].to_markdown(index=False, floatfmt=".3f"), ""]
    if len(Pm):
        L += [f"Message cohort ({len(msg)} events; imprecise):", "", Pm[[c for c in pcols if c in Pm.columns]].to_markdown(index=False, floatfmt=".3f"), ""]
(out / "TX_CONTEXT_CONCEPTS.md").write_text("\n".join(L))
print(f"written: {out / 'TX_CONTEXT_CONCEPTS.md'}\nnext: python scripts/report_aim3.py --run {a.run}")
