"""Model-agnostic text controls on the logistic baselines (added 2026-11-17; exploratory).

For TXT_LR_v11 (previous best architecture) and TXT_LR (flat text vector), on the same splits as the main run:
  <arm>          text as in the main run (hindsight-masked notes + linked messages)
  <arm>__shuf    NEGATIVE CONTROL: all text features of event i taken from event perm[i], shuffled within facility
                 (same permutation as TX__shuf). If the text gain is event-specific, it should vanish here.
  <arm>__raw     HINDSIGHT CHECK: unmasked notes (and their 4M concepts). If masking removed little predictive signal,
                 raw ~ masked; a large raw > masked gap would mean explicit post-transfer statements were driving predictions.
S_LR (structured only) is refitted as the common reference. Structured preprocessing, random effects and C/tau selection are
exactly as in the main run (Experiment.run_split).

python scripts/text_controls.py [--profile full] [--name text_controls] [--scheme crossed] [--repeats 3] [--bootstrap 1000]
  ->  results/runs/<name>/  predictions/ (resumable), TEXT_CONTROLS.md, tables/text_controls_{metrics,paired}.csv
Only hashed IDs and predictions are written: no note or message text."""
import argparse
import hashlib
import json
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
from mine4ms_tx.experiment import Experiment, make_splits, text_features, within_facility_perm
from mine4ms_tx.report import Report

ap = argparse.ArgumentParser()
ap.add_argument("--profile", default="full")
ap.add_argument("--name", default="text_controls")
ap.add_argument("--scheme", default=None, help="default: the primary scheme (crossed)")
ap.add_argument("--repeats", type=int, default=None, help="default: the config's repeats (3 in full); 1 is quicker")
ap.add_argument("--bootstrap", type=int, default=None)
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
a = ap.parse_args()

cfg = load_config(a.profile)
scheme = a.scheme or cfg.primary_scheme
if a.repeats is not None:
    cfg["repeats"] = int(a.repeats)
run = BASE_DIR / "results" / "runs" / a.name
(run / "predictions").mkdir(parents=True, exist_ok=True)
d = StudyData(cfg, BASE_DIR / "results" / "cache", a.survey, a.messages)
y, res, fac = d.y, d.resident, d.facility
MASKED = bool(cfg.hindsight_mask)
if not MASKED:
    raise SystemExit("hindsight_mask is off in this profile: the raw-vs-masked check needs it on")

# run folder in the format Report reads (hashed IDs only)
hsh = lambda v: hashlib.sha256(("mine4ms|" + str(v)).encode()).hexdigest()[:10]
pd.DataFrame({"event_idx": np.arange(d.n), "y": y, "facility": [hsh(v) for v in fac], "resident": [hsh(v) for v in res],
              "has_messages": d.link.has_messages if d.link is not None else False}).to_csv(run / "events.csv.gz", index=False)
(run / "run_meta.json").write_text(json.dumps({"package": "mine4ms_tx text_controls", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                               "fingerprint": cfg.fingerprint(), "config": dict(cfg), "data": {}}, indent=2, default=str))

shim = types.SimpleNamespace(d=d, cfg=cfg, gd=GroupData(fac, res))
shim._clf = lambda s: Experiment._clf(shim, s)
has_text = d.notes.present(True).any(1) | (d.link.has_messages if d.link is not None else False)
perm = within_facility_perm(fac, has_text, int(cfg.seed) + 99)          # the same permutation as TX__shuf in the main run
_VI = {}


def v11_H(masked: bool, tr: np.ndarray) -> np.ndarray:
    """TXT_LR_v11 text matrix with masked or raw notes (v11 views + the transformer's 4M concepts), fitted on tr."""
    old = cfg["hindsight_mask"]
    cfg["hindsight_mask"] = masked
    try:
        d._v11 = _VI.get(masked)
        if d._v11 is None:
            _VI[masked] = d.v11_inputs()
        return Experiment._v11_H(shim, tr)
    finally:
        cfg["hindsight_mask"] = old
        d._v11 = _VI.get(old)


def flat_H(masked: bool, tr: np.ndarray, shuffled: bool = False) -> np.ndarray:
    ev = d.event_inputs(cfg.primary_taxonomy, cfg.primary_encoder, masked)
    if d.link is None:
        ev = ev.without_messages()
    if shuffled:
        ev = ev.permuted(perm)
    return text_features(ev, tr, seed=int(cfg.seed))[0]


splits = make_splits(cfg, y, res, fac, d.t0, scheme)
print(f"[text controls] scheme {scheme}: {len(splits)} splits")
for sp in splits:
    tag = f"{scheme}__r{sp['repeat']}__f{sp['fold']}"
    pfile = run / "predictions" / f"{tag}.csv.gz"
    if pfile.exists():
        print(f"   {tag}: done (skipped)")
        continue
    t = time.time()
    tr, te = sp["tr"], sp["te"]
    clf = shim._clf(scheme)
    pre = FoldPreprocessor(d.block.columns, seed=int(cfg.seed))
    pre.fit(d.block.X.iloc[tr], y[tr], res[tr])
    X = pre.transform(d.block.X)
    X[tr] = pre.transform(d.block.X.iloc[tr], train=True)
    g_in, _ = TaskSplitter.inner_groups(SCHEME_TASK[scheme], res, fac, tr)
    gd_tr, gd_te = shim.gd.take(tr), shim.gd.take(te)
    vc = fit_variance_components(X[tr], y[tr], gd_tr, g_in, clf)
    tau = (float(vc["tau_f"]), float(vc["tau_r"]))

    Hv = v11_H(True, tr)
    Hf = flat_H(True, tr)
    texts = {"TXT_LR_v11": Hv, "TXT_LR_v11__shuf": Hv[perm], "TXT_LR_v11__raw": v11_H(False, tr),
             "TXT_LR": Hf, "TXT_LR__shuf": flat_H(True, tr, shuffled=True), "TXT_LR__raw": flat_H(False, tr)}
    L = {}
    m = Learner("lr", clf, use_text=False, name="S_LR", re=True).fit(Inputs(X[tr], None), y[tr], g_in, gd_tr, tau)
    L["S_LR"] = m.logit(Inputs(X[te], None), gd_te)
    for nm, H in texts.items():
        m = Learner("lr", clf, use_text=True, name=nm, re=True).fit(Inputs(X[tr], H[tr]), y[tr], g_in, gd_tr, tau)
        L[nm] = m.logit(Inputs(X[te], H[te]), gd_te)
    d.release_gpu()
    pd.DataFrame({"event_idx": te, "y": y[te], **L}).to_csv(pfile, index=False)       # written last: marks a finished split
    print(f"   {tag}: {time.time() - t:.0f}s", flush=True)

# ---------------------------------------------------------------------------------------------- summary
R = Report(run, B=a.bootstrap)
arms = ["S_LR", "TXT_LR_v11", "TXT_LR_v11__shuf", "TXT_LR_v11__raw", "TXT_LR", "TXT_LR__shuf", "TXT_LR__raw"]
msg = R.ev.loc[R.ev.has_messages.astype(bool), "event_idx"].to_numpy()
M = pd.DataFrame([R.arm_metrics(scheme, x) for x in arms])
pairs = []
for base in ("TXT_LR_v11", "TXT_LR"):
    pairs += [(base, "S_LR", "text gain (main run comparison)"),
              (f"{base}__shuf", "S_LR", "negative control: shuffled text vs no text (expect ~0)"),
              (base, f"{base}__shuf", "event-specific text gain (real text vs shuffled text)"),
              (f"{base}__raw", base, "hindsight: raw vs masked notes (expect ~0)")]
P = pd.DataFrame([{"question": q, **r} for x, ref, q in pairs for r in [R.paired(scheme, x, ref)] if r])
PM = pd.DataFrame([{"question": q, **r} for x, ref, q in pairs for r in [R.paired(scheme, x, ref, msg)] if r]) if len(msg) >= 20 else pd.DataFrame()
(run / "tables").mkdir(exist_ok=True)
M.to_csv(run / "tables" / "text_controls_metrics.csv", index=False)
P.to_csv(run / "tables" / "text_controls_paired.csv", index=False)
if len(PM):
    PM.to_csv(run / "tables" / "text_controls_paired_message_cohort.csv", index=False)
mcols = [c for c in ["arm", "n_events", "n_repeats", "AUROC", "AUROC_lo", "AUROC_hi", "Brier", "cal_slope", "cal_intercept"] if c in M.columns]
pcols = [c for c in ["question", "arm", "ref", "n_events", "repeats", "dAUROC", "dAUROC_lo", "dAUROC_hi", "p_boot", "dLogLoss", "p_logloss"] if c in P.columns]
L = ["# Text controls on the logistic baselines (exploratory, nominal p-values)", "",
     f"Scheme `{scheme}`, repeats {cfg.repeats}, same splits and fitting as the main run. `__shuf` = all text features shuffled within facility "
     "(same permutation as TX__shuf); `__raw` = unmasked notes and their 4M concepts. dLogLoss > 0 = arm better than ref.", "",
     "## Discrimination and calibration", "", M[mcols].to_markdown(index=False, floatfmt=".3f"), "",
     "## Paired comparisons (two-stage cluster bootstrap)", "", P[pcols].to_markdown(index=False, floatfmt=".3f"), ""]
if len(PM):
    L += [f"## Same comparisons in the message cohort ({len(msg)} events with linked messages; imprecise)", "",
          PM[[c for c in pcols if c in PM.columns]].to_markdown(index=False, floatfmt=".3f"), ""]
L += ["## Reading", "",
      "* Text is event-specific signal if `<arm>` beats `<arm>__shuf` and `<arm>__shuf` ~ S_LR.",
      "* Shuffling within facility keeps facility-level differences in text (documentation style, staffing), so `__shuf` vs S_LR isolates "
      "what text adds beyond who the facility is; a positive value there would point to facility-level rather than event-level information.",
      "* Masking is not driving the result if `<arm>__raw` ~ `<arm>`. Raw notes are for this check only: the main analysis always uses masked notes."]
(run / "TEXT_CONTROLS.md").write_text("\n".join(L))
print(P[pcols].to_string(index=False))
print(f"written: {run / 'TEXT_CONTROLS.md'}")
