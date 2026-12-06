"""Pre-specified incremental-value test of the care-team messages (docs/MESSAGE_VALUE_TEST_PLAN.md), for every message window.
python scripts/message_value_test.py [--profile full] [--name msgtest]   ->  results/message_value/<name>/
Writes: summary.csv (one row per window: cohort, joint tests), features.csv (per-feature odds ratios), MESSAGE_VALUE_TEST.md."""
import argparse
import json
import types

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from mine4ms11re.groups import GroupData
from mine4ms_tx import msgtest as MT
from mine4ms_tx.config import BASE_DIR, load_config
from mine4ms_tx.data import StudyData
from mine4ms_tx.experiment import Experiment

ap = argparse.ArgumentParser()
ap.add_argument("--profile", default="full")
ap.add_argument("--name", default="msgtest")
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
a = ap.parse_args()
cfg = load_config(a.profile)
out = BASE_DIR / "results" / "message_value" / a.name
out.mkdir(parents=True, exist_ok=True)
d = StudyData(cfg, BASE_DIR / "results" / "cache", a.survey, a.messages)
if d.link is None:
    raise SystemExit("no message file: nothing to test")
shim = types.SimpleNamespace(d=d, cfg=cfg, gd=GroupData(d.facility, d.resident))
shim._clf = lambda scheme: Experiment._clf(shim, scheme)
print("[base score] cross-fitting the structured + survey-note GLMM on all events ...")
base = MT.crossfit_base_score(shim)
windows = [int(cfg.msg_window_days)] + [int(w) for w in (cfg.window_compare or []) if int(w) != int(cfg.msg_window_days)]
pstore = d.store(cfg.v11_views["process_encoder"])
rows, feats = [], []
for w in windows:
    lk = d.link_for(w)
    coh = np.where(lk.has_messages)[0]
    hits = d.concepts(cfg.primary_taxonomy, bool(cfg.hindsight_mask), w).hits
    ps = MT.process_scores_for(lk.event_messages, pstore)
    F = MT.message_features(hits, lk.event_messages, ps, coh)
    summ, fe = MT.incremental_value_test(d.y[coh], base[coh], F, d.resident[coh])
    summ = {"window_days": w, "primary_window": w == int(cfg.msg_window_days), **summ}
    rows.append(summ)
    feats.append(fe.assign(window_days=w))
    print(f"window {w:>2} d: n={summ['n_events']} (avoidable {summ['n_avoidable']}), joint Wald p={summ['p_joint_wald_cluster_robust']:.4f}, "
          f"LR p={summ['p_joint_lr_naive']:.4f} {summ['note']}")
d.release_gpu()
S, Fe = pd.DataFrame(rows), pd.concat(feats, ignore_index=True)
S.to_csv(out / "summary.csv", index=False)
Fe.to_csv(out / "features.csv", index=False)
L = ["# Incremental value of the care-team messages (pre-specified test)", "",
     "Plan: docs/MESSAGE_VALUE_TEST_PLAN.md (2026-11-17). Nominal p-values; all windows reported. Cohorts of wider windows CONTAIN the narrower ones,",
     "so the windows are not independent replications.", "",
     "## Joint test of the 11 message features, per window", "",
     S[["window_days", "n_events", "n_avoidable", "n_residents", "df", "wald_chi2", "p_joint_wald_cluster_robust", "p_joint_lr_naive",
        "events_per_parameter", "converged", "quasi_separation", "ridge_used", "note"]].to_markdown(index=False, floatfmt=".4f"), "",
     "## Message features (odds ratio per 1 SD, cluster-robust 95% CI)", "",
     Fe[["window_days", "feature", "OR_per_SD", "OR_lo", "OR_hi", "p"]].to_markdown(index=False, floatfmt=".3f"), ""]
(out / "MESSAGE_VALUE_TEST.md").write_text("\n".join(L))
(out / "run_info.json").write_text(json.dumps({"profile": a.profile, "windows": windows, "config_fingerprint": cfg.fingerprint()}, indent=2))
print(f"written: {out}")
