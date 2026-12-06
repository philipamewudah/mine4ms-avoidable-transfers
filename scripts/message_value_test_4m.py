"""POST HOC (added 2026-11-17 after the pre-specified test was seen): incremental value of the 4M message features ONLY, for every window.
Same cohorts, base score and fitting as scripts/message_value_test.py; the 7 process features are left out, so the joint test has 4 df.
Also writes a concept inventory: which 4M concepts make up each msg_4M_<M> feature (taxonomy labels only, no message text).

python scripts/message_value_test_4m.py [--profile full] [--name msgtest_4m]   ->  results/message_value/<name>/
Writes: summary.csv, features.csv, concept_inventory.csv, MESSAGE_VALUE_TEST_4M.md, run_info.json"""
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
ap.add_argument("--name", default="msgtest_4m")
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
ap.add_argument("--min-events", type=int, default=5, help="concept inventory: hide concepts seen in fewer cohort events (small-cell rule)")
a = ap.parse_args()
cfg = load_config(a.profile)
out = BASE_DIR / "results" / "message_value" / a.name
out.mkdir(parents=True, exist_ok=True)
d = StudyData(cfg, BASE_DIR / "results" / "cache", a.survey, a.messages)
if d.link is None:
    raise SystemExit("no message file: nothing to test")
tax = d.tax[cfg.primary_taxonomy]
shim = types.SimpleNamespace(d=d, cfg=cfg, gd=GroupData(d.facility, d.resident))
shim._clf = lambda scheme: Experiment._clf(shim, scheme)
print("[base score] cross-fitting the structured + survey-note GLMM on all events ...")
base = MT.crossfit_base_score(shim)
windows = [int(cfg.msg_window_days)] + [int(w) for w in (cfg.window_compare or []) if int(w) != int(cfg.msg_window_days)]
COLS4 = [f"msg_4M_{m}" for m in MT.M_NAMES]
rows, feats, inv = [], [], []
for w in windows:
    lk = d.link_for(w)
    coh = np.where(lk.has_messages)[0]
    hits = d.concepts(cfg.primary_taxonomy, bool(cfg.hindsight_mask), w).hits
    F = MT.message_features(hits, lk.event_messages, np.zeros((d.n, 7), np.float32), coh)[COLS4]
    y = d.y[coh]
    summ, fe = MT.incremental_value_test(y, base[coh], F, d.resident[coh])
    summ = {"window_days": w, "primary_window": w == int(cfg.msg_window_days), **summ}
    rows.append(summ)
    feats.append(fe.assign(window_days=w))
    # concept inventory: affirmed message hits in the cohort, by concept
    rec = {}
    for r, i in enumerate(coh):
        for h in hits[i]:
            if h.source != "message" or h.assertion != 0:
                continue
            key = (h.m, h.node, h.map_method == "m_level")
            e = rec.setdefault(key, {"events": set(), "n_mentions": 0, "conf_sum": 0.0})
            e["events"].add(r)
            e["n_mentions"] += 1
            e["conf_sum"] += h.conf
    tot = {m: sum(v["conf_sum"] for (mm, _, _), v in rec.items() if mm == m) for m in range(4)}
    for (m, node, mlev), v in rec.items():
        ev = np.array(sorted(v["events"]))
        has = np.zeros(len(coh), bool)
        has[ev] = True
        n_ev = int(has.sum())
        inv.append({"window_days": w, "M": MT.M_NAMES[m],
                    "concept": f"(M-level: {MT.M_NAMES[m]}, no specific concept)" if mlev else tax.labels[node],
                    "path": "" if mlev else " > ".join(tax.path_labels(node)),
                    "n_events": n_ev, "pct_cohort": 100 * n_ev / len(coh), "n_mentions": v["n_mentions"],
                    "share_of_M_feature_pct": 100 * v["conf_sum"] / tot[m] if tot[m] > 0 else np.nan,
                    "avoidable_rate_with": float(y[has].mean()) if n_ev >= a.min_events else np.nan,
                    "avoidable_rate_without": float(y[~has].mean()) if n_ev >= a.min_events and (~has).any() else np.nan})
    print(f"window {w:>2} d: n={summ['n_events']} (avoidable {summ['n_avoidable']}), 4M joint Wald p={summ['p_joint_wald_cluster_robust']:.4f}, "
          f"LR p={summ['p_joint_lr_naive']:.4f} {summ['note']}")
d.release_gpu()
S, Fe = pd.DataFrame(rows), pd.concat(feats, ignore_index=True)
I = pd.DataFrame(inv).sort_values(["window_days", "M", "n_events"], ascending=[True, True, False])
small = I["n_events"] < a.min_events
I.loc[small, "concept"] = f"(concepts in < {a.min_events} events, pooled)"
I.loc[small, "path"] = ""
I = (I.groupby(["window_days", "M", "concept", "path"], sort=False, as_index=False)
      .agg(n_concepts=("n_events", "size"), n_events=("n_events", "max"), pct_cohort=("pct_cohort", "max"), n_mentions=("n_mentions", "sum"),
           share_of_M_feature_pct=("share_of_M_feature_pct", "sum"), avoidable_rate_with=("avoidable_rate_with", "first"),
           avoidable_rate_without=("avoidable_rate_without", "first")))
pooled = I["concept"].str.startswith("(concepts in <")
I.loc[pooled, ["n_events", "pct_cohort"]] = np.nan                       # events overlap across pooled concepts: no single count
S.to_csv(out / "summary.csv", index=False)
Fe.to_csv(out / "features.csv", index=False)
I.to_csv(out / "concept_inventory.csv", index=False)
L = ["# POST HOC: incremental value of the 4M message features only", "",
     "Added 2026-11-17 AFTER the pre-specified test (docs/MESSAGE_VALUE_TEST_PLAN.md) was seen; label as post hoc in any report.",
     "Same cohorts, base score and fitting as the pre-specified test; the 7 process features are left out (joint test df = 4).",
     "Nominal p-values; cohorts of wider windows CONTAIN the narrower ones.", "",
     "## Joint test of the 4 message 4M features, per window", "",
     S[["window_days", "n_events", "n_avoidable", "n_residents", "df", "wald_chi2", "p_joint_wald_cluster_robust", "p_joint_lr_naive",
        "events_per_parameter", "converged", "quasi_separation", "ridge_used", "note"]].to_markdown(index=False, floatfmt=".4f"), "",
     "## 4M features (odds ratio per 1 SD, cluster-robust 95% CI)", "",
     Fe[["window_days", "feature", "OR_per_SD", "OR_lo", "OR_hi", "p"]].to_markdown(index=False, floatfmt=".3f"), "",
     f"## Concepts behind each feature (top 10 per M and window; full list in concept_inventory.csv; concepts in < {a.min_events} events pooled)", "",
     I.groupby(["window_days", "M"], sort=False).head(10)[["window_days", "M", "concept", "n_events", "pct_cohort", "share_of_M_feature_pct",
                                                          "avoidable_rate_with", "avoidable_rate_without"]].to_markdown(index=False, floatfmt=".2f"), ""]
(out / "MESSAGE_VALUE_TEST_4M.md").write_text("\n".join(L))
(out / "run_info.json").write_text(json.dumps({"post_hoc": True, "profile": a.profile, "windows": windows, "taxonomy": cfg.primary_taxonomy,
                                               "config_fingerprint": cfg.fingerprint()}, indent=2))
print(f"written: {out}")
