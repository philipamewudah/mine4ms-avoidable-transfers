"""Run the Aim 3 experiment.   python scripts/run_aim3.py --profile full --run-name aim3_v04
Resumable: finished splits are skipped (same configuration fingerprint required).
--set overrides any config value for this run, e.g.  --set train.lr=0.0003 train.weight_decay=0.05  (use a new run name per setting)."""
import argparse

import _bootstrap  # noqa: F401
import yaml

from mine4ms_tx.config import BASE_DIR, load_config
from mine4ms_tx.data import StudyData
from mine4ms_tx.experiment import Experiment

ap = argparse.ArgumentParser()
ap.add_argument("--profile", default="full")
ap.add_argument("--run-name", required=True)
ap.add_argument("--schemes", nargs="*", default=None)
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
over = {}
for kv in a.set:
    k, v = kv.split("=", 1)
    d = over
    parts = k.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = yaml.safe_load(v)
cfg = load_config(a.profile, **over)
if over:
    print("overrides:", over)
results = BASE_DIR / "results"
data = StudyData(cfg, results / "cache", a.survey, a.messages)
exp = Experiment(data, results / "runs" / a.run_name, cfg)
exp.run(a.schemes, force=a.force)
print(f"done: results/runs/{a.run_name}  ->  python scripts/report_aim3.py --run {a.run_name}")
