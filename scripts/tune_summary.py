"""Compare training settings on the INNER validation loss only (never on the outer test AUROC).
python scripts/tune_summary.py tune_a tune_b ...      (run names under results/runs/)
Per run and arm: mean ensemble validation log-loss over folds, the base-rate log-loss on the same validation events (a model that learned
nothing), how far below the base rate the arm gets, and the best epochs. Pick the setting with the lowest validation loss for TX / TX_RES and
check that TX_structOnly now gets clearly below the base rate."""
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from mine4ms_tx.config import BASE_DIR

rows = []
for run in sys.argv[1:]:
    meta = json.loads((BASE_DIR / "results" / "runs" / run / "run_meta.json").read_text())
    tr = meta["config"]["train"]
    for f in sorted((BASE_DIR / "results" / "runs" / run / "diagnostics").glob("*__r*__f*.json")):
        d = json.loads(f.read_text())
        for arm, info in d["arms"].items():
            if "val_logloss_ensemble" not in info:
                continue
            rows.append({"run": run, "lr": tr.get("lr"), "wd": tr.get("weight_decay"), "arm": arm, "split": f.stem,
                         "val_logloss": info["val_logloss_ensemble"], "base_rate": info.get("val_logloss_base_rate", np.nan),
                         "best_epochs": ";".join(str(s["best_epoch"]) for s in info["seeds"])})
if not rows:
    sys.exit("no transformer diagnostics found")
df = pd.DataFrame(rows)
df["below_base_rate"] = df["base_rate"] - df["val_logloss"]
out = df.groupby(["run", "lr", "wd", "arm"]).agg(val_logloss=("val_logloss", "mean"), base_rate=("base_rate", "mean"),
                                                 below_base_rate=("below_base_rate", "mean"), folds=("split", "count")).reset_index()
pd.set_option("display.width", 200)
print(out.sort_values(["arm", "val_logloss"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nper fold best epochs:")
print(df.pivot_table(index=["run", "split"], columns="arm", values="best_epochs", aggfunc="first").to_string())
