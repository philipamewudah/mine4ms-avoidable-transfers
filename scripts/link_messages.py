"""Message -> survey linkage audit without running models (counts per linkage step, cutoff, learned facility crosswalk).
python scripts/link_messages.py [--messages data/messages/Mediprocity_Text_Messages.csv]"""
import argparse
import json

import _bootstrap  # noqa: F401
from pathlib import Path

import pandas as pd

from mine4ms11re.survey import load_survey
from mine4ms_tx.config import load_config
from mine4ms_tx.linkage import link_messages, read_messages

ap = argparse.ArgumentParser()
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
a = ap.parse_args()
cfg = load_config("full")
sv = load_survey(Path(a.survey or cfg.path("survey_csv")))
xw = cfg.path("facility_crosswalk")
xw_df = pd.read_csv(xw, dtype=str) if xw and xw.exists() and len(pd.read_csv(xw)) else None
m = read_messages(Path(a.messages or cfg.path("messages_csv")), cfg.message_columns or {})
r = link_messages(m, sv.df, sv.groups, sv.t0, int(cfg.msg_window_days), float(cfg.fuzzy_threshold), xw_df, int(cfg.transfer_date_tolerance_days),
                  use_facility=bool(cfg.link_use_facility))
print(json.dumps(r.audit, indent=2))
out = Path("results/review")
out.mkdir(parents=True, exist_ok=True)
r.learned_crosswalk.to_csv(out / "facility_crosswalk_learned.csv", index=False)
print(r.learned_crosswalk.to_string(index=False))
print("check the learned crosswalk; copy confirmed pairs into config/facility_crosswalk.csv")
