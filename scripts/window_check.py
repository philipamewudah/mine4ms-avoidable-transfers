"""Message cohort size for several windows (linkage only, no models).   python scripts/window_check.py [7 14 30 60 90]"""
import sys

import _bootstrap  # noqa: F401
import pandas as pd

from mine4ms11re.survey import load_survey
from mine4ms_tx.config import load_config
from mine4ms_tx.linkage import link_messages, read_messages

cfg = load_config("full")
sv = load_survey(cfg.path("survey_csv"))
m = read_messages(cfg.path("messages_csv"), cfg.message_columns or {})
xw = cfg.path("facility_crosswalk")
xw_df = pd.read_csv(xw, dtype=str) if xw and xw.exists() else None
for w in [int(x) for x in sys.argv[1:]] or [7, 14, 30, 60, 90]:
    a = link_messages(m, sv.df, sv.groups, sv.t0, w, float(cfg.fuzzy_threshold), xw_df, int(cfg.transfer_date_tolerance_days),
                      use_facility=bool(cfg.link_use_facility)).audit
    print(f"window {w:>3} days: events {a['n_events_with_messages']:>4} ({a['share_events_with_messages']:.1%}), residents {a['n_residents_with_messages']}, "
          f"messages {a['message_assignment']['assigned']}, median per event {a['messages_per_linked_event_median']}")
