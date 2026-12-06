"""ID / name overlap between the survey and the message file (counts and character patterns only: safe to share).
python scripts/diagnose_linkage.py"""
import re
from collections import Counter

import _bootstrap  # noqa: F401

from mine4ms11re.survey import load_survey
from mine4ms_tx.config import load_config
from mine4ms_tx.linkage import norm_id, norm_name, read_messages

cfg = load_config("full")
sv = load_survey(cfg.path("survey_csv"))
m = read_messages(cfg.path("messages_csv"), cfg.message_columns or {})
pat = lambda v: re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", str(v)))
s_id = sv.df["Resident ID #"].fillna("").astype(str)
print("survey ID patterns :", Counter(map(pat, s_id)).most_common(6))
print("message ID patterns:", Counter(map(pat, m["id"])).most_common(6))
s_ids, m_ids = set(s_id.map(norm_id)) - {""}, set(m["id_key"]) - {""}
print(f"distinct IDs: survey {len(s_ids)}, messages {len(m_ids)}, in both {len(s_ids & m_ids)}")
s_names = {norm_name(f, l) for f, l in zip(sv.df["firstname"], sv.df["lastname"])} - {""}
m_names = set(m["name_key"]) - {""}
print(f"distinct names: survey {len(s_names)}, messages {len(m_names)}, exact in both {len(s_names & m_names)}")
print("v11 residents:", len(set(sv.groups)))
