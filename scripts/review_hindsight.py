"""Writes the hindsight-masking review files (LOCAL ONLY: they contain note text):
  results/review/hindsight_removed.csv          every removed sentence with the rule that removed it
  results/review/hindsight_kept_borderline.csv  kept sentences that mention transfer/ER/hospital (to check nothing obvious stayed in)
  results/review/hindsight_rules.csv            the rules, their reasons and the examples they must remove / keep
python scripts/review_hindsight.py [--survey data/raw/MOQI_Qualtrics_Survey.csv]"""
import argparse

import _bootstrap  # noqa: F401
from pathlib import Path

import pandas as pd

from mine4ms11re.survey import load_survey
from mine4ms_tx.config import load_config
from mine4ms_tx.hindsight import rules_table
from mine4ms_tx.notes import build_notes

ap = argparse.ArgumentParser()
ap.add_argument("--survey", default=None)
a = ap.parse_args()
cfg = load_config("full")
sv = load_survey(Path(a.survey or cfg.path("survey_csv")))
ns = build_notes(sv.df, include_pain_fields=bool(cfg.include_pain_fields))
out = Path("results/review")
out.mkdir(parents=True, exist_ok=True)
ns.audit[ns.audit.kind == "removed"].to_csv(out / "hindsight_removed.csv", index=False)
ns.audit[ns.audit.kind == "kept_borderline"].to_csv(out / "hindsight_kept_borderline.csv", index=False)
pd.DataFrame(rules_table()).to_csv(out / "hindsight_rules.csv", index=False)
print(ns.summary.to_string(index=False))
print(ns.audit[ns.audit.kind == "removed"].rule_id.value_counts().to_string())
print(f"review files in {out}/ (contain note text - keep them local)")
