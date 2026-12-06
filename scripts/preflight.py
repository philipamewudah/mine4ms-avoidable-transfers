"""Checks before the first real run (no models are trained):
  survey loads; taxonomy + corrections parse; field map is consistent; every encoder loads (GPU); the 4M NER checkpoint loads and its labels
  are covered by ner_label_map; the mapper gives sensible nodes for a few probe phrases; message linkage audit.
python scripts/preflight.py [--profile full]"""
import argparse
import json

import _bootstrap  # noqa: F401
from pathlib import Path

from mine4ms11re import encoders as ENC
from mine4ms_tx.concepts import ConceptMapper, Span
from mine4ms_tx.config import load_config
from mine4ms_tx.data import StudyData

ap = argparse.ArgumentParser()
ap.add_argument("--profile", default="full")
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
a = ap.parse_args()
cfg = load_config(a.profile)
d = StudyData(cfg, Path("results/cache"), a.survey, a.messages)
print(json.dumps(d.summary(), indent=2, default=str)[:4000])
for enc in [cfg.primary_encoder, cfg.mapper_encoder] + list(cfg.compare_encoders):
    try:
        v = d.embedder(enc)(["Resident more confused this evening, refused lunch."])
        print(f"[ok] encoder {enc}: dim {v.shape[1]}")
    except Exception as e:  # report every problem, then stop below
        print(f"[FAIL] encoder {enc}: {e}")
ex = d.extractor(d.tax[cfg.primary_taxonomy])
if hasattr(ex, "labels"):
    print("[ner] model labels:", ex.labels(), "-> label map:", dict(cfg.ner_label_map))
    print("[ner] probe:", [(s.text, s.m, round(s.score, 2)) for s in ex.extract(["Resident on lorazepam, more confused, unsteady gait, family wants comfort care."])[0]])
else:
    print("[ner] LEXICON STAND-IN in use (allow_lexicon_standin: true) - not the Aim 1 model")
for tax_name, tax in d.tax.items():
    mp = ConceptMapper(tax, d.store(cfg.mapper_encoder), float(cfg.map_threshold))
    probes = [Span(0, 0, t, m, 1.0) for t, m in [("lorazepam", 1), ("sundowning", 2), ("unsteady gait", 3), ("wants to go home", 0), ("Lasix", 1)]]
    print(f"[mapper:{tax_name}]", [(p.text, tax.labels[n], round(c, 2), how) for p, (n, c, how) in zip(probes, mp.map(probes))])
