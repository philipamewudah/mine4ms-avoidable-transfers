"""
Survey note fields (Sections 1-3 free text) -> one document per field per event, hindsight-masked (hindsight.py) or raw.

Default fields follow the Aim 3 design: every Section 1-3 free-text box except
    Q37, Q42  (why the APRN / RN was not consulted: written about the transfer process after the fact; excluded in the design)
    Q53       (advance-directive orders added/modified BECAUSE of this change; excluded in the design)
    Q11, Q13  (baseline chronic-pain location: ~9% filled, no content for the task; excluded in v11, `include_pain_fields` re-adds them)
Each field becomes its own token in the transformer (a field embedding replaces position), so long notes never share one 512/8192 window.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from mine4ms11re.narratives import clean_text
from mine4ms11re.survey import clean_str

from .hindsight import HINDSIGHT_LEXICON_VERSION, mask_text

NOTE_FIELDS: Dict[str, str] = {
    "Q10": "other major diagnoses at admission",
    "Q14": "other major diagnosis at admission (dysphagia branch)",
    "Q18": "hospitalisations in the 30 days before admission",
    "Q20": "hospitalisations / ED visits in the past 12 months",
    "Q25": "other new or worsening symptoms",
    "Q27": "other abnormal labs or test results",
    "Q28": "change that led to the transfer",
    "Q30": "other diagnosis or presumed diagnosis",
    "Q33": "how the changes were evaluated and managed",
    "Q45": "other medical evaluations / communications",
    "Q8_3_TEXT": "primary goal of admission: other",
    "Q47_74_TEXT": "testing done: other",
    "Q48_49_TEXT": "interventions done: other",
    "Q50_3_TEXT": "CPR status: other",
}
EXCLUDED_FIELDS = {"Q37": "design: why APRN not examined (process, after the fact)", "Q42": "design: why RN not consulted (process, after the fact)",
                   "Q53": "design: directive orders changed because of this change", "Q11": "v11 decision: sparse chronic-pain location",
                   "Q13": "v11 decision: sparse chronic-pain location"}


@dataclass
class NoteSet:
    fields: List[str]
    raw: Dict[str, List[str]]                   # field -> per-event cleaned text ('' = blank)
    masked: Dict[str, List[str]]
    audit: pd.DataFrame                         # one row per removed / borderline sentence (event, field, rule_id, kind, sentence) - LOCAL ONLY
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    lexicon_version: str = HINDSIGHT_LEXICON_VERSION

    def texts(self, masked: bool = True) -> Dict[str, List[str]]:
        return self.masked if masked else self.raw

    def present(self, masked: bool = True) -> np.ndarray:
        t = self.texts(masked)
        return np.array([[bool(t[f][i]) for f in self.fields] for i in range(len(t[self.fields[0]]))], dtype=bool)


def build_notes(df: pd.DataFrame, fields: Sequence[str] = tuple(NOTE_FIELDS), include_pain_fields: bool = False) -> NoteSet:
    fields = [f for f in fields if f not in EXCLUDED_FIELDS or (include_pain_fields and f in ("Q11", "Q13"))]
    if include_pain_fields:
        fields += [f for f in ("Q11", "Q13") if f not in fields]
    n = len(df)
    raw, masked, rows, summ = {}, {}, [], []
    for f in fields:
        col = clean_str(df[f]) if f in df.columns else pd.Series([""] * n)
        r = [clean_text(x) for x in col.tolist()]
        mk = []
        n_rm = n_ev = 0
        for i, t in enumerate(r):
            res = mask_text(t, f)
            mk.append(clean_text(res.text) if res.text else "")
            n_rm += len(res.removed)
            n_ev += int(bool(res.removed))
            rows += [dict(event=i, field=f, kind="removed", rule_id=rid, sentence=s) for rid, s in res.removed]
            rows += [dict(event=i, field=f, kind="kept_borderline", rule_id="", sentence=s) for s in res.borderline]
        raw[f], masked[f] = r, mk
        summ.append(dict(field=f, description=NOTE_FIELDS.get(f, ""), in_export=f in df.columns, n_present_raw=int(sum(bool(x) for x in r)),
                         n_present_masked=int(sum(bool(x) for x in mk)), events_with_removal=n_ev, sentences_removed=n_rm,
                         emptied_by_masking=int(sum(bool(a) and not b for a, b in zip(r, mk)))))
    audit = pd.DataFrame(rows, columns=["event", "field", "kind", "rule_id", "sentence"])
    return NoteSet(list(fields), raw, masked, audit, pd.DataFrame(summ))
