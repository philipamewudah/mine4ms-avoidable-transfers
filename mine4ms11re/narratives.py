"""
Narrative corpora built from the survey's free-text items.  One document per corpus per event (the survey stores one answer per item),
kept SEPARATE per corpus ("native documents intact per category"); an empty string + presence flag when the field is blank.

  nursing_shift_notes        Q28   'Briefly describe the change that led to the transfer'          (shown to every respondent)
  sbar_condition_change      Q33   'How were the changes evaluated and managed'                    (shown to every respondent)
  provider_telephone_orders  Q45   'other medical evaluations/communications' (only if Q44 = Other)      -> sparse
  advance_directive_orders   Q53   'what specific orders were added/modified' (only if Q52 = Modified)   -> sparse
  baseline_chronic_pain      Q11 + Q13  chronic-pain location at admission (conditional items)           -> sparse, static
Dictionary corpora with NO survey source (cna_kiosk_bedside_comments, therapy_notes) are listed in PLACEHOLDER_CORPORA and not modelled.
Sections 4-5 free text (Q69, Q71, ...) can never enter: only the columns named below are read.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import schema
from .survey import clean_str, MISSING_TOKENS

EMPTY_ANSWERS = MISSING_TOKENS | {"no", "none", "nothing", "nil", "unknown", "-", "--", "x", "n/a.", "na.", "none.", "no.", "see above", "same"}


@dataclass(frozen=True)
class Corpus:
    key: str
    dictionary_name: str
    cols: Tuple[str, ...]
    survey_items: str
    static: bool = False
    note: str = ""


CORPORA: List[Corpus] = [
    Corpus("nursing_shift_notes", "text_corpus_nursing_shift_notes", ("Q28",), "Q28", note="dense (all respondents)"),
    Corpus("sbar_condition_change", "text_corpus_sbar_condition_change_notes", ("Q33",), "Q33", note="dense (all respondents)"),
    Corpus("provider_telephone_orders", "text_corpus_provider_telephone_orders_notes", ("Q45",), "Q45", note="only when Q44 = Other: sparse"),
    Corpus("advance_directive_orders", "text_corpus_advance_directives_order_narrative", ("Q53",), "Q53", note="only when Q52 = Modified: sparse"),
    Corpus("baseline_chronic_pain", "text_corpus_baseline_chronic_pain_notes", ("Q11", "Q13"), "Q11, Q13", static=True,
           note="conditional on chronic-pain selection: sparse"),
]
PLACEHOLDER_CORPORA = [
    ("text_corpus_cna_kiosk_bedside_comments", "Q24 is a checklist; the survey has no aide free-text"),
    ("text_corpus_therapy_notes", "the survey has no therapy-note field"),
]
CORPUS_KEYS = [c.key for c in CORPORA]


def clean_text(x: str) -> str:
    x = re.sub(r"\s+", " ", str(x)).strip()
    return "" if x.lower() in EMPTY_ANSWERS or len(re.sub(r"[^A-Za-z0-9]", "", x)) < 2 else x


def build_corpora(df: pd.DataFrame) -> Dict[str, List[str]]:
    bad = schema.forbidden_in_registry([c for k in CORPORA for c in k.cols])
    if bad:
        raise AssertionError(f"narrative registry reads quarantined columns: {bad}")
    out: Dict[str, List[str]] = {}
    for c in CORPORA:
        parts = [clean_str(df[col]) if col in df.columns else pd.Series("", index=df.index) for col in c.cols]
        merged = parts[0]
        for p in parts[1:]:
            merged = (merged.where(merged == "", merged + ". ") + p).where(p != "", merged)
        out[c.key] = [clean_text(t) for t in merged.tolist()]
    return out


def corpus_stats(texts: Dict[str, List[str]], y: np.ndarray) -> pd.DataFrame:
    rows = []
    for c in CORPORA:
        t = np.array(texts[c.key], dtype=object)
        pres = np.array([bool(x) for x in t])
        words = np.array([len(x.split()) for x in t])
        rows.append(dict(corpus=c.key, survey_items=c.survey_items, n_present=int(pres.sum()), share_present=float(pres.mean()),
                         median_words_if_present=float(np.median(words[pres])) if pres.any() else 0.0,
                         prevalence_if_present=float(y[pres].mean()) if pres.any() else np.nan,
                         prevalence_if_absent=float(y[~pres].mean()) if (~pres).any() else np.nan, note=c.note))
    return pd.DataFrame(rows)
