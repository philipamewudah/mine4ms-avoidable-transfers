"""
Hindsight audit of the narratives (framework v2: "pre-T0 text only").

The survey narratives are written AFTER the transfer, on the same form as the preventability label.  A sentence that states the transfer
action, the hospital course, or a judgement about avoidability is not information that existed before the decision - it can leak the
outcome.  The audit works at SENTENCE level:

  transfer_action        'EMS called', 'sent to the ER', 'transferred to hospital', '911', 'ambulance'
  hospital_course        'admitted', 'ICU', 'returned from the hospital', 'discharged', 'readmitted'
  avoidability_judgment  'could have been treated in house', 'avoidable', 'unnecessary transfer', 'treat in place'

Sentences matching a category are removed (`text_version = audited`, the primary analysis); `raw` keeps everything (sensitivity analysis).
A note that becomes empty counts as absent.  `audit_report` writes the evidence: how much was removed, and how strongly the removed
material alone predicts the outcome (a large AUROC means the raw text was leaking).
The patterns are deliberately conservative and are a starting point: read `removed_sentences.csv` and edit `LEAK_PATTERNS` if needed.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .metrics import auroc
from .narratives import CORPUS_KEYS, build_corpora, clean_text

LEAK_PATTERNS: Dict[str, List[str]] = {
    "transfer_action": [
        r"\b(?:ems|911|ambulance|paramedics?|squad)\b",
        r"\b(?:transferred|transferring|sent|send(?:ing)?|taken|take(?:n)?|brought|bringing)\s+(?:out\s+)?(?:to|via)\b.*\b(?:hospital|er|ed|emergency)\b",
        r"\b(?:to|at|in)\s+the\s+(?:er|ed|emergency\s+(?:room|department|dept))\b",
        r"\b(?:sent|transferred|transfer(?:red)?)\s+(?:out|to\s+(?:the\s+)?hospital)\b",
        r"\bhospital\s+transfer\b",
    ],
    "hospital_course": [
        r"\b(?:admitted|admission|readmitted|readmission|hospitali[sz]ed)\b",
        r"\b(?:icu|intensive\s+care)\b",
        r"\b(?:returned|returning|came\s+back)\s+(?:from|to)\b.*\b(?:hospital|facility)\b",
        r"\b(?:upon|on)\s+return\b",
        r"\bdischarg(?:ed|e)\s+(?:from|back)\b",
        r"\b(?:expired|died|passed\s+away)\b",
    ],
    "avoidability_judgment": [
        r"\b(?:avoidable|unavoidable|preventable|unnecessary|inappropriate)\b",
        r"\bcould\s+(?:have\s+)?(?:been\s+)?(?:treated|managed|handled|prevented)\b",
        r"\b(?:treat(?:ed)?|manage[d]?)\s+(?:in\s+place|in[- ]house|on[- ]site|at\s+the\s+facility)\b",
        r"\bappropriate(?:ly)?\s+transfer",
        r"\bshould\s+(?:not\s+)?have\s+(?:been\s+)?(?:sent|transferred)\b",
    ],
}
_COMPILED = {k: [re.compile(p, re.I) for p in v] for k, v in LEAK_PATTERNS.items()}
_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SPLIT.split(text) if s.strip()]


def classify_sentence(sentence: str) -> List[str]:
    return [cat for cat, pats in _COMPILED.items() if any(p.search(sentence) for p in pats)]


def audit_text(text: str) -> Tuple[str, List[Tuple[str, List[str]]]]:
    """(kept text, [(removed sentence, [categories])])."""
    kept, removed = [], []
    for s in split_sentences(text):
        cats = classify_sentence(s)
        (removed.append((s, cats)) if cats else kept.append(s))
    return clean_text(" ".join(kept)), removed


def prepare_corpora(df: pd.DataFrame, text_version: str = "audited", keys: Sequence[str] = ()) -> Dict[str, List[str]]:
    """The narrative texts the models (and the Ollama extraction) must use.  Single source of truth for both."""
    if text_version not in ("audited", "raw"):
        raise ValueError("text_version must be 'audited' or 'raw'")
    raw = build_corpora(df)
    keys = list(keys) or list(CORPUS_KEYS)
    if text_version == "raw":
        return {k: raw[k] for k in keys}
    return {k: [audit_text(t)[0] if t else "" for t in raw[k]] for k in keys}


def audit_report(df: pd.DataFrame, y: np.ndarray, keys: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(per-corpus summary, removed sentences)."""
    raw = build_corpora(df)
    rows, rem_rows = [], []
    for k in keys:
        flagged = np.zeros(len(y), dtype=float)
        n_sent = n_removed = n_now_empty = 0
        cat_counts = {c: 0 for c in LEAK_PATTERNS}
        for i, t in enumerate(raw[k]):
            if not t:
                continue
            kept, removed = audit_text(t)
            n_sent += len(split_sentences(t))
            n_removed += len(removed)
            if removed:
                flagged[i] = 1.0
                for s, cats in removed:
                    for c in cats:
                        cat_counts[c] += 1
                    rem_rows.append({"corpus": k, "event_idx": i, "categories": "|".join(cats), "sentence": s})
            if not kept:
                n_now_empty += 1
        pres = np.array([bool(t) for t in raw[k]])
        yy, ff = y[pres], flagged[pres]
        rows.append({"corpus": k, "n_notes": int(pres.sum()), "share_notes_with_removed_sentence": float(ff.mean()) if len(ff) else np.nan,
                     "share_sentences_removed": n_removed / max(n_sent, 1), "notes_empty_after_audit": n_now_empty,
                     **{f"n_{c}": v for c, v in cat_counts.items()},
                     "prevalence_if_flagged": float(yy[ff == 1].mean()) if (ff == 1).any() else np.nan,
                     "prevalence_if_not_flagged": float(yy[ff == 0].mean()) if (ff == 0).any() else np.nan,
                     "AUROC_of_flag_alone": auroc(yy, ff) if len(np.unique(ff)) > 1 else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(rem_rows, columns=["corpus", "event_idx", "categories", "sentence"])
