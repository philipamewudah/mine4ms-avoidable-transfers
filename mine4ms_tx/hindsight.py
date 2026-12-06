"""
Hindsight masking of the survey narratives - STRICT, versioned lexicon (HINDSIGHT_LEXICON_VERSION).

Review criterion (agreed for Aim 3):
    Remove a sentence ONLY when it states plainly that the transfer has already happened, or reports information that can only be known
    after the resident left (hospital admission, ER/hospital findings, observation stay, return from the hospital, death at the hospital).
    Ordinary documentation of the transfer DECISION or PROCESS stays: plans ("will send to ER if worse"), orders ("order to send out"),
    requests ("family wants him sent out"), actions under way ("911 called", "sending resident out", "ambulance called"), and the word
    "transfer" on its own.

Scope: rules run on the ACUTE-EPISODE fields only (Q25, Q27, Q28, Q30, Q33, Q45 and the 'other (describe)' text boxes). History fields
(Q10, Q14, Q18, Q20) describe hospital stays BEFORE this transfer and are never masked.

Every rule has an id, a plain-language reason, the regex, and examples that must be removed / kept (tests/test_hindsight.py runs them).
Sentences that mention a transfer but match no removal rule are written to the review file as 'kept_borderline' so the team can audit
what stayed in. `python scripts/review_hindsight.py` writes both lists for the real data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

HINDSIGHT_LEXICON_VERSION = "aim3-strict-1.0"

_DEST = r"(?:the\s+)?(?:er|ed|e\.r\.|emergency(?:\s+(?:room|department|dept))?|hospital|hosp|[A-Z][\w'.&-]*(?:\s+[A-Z][\w'.&-]*){0,3}\s+(?:hospital|er|ed|medical\s+center))"
_AUX = r"(?:was|were|has\s+been|had\s+been|have\s+been|got|is\s+now|went)"
_EMS = r"(?:ems|ambulance|911|paramedics?|stretcher|wheelchair\s+van)"


@dataclass(frozen=True)
class Rule:
    rule_id: str
    reason: str
    pattern: str
    remove_examples: Tuple[str, ...]
    keep_examples: Tuple[str, ...] = ()

    @property
    def rx(self):
        return re.compile(self.pattern, re.I)


RULES: List[Rule] = [
    Rule("H1_completed_transfer",
         "Auxiliary + participle: the transfer is reported as completed ('was sent to the ER', 'has been transferred to hospital').",
         rf"\b{_AUX}\s+(?:\w+\s+){{0,2}}(?:sent|transferred|transported|taken|shipped|rushed)\s+(?:out\s+)?(?:to|into)\s+{_DEST}",
         ("Resident was sent to the ER at 1400.", "Pt has been transferred to St. Mary's Hospital.", "She was taken to the hospital by her son."),
         ("Will send to ER if temp rises.", "Order received to send to ER for evaluation.", "Family wants him sent out.")),
    Rule("H1b_departed_by_ems",
         "Departure by ambulance/EMS is reported as done ('transported to ER via ambulance', 'left facility by EMS').",
         rf"\b(?:transported|transferred|sent|left(?:\s+the)?\s+facility|departed)\b[^.;\n]{{0,60}}\b(?:via|by|per|with)\s+{_EMS}\b",
         ("Resident transported to ER via ambulance at 2200.", "Left the facility by EMS with daughter.", "Sent to hospital via 911."),
         ("911 called.", "Ambulance called for transport.", "Called EMS, awaiting arrival.")),
    Rule("H2_admitted",
         "Hospital admission or observation stay is reported (an outcome of the transfer).",
         r"\b(?:(?:was|were|got|been)\s+(?:re)?admitted|(?:re)?admitted\s+(?:to|at|in)\s+(?:the\s+)?(?:hospital|icu|floor|tele)|admitted\s+(?:with|for)\s+\w+|"
         r"held\s+for\s+observation|kept\s+for\s+observation|observation\s+stay|inpatient\s+admission|readmitted)\b",
         ("Resident was admitted with pneumonia.", "Admitted to the hospital for sepsis.", "Held for observation overnight.", "Readmitted to hospital."),
         ("Admission diagnosis was CHF.", "Recently admitted to the facility from home.")),
    Rule("H3_hospital_findings",
         "Findings attributed to the ER/hospital (only known after arrival).",
         r"\b(?:(?:er|ed|hospital|e\.r\.)\s+(?:diagnosed|dx(?:'?d)?|found|reported|confirmed|stated|said|called|notified|informed)|"
         r"diagnosed\s+(?:at|in|by)\s+(?:the\s+)?(?:er|ed|hospital)|per\s+(?:the\s+)?(?:er|ed|hospital)(?:\s+(?:report|staff|nurse|md|physician))?|"
         r"(?:er|ed|hospital)\s+(?:md|doctor|physician|staff|nurse)\s+(?:said|stated|reported|found)|while\s+(?:in|at)\s+(?:the\s+)?(?:er|ed|hospital))\b",
         ("ER diagnosed a UTI.", "Per hospital report she had a hip fracture.", "While in the hospital he developed delirium."),
         ("Called the hospital to ask for records from last stay.",)),
    Rule("H4_returned_or_discharged",
         "Return from / discharge from THIS hospital trip (acute-episode fields only).",
         r"\b(?:returned|came\s+back|was\s+discharged|discharged)\s+(?:from|back\s+from)\s+(?:the\s+)?(?:er|ed|hospital)\b|\breturned\s+to\s+(?:the\s+)?facility\b",
         ("Returned from ER with new orders.", "Discharged from the ED the same night.", "Resident returned to facility at 0300."),
         ("Plan to return to facility after evaluation is unknown",)),
    Rule("H5_died_after_transfer",
         "Death at the hospital or in the ambulance.",
         r"\b(?:expired|died|passed\s+away|deceased)\s+(?:at|in|on\s+the\s+way\s+to)\s+(?:the\s+)?(?:er|ed|hospital|ambulance)\b",
         ("Resident expired at the hospital.",)),
]
RULE_BY_ID = {r.rule_id: r for r in RULES}

# words that make a kept sentence worth showing to the reviewers ('kept_borderline')
TRANSFER_WORDS = re.compile(r"\b(?:transfer\w*|sent|send\w*|er|ed|hospital\w*|ems|911|ambulance|admit\w*|observation)\b", re.I)
_SPLIT = re.compile(r"(?<=[.;!?])\s+|\n+")

ACUTE_FIELDS = ("Q25", "Q27", "Q28", "Q30", "Q33", "Q45", "Q8_3_TEXT", "Q47_74_TEXT", "Q48_49_TEXT", "Q50_3_TEXT")
HISTORY_FIELDS = ("Q10", "Q14", "Q18", "Q20", "Q11", "Q13")       # prior episodes: never masked


@dataclass
class MaskResult:
    text: str
    removed: List[Tuple[str, str]] = field(default_factory=list)      # (rule_id, sentence)
    borderline: List[str] = field(default_factory=list)


_ABBREV = re.compile(r"\b(?:st|dr|mr|mrs|ms|pt|res|approx|vs|e\.g|i\.e|a\.m|p\.m|no)\.$", re.I)


def split_sentences(text: str) -> List[str]:
    parts = [x.strip() for x in _SPLIT.split(text or "") if x and x.strip()]
    out: List[str] = []
    for p in parts:                                    # re-join splits made after an abbreviation ('St. Mary's', 'Dr. Lee')
        if out and _ABBREV.search(out[-1]):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def mask_text(text: str, field_name: str = "Q28", rules: Sequence[Rule] = RULES) -> MaskResult:
    if not text or field_name in HISTORY_FIELDS:
        return MaskResult(text or "")
    keep, removed, border = [], [], []
    for s in split_sentences(text):
        hit = next((r for r in rules if r.rx.search(s)), None)
        if hit is not None:
            removed.append((hit.rule_id, s))
        else:
            keep.append(s)
            if TRANSFER_WORDS.search(s):
                border.append(s)
    return MaskResult(" ".join(keep), removed, border)


def rules_table() -> List[Dict[str, str]]:
    return [{"rule_id": r.rule_id, "reason": r.reason, "removed_examples": " | ".join(r.remove_examples),
             "kept_examples": " | ".join(r.keep_examples), "regex": r.pattern} for r in RULES]
