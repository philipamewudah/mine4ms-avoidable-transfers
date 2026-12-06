"""
Column-level rules for the v9 study.

WHITELIST DESIGN: only columns named by the feature registry (features.py) and the narrative registry (narratives.py) can ever
reach a model.  This module adds three explicit guards on top of that:

  1. DERIVED_COLUMNS_IGNORED - analyst-derived columns appended to the Qualtrics export (NOT survey items). Dropped at load time.
  2. Section 4 / Section 5 items (Q54-Q74) are excluded. The only two exceptions are
        Q55 (date of transfer)  -> used ONLY to compute T0 (days since admission), never as a predictor itself
        Q65 (preventable?)      -> the supervised label
  3. Qualtrics Text-iQ 'Topics' columns are dropped.
"""
from __future__ import annotations

import re
from typing import Iterable, List

LABEL_COL = "Q65"
RESIDENT_ID_COLS = ["Resident ID #"]                       # the only resident ID used (has gaps, but is reliable)
UNUSED_ID_COLS = ["Q4_5"]                                  # typed-in copy of the resident ID, full of typos: never used for linkage or as a predictor
T0_PARTS = ["Q55.1_1", "Q55.2_1", "Q55.3_1"]            # month, day, year of transfer  (anchor only)
ADMISSION_PARTS = ["month", "day", "year"]               # Q7: most recent admission
DOB_PARTS = ["Q6.1_1", "Q6.2_1", "Q6.3_1"]
FIRST_NAME_COL = "firstname"
LAST_NAME_COL = "lastname"
SEX_COL = "Sex.of.Resident"
# other columns that can carry a RESIDENT id (v6 candidates; used only to link events, never as predictors).
# SURVEY-side ids (ResponseId, Qualtrics.Incident.ID, ExternalReference) identify the response, not the person, and are never used here.
IDENTITY_AUX_COLS = ["Resident ID #", "subject_id", "resident_id_number", "resident_id", "_resident_id_link"]

DERIVED_COLUMNS_IGNORED = [
    "Dem_Dx", "Dem_Dx2", "date_string", "date_as_date", "numeric_date", "subject_id", "num_rows",
    "same_status", "date_difference", "new_status", "Dem_Dx_init",
]
TEXT_IQ_TOPIC_COLUMNS = ["Q11...Topics", "Q23_8...Topics"]
ALWAYS_DROP_ON_LOAD = DERIVED_COLUMNS_IGNORED + TEXT_IQ_TOPIC_COLUMNS

_SEC45 = re.compile(r"^Q(5[4-9]|6[0-9]|7[0-4])(?![0-9])")
ANCHOR_ONLY_PREFIX = "Q55"      # allowed solely to build T0
LABEL_PREFIX = "Q65"


def is_section45(col: str) -> bool:
    return bool(_SEC45.match(str(col)))


def is_quarantined(col: str) -> bool:
    """True for any column a MODEL may not read: sections 4-5 (incl. the label) and analyst-derived columns."""
    c = str(col)
    return c in ALWAYS_DROP_ON_LOAD or is_section45(c)


def forbidden_in_registry(cols: Iterable[str]) -> List[str]:
    """Columns that a feature/narrative definition is NOT allowed to read (everything quarantined except the Q55 anchor parts)."""
    bad = []
    for c in cols:
        if c in ALWAYS_DROP_ON_LOAD:
            bad.append(c)
        elif is_section45(c) and not str(c).startswith(ANCHOR_ONLY_PREFIX):
            bad.append(c)
    return bad
