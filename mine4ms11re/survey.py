"""
Loading and cleaning of the MOQI/INTERACT Qualtrics export.

* All columns are read as strings (Qualtrics exports mix codes and option labels).
* The 11 analyst-derived columns and the Text-iQ topic columns are dropped immediately.
* Qualtrics' extra header rows (question text / ImportId) are removed.
* The label is Q65 (rows without a parseable label are dropped). Everything in Sections 4-5 is removed from the
  predictor table; Q55 (transfer date) survives ONLY as the anchor T0 (a separate Series, never a column of the predictors).
* Resident identity (grouping key for cross-validation): 'Resident ID #' only (Q4_5 is not used), and/or normalised name + date of birth
  (residents.py; default rule 'union'). An event with no usable key is its own one-event resident.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import schema

MISSING_TOKENS = {"", "nan", "none", "nat", "null", ".", "<na>", "na", "n/a"}
MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], 1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})


def clean_str(s: pd.Series) -> pd.Series:
    out = s.astype("object").where(s.notna(), "")
    return out.astype(str).str.strip()


def is_missing(s: pd.Series) -> pd.Series:
    return clean_str(s).str.lower().isin(MISSING_TOKENS)


@dataclass
class SurveyData:
    df: pd.DataFrame                  # predictor table (quarantined columns removed)
    y: np.ndarray
    groups: np.ndarray
    t0: pd.Series                     # transfer timestamp (anchor; not a feature)
    meta: Dict[str, Any] = field(default_factory=dict)
    inventory: Optional[pd.DataFrame] = None   # one row per column of the raw export: status and blank share on the analysed events (no values)

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def facility(self) -> np.ndarray:
        """Facility label (survey item Q3) used as the second random-effect level; 'unknown' when blank."""
        from .groups import clean_facility

        if "Q3" in self.df.columns:
            return clean_facility(self.df["Q3"].reset_index(drop=True))
        return np.array(["unknown"] * self.n, dtype=object)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(clean_str(s).str.extract(r"(-?\d+(?:\.\d+)?)", expand=False), errors="coerce")


def _month(s: pd.Series) -> pd.Series:
    c = clean_str(s).str.lower()
    by_name = c.map(lambda v: MONTHS.get(v, MONTHS.get(v[:3], np.nan)) if v and not v[0].isdigit() else np.nan)
    num = _num(s)
    return by_name.where(by_name.notna(), num)


def parse_date_parts(df: pd.DataFrame, parts: List[str]) -> pd.Series:
    """month / day / year columns -> Timestamp (NaT when any part is missing or invalid)."""
    if not all(p in df.columns for p in parts):
        return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    m, d, y = _month(df[parts[0]]), _num(df[parts[1]]), _num(df[parts[2]])
    ok = m.between(1, 12) & d.between(1, 31) & y.between(1900, 2100)
    frame = pd.DataFrame({"year": y.where(ok), "month": m.where(ok), "day": d.where(ok)})
    return pd.to_datetime(frame, errors="coerce")


def normalize_id(series: pd.Series) -> pd.Series:
    out = []
    for v in clean_str(series).tolist():
        if v.lower() in MISSING_TOKENS:
            out.append("")
            continue
        v = re.sub(r"\.0+$", "", v).upper()
        out.append(str(int(v)) if v.isdigit() else v)
    return pd.Series(out, index=series.index, dtype="object")


def parse_label(raw: pd.Series) -> pd.Series:
    """Q65: 'Yes (1) / No (0)' per the codebook; Qualtrics' own Yes=2/No=1 coding is also recognised."""
    s = clean_str(raw).str.lower()
    valid = ~s.isin(MISSING_TOKENS)
    uniq = set(s[valid].unique())
    y = pd.Series(np.nan, index=raw.index, dtype=float)
    if uniq and uniq.issubset({"0", "1", "0.0", "1.0"}):
        y[valid & s.isin({"1", "1.0"})] = 1.0
        y[valid & s.isin({"0", "0.0"})] = 0.0
        rule = "binary 0/1 (1 = preventable)"
    else:
        yes = s.isin({"2", "2.0", "yes", "y", "true"}) | s.str.startswith("yes", na=False)
        no = s.isin({"1", "1.0", "no", "n", "false"}) | s.str.startswith("no", na=False)
        y[valid & yes] = 1.0
        y[valid & no] = 0.0
        rule = "Qualtrics coding (2/'Yes' = preventable, 1/'No' = not)"
    bad = valid & y.isna()
    if bad.any():
        raise ValueError(f"{int(bad.sum())} unparseable values in {schema.LABEL_COL}: {s[bad].value_counts().head(5).to_dict()}")
    y.attrs["rule"] = rule
    return y


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


METADATA_COLS = {"Qualtrics.Incident.ID", "StartDate", "EndDate", "Status", "IPAddress", "Progress", "Duration..in.seconds.", "Finished",
                 "RecordedDate", "ResponseId", "RecipientLastName", "RecipientFirstName", "RecipientEmail", "ExternalReference",
                 "LocationLatitude", "LocationLongitude", "DistributionChannel", "UserLanguage"}


def _inventory(raw: pd.DataFrame, dropped_derived: List[str], rid_col: Optional[str]) -> pd.DataFrame:
    """Status of every column of the export and its blank share on the analysed events. Counts only: no cell values are kept."""
    identity = {schema.FIRST_NAME_COL, schema.LAST_NAME_COL, schema.SEX_COL, *schema.RESIDENT_ID_COLS, *schema.UNUSED_ID_COLS, *schema.DOB_PARTS}
    rows = []
    for c in raw.columns:
        if c in schema.TEXT_IQ_TOPIC_COLUMNS:
            st = "Text-iQ topic column (dropped)"
        elif c == schema.LABEL_COL:
            st = "label (Q65)"
        elif c.startswith(schema.ANCHOR_ONLY_PREFIX) and schema.is_section45(c):
            st = "transfer date: anchor T0 only"
        elif schema.is_section45(c):
            st = "Section 4-5 (excluded by design)"
        elif c in identity:
            st = "resident identity / linkage"
        elif c in METADATA_COLS:
            st = "survey metadata"
        else:
            st = "predictor-table candidate"
        blank = float(is_missing(raw[c]).mean())
        rows.append(dict(column=c, status=st, pct_blank=round(100 * blank, 2), n_nonblank=int((~is_missing(raw[c])).sum()), n_unique=int(raw[c].nunique(dropna=True))))
    for c in dropped_derived:
        rows.append(dict(column=c, status="analyst-derived column (dropped on load)", pct_blank=np.nan, n_nonblank=np.nan, n_unique=np.nan))
    return pd.DataFrame(rows)


def load_survey(path: Path, allow_fixture: bool = False, resident_rule: str = "composite", id_scope: str = "facility") -> SurveyData:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Put the real Qualtrics export in data/raw/ (see data/raw/README.md).")
    is_fixture = (path.parent / "SYNTHETIC_FIXTURE_MARKER.txt").exists()
    if is_fixture and not allow_fixture:
        raise PermissionError("SYNTHETIC test fixture found next to the CSV; refusing to run (allow_fixture=True is for software tests only).")

    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], low_memory=False)
    n_raw = len(raw)
    dropped_derived = [c for c in schema.ALWAYS_DROP_ON_LOAD if c in raw.columns]
    for c in schema.IDENTITY_AUX_COLS:                    # carried (under a private prefix) only for resident linkage, removed below
        if c in raw.columns:
            raw["__id__" + c] = raw[c]
    raw = raw.drop(columns=dropped_derived)

    # Qualtrics export artefacts: question-text row / ImportId row / preview and test responses
    if "ResponseId" in raw.columns:
        rid = clean_str(raw["ResponseId"])
        artefact = rid.str.startswith("{") | rid.str.lower().isin({"response id", "responseid"})
        raw = raw.loc[~artefact].copy()
        raw = raw.drop_duplicates(subset=["ResponseId"], keep="first")
    n_after_artefacts = len(raw)

    if schema.LABEL_COL not in raw.columns:
        raise ValueError(f"label column {schema.LABEL_COL} not in the CSV")
    y_all = parse_label(raw[schema.LABEL_COL])
    keep = y_all.notna().to_numpy()
    raw = raw.loc[keep].reset_index(drop=True)
    y = y_all[keep].astype(int).to_numpy()

    rid_col = next((c for c in schema.RESIDENT_ID_COLS if c in raw.columns and (~is_missing(raw[c])).any()), None)
    if rid_col is None:
        raise ValueError(f"no resident id column found among {schema.RESIDENT_ID_COLS}")
    id_series = normalize_id(raw[rid_col])
    # resident identity: ID, name + date of birth, or both (see residents.py); names and DOB never leave this function
    from .residents import resolve_residents
    first = raw[schema.FIRST_NAME_COL] if schema.FIRST_NAME_COL in raw.columns else None
    last = raw[schema.LAST_NAME_COL] if schema.LAST_NAME_COL in raw.columns else None
    dob_s = parse_date_parts(raw, schema.DOB_PARTS) if all(c in raw.columns for c in schema.DOB_PARTS) else None
    fac_s = raw["Q3"] if "Q3" in raw.columns else None
    sex_s = raw[schema.SEX_COL] if schema.SEX_COL in raw.columns else None
    rid_cols = [raw[c] for c in schema.RESIDENT_ID_COLS if c in raw.columns]      # Resident ID # only (Q4_5 is not used)
    extra = {c: raw["__id__" + c] for c in schema.IDENTITY_AUX_COLS if "__id__" + c in raw.columns and c != rid_col}
    mid_s = raw["Q4_2"] if "Q4_2" in raw.columns else None
    subj_s = raw["__id__subject_id"] if "__id__subject_id" in raw.columns else None
    ids_arr, resident_audit = resolve_residents(id_series, first, last, dob_s, fac_s, rule=resident_rule, id_scope=id_scope, sex=sex_s,
                                                extra_ids=extra, middle=mid_s, subject=subj_s, resident_id_cols=rid_cols)
    raw = raw.drop(columns=[c for c in raw.columns if c.startswith("__id__")])
    ids = pd.Series(ids_arr, dtype="object")

    t0 = parse_date_parts(raw, schema.T0_PARTS)
    n_t0_missing = int(t0.isna().sum())
    if n_t0_missing:
        # documented fallback so days-since-admission stays defined: the survey completion time
        for c in ("EndDate", "RecordedDate", "StartDate"):
            if c in raw.columns:
                fb = pd.to_datetime(raw[c], errors="coerce")
                t0 = t0.fillna(fb.dt.normalize())
    t0.name = "T0"

    inventory = _inventory(raw, dropped_derived, rid_col)
    quarantined = [c for c in raw.columns if schema.is_section45(c)]
    pred = raw.drop(columns=quarantined).copy()          # Section 4-5 (incl. Q55 parts and Q65) are no longer in the predictor table

    meta = {
        "file": str(path), "sha256": _sha256(path), "is_synthetic_fixture": bool(is_fixture),
        "rows_in_csv": int(n_raw), "rows_after_artefact_removal": int(n_after_artefacts),
        "n_events": int(len(y)), "n_residents": int(len(set(ids))), "resident_linkage": resident_audit, "n_facilities": int(pred["Q3"].nunique()) if "Q3" in pred.columns else 0, "prevalence": float(y.mean()),
        "label_rule": y_all.attrs.get("rule", ""), "resident_id_column": rid_col,
        "derived_columns_dropped": dropped_derived, "n_section45_columns_removed_from_predictors": len(quarantined),
        "t0_missing_before_fallback": n_t0_missing, "t0_missing_after_fallback": int(t0.isna().sum()),
    }
    return SurveyData(df=pred, y=y, groups=ids.to_numpy(), t0=t0.reset_index(drop=True), meta=meta, inventory=inventory)
