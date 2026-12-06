"""
Structured feature registry: the Window-Agnostic Feature Dictionary re-expressed on the survey columns.

Tiers (see docs/Feature_Mapping_Table.csv)
  A  the survey item carries the dictionary feature's meaning (emitted under the dictionary name)
  B  binary / coarse PROXY of a dynamic or count feature (emitted as '<name>__proxy' so it can never be mistaken for the real EHR feature)
  C  EHR-only: the survey has no source (kept in the table, NOT emitted, NOT trained on)
  A feature whose value is identical to another feature in a one-time survey snapshot (e.g. temp_min == temp_max) is marked
  `collapse_to` and not emitted twice.

Window W: the survey is ONE snapshot at the transfer (T0). W is schema metadata only; every column describes the state at T0
(Q23 vitals are 'at time of transfer'; Q24/Q26/Q48 checklists describe the acute episode that led to the transfer).

Only columns named in `Feature.cols` are ever read.  Sections 4-5 (Q54-Q74) are never read, except the Q55 date, and that only
inside survey.load_survey to build T0.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import schema
from .survey import MISSING_TOKENS, clean_str, is_missing, parse_date_parts

ABSENT_TOKENS = MISSING_TOKENS | {"0", "0.0", "no", "false", "unchecked"}

# Q9 is a drop-down whose stored value is an option code (10293 ... 10339). If the export holds LABELS the keyword match below works;
# if it holds numeric codes, put {code: "label"} here (the option list is in the Qualtrics instrument).
Q9_CODE_TO_LABEL: Dict[str, str] = {}


# ------------------------------------------------------------------------------------------------------------------
class Src:
    """Typed accessors over the predictor table. Missing columns are recorded (and treated as 'not selected')."""

    def __init__(self, df: pd.DataFrame, t0: pd.Series):
        self.df, self.t0 = df, t0
        self.absent_cols: set = set()

    def has(self, c: str) -> bool:
        ok = c in self.df.columns
        if not ok:
            self.absent_cols.add(c)
        return ok

    def zeros(self) -> pd.Series:
        return pd.Series(0.0, index=self.df.index)

    def nan(self) -> pd.Series:
        return pd.Series(np.nan, index=self.df.index)

    def chk(self, *cols: str) -> pd.Series:
        """1.0 if ANY of the checkbox columns is ticked (numeric code or option label), else 0.0."""
        out = self.zeros()
        for c in cols:
            if self.has(c):
                v = clean_str(self.df[c]).str.lower()
                out = np.maximum(out, (~v.isin(ABSENT_TOKENS)).astype(float))
        return out

    def _yes(self, c: str, yes_codes: set, no_codes: set) -> pd.Series:
        out = self.nan()
        if not self.has(c):
            return out
        v = clean_str(self.df[c]).str.lower()
        valid = ~v.isin(MISSING_TOKENS)
        y = v.isin(yes_codes) | v.str.startswith("yes", na=False)
        n = v.isin(no_codes) | v.str.startswith("no", na=False)
        out[valid & y] = 1.0
        out[valid & n] = 0.0
        return out

    def yes1(self, c: str) -> pd.Series:      # Yes = 1, No = 2   (Q35, Q38, Q40, Q51)
        return self._yes(c, {"1", "1.0", "y", "true"}, {"2", "2.0", "0", "0.0", "n", "false"})

    def yes2(self, c: str) -> pd.Series:      # No = 1, Yes = 2   (Q17, Q19)
        return self._yes(c, {"2", "2.0", "y", "true"}, {"1", "1.0", "0", "0.0", "n", "false"})

    def num(self, c: str, lo: float = -np.inf, hi: float = np.inf) -> pd.Series:
        if not self.has(c):
            return self.nan()
        x = pd.to_numeric(clean_str(self.df[c]).str.extract(r"(-?\d+(?:\.\d+)?)", expand=False), errors="coerce")
        return x.where((x >= lo) & (x <= hi))

    def txt(self, c: str) -> pd.Series:
        if not self.has(c):
            return pd.Series("", index=self.df.index)
        s = clean_str(self.df[c])
        return s.where(~s.str.lower().isin(MISSING_TOKENS), "")

    def code(self, c: str) -> pd.Series:
        return clean_str(self.df[c]).str.lower() if self.has(c) else pd.Series("", index=self.df.index)

    def q9_has(self, *keywords: str) -> pd.Series:
        if not self.has("Q9"):
            return self.zeros()
        v = clean_str(self.df["Q9"])
        v = v.map(lambda x: Q9_CODE_TO_LABEL.get(x, x)).str.lower()
        out = self.zeros()
        for kw in keywords:
            out = np.maximum(out, v.str.contains(re.escape(kw.lower()), na=False).astype(float))
        return out


@dataclass
class Feature:
    name: str                       # dictionary base name (without '(W)')
    domain: str
    tier: str                       # 'A' | 'B' | 'C'
    survey_items: str               # human-readable survey origin
    cols: Tuple[str, ...]           # columns actually read
    survey_rule: str                # how the value is derived from the survey
    kind: str = "bin"               # bin | cont | ord | cat | te (target-encoded categorical) | count
    fill: Any = "zero"              # 'zero' | 'median' | number | 'Unknown' | None
    fn: Optional[Callable[[Src], pd.Series]] = None
    cats: Optional[Tuple[str, ...]] = None
    xform: str = ""                 # '' | 'log1p'
    collapse_to: str = ""
    note: str = ""
    windowed: bool = False          # dictionary name carries '(W)'

    @property
    def emitted_name(self) -> str:
        return self.name + ("__proxy" if self.tier == "B" else "")

    @property
    def emitted(self) -> bool:
        return self.tier in ("A", "B") and self.fn is not None and not self.collapse_to


def _o(*xs): return tuple(xs)


def _age(s: Src) -> pd.Series:
    a = s.num("Q4_4", 0, 2100)
    year = s.t0.dt.year
    a = a.where(~(a > 1900), year - a)                       # birth year typed instead of age
    dob = parse_date_parts(s.df, schema.DOB_PARTS) if all(c in s.df.columns for c in schema.DOB_PARTS) else None
    if dob is not None:
        from_dob = (s.t0 - dob).dt.days / 365.25
        a = a.where(a.notna(), from_dob)
    return a.where(a.between(18, 115))


def _race(s: Src) -> pd.Series:
    c = "race" if s.has("race") else "Q5"
    v = clean_str(s.df[c]).str.lower() if s.has(c) else pd.Series("", index=s.df.index)
    return v.where(~v.isin(MISSING_TOKENS), "unknown")


def _goal(s: Src) -> pd.Series:
    v = s.code("Q8")
    out = pd.Series("2", index=s.df.index)                   # dictionary default: long-stay custodial
    out[v.str.startswith("1") | v.str.startswith("post")] = "1"
    out[v.str.startswith("2") | v.str.startswith("long")] = "2"
    out[v.str.startswith("3") | v.str.startswith("other")] = "3"
    return out


def _days_since_admission(s: Src) -> pd.Series:
    if not all(c in s.df.columns for c in schema.ADMISSION_PARTS):
        s.has("month")
        return s.nan()
    adm = parse_date_parts(s.df, schema.ADMISSION_PARTS)
    d = (s.t0 - adm).dt.days.astype(float)
    return d.where(d >= 0)


def _ckd_stage(s: Src) -> pd.Series:
    esrd = s.chk("Q12_53", "Q12_54", "Q15_9", "Q15_12") > 0
    ckd = s.chk("Q12_5", "Q15_5") > 0
    out = s.zeros()
    out[ckd] = 1.0          # CKD, stage not recorded (EHR stages 1-4 must be coarsened to 1 when this model is deployed)
    out[esrd] = 5.0
    return out


def _dementia(s: Src) -> pd.Series:
    return np.maximum(s.chk("Q12_8", "Q15_7"), s.q9_has("dementia"))


def _charlson(s: Src) -> pd.Series:
    chf = np.maximum(s.chk("Q12_7", "Q15_4"), s.q9_has("chf", "heart failure"))
    copd = np.maximum(s.chk("Q12_4", "Q15_6"), s.q9_has("copd"))
    dm = np.maximum(s.chk("Q12_10", "Q15_8"), s.q9_has("diabetes"))
    cva = np.maximum(s.chk("Q12_3"), s.q9_has("cerebrovascular", "cva"))
    plegia = s.chk("Q12_19", "Q12_20")
    renal = s.chk("Q12_5", "Q12_53", "Q12_54", "Q15_5", "Q15_9", "Q15_12")
    cancer = s.chk("Q15_3")
    return chf + copd + _dementia(s) + dm + cva + 2 * plegia + 2 * renal + 2 * cancer


def _dementia_stage(s: Src) -> pd.Series:
    v = s.code("Q16")
    st = pd.Series(np.nan, index=s.df.index)
    st[v.str.startswith("1") | v.str.startswith("early")] = 1.0
    st[v.str.startswith("2") | v.str.startswith("middle")] = 2.0
    st[v.str.startswith("3") | v.str.startswith("late")] = 3.0
    st[v.str.startswith("4") | v.str.startswith("final")] = 4.0
    has_dem = _dementia(s) > 0
    st[~has_dem & st.isna()] = 0.0                            # no dementia recorded -> 'intact'
    return st


def _count_dates(text: str) -> int:
    pat = r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}\b"
    return len(re.findall(pat, text.lower()))


def _prior_ed_count(s: Src) -> pd.Series:
    flag = s.yes2("Q19")
    cnt = s.txt("Q20").map(_count_dates).astype(float)
    out = flag.copy()
    out = out.where(flag != 1.0, np.maximum(1.0, cnt))
    return out.where(flag.notna(), np.nan)


def _sepsis_history(s: Src) -> pd.Series:
    rx = r"sepsis|septic|bacteremia|urosepsis"
    t = s.txt("Q18") + " " + s.txt("Q20")
    return np.maximum(s.chk("Q12_55"), t.str.lower().str.contains(rx, regex=True, na=False).astype(float))


def _temp_f(s: Src) -> pd.Series:
    t = s.num("Q23_1", 25, 115)
    t = t.where(~t.between(25, 45), t * 9 / 5 + 32)           # Celsius typed in
    return t.where(t.between(90, 110))


def _shock_index(s: Src) -> pd.Series:
    hr, sbp = s.num("Q23_3", 20, 250), s.num("Q23_4", 40, 300)
    return (hr / sbp).where(sbp > 0)


def _triage_type(s: Src) -> pd.Series:
    out = pd.Series("0", index=s.df.index)                    # none / nursing-home staff only
    out[s.chk("Q44_189") > 0] = "1"                           # telephone only
    out[s.chk("Q44_195") > 0] = "2"                           # secure text (Mediprocity)
    out[s.chk("Q44_190", "Q44_191") > 0] = "3"                # NP/PA or MU APRN visit
    out[s.chk("Q44_192", "Q44_194") > 0] = "4"                # physician / psychiatrist visit
    return out


def _fall_no_injury(s: Src) -> pd.Series:
    return ((s.chk("Q24_11") > 0) & (s.chk("Q24_27") == 0)).astype(float)


def _glucose_hypo(s: Src) -> pd.Series:
    g = s.num("Q23_7", 20, 900)
    return np.maximum(s.chk("Q26_450"), (g < 70).astype(float))


def _aprn(s: Src) -> pd.Series:
    return np.maximum(s.yes1("Q35").fillna(0.0), s.yes1("Q38").fillna(0.0))


def _dnr(s: Src) -> pd.Series:
    v = s.code("Q50")
    return (v.str.startswith("1") | v.str.startswith("do not")).astype(float)


def F(*a, **k) -> Feature:
    return Feature(*a, **k)


FEATURES: List[Feature] = [
    # ---- Demographics & stay --------------------------------------------------------------------------------------------
    F("demo_age_years", "Demographics & Stay", "A", "Q4_4 (Q6 DOB fallback)", _o("Q4_4", "Q6.1_1", "Q6.2_1", "Q6.3_1"),
      "age in years at T0", "cont", "median", _age),
    F("demo_race_ethnicity", "Demographics & Stay", "A", "Q5 ('race' column)", _o("race", "Q5"),
      "one-hot; categories <2% pooled into 'other'; missing -> 'unknown'", "cat", "unknown", _race),
    F("stay_goal_type", "Demographics & Stay", "A", "Q8", _o("Q8"), "1 post-acute, 2 long-stay, 3 other; default 2", "cat", "2", _goal,
      cats=("1", "2", "3")),
    F("stay_days_since_admission", "Demographics & Stay", "A", "Q7 (+ T0 from Q55)", _o("month", "day", "year", "Q55.1_1", "Q55.2_1", "Q55.3_1"),
      "days from most recent admission to T0", "cont", "median", _days_since_admission, xform="log1p",
      note="Q55 is used only as the T0 anchor"),
    F("facility_cluster_id", "Demographics & Stay", "A", "Q3", _o("Q3"), "in-fold smoothed target encoding of the facility", "te", None,
      lambda s: s.code("Q3").where(s.code("Q3") != "", "unknown")),
    # ---- Comorbidities & risk --------------------------------------------------------------------------------------------
    F("comorb_chf_flag", "Comorbidities & Risk", "A", "Q9, Q12_7, Q15_4", _o("Q9", "Q12_7", "Q15_4"), "any CHF selection", "bin", "zero",
      lambda s: np.maximum(s.chk("Q12_7", "Q15_4"), s.q9_has("chf", "heart failure"))),
    F("comorb_copd_asthma_flag", "Comorbidities & Risk", "A", "Q9, Q12_4, Q15_6", _o("Q9", "Q12_4", "Q15_6"),
      "any COPD selection (asthma has no checkbox in Q12/Q15)", "bin", "zero",
      lambda s: np.maximum(s.chk("Q12_4", "Q15_6"), s.q9_has("copd", "asthma"))),
    F("comorb_ckd_stage", "Comorbidities & Risk", "B", "Q12_5, Q12_53, Q12_54, Q15_5, Q15_9, Q15_12", _o("Q12_5", "Q12_53", "Q12_54", "Q15_5", "Q15_9", "Q15_12"),
      "0 none, 1 CKD (stage not recorded), 5 ESRD/hemodialysis", "ord", "zero", _ckd_stage, note="stages 1-4 are not distinguishable in the survey"),
    F("comorb_hemodialysis_flag", "Comorbidities & Risk", "A", "Q12_54, Q15_12", _o("Q12_54", "Q15_12"), "hemodialysis selected", "bin", "zero",
      lambda s: s.chk("Q12_54", "Q15_12")),
    F("comorb_diabetes_flag", "Comorbidities & Risk", "A", "Q9, Q12_10, Q15_8", _o("Q9", "Q12_10", "Q15_8"), "any diabetes selection", "bin", "zero",
      lambda s: np.maximum(s.chk("Q12_10", "Q15_8"), s.q9_has("diabetes"))),
    F("comorb_sepsis_history_flag", "Comorbidities & Risk", "B", "Q12_55, Q18, Q20 (text)", _o("Q12_55", "Q18", "Q20"),
      "sepsis at admission, or sepsis/bacteremia mentioned in the prior-hospitalization narratives", "bin", "zero", _sepsis_history),
    F("comorb_active_cancer_flag", "Comorbidities & Risk", "A", "Q15_3", _o("Q15_3"), "cancer on active chemo/radiation selected", "bin", "zero",
      lambda s: s.chk("Q15_3")),
    F("comorb_charlson_index", "Comorbidities & Risk", "B", "Q9, Q12, Q15", _o("Q9", "Q12_3", "Q12_4", "Q12_5", "Q12_7", "Q12_8", "Q12_10", "Q12_19", "Q12_20",
                                                                              "Q12_53", "Q12_54", "Q15_3", "Q15_4", "Q15_5", "Q15_6", "Q15_7", "Q15_8", "Q15_9", "Q15_12"),
      "partial Charlson: CHF, COPD, dementia, diabetes, CVA (1 each); paraplegia/paralysis, renal disease, active cancer (2 each)", "cont", "zero", _charlson,
      note="only the Charlson conditions that exist as checkboxes"),
    F("comorb_polypharmacy_count", "Comorbidities & Risk", "B", "Q15_14", _o("Q15_14"), "1 if '9 or more medications' ticked (count not collected)", "bin", "zero",
      lambda s: s.chk("Q15_14")),
    # ---- Cognitive & functional ---------------------------------------------------------------------------------------
    F("cog_dementia_stage", "Cognitive & Functional", "A", "Q16 (+ Q12_8, Q15_7)", _o("Q16", "Q12_8", "Q15_7", "Q9"),
      "0 no dementia, 1 early, 2 middle, 3 late, 4 final; stage missing while dementia ticked -> median", "ord", "median", _dementia_stage),
    F("func_adl_dependency_total", "Cognitive & Functional", "C", "-", _o(), "no ADL score in the survey", "cont", None, None,
      note="EHR-only (MDS Section GG / CNA POC)"),
    F("func_dysphagia_flag", "Cognitive & Functional", "A", "Q12_11", _o("Q12_11"), "dysphagia selected", "bin", "zero", lambda s: s.chk("Q12_11")),
    # ---- Prior utilization ----------------------------------------------------------------------------------------------
    F("prior_hosp_transfer_flag", "Prior Utilization", "B", "Q17", _o("Q17"), "hospitalized in the 30 days before the latest admission (Yes=2)", "bin", "zero",
      lambda s: s.yes2("Q17"), windowed=True, note="fixed 30-day pre-admission window, not [T0-W, T0]"),
    F("prior_ed_hosp_count", "Prior Utilization", "B", "Q19, Q20 (text)", _o("Q19", "Q20"), "0 if No; else max(1, number of dates written in Q20)", "count", "zero",
      _prior_ed_count, xform="log1p", windowed=True, note="12-month look-back"),
    # ---- Bedside CNA POC (Q24 checklist = binary proxies) ------------------------------------------------------
    F("cna_meal_intake_pct_mean", "Bedside CNA POC", "C", "-", _o(), "no meal-percentage data", "cont", None, None, windowed=True, note="EHR-only"),
    F("cna_meal_intake_pct_delta", "Bedside CNA POC", "B", "Q24_13", _o("Q24_13"), "1 if decreased food/fluid intake reported", "bin", "zero",
      lambda s: s.chk("Q24_13"), windowed=True),
    F("cna_fluid_refusal_count", "Bedside CNA POC", "B", "Q24_13, Q24_46", _o("Q24_13", "Q24_46"), "1 if reduced intake or dehydration symptoms reported", "bin", "zero",
      lambda s: s.chk("Q24_13", "Q24_46"), windowed=True),
    F("cna_locomotion_assist_max", "Bedside CNA POC", "C", "-", _o(), "no locomotion assistance level", "ord", None, None, windowed=True,
      note="EHR-only; the survey's function-decline flag is carried by cna_locomotion_assist_slope"),
    F("cna_locomotion_assist_slope", "Bedside CNA POC", "B", "Q24_14", _o("Q24_14"), "1 if function/mobility decline reported", "bin", "zero",
      lambda s: s.chk("Q24_14"), windowed=True),
    F("cna_incontinence_spike_flag", "Bedside CNA POC", "A", "Q24_49, Q24_29", _o("Q24_49", "Q24_29"), "new/increased incontinence or urinary incontinence", "bin", "zero",
      lambda s: s.chk("Q24_49", "Q24_29"), windowed=True),
    # ---- Longitudinal dynamics ----------------------------------------------------------------------------------------
    F("vital_weight_loss_pct", "Longitudinal Dynamics", "B", "Q24_30", _o("Q24_30"), "1 if weight loss reported", "bin", "zero", lambda s: s.chk("Q24_30"), windowed=True),
    F("incident_falls_count", "Longitudinal Dynamics", "B", "Q24_11", _o("Q24_11"), "1 if a fall is reported", "bin", "zero", lambda s: s.chk("Q24_11"), windowed=True),
    F("skin_wound_worsening_flag", "Longitudinal Dynamics", "B", "Q24_25", _o("Q24_25"), "1 if new/worsening skin wound or ulcer reported", "bin", "zero",
      lambda s: s.chk("Q24_25"), windowed=True),
    # ---- Vitals at the time of transfer (Q23) ----------------------------------------------------------------------
    F("vital_temp_max", "Vitals Dynamics", "A", "Q23_1", _o("Q23_1"), "temperature (F; Celsius entries converted)", "cont", 98.6, _temp_f, windowed=True),
    F("vital_temp_min", "Vitals Dynamics", "A", "Q23_1", _o("Q23_1"), "identical to vital_temp_max in a one-time snapshot", "cont", 98.6, None, windowed=True,
      collapse_to="vital_temp_max"),
    F("vital_temp_delta_from_baseline", "Vitals Dynamics", "C", "-", _o(), "no resident baseline temperature", "cont", None, None, windowed=True, note="EHR-only"),
    F("vital_heart_rate_max", "Vitals Dynamics", "A", "Q23_3", _o("Q23_3"), "pulse (bpm), plausible 20-250", "cont", 76.0, lambda s: s.num("Q23_3", 20, 250), windowed=True),
    F("vital_respiratory_rate_max", "Vitals Dynamics", "A", "Q23_2", _o("Q23_2"), "respiratory rate, plausible 4-80", "cont", 18.0, lambda s: s.num("Q23_2", 4, 80), windowed=True),
    F("vital_sbp_min", "Vitals Dynamics", "A", "Q23_4", _o("Q23_4"), "systolic BP, plausible 40-300", "cont", 122.0, lambda s: s.num("Q23_4", 40, 300), windowed=True),
    F("vital_shock_index_max", "Vitals Dynamics", "A", "Q23_3, Q23_4", _o("Q23_3", "Q23_4"), "pulse / systolic BP", "cont", 0.65, _shock_index, windowed=True),
    F("vital_spo2_min", "Vitals Dynamics", "A", "Q23_5", _o("Q23_5"), "SpO2 %, plausible 50-100", "cont", 95.0, lambda s: s.num("Q23_5", 50, 100), windowed=True),
    F("vital_o2_flow_delta", "Vitals Dynamics", "A", "Q23_6", _o("Q23_6"), "oxygen L/min (baseline = room air = 0)", "cont", 0.0, lambda s: s.num("Q23_6", 0, 15), windowed=True),
    F("vital_glucose_max", "Vitals Dynamics", "A", "Q23_7", _o("Q23_7"), "blood glucose mg/dL, plausible 20-900", "cont", 130.0, lambda s: s.num("Q23_7", 20, 900), windowed=True),
    F("vital_glucose_hypo_flag", "Vitals Dynamics", "A", "Q23_7, Q26_450", _o("Q23_7", "Q26_450"), "glucose < 70 or 'blood sugar (low)' ticked", "bin", "zero", _glucose_hypo, windowed=True),
    # ---- Acute presentation (Q24) ---------------------------------------------------------------------------------------
    F("symptom_fall_no_injury_flag", "Acute Presentation", "B", "Q24_11, Q24_27", _o("Q24_11", "Q24_27"), "fall ticked without 'trauma' ticked (fracture not observable)", "bin", "zero",
      _fall_no_injury, windowed=True),
    F("symptom_acute_edema_spike", "Acute Presentation", "A", "Q24_10", _o("Q24_10"), "new or worsening edema", "bin", "zero", lambda s: s.chk("Q24_10"), windowed=True),
    F("symptom_cough_congestion_flag", "Acute Presentation", "A", "Q24_32", _o("Q24_32"), "new or increased cough", "bin", "zero", lambda s: s.chk("Q24_32"), windowed=True),
    F("symptom_cva_tenderness_flag", "Acute Presentation", "A", "Q24_45", _o("Q24_45"), "costovertebral angle tenderness", "bin", "zero", lambda s: s.chk("Q24_45"), windowed=True),
    # ---- Diagnostics & labs (Q26) ---------------------------------------------------------------------------------------
    F("lab_wbc_high_flag", "Diagnostics & Labs", "A", "Q26_461", _o("Q26_461"), "WBC high", "bin", "zero", lambda s: s.chk("Q26_461"), windowed=True),
    F("lab_bun_cr_ratio_spike", "Diagnostics & Labs", "B", "Q26_456", _o("Q26_456"), "1 if abnormal kidney function (BUN/creatinine) reported", "bin", "zero",
      lambda s: s.chk("Q26_456"), windowed=True),
    F("lab_urinalysis_positive_flag", "Diagnostics & Labs", "A", "Q26_459", _o("Q26_459"), "abnormal urinalysis / urine culture", "bin", "zero", lambda s: s.chk("Q26_459"), windowed=True),
    F("orders_diagnostic_pending_count", "Diagnostics & Labs", "C", "-", _o(), "pending-order latency is not collected (Q47 lists tests done)", "count", None, None,
      windowed=True, note="EHR-only"),
    # ---- Therapeutic eMAR (Q48) ------------------------------------------------------------------------------------------
    F("emar_prn_admin_count", "Therapeutic eMAR", "B", "Q48_39", _o("Q48_39"), "1 if PRN medications were given", "bin", "zero", lambda s: s.chk("Q48_39"), windowed=True),
    F("emar_prn_respiratory_count", "Therapeutic eMAR", "B", "Q48_47, Q48_56", _o("Q48_47", "Q48_56"), "1 if nebulizer or bronchodilator given", "bin", "zero",
      lambda s: s.chk("Q48_47", "Q48_56"), windowed=True),
    F("emar_new_oral_abx_flag", "Therapeutic eMAR", "C", "-", _o(), "Q48 has 'new P.O. medication' but no oral-antibiotic item", "bin", None, None, windowed=True, note="EHR-only"),
    F("emar_antibiotic_courses_count", "Therapeutic eMAR", "B", "Q48_40", _o("Q48_40"), "1 if an IV/IM antibiotic was given", "bin", "zero", lambda s: s.chk("Q48_40"), windowed=True),
    F("emar_regimen_changes_count", "Therapeutic eMAR", "B", "Q48_38", _o("Q48_38"), "1 if medication adjusted (increase/decrease/stop)", "bin", "zero", lambda s: s.chk("Q48_38"), windowed=True),
    F("emar_iv_therapy_active_flag", "Therapeutic eMAR", "A", "Q48_40, Q48_43", _o("Q48_40", "Q48_43"), "IV/IM antibiotic or new IV fluid", "bin", "zero", lambda s: s.chk("Q48_40", "Q48_43"), windowed=True),
    F("emar_loop_diuretic_increase_flag", "Therapeutic eMAR", "B", "Q48_41", _o("Q48_41"), "1 if IV/IM diuretic given (loop-diuretic dose change not collected)", "bin", "zero",
      lambda s: s.chk("Q48_41"), windowed=True),
    # ---- Advance care planning ----------------------------------------------------------------------------------------------
    F("code_status_dnr_flag", "Advance Care Planning", "A", "Q50", _o("Q50"), "1 DNR, 0 full code/other", "bin", "zero", _dnr),
    F("acp_polst_order_in_place_flag", "Advance Care Planning", "B", "Q51, Q52_2", _o("Q51", "Q52_2"), "directive 'already in place and documented'", "bin", "zero", lambda s: s.chk("Q52_2")),
    F("acp_order_modified_flag", "Advance Care Planning", "A", "Q52_1, Q52_3", _o("Q52_1", "Q52_3"), "directive modified or newly created for this change in condition", "bin", "zero",
      lambda s: s.chk("Q52_1", "Q52_3"), windowed=True),
    # ---- CDS & triage ---------------------------------------------------------------------------------------------------------
    F("cds_interact_tool_active_flag", "CDS & Triage", "A", "Q43_151..153", _o("Q43_151", "Q43_152", "Q43_153"), "Stop and Watch, SBAR or Care Path used", "bin", "zero",
      lambda s: s.chk("Q43_151", "Q43_152", "Q43_153"), windowed=True),
    F("triage_provider_exam_type", "CDS & Triage", "A", "Q44_189..196", _o("Q44_189", "Q44_190", "Q44_191", "Q44_192", "Q44_194", "Q44_195"),
      "highest acuity: 0 none/staff only, 1 phone only, 2 secure text, 3 NP/PA/APRN visit, 4 physician/psychiatrist visit", "cat", "0", _triage_type,
      cats=("0", "1", "2", "3", "4"), windowed=True),
    F("triage_aprn_consulted_flag", "CDS & Triage", "A", "Q35, Q38", _o("Q35", "Q38"), "APRN examined or consulted", "bin", "zero", _aprn, windowed=True),
    F("sbar_alerts_count", "CDS & Triage", "B", "Q43_152", _o("Q43_152"), "1 if SBAR was used (count not collected)", "bin", "zero", lambda s: s.chk("Q43_152"), windowed=True),
]


def feature_by_name() -> Dict[str, Feature]:
    return {f.name: f for f in FEATURES}


def registry_columns() -> List[str]:
    return sorted({c for f in FEATURES for c in f.cols})


# ------------------------------------------------------------------------------------------------------------------
@dataclass
class StructuredBlock:
    X: pd.DataFrame                       # raw (unimputed) matrix: NaN where missing
    columns: pd.DataFrame                 # one row per emitted column: column, feature, tier, kind, fill, xform, domain
    absent_columns: List[str]             # registry columns that are not in the CSV
    fill_report: pd.DataFrame


def build_structured(df: pd.DataFrame, t0: pd.Series, min_cat_frac: float = 0.02) -> StructuredBlock:
    bad = schema.forbidden_in_registry(registry_columns())
    if bad:
        raise AssertionError(f"feature registry reads quarantined columns: {bad}")
    s = Src(df, t0)
    cols: Dict[str, pd.Series] = {}
    meta: List[Dict[str, Any]] = []
    for f in FEATURES:
        if not f.emitted:
            continue
        v = f.fn(s)
        v = v.reset_index(drop=True) if isinstance(v, pd.Series) else v
        if f.kind in ("cat", "te"):
            v = v.astype(str)
            if f.kind == "cat":
                if f.cats is None:
                    freq = v.value_counts(normalize=True)
                    keep = set(freq[freq >= min_cat_frac].index)
                    v = v.where(v.isin(keep), "other")
                    cats = sorted(set(v))
                else:
                    cats = list(f.cats)
                    v = v.where(v.isin(cats), f.fill)
                if len(cats) > 1:
                    cats = cats[:]                                    # all levels kept (trees); LR is ridge-penalised
                for c in cats:
                    name = f"{f.emitted_name}={c}"
                    cols[name] = (v == c).astype(float)
                    meta.append(dict(column=name, feature=f.name, tier=f.tier, kind="bin", fill="zero", xform="", domain=f.domain))
            else:
                cols[f.emitted_name] = v
                meta.append(dict(column=f.emitted_name, feature=f.name, tier=f.tier, kind="te", fill=None, xform="", domain=f.domain))
        else:
            cols[f.emitted_name] = pd.to_numeric(v, errors="coerce").astype(float)
            meta.append(dict(column=f.emitted_name, feature=f.name, tier=f.tier, kind=f.kind, fill=f.fill, xform=f.xform, domain=f.domain))
    X = pd.DataFrame(cols)
    colmeta = pd.DataFrame(meta)
    rep = []
    for _, r in colmeta.iterrows():
        if r["kind"] == "te":
            rep.append(dict(column=r["column"], n_missing=int((X[r["column"]] == "unknown").sum()), share_missing=float((X[r["column"]] == "unknown").mean()),
                            share_nonzero=np.nan))
        else:
            col = X[r["column"]]
            rep.append(dict(column=r["column"], n_missing=int(col.isna().sum()), share_missing=float(col.isna().mean()),
                            share_nonzero=float((col.fillna(0) != 0).mean())))
    return StructuredBlock(X=X, columns=colmeta, absent_columns=sorted(s.absent_cols), fill_report=pd.DataFrame(rep))
