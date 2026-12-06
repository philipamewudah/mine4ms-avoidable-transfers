"""
Synthetic MOQI-like Qualtrics export that uses the REAL 360 column headers (tests/real_column_headers.txt).
Used by the automated tests only.  The output folder gets a marker file so that load_survey refuses it unless allow_fixture=True.

Planted structure (so tests can check that real signal is found and that leakage columns are never read):
  * structured signal : DNR, APRN consulted, reduced intake, abnormal UA, hypoxia, CDS tool use
  * text signal       : Q28 / Q33 wording differs for preventable vs not (and Q53 only for 'modified' directives)
  * LEAK columns      : Section 4-5 items (Q59-Q71) and the 11 analyst-derived columns are almost perfect copies of the label;
                        any model that reads them would score ~1.0
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HEADERS = [h for h in (Path(__file__).parent / "real_column_headers.txt").read_text().split("\n") if h]

PREV_PHRASES = ["resident was more sleepy than usual and refused fluids for two days, urinary symptoms suspected",
                "mild confusion and decreased intake, vitals stable, could have been treated in house",
                "low grade temperature with foul smelling urine, oral antibiotics could be started on site",
                "family anxious about poor appetite and weakness, no acute distress documented"]
NOTPREV_PHRASES = ["sudden chest pain with shortness of breath and diaphoresis, ems called immediately",
                   "witnessed fall with obvious deformity of the hip, severe pain, unable to bear weight",
                   "acute stroke symptoms with facial droop and slurred speech, last known well one hour ago",
                   "unresponsive with agonal breathing, cpr started, emergency transfer"]
GENERIC = ["nurse notified provider and obtained orders", "vitals taken and recorded", "family was informed of the change", "resident monitored closely"]


def make_survey(n: int = 600, seed: int = 0, n_residents: int = 380, blank_text_frac: float = 0.0, n_fac: int = 12, tau_f: float = 1.0, tau_r: float = 0.7,
                movers: int = 0):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame("", index=range(n), columns=HEADERS)
    res = rng.randint(0, n_residents, n)
    df["ResponseId"] = [f"R_{i:06d}" for i in range(n)]
    df["Resident ID #"] = [f"{r + 1000}" for r in res]
    df["Q4_5"] = df["Resident ID #"]
    # name and date of birth per resident (the real export carries both; used by residents.py for linkage)
    df["firstname"] = [f"First{r}" for r in res]
    df["lastname"] = [f"Last{r % 97}x{r}" for r in res]
    dob = pd.Timestamp("1930-01-01") + pd.to_timedelta((res * 37) % 7000, unit="D")
    df["Q6.1_1"], df["Q6.2_1"], df["Q6.3_1"] = dob.month.astype(str), dob.day.astype(str), dob.year.astype(str)
    # nested design: every resident lives in one facility (unless `movers` > 0: that many residents appear in a second facility for part of their events)
    fac_of_res = rng.randint(1, n_fac + 1, n_residents)
    fac = fac_of_res[res].copy()
    if movers:
        for r_ in range(min(movers, n_residents)):
            idx = np.where(res == r_)[0]
            if len(idx) > 1:
                fac[idx[len(idx) // 2:]] = (fac_of_res[r_] % n_fac) + 1
    df["Q3"] = fac.astype(str)
    df["Q4_4"] = np.clip(rng.normal(80, 9, n), 55, 105).round().astype(int).astype(str)
    df["race"] = rng.choice(["White", "Black or African American", "Hispanic or Latino", "Asian"], n, p=[0.7, 0.2, 0.06, 0.04])
    df["Sex.of.Resident"] = rng.choice(["F", "M"], n)
    t0 = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.randint(0, 900, n), unit="D")
    adm = t0 - pd.to_timedelta(rng.exponential(120, n).astype(int) + 1, unit="D")
    df["Q55.1_1"], df["Q55.2_1"], df["Q55.3_1"] = t0.month.astype(str), t0.day.astype(str), t0.year.astype(str)
    df["month"], df["day"], df["year"] = adm.month.astype(str), adm.day.astype(str), adm.year.astype(str)
    df["Q8"] = rng.choice(["1", "2", "3"], n, p=[0.3, 0.65, 0.05])
    df["Q9"] = rng.choice(["Congestive Heart Failure", "Diabetes", "Dementia", "COPD", "Other"], n)

    def tick(cols, p):
        for c in cols:
            code = c.split("_")[-1]
            df[c] = np.where(rng.rand(n) < p, code, "")

    tick(["Q12_7", "Q12_4", "Q12_5", "Q12_10", "Q12_8", "Q12_11", "Q12_54", "Q12_55", "Q12_19"], 0.12)
    tick(["Q15_3", "Q15_4", "Q15_5", "Q15_6", "Q15_7", "Q15_8", "Q15_9", "Q15_12", "Q15_14"], 0.12)
    dem = (df["Q15_7"] != "") | (df["Q12_8"] != "")
    df.loc[dem, "Q16"] = rng.choice(["1", "2", "3", "4"], dem.sum())
    df["Q17"] = rng.choice(["1", "2"], n, p=[0.7, 0.3])
    df.loc[df["Q17"] == "2", "Q18"] = "pneumonia 3/4/2021"
    df["Q19"] = rng.choice(["1", "2"], n, p=[0.6, 0.4])
    df.loc[df["Q19"] == "2", "Q20"] = "UTI 1/5/21, fall 2/9/21"

    # --- latent preventability --------------------------------------------------------------------------------------------
    intake = rng.rand(n) < 0.35
    ua = rng.rand(n) < 0.25
    hypox = rng.rand(n) < 0.15
    dnr = rng.rand(n) < 0.3
    aprn = rng.rand(n) < 0.4
    cds = rng.rand(n) < 0.5
    u_fac = rng.randn(n_fac + 1) * tau_f                 # facility random effect on the avoidability score
    v_res = rng.randn(n_residents) * tau_r               # resident random effect
    z = -0.4 + 1.1 * intake + 0.9 * ua - 1.2 * hypox + 0.7 * dnr + 0.9 * aprn + 0.4 * cds + u_fac[fac] + v_res[res] + rng.randn(n) * 0.8
    y = (z > np.quantile(z, 0.55)).astype(int)

    spo2 = np.where(hypox, rng.normal(86, 3, n), rng.normal(95, 2, n)).round()
    df["Q23_1"] = rng.normal(98.8, 1.1, n).round(1).astype(str)
    df["Q23_2"] = rng.normal(19, 3, n).round().astype(str)
    df["Q23_3"] = rng.normal(84, 12, n).round().astype(str)
    df["Q23_4"] = rng.normal(124, 17, n).round().astype(str)
    df["Q23_5"] = spo2.astype(int).astype(str)
    df["Q23_5"] = np.where(rng.rand(n) < 0.1, "", df["Q23_5"])
    df["Q23_6"] = np.where(hypox, "2", "")
    df["Q23_7"] = rng.normal(140, 40, n).round().astype(str)
    df["Q24_13"] = np.where(intake, "13", "")
    tick(["Q24_11", "Q24_10", "Q24_32", "Q24_14", "Q24_30", "Q24_25", "Q24_45", "Q24_49", "Q24_27", "Q24_46"], 0.1)
    df["Q26_459"] = np.where(ua, "459", "")
    tick(["Q26_461", "Q26_456", "Q26_450"], 0.1)
    tick(["Q48_40", "Q48_43", "Q48_41", "Q48_39", "Q48_47", "Q48_56", "Q48_38"], 0.1)
    df["Q43_151"] = np.where(cds, "151", "")
    tick(["Q43_152", "Q43_153"], 0.2)
    df["Q35"] = np.where(aprn, "1", "2")
    df["Q38"] = np.where(aprn & (rng.rand(n) < 0.7), "1", "2")
    tick(["Q44_189", "Q44_190", "Q44_191", "Q44_192", "Q44_193", "Q44_195"], 0.2)
    df["Q50"] = np.where(dnr, "1", "2")
    df["Q51"] = rng.choice(["1", "2"], n)
    mod = (df["Q51"] == "1") & (rng.rand(n) < 0.5)
    df["Q52_1"] = np.where(mod, "1", "")
    df["Q52_2"] = np.where((df["Q51"] == "1") & ~mod, "2", "")

    # --- narratives -------------------------------------------------------------------------------------------------------
    def narrative(yi):
        base = rng.choice(PREV_PHRASES if (yi == 1 and rng.rand() < 0.75) or (yi == 0 and rng.rand() < 0.25) else NOTPREV_PHRASES)
        return base + ". " + rng.choice(GENERIC)

    df["Q28"] = [narrative(v) for v in y]
    df["Q33"] = [rng.choice(GENERIC) + ". " + (rng.choice(PREV_PHRASES[:2]) if (v == 1 and rng.rand() < 0.6) else rng.choice(GENERIC)) for v in y]
    sparse = rng.rand(n) < 0.15
    df.loc[sparse, "Q45"] = "called covering physician and discussed options"
    df.loc[mod, "Q53"] = np.where(y[mod] == 1, "DNR confirmed, treat in place with oral antibiotics", "full code, transfer for emergency evaluation")
    df.loc[rng.rand(n) < 0.1, "Q11"] = "chronic low back pain"
    df.loc[rng.rand(n) < 0.05, "Q28"] = ""          # a few empty narratives
    df.loc[rng.rand(n) < 0.03, "Q33"] = "n/a"        # placeholder answers must be treated as empty

    if blank_text_frac > 0:                       # events with NO narrative at all (m_t = 0)
        blank = rng.rand(n) < blank_text_frac
        for c in ("Q28", "Q33", "Q45", "Q53", "Q11", "Q13"):
            df.loc[blank, c] = ""

    # --- leak columns: Section 4-5 and analyst-derived columns copy the label ----------------------------------------------
    df["Q65"] = np.where(y == 1, "1", "0")
    for c in ("Q59", "Q61", "Q62", "Q68", "Q69", "Q70", "Q71", "Q58", "Q56", "Q57", "Q63_1", "Q66_1", "Q67_1", "Q60_1"):
        df[c] = np.where(y == 1, "1", "")
    df["Q69"] = np.where(y == 1, "could have been sent sooner not", "sent too late")
    df["Dem_Dx"] = np.where(y == 1, "A", "B")
    df["subject_id"] = df["Resident ID #"]
    df["new_status"] = np.where(y == 1, "1", "0")
    df["date_difference"] = np.where(y == 1, "5", "300")
    df["Dem_Dx_init"] = df["Dem_Dx"]
    df["Q11...Topics"] = np.where(y == 1, "x", "")
    return df, y, z


def write_fixture(folder: Path, n: int = 600, seed: int = 0, blank_text_frac: float = 0.0, **kw) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    df, _, _ = make_survey(n, seed, blank_text_frac=blank_text_frac, **kw)
    (folder / "SYNTHETIC_FIXTURE_MARKER.txt").write_text("synthetic test data - never report results from it\n")
    p = folder / "MOQI_Qualtrics_Survey.csv"
    df.to_csv(p, index=False)
    return p
