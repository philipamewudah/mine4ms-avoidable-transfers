"""
Synthetic Aim 3 fixture = the v11-RE survey fixture (real 360 headers) + de-identified facility labels (Facility A-P) in Q3 + 4M checkbox items + 4M wording and hindsight
sentences in the notes + a Mediprocity-like message file in the REAL format variants (initials for the facility, IDs with/without 'RES_',
some IDs blank so name+facility linkage is exercised, some messages on/after the transfer day so the cutoff is exercised).
SOFTWARE TESTS ONLY: the folder is marked with SYNTHETIC_FIXTURE_MARKER.txt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from make_fixture import make_survey

FACILITIES = [f"Facility {c}" for c in "ABCDEFGHIJKLMNOP"]      # de-identified labels, as in the preprints
AVOID_MSG = ["Daughter called demanding transfer to hospital, nurse reassured.", "Resident more confused this evening, sundowning noted.",
             "Waiting on pharmacy for delivery of Lasix and antibiotic refill.", "Decreased appetite, refused lunch, encouraging fluids.",
             "Family meeting held, confirmed DNR comfort care directives in chart."]
OTHER_MSG = ["Slipped from wheelchair onto mat, denies head strike or hip pain.", "Still febrile despite 48h of Rocephin, lethargic this evening.",
             "APRN consulted regarding cough and crackles in right lower lobe.", "Resident noted with unsteady gait, PT requested assist of 2.",
             "Resident combative at shift change, sundowning behaviors noted."]


def make_aim3(n: int = 700, seed: int = 3, n_residents: int = 380, n_fac: int = 12):
    rng = np.random.RandomState(seed)
    df, y, _ = make_survey(n, seed, n_residents=n_residents, n_fac=n_fac, blank_text_frac=0.05)
    code = df["Q3"].astype(int).to_numpy()
    alpha = lambda v: "".join("abcdefghij"[int(ch)] for ch in str(v) if ch.isdigit())        # real names are letters only
    df["firstname"] = ["Fn" + alpha(v) for v in df["Resident ID #"]]
    df["lastname"] = ["Ln" + alpha(v)[::-1] + "son" for v in df["Resident ID #"]]
    df["Q3"] = [FACILITIES[c - 1] for c in code]
    for c, p1, p0 in (("Q24_3", 0.35, 0.15), ("Q24_4", 0.2, 0.1), ("Q29_557", 0.15, 0.05), ("Q12_12", 0.2, 0.2), ("Q48_51", 0.3, 0.2), ("Q51", None, None)):
        if p1 is None:
            df[c] = rng.choice(["1", "2"], n)
            continue
        df[c] = np.where(rng.rand(n) < np.where(y == 1, p1, p0), c.split("_")[-1], "")
    # notes: 4M wording + hindsight sentences (that must be removed) + transfer-process wording (that must stay)
    add28 = np.where(y == 1, rng.choice(["Resident confused and agitated, poor appetite.", "Family wishes to send out, resident on benzodiazepines."], n),
                     rng.choice(["Unsteady gait with fall, possible fracture.", "No confusion noted, lethargic."], n))
    hs = rng.rand(n) < 0.2
    df["Q28"] = [f"{a} {b}".strip() + (" Resident was sent to the ER at 1400." if h else "") for a, b, h in zip(df["Q28"], add28, hs)]
    df["Q33"] = [f"{a} Will send to ER if worsens." + (" Admitted to the hospital for sepsis." if h else "") for a, h in zip(df["Q33"], rng.rand(n) < 0.15)]
    df["Q18"] = np.where(df["Q17"] == "2", "Admitted to the hospital for pneumonia last month", "")       # history field: never masked
    df["Q25"] = np.where(rng.rand(n) < 0.2, "daughter has dementia; resident denies pain", "")

    # messages for ~60% of residents
    t0 = pd.to_datetime(df["Q55.3_1"] + "-" + df["Q55.1_1"] + "-" + df["Q55.2_1"])
    rid = df["Resident ID #"].to_numpy()
    rows, k = [], 0
    res_list = sorted(set(rid))
    with_msgs = set(rng.choice(res_list, int(0.6 * len(res_list)), replace=False))
    blank_id = set(rng.choice(sorted(with_msgs), int(0.25 * len(with_msgs)), replace=False))
    for i in range(n):
        if rid[i] not in with_msgs:
            continue
        fac = FACILITIES[code[i] - 1]
        ini = "".join(w[0] for w in fac.replace(",", "").split() if w.lower() not in {"and", "of", "the", "at", "llc"}).upper()
        for _ in range(rng.randint(2, 7)):
            day = int(rng.choice([-9, -6, -4, -3, -2, -1, -1, 0, 1]))            # 0 and 1 = same/after transfer day: must be cut
            when = t0[i] + pd.Timedelta(days=day) + pd.Timedelta(minutes=int(rng.randint(0, 1440)))
            txt = rng.choice(AVOID_MSG if (y[i] == 1 and rng.rand() < 0.7) or (y[i] == 0 and rng.rand() < 0.3) else OTHER_MSG)
            if day >= 0:
                txt = "POST-T0 " + txt
            k += 1
            rows.append(dict(mediprocity_id=f"MSG_{k}", resident_id_number="" if rid[i] in blank_id else (f"RES_{rid[i]}" if k % 2 else rid[i]),
                             resident_last_name=df["lastname"].iat[i], resident_middle_initial="A", resident_first_name=df["firstname"].iat[i],
                             nursing_home=ini, text_message_subject="Resident Condition Update", date=when.strftime("%Y-%m-%d"),
                             time=when.strftime("%H:%M:%S"), message=txt, thread=f"THR_{rid[i]}_{i}"))
    msgs = pd.DataFrame(rows)
    return df, y, msgs


def write_aim3_fixture(folder: Path, **kw):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    df, y, msgs = make_aim3(**kw)
    (folder / "SYNTHETIC_FIXTURE_MARKER.txt").write_text("synthetic test data - never report results from it\n")
    sp, mp = folder / "MOQI_Qualtrics_Survey.csv", folder / "Mediprocity_Text_Messages.csv"
    df.to_csv(sp, index=False)
    msgs.to_csv(mp, index=False)
    return sp, mp
