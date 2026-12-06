# Hindsight masking: review criteria (lexicon `aim3-strict-1.0`)

## Criterion

A sentence is removed **only** when it states plainly that the transfer has already happened, or when it reports information that can only be known after the resident left. Examples are a hospital admission or observation stay, ER or hospital findings, a return from the hospital, or a death at the hospital.

Ordinary documentation of the transfer **decision or process** stays in the notes, because it is part of routine nursing documentation before disposition:
- plans: "will send to ER if worse"
- orders: "order received to send out"
- requests: "family wants him sent out", "daughter demanding transfer"
- actions under way: "911 called", "sending resident out", "ambulance called"
- the word "transfer" on its own

**Scope.** The rules run on the acute-episode fields: Q25, Q27, Q28, Q30, Q33, Q45, Q8_3_TEXT, Q47_74_TEXT, Q48_49_TEXT, Q50_3_TEXT.
**Never masked.** The history fields Q10, Q14, Q18, Q20, Q11, Q13 describe hospital stays before this transfer.

**Unit.** The whole sentence is removed. Sentence splitting does not break on abbreviations such as "St." or "Dr.".

## Rules (the code is the source of truth: `mine4ms_tx/hindsight.py`; `tests/test_hindsight.py` checks every example)

### H1_completed_transfer
Auxiliary + participle: the transfer is reported as completed ('was sent to the ER', 'has been transferred to hospital').

Removed: "Resident was sent to the ER at 1400." | "Pt has been transferred to St. Mary's Hospital." | "She was taken to the hospital by her son."
Kept: "Will send to ER if temp rises." | "Order received to send to ER for evaluation." | "Family wants him sent out."

### H1b_departed_by_ems
Departure by ambulance/EMS is reported as done ('transported to ER via ambulance', 'left facility by EMS').

Removed: "Resident transported to ER via ambulance at 2200." | "Left the facility by EMS with daughter." | "Sent to hospital via 911."
Kept: "911 called." | "Ambulance called for transport." | "Called EMS, awaiting arrival."

### H2_admitted
Hospital admission or observation stay is reported (an outcome of the transfer).

Removed: "Resident was admitted with pneumonia." | "Admitted to the hospital for sepsis." | "Held for observation overnight." | "Readmitted to hospital."
Kept: "Admission diagnosis was CHF." | "Recently admitted to the facility from home."

### H3_hospital_findings
Findings attributed to the ER/hospital (only known after arrival).

Removed: "ER diagnosed a UTI." | "Per hospital report she had a hip fracture." | "While in the hospital he developed delirium."
Kept: "Called the hospital to ask for records from last stay."

### H4_returned_or_discharged
Return from / discharge from THIS hospital trip (acute-episode fields only).

Removed: "Returned from ER with new orders." | "Discharged from the ED the same night." | "Resident returned to facility at 0300."
Kept: "Plan to return to facility after evaluation is unknown"

### H5_died_after_transfer
Death at the hospital or in the ambulance.

Removed: "Resident expired at the hospital."


## How to review
1. Run `python scripts/review_hindsight.py`. It writes `results/review/hindsight_removed.csv` (every removed sentence with its rule) and `hindsight_kept_borderline.csv` (kept sentences that mention transfer, ER, hospital, EMS or admission).
2. Check the removed file for false removals and the borderline file for clear post-transfer statements that stayed in.
3. Change a rule in `hindsight.py` and add the sentence that prompted it as a `remove_examples` or `keep_examples` entry.
4. Bump `HINDSIGHT_LEXICON_VERSION`. The version is printed in every report.
