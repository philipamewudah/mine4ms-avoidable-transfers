"""De-identified facility table and free-text completion for the manuscript (Supplementary Tables S2 and S3).

python scripts/facility_table.py --run aim3_v04   ->  results/manuscript/facility_table.csv, note_field_completion.csv, FACILITY_TABLE.md
Facilities are labeled A, B, C ... by number of transfers; no facility names, resident identifiers or text are written."""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from mine4ms_tx.config import BASE_DIR, Aim3Config, load_config
from mine4ms_tx.data import StudyData

ap = argparse.ArgumentParser()
ap.add_argument("--run", default=None, help="main run whose configuration to use (default: --profile)")
ap.add_argument("--profile", default="full")
ap.add_argument("--survey", default=None)
ap.add_argument("--messages", default=None)
a = ap.parse_args()
cfg = load_config(a.profile)
if a.run:
    meta = json.loads((BASE_DIR / "results" / "runs" / a.run / "run_meta.json").read_text())
    cfg = Aim3Config(meta["config"]) if "config" in meta else cfg
d = StudyData(cfg, BASE_DIR / "results" / "cache", a.survey, a.messages)
out = BASE_DIR / "results" / "manuscript"
out.mkdir(parents=True, exist_ok=True)
X = d.block.X
num = lambda c: pd.to_numeric(X[c], errors="coerce") if c in X.columns else pd.Series(np.nan, index=X.index)
fac = pd.Series(d.facility).replace({"nan": np.nan, "": np.nan, "None": np.nan})
notes_any = d.notes.present(bool(cfg.hindsight_mask)).any(1)
msg = d.link.has_messages.astype(bool) if d.link is not None else np.zeros(d.n, bool)
df = pd.DataFrame({"facility": fac, "resident": d.resident, "y": d.y, "age": num("demo_age_years"), "dementia": num("cog_dementia_stage") > 0,
                   "dementia_known": num("cog_dementia_stage").notna(), "dnr": num("code_status_dnr_flag") == 1,
                   "aprn": num("triage_aprn_consulted_flag") == 1, "phone": num("triage_provider_exam_type=1") == 1,
                   "note": notes_any, "msg": msg, "t0": pd.to_datetime(d.t0, errors="coerce")})


def summarize(g: pd.DataFrame) -> dict:
    return {"transfers": len(g), "residents": g.resident.nunique(), "avoidable_pct": 100 * g.y.mean(),
            "age_median": g.age.median(), "dementia_pct": 100 * g.dementia[g.dementia_known].mean() if g.dementia_known.any() else np.nan,
            "dnr_pct": 100 * g.dnr.mean(), "aprn_examined_or_consulted_pct": 100 * g.aprn.mean(),
            "telephone_only_evaluation_pct": 100 * g.phone.mean(), "any_note_pct": 100 * g.note.mean(),
            "linked_messages_7d_pct": 100 * g.msg.mean(),
            "first_transfer": g.t0.min().strftime("%Y-%m") if g.t0.notna().any() else "", "last_transfer": g.t0.max().strftime("%Y-%m") if g.t0.notna().any() else ""}


known = df[df.facility.notna()]
order = known.facility.value_counts().index.tolist()
labels = {f: (chr(65 + k) if k < 26 else f"F{k + 1}") for k, f in enumerate(order)}
rows = [{"facility": labels[f], **summarize(known[known.facility == f])} for f in order]
if df.facility.isna().any():
    rows.append({"facility": "missing code", **summarize(df[df.facility.isna()])})
rows.append({"facility": "All", **summarize(df)})
T = pd.DataFrame(rows)
T.to_csv(out / "facility_table.csv", index=False)

pres = d.notes.present(bool(cfg.hindsight_mask))
C = pd.DataFrame({"field": d.notes.fields, "completed_n": pres.sum(0), "completed_pct": 100 * pres.mean(0)})
C.to_csv(out / "note_field_completion.csv", index=False)

span = f"{df.t0.min():%Y-%m-%d} to {df.t0.max():%Y-%m-%d}" if df.t0.notna().any() else "unknown"
L = ["# Facility table and free-text completion (de-identified)", "", f"Transfer dates in the analytic data: {span}.", "",
     "## Supplementary Table S3: participating nursing homes", "", T.to_markdown(index=False, floatfmt=".1f"), "",
     "Facilities labeled by number of transfers (A = most). Percentages per transfer; dementia % among transfers with a recorded stage.", "",
     "## Free-text completion (for Supplementary Table S2)", "", C.to_markdown(index=False, floatfmt=".1f")]
(out / "FACILITY_TABLE.md").write_text("\n".join(L))
print(f"transfer dates: {span}\nwritten: {out / 'FACILITY_TABLE.md'}")
