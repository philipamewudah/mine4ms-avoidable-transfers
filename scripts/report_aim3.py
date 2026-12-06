"""python scripts/report_aim3.py --run aim3_prelim   ->  results/runs/<run>/report/REPORT.md, tables/, figures/"""
import argparse

import _bootstrap  # noqa: F401

from mine4ms_tx.config import BASE_DIR
from mine4ms_tx.report import Report

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--bootstrap", type=int, default=None)
a = ap.parse_args()
print(Report(BASE_DIR / "results" / "runs" / a.run, B=a.bootstrap).write())
