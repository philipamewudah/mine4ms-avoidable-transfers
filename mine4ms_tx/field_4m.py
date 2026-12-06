"""
Structured survey fields -> 4M domain tags (and an optional taxonomy anchor node), built from the MOQI adaptation of the INTERACT transfer-review form (a licensed instrument; not distributed with this code).

* The v11 61-feature dictionary is kept unchanged (same features as the v11-RE baselines).
* `EXTENSION` adds Section 1-3 checkbox items that the 4M heads need and the v11 dictionary did not carry (altered mental status, behavioural
  symptoms, presumed delirium, fall/fracture history, steroids, advance care planning considered, ...). They go to EVERY arm of this package,
  baselines included, so the transformer never sees structured information the baselines do not (`structured_set: v11_plus_4m`).
* Q31 ("Other factors that contributed to the transfer") is written about the transfer itself; its two 4M items are OFF by default
  (`include_q31: false`) and are listed in the report as needing review.
* The tag table lives in config/field_4m_map.csv (one row per feature: m_tags, anchor nodes, rationale) so the expert team can edit it.
  A field with no tag is seen only by the shared heads.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from mine4ms11re.features import FEATURES, Feature, Src, StructuredBlock, build_structured, _o

from .ontology import M_ORDER, Taxonomy

EXT_DOMAIN = "4M extension"


def _yes1(s: Src, c: str) -> pd.Series:
    return s.yes1(c).fillna(0.0)


EXTENSION: List[Feature] = [
    # ---- Mentation ---------------------------------------------------------------------------------------------------------------
    Feature("ment_altered_mental_status_flag", EXT_DOMAIN, "A", "Q24_3", _o("Q24_3"), "altered mental status (new/worsening)", "bin", "zero",
            lambda s: s.chk("Q24_3"), windowed=True),
    Feature("ment_behavioral_symptoms_flag", EXT_DOMAIN, "A", "Q24_4", _o("Q24_4"), "behavioural symptoms (agitation, psychosis)", "bin", "zero",
            lambda s: s.chk("Q24_4"), windowed=True),
    Feature("ment_unresponsive_flag", EXT_DOMAIN, "A", "Q24_28", _o("Q24_28"), "unresponsive", "bin", "zero", lambda s: s.chk("Q24_28"), windowed=True),
    Feature("ment_presumed_delirium_flag", EXT_DOMAIN, "A", "Q29_557", _o("Q29_557"), "presumed diagnosis: delirium", "bin", "zero",
            lambda s: s.chk("Q29_557"), windowed=True),
    Feature("ment_presumed_behavior_psychosis_flag", EXT_DOMAIN, "A", "Q29_552, Q29_564", _o("Q29_552", "Q29_564"),
            "presumed diagnosis: behavioural change or psychosis", "bin", "zero", lambda s: s.chk("Q29_552", "Q29_564"), windowed=True),
    Feature("ment_anxiety_depression_dx_flag", EXT_DOMAIN, "A", "Q12_1, Q12_9, Q15_2", _o("Q12_1", "Q12_9", "Q15_2"),
            "anxiety or depression at admission", "bin", "zero", lambda s: s.chk("Q12_1", "Q12_9", "Q15_2")),
    Feature("ment_serious_mental_illness_dx_flag", EXT_DOMAIN, "A", "Q12_2, Q12_21", _o("Q12_2", "Q12_21"), "bipolar or schizophrenia", "bin", "zero",
            lambda s: s.chk("Q12_2", "Q12_21")),
    # ---- Mobility ------------------------------------------------------------------------------------------------------------------
    Feature("mob_falls_history_flag", EXT_DOMAIN, "A", "Q12_12", _o("Q12_12"), "falls as an admission diagnosis", "bin", "zero", lambda s: s.chk("Q12_12")),
    Feature("mob_fracture_history_flag", EXT_DOMAIN, "A", "Q12_13, Q15_10, Q15_11", _o("Q12_13", "Q15_10", "Q15_11"), "fracture (admission / risk)", "bin", "zero",
            lambda s: s.chk("Q12_13", "Q15_10", "Q15_11")),
    Feature("mob_paralysis_flag", EXT_DOMAIN, "A", "Q12_19, Q12_20", _o("Q12_19", "Q12_20"), "paralysis or paraplegia", "bin", "zero",
            lambda s: s.chk("Q12_19", "Q12_20")),
    Feature("mob_trauma_flag", EXT_DOMAIN, "A", "Q24_27", _o("Q24_27"), "trauma (fall-related or other)", "bin", "zero", lambda s: s.chk("Q24_27"), windowed=True),
    # ---- Medication ----------------------------------------------------------------------------------------------------------------
    Feature("med_review_flag", EXT_DOMAIN, "A", "Q48_51", _o("Q48_51"), "medication review done", "bin", "zero", lambda s: s.chk("Q48_51"), windowed=True),
    Feature("med_new_po_flag", EXT_DOMAIN, "A", "Q48_37", _o("Q48_37"), "new P.O. medication", "bin", "zero", lambda s: s.chk("Q48_37"), windowed=True),
    Feature("med_steroid_flag", EXT_DOMAIN, "A", "Q48_52, Q48_53", _o("Q48_52", "Q48_53"), "IV or PO steroid", "bin", "zero",
            lambda s: s.chk("Q48_52", "Q48_53"), windowed=True),
    Feature("med_inr_high_flag", EXT_DOMAIN, "A", "Q26_455", _o("Q26_455"), "abnormal lab: INR high", "bin", "zero", lambda s: s.chk("Q26_455"), windowed=True),
    Feature("med_glucose_high_flag", EXT_DOMAIN, "A", "Q26_449", _o("Q26_449"), "abnormal lab: blood sugar high", "bin", "zero",
            lambda s: s.chk("Q26_449"), windowed=True),
    # ---- What Matters ----------------------------------------------------------------------------------------------------------------
    Feature("wm_acp_considered_flag", EXT_DOMAIN, "A", "Q51", _o("Q51"), "advance care planning / directives considered (Yes=1)", "bin", "zero",
            lambda s: _yes1(s, "Q51"), windowed=True),
]
Q31_EXTENSION: List[Feature] = [
    Feature("wm_q31_family_resident_preference_flag", EXT_DOMAIN, "A", "Q31_36", _o("Q31_36"), "family and/or resident preference or concerns", "bin", "zero",
            lambda s: s.chk("Q31_36"), windowed=True, note="Q31 describes factors that contributed to the transfer: review before use"),
    Feature("wm_q31_advance_directive_missing_flag", EXT_DOMAIN, "A", "Q31_35", _o("Q31_35"), "advance directive not in place", "bin", "zero",
            lambda s: s.chk("Q31_35"), windowed=True, note="Q31 describes factors that contributed to the transfer: review before use"),
]


@dataclass
class FieldTag:
    feature: str
    m_tags: Tuple[int, ...]
    anchors: Tuple[str, ...]          # taxonomy node ids in preference order (first one present in the taxonomy variant is used)
    rationale: str


def read_field_map(path: Path) -> Dict[str, FieldTag]:
    out: Dict[str, FieldTag] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            f = (r.get("feature") or "").strip()
            if not f or f.startswith("#"):
                continue
            tags = tuple(M_ORDER.index(t.strip()) for t in (r.get("m_tags") or "").split(";") if t.strip())
            anchors = tuple(a.strip() for a in (r.get("anchor_nodes") or "").split("|") if a.strip())
            out[f] = FieldTag(f, tags, anchors, (r.get("rationale") or "").strip())
    return out


def build_structured_4m(df: pd.DataFrame, t0: pd.Series, structured_set: str = "v11_plus_4m", include_q31: bool = False) -> StructuredBlock:
    """v11 structured block (facility target encoding removed, as in v11-RE) + the 4M extension columns."""
    blk = build_structured(df, t0)
    keep = blk.columns["kind"] != "te"
    cols = blk.columns.loc[keep].reset_index(drop=True)
    X = blk.X[cols["column"].tolist()].copy()
    fill = blk.fill_report[blk.fill_report["column"].isin(cols["column"])].reset_index(drop=True)
    if structured_set == "v11":
        return StructuredBlock(X=X, columns=cols, absent_columns=blk.absent_columns, fill_report=fill)
    if structured_set != "v11_plus_4m":
        raise ValueError(f"structured_set must be v11 or v11_plus_4m, not {structured_set!r}")
    s = Src(df, t0)
    meta, rep = [], []
    for f in EXTENSION + (Q31_EXTENSION if include_q31 else []):
        v = pd.to_numeric(pd.Series(f.fn(s)).reset_index(drop=True), errors="coerce").astype(float)
        X[f.name] = v.to_numpy()
        meta.append(dict(column=f.name, feature=f.name, tier=f.tier, kind="bin", fill="zero", xform="", domain=EXT_DOMAIN))
        rep.append(dict(column=f.name, n_missing=int(v.isna().sum()), share_missing=float(v.isna().mean()), share_nonzero=float((v.fillna(0) != 0).mean())))
    cols = pd.concat([cols, pd.DataFrame(meta)], ignore_index=True)
    fill = pd.concat([fill, pd.DataFrame(rep)], ignore_index=True)
    return StructuredBlock(X=X, columns=cols, absent_columns=sorted(set(blk.absent_columns) | s.absent_cols), fill_report=fill)


def tags_for_columns(names: Sequence[str], colmeta: pd.DataFrame, fmap: Dict[str, FieldTag], tax: Taxonomy) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """For every PREPROCESSED column name (e.g. 'stay_goal_type=1', 'vital_spo2_min__miss') -> (M multi-hot [p, 4], anchor node index or -1, feature).
    Missing-value flags inherit the tags of their column."""
    col2feat = dict(zip(colmeta["column"], colmeta["feature"]))
    idx = tax.index()
    M = np.zeros((len(names), 4), dtype=np.float32)
    A = np.full(len(names), -1, dtype=np.int64)
    feats = []
    for j, nm in enumerate(names):
        base = nm[:-6] if nm.endswith("__miss") else nm
        feat = col2feat.get(base, base.split("=")[0])
        feats.append(feat)
        t = fmap.get(feat)
        if t is None:
            continue
        for m in t.m_tags:
            M[j, m] = 1.0
        for a in t.anchors:
            if a in idx:
                A[j] = idx[a]
                break
        if A[j] < 0 and len(t.m_tags) == 1:
            A[j] = tax.root_of_m(t.m_tags[0])
    return M, A, feats


def check_field_map(fmap: Dict[str, FieldTag], tax: Taxonomy, include_q31: bool) -> List[str]:
    """Problems that should stop a run: unknown features, anchors not in the ORIGINAL taxonomy with no fallback."""
    known = {f.name for f in FEATURES} | {f.name for f in EXTENSION} | {f.name for f in Q31_EXTENSION}
    probs = [f"unknown feature in field map: {k}" for k in fmap if k not in known]
    idx = tax.index()
    for k, t in fmap.items():
        if t.anchors and not any(a in idx for a in t.anchors) and len(t.m_tags) != 1:
            probs.append(f"{k}: none of the anchors {t.anchors} is in taxonomy '{tax.name}' and there is no single M to fall back to")
    return probs
