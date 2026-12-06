"""
Care-team (Mediprocity) messages -> survey transfer events.

Survey residents are the v11 residents (`composite` rule): every event with a Resident ID # is that ID's resident, and a blank-ID event that
v11 matched on facility + name + DOB + sex carries that resident too. So a message linked to a resident reaches ALL of that resident's events,
including the ones whose Resident ID # was blank. v11 scopes IDs within a facility, so one ID can belong to two v11 residents.
Resident level (first rule that gives exactly one v11 resident wins):
  1. id_and_name      message resident_id_number == survey Resident ID # (digits compared, 'RES_000123' == '123') and the name agrees
                      (first + last, any order, middle initials ignored, fuzzy >= 80); several v11 residents with that ID -> the one whose name agrees
     id_only          the message row has no name and the ID is one v11 resident
     id_conflict      the ID matches but the name does not: NOT linked (an ID reused for a different person)
  2. name_exact       no usable ID: exact first + last name, unique among v11 residents (this is how residents with no Resident ID # are reached)
  3. name_fuzzy       unique fuzzy name match (token-sort ratio >= fuzzy_threshold)
Facility (`link_use_facility`, default false) only narrows the candidates when switched on.
Facility compatibility: the message facility (full name or initials, e.g. 'DGS') is compared with initials generated from the survey Q3
label (several variants: all words, without 'and/of/the/at/LLC', acronyms kept whole) and with an optional crosswalk file
(config/facility_crosswalk.csv: survey_q3,message_facility). A crosswalk is also LEARNED from residents linked by ID (majority vote, >= 3
residents) and written to the audit for review.

Event level: a linked message is assigned to the resident's next transfer T0 (Q55) such that
      T0 - window_days <= message date < T0 date          (STRICTLY before the transfer day: same-day messages are dropped)
  and the message is after the previous transfer of that resident. If the message file has a transfer-date column, the event must also lie
  within `transfer_date_tolerance_days` of it.
No names, IDs or DOBs leave this module except as salted hashes in the audit.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from mine4ms11re.survey import clean_str, is_missing

try:
    from rapidfuzz import fuzz as _fuzz

    def _ratio(a: str, b: str) -> float:
        return float(_fuzz.token_sort_ratio(a, b))
except Exception:  # pragma: no cover
    from difflib import SequenceMatcher

    def _ratio(a: str, b: str) -> float:
        a, b = " ".join(sorted(a.split())), " ".join(sorted(b.split()))
        return 100.0 * SequenceMatcher(None, a, b).ratio()

STOP = {"and", "of", "the", "at", "llc", "inc", "co", "a", "an", "&"}
DEFAULT_MSG_COLS = {"id": "resident_id_number", "last": "resident_last_name", "first": "resident_first_name", "full_name": "resident_name",
                    "facility": "nursing_home", "date": "date", "time": "time", "text": "message", "thread": "thread", "msg_id": "mediprocity_id",
                    "transfer_date": "date_of_transfer"}


def norm_id(v) -> str:
    s = str(v or "").strip()
    if s.lower() in {"", "nan", "none", "na", "n/a"}:
        return ""
    d = re.sub(r"\D", "", s)
    return d.lstrip("0") or ("0" if d else re.sub(r"[^a-z0-9]", "", s.lower()))


def norm_name(*parts) -> str:
    toks = []
    for p in parts:
        toks += re.findall(r"[a-z]+", str(p or "").lower())
    toks = [t for t in toks if t not in {"nan", "none"} and len(t) > 1]          # middle initials dropped
    return " ".join(sorted(toks))


def facility_initials(name: str) -> List[str]:
    """'Facility A' -> ['FA', 'FACILITYA', ...]; 'The Facility C at the XYZ' -> ['TFCATXYZ', 'FCXYZ', 'TFCATX', 'FCX', ...]."""
    s = re.sub(r"\(\d+\)\s*$", "", str(name or "")).strip()
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", s)
    if not words:
        return []

    def ini(ws, keep_acr):
        out = ""
        for w in ws:
            out += w.upper() if (keep_acr and w.isupper() and len(w) > 1) else w[0].upper()
        return out

    no_stop = [w for w in words if w.lower() not in STOP]
    v = {ini(words, True), ini(words, False), ini(no_stop, True), ini(no_stop, False), re.sub(r"[^A-Z]", "", s.upper())}
    return sorted(x for x in v if x)


def norm_fac(v: str) -> str:
    return re.sub(r"[^A-Z]", "", str(v or "").upper())


@dataclass
class LinkResult:
    event_messages: List[List[Dict[str, Any]]]       # per survey event: list of {text, dt, hours_before, thread}
    audit: Dict[str, Any] = field(default_factory=dict)
    resident_table: pd.DataFrame = field(default_factory=pd.DataFrame)   # hashed message resident -> step, hashed survey resident
    learned_crosswalk: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def has_messages(self) -> np.ndarray:
        return np.array([len(m) > 0 for m in self.event_messages], dtype=bool)


def _h(x: str, salt: str) -> str:
    return hashlib.sha256((salt + "|" + str(x)).encode()).hexdigest()[:12]


def _read_csv_any_encoding(path: Path) -> pd.DataFrame:
    """Message exports from Excel on Windows are often cp1252 (e.g. byte 0xE9 = 'é'), not UTF-8."""
    last = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc)
            if enc != "utf-8":
                print(f"[messages] read {Path(path).name} with encoding {enc}")
            return df
        except UnicodeDecodeError as e:
            last = e
    raise last


def read_messages(path: Path, cols: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    c = {**DEFAULT_MSG_COLS, **(cols or {})}
    raw = _read_csv_any_encoding(path)
    out = pd.DataFrame(index=raw.index)
    for k, v in c.items():
        out[k] = raw[v] if v in raw.columns else ""
    if not (raw.columns.isin([c["text"]]).any() and raw.columns.isin([c["date"]]).any()):
        raise ValueError(f"message file needs at least the text ({c['text']}) and date ({c['date']}) columns; found {list(raw.columns)[:12]}")
    dt = pd.to_datetime(out["date"].str.strip() + " " + out["time"].replace("", "00:00:00").str.strip(), errors="coerce")
    out["dt"] = dt.fillna(pd.to_datetime(out["date"], errors="coerce"))
    out["tdate"] = pd.to_datetime(out["transfer_date"], errors="coerce") if (out["transfer_date"] != "").any() else pd.NaT
    out["name_key"] = [norm_name(a, b) if (a or b) else norm_name(f) for a, b, f in zip(out["first"], out["last"], out["full_name"])]
    out["id_key"] = out["id"].map(norm_id)
    out["fac_key"] = out["facility"].map(norm_fac)
    out["text"] = out["text"].astype(str).str.strip()
    return out.loc[(out["text"] != "") & out["dt"].notna()].reset_index(drop=True)


def link_messages(msgs: pd.DataFrame, survey_df: pd.DataFrame, resident: np.ndarray, t0: pd.Series, window_days: int = 7,
                  fuzzy_threshold: float = 92.0, crosswalk: Optional[pd.DataFrame] = None, transfer_date_tolerance_days: int = 2,
                  salt: str = "mine4ms", use_facility: bool = False) -> LinkResult:
    n = len(survey_df)
    resident = np.asarray(resident).astype(str)
    t0d = pd.to_datetime(t0).dt.normalize().reset_index(drop=True)
    sid = survey_df["Resident ID #"].map(norm_id).to_numpy() if "Resident ID #" in survey_df.columns else np.array([""] * n)
    sname = np.array([norm_name(a, b) for a, b in zip(survey_df.get("firstname", pd.Series([""] * n)), survey_df.get("lastname", pd.Series([""] * n)))])
    sfac = clean_str(survey_df["Q3"]).to_numpy() if "Q3" in survey_df.columns else np.array([""] * n)
    fac_variants = {f: set(facility_initials(f)) for f in set(sfac)}
    xw: Dict[str, set] = {}
    if crosswalk is not None and len(crosswalk):
        for a, b in zip(crosswalk["survey_q3"].astype(str), crosswalk["message_facility"].astype(str)):
            xw.setdefault(a.strip(), set()).add(norm_fac(b))

    # survey resident -> its events, raw ids, names, facilities
    res_events: Dict[str, List[int]] = {}
    for i, r in enumerate(resident):
        res_events.setdefault(r, []).append(i)
    by_id: Dict[str, set] = {}
    for i, k in enumerate(sid):
        if k:
            by_id.setdefault(k, set()).add(resident[i])
    by_name: Dict[str, set] = {}
    for i, k in enumerate(sname):
        if k:
            by_name.setdefault(k, set()).add(resident[i])

    def fac_ok(r: str, mfac: str, learned: Dict[str, set]) -> bool:
        if not mfac:
            return True                                      # message file without facility: cannot disagree
        for i in res_events[r]:
            f = sfac[i]
            if mfac in fac_variants.get(f, set()) or mfac in xw.get(f, set()) or mfac in learned.get(f, set()):
                return True
        return False

    def name_ok(r: str, mname: str) -> bool:
        return bool(mname) and max(_ratio(mname, sname[i]) for i in res_events[r]) >= 80.0

    # pass 1 (IDs only) -> learned crosswalk survey Q3 -> message facility
    keys = msgs.groupby(["id_key", "name_key", "fac_key"], sort=False).size().reset_index()[["id_key", "name_key", "fac_key"]]
    votes: Dict[Tuple[str, str], set] = {}
    for _, k in keys.iterrows():
        cand = by_id.get(k["id_key"], set()) if k["id_key"] else set()
        if len(cand) == 1 and k["fac_key"]:
            r = next(iter(cand))
            if name_ok(r, k["name_key"]):
                for i in res_events[r]:
                    votes.setdefault((sfac[i], k["fac_key"]), set()).add(r)
    learned: Dict[str, set] = {}
    lw = []
    for (f, m), rs in votes.items():
        lw.append(dict(survey_q3=f, message_facility=m, n_residents=len(rs)))
        if len(rs) >= 3:
            learned.setdefault(f, set()).add(m)
    learned_df = pd.DataFrame(lw, columns=["survey_q3", "message_facility", "n_residents"]).sort_values("n_residents", ascending=False) if lw else pd.DataFrame(
        columns=["survey_q3", "message_facility", "n_residents"])

    # pass 2: resolve every message resident key onto a v11 resident (sv.groups: ID-bearing events + blank-ID events v11 attached to them)
    link: Dict[Tuple[str, str, str], Tuple[Optional[str], str]] = {}
    for _, k in keys.iterrows():
        idk, nk, fk = k["id_key"], k["name_key"], k["fac_key"]
        step, target = "unmatched", None
        cand = sorted(by_id.get(idk, set())) if idk else []
        if cand:
            named = [r for r in cand if name_ok(r, nk)]
            if len(named) == 1:
                step, target = "id_and_name", named[0]
            elif len(named) > 1:
                fac = [r for r in named if use_facility and fk and fac_ok(r, fk, learned)]
                step, target = ("id_name_facility", fac[0]) if len(fac) == 1 else ("id_ambiguous", None)
            elif not nk:                                        # message row has no name: the ID alone, if it is one v11 resident
                step, target = ("id_only", cand[0]) if len(cand) == 1 else ("id_ambiguous", None)
            elif use_facility and fk:
                fac = [r for r in cand if fac_ok(r, fk, learned)]
                step, target = ("id_and_facility_name_differs", fac[0]) if len(fac) == 1 else ("id_conflict", None)
            else:
                step = "id_conflict"                            # same ID, different person: never linked
        if target is None and step not in ("id_conflict", "id_ambiguous") and nk:
            pool = [r for r in res_events if (not use_facility) or fac_ok(r, fk, learned)]
            exact = [r for r in by_name.get(nk, set()) if r in set(pool)]
            if len(exact) == 1:
                step, target = "name_exact", exact[0]
            elif len(exact) > 1:
                step = "name_ambiguous"
            else:
                scored = sorted(((max(_ratio(nk, sname[i]) for i in res_events[r]), r) for r in pool), reverse=True)
                if scored and scored[0][0] >= fuzzy_threshold and (len(scored) == 1 or scored[1][0] < fuzzy_threshold):
                    step, target = "name_fuzzy", scored[0][1]
        link[(idk, nk, fk)] = (target, step)

    # event assignment
    ev_msgs: List[List[Dict[str, Any]]] = [[] for _ in range(n)]
    counts = {"same_or_after_t0_day": 0, "before_window": 0, "after_previous_transfer_check_failed": 0, "transfer_date_mismatch": 0, "assigned": 0}
    for (idk, nk, fk), g in msgs.groupby(["id_key", "name_key", "fac_key"], sort=False):
        target, _ = link[(idk, nk, fk)]
        if target is None:
            continue
        evs = sorted(res_events[target], key=lambda i: (t0d[i] if pd.notna(t0d[i]) else pd.Timestamp.max))
        for _, m in g.iterrows():
            d = m["dt"].normalize()
            nxt = [i for i in evs if pd.notna(t0d[i]) and d < t0d[i]]
            if not nxt:
                counts["same_or_after_t0_day"] += 1
                continue
            e = nxt[0]
            prev = [t0d[i] for i in evs if pd.notna(t0d[i]) and t0d[i] < t0d[e]]
            if prev and d < max(prev):
                counts["after_previous_transfer_check_failed"] += 1
                continue
            if d < t0d[e] - pd.Timedelta(days=window_days):
                counts["before_window"] += 1
                continue
            if pd.notna(m["tdate"]) and abs((m["tdate"].normalize() - t0d[e]).days) > transfer_date_tolerance_days:
                counts["transfer_date_mismatch"] += 1
                continue
            ev_msgs[e].append({"text": m["text"], "dt": m["dt"], "hours_before": float((t0d[e] - m["dt"]).total_seconds() / 3600.0),
                               "thread": m["thread"]})
            counts["assigned"] += 1
    for lst in ev_msgs:
        lst.sort(key=lambda x: x["dt"])

    steps = pd.Series([v[1] for v in link.values()]).value_counts().to_dict()
    rt = pd.DataFrame([dict(message_resident=_h(f"{a}|{b}|{c}", salt), step=s, survey_resident=_h(t, salt) if t else "")
                       for (a, b, c), (t, s) in link.items()])
    has = np.array([len(x) > 0 for x in ev_msgs])
    audit = {"n_messages": int(len(msgs)), "n_message_residents": int(len(keys)), "resident_link_steps": {k: int(v) for k, v in steps.items()},
             "message_assignment": counts, "window_days": int(window_days), "cutoff": "message date strictly before the T0 (transfer) day",
             "n_events": int(n), "n_events_with_messages": int(has.sum()), "share_events_with_messages": float(has.mean()) if n else 0.0,
             "n_residents_with_messages": int(len({resident[i] for i in np.where(has)[0]})),
             "messages_per_linked_event_median": float(np.median([len(x) for x in ev_msgs if x])) if has.any() else 0.0,
             "learned_crosswalk_pairs_used": int(sum(len(v) for v in learned.values())), "facility_used_in_linkage": bool(use_facility),
             "survey_residents_v11": int(len(res_events)),
             "survey_residents_with_any_resident_id": int(sum(1 for r, ev in res_events.items() if any(sid[i] for i in ev))),
             "survey_residents_linked": int(len({t for t, _ in link.values() if t})),
             "linked_residents_without_resident_id": int(len({t for t, _ in link.values() if t and not any(sid[i] for i in res_events[t])})),
             "message_ids_found_in_survey": int(len({k for k in keys["id_key"] if k and k in by_id})),
             "message_ids_total": int(len({k for k in keys["id_key"] if k}))}
    return LinkResult(ev_msgs, audit, rt, learned_df)
