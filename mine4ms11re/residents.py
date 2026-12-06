"""
Resident identity: who is the same person?

A resident can appear in several transfer events, possibly under different ID numbers (IDs are often assigned by the
facility) or with the ID missing. The export also carries `firstname`, `lastname`, the date of birth (Q6.1_1..Q6.3_1),
`Sex.of.Resident` and the facility (Q3). This module links events into residents with those fields.

Rules (`rule=`):
  id        legacy: 'Resident ID #' only; Q4_5 is not used; events without an ID are one-event residents
  name_dob  same normalised last name + first name + date of birth
  composite (DEFAULT) hierarchy: (1) an event with an ID is that ID's resident; (2) an event without an ID is matched on facility + name + DOB
            + sex to the ID-bearing events and takes their ID if exactly one ID matches; (3) otherwise it is a new resident (same facility+name+DOB+sex
            share one). A reused ID is NOT split by name; an ambiguous or unmatched blank-ID event is never forced onto an ID.
  bridge    port of the v6 pipeline: ID column with the most values, blanks filled row by row from subject_id, name+middle initial,
            a name pair that maps to exactly one ID, the other ID columns, then first+last name; leftovers are one-event residents.
            Never merges two different IDs and does not use DOB.
  union     (alternative) two events are the same resident if they share an ID key OR a name+DOB key (transitive closure)

`id_scope="facility"` (default) treats an ID as unique only inside its facility, because facility-assigned IDs can collide
across sites; `"global"` treats the ID as unique everywhere. The audit reports the count under each choice so the effect
is visible.

Privacy: names and dates of birth are used in memory only. The audit contains counts and hashed cluster labels, never names.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PLACEHOLDER_MIN_NAMES = 5      # an ID carried by this many different people (distinct last+first names) is a placeholder, not an identifier
RULES = ("id", "name_dob", "union", "bridge", "composite")
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "mr", "mrs", "ms", "dr"}


def norm_name(v) -> str:
    """lower case, accents removed, punctuation dropped, suffixes and titles removed, single spaces."""
    s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z\s]", " ", s.lower())
    toks = [t for t in s.split() if t not in SUFFIXES]
    return " ".join(toks)


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _cluster(n: int, key_lists: List[List[Optional[str]]]) -> np.ndarray:
    """Events sharing any non-empty key are joined; returns an int cluster label per event."""
    uf = _UF(n)
    for keys in key_lists:
        first: Dict[str, int] = {}
        for i, k in enumerate(keys):
            if not k:
                continue
            if k in first:
                uf.union(first[k], i)
            else:
                first[k] = i
    roots = np.array([uf.find(i) for i in range(n)])
    return roots


def build_keys(ids: pd.Series, first: Optional[pd.Series], last: Optional[pd.Series], dob: Optional[pd.Series],
               facility: Optional[pd.Series], id_scope: str = "facility") -> Tuple[List[Optional[str]], List[Optional[str]]]:
    """(id_key, name_dob_key) per event; None where the key cannot be formed."""
    n = len(ids)
    fac = facility.astype(str).str.strip().str.lower().tolist() if facility is not None else [""] * n
    id_key: List[Optional[str]] = []
    for i, v in enumerate(ids.tolist()):
        if not v:
            id_key.append(None)
        else:
            id_key.append(f"{fac[i]}|{v}" if id_scope == "facility" else str(v))
    nd_key: List[Optional[str]] = [None] * n
    if first is not None and last is not None and dob is not None:
        f = first.map(norm_name).tolist()
        l = last.map(norm_name).tolist()
        d = pd.to_datetime(dob, errors="coerce")
        for i in range(n):
            if f[i] and l[i] and pd.notna(d.iloc[i]):
                nd_key[i] = f"{l[i]}|{f[i]}|{d.iloc[i].date().isoformat()}"
    return id_key, nd_key


def _tok(v) -> str:
    """v6 name token: letters only, upper case."""
    s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    return re.sub(r"[^A-Za-z]", "", s).upper()


def _idn(v) -> str:
    """v6 ID normalisation: trim, drop trailing .0, upper case, strip leading zeros of numeric IDs."""
    s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
    if s.lower() in ("", "nan", "none", "nat", "null", ".", "<na>", "na", "n/a"):
        return ""
    s = re.sub(r"\.0+$", "", s).upper()
    return str(int(s)) if s.isdigit() else s


def bridge_v6(id_cols: Dict[str, pd.Series], first: Optional[pd.Series], last: Optional[pd.Series],
              middle: Optional[pd.Series] = None, subject: Optional[pd.Series] = None,
                      resident_id_cols: Optional[List[pd.Series]] = None) -> Tuple[np.ndarray, Dict[str, int]]:
    """Port of v6 `resolve_cohort_timestamps_and_residents` (resident part, without the Mediprocity file)."""
    cols = {k: v.map(_idn) for k, v in id_cols.items()}
    n = len(next(iter(cols.values()))) if cols else (len(first) if first is not None else 0)
    order = sorted(cols, key=lambda c: (-int((cols[c] != "").sum()), list(cols).index(c)))
    idx = range(n)
    fn = first.map(_tok).tolist() if first is not None else [""] * n
    ln = last.map(_tok).tolist() if last is not None else [""] * n
    mi = [m[:1] for m in middle.map(_tok).tolist()] if middle is not None else [""] * n
    subj = subject.map(_idn).tolist() if subject is not None else [""] * n
    for i in idx:                                         # first/last name from "First_Last" subject ids
        if (not fn[i] or not ln[i]) and "_" in subj[i]:
            parts = [_tok(p) for p in subj[i].split("_") if p]
            if len(parts) >= 2:
                fn[i] = fn[i] or parts[0]
                ln[i] = ln[i] or parts[-1]
    pair = [f"{fn[i]}_{ln[i]}" if fn[i] and ln[i] else "" for i in idx]
    pmi = [f"{fn[i]}_{mi[i]}_{ln[i]}" if fn[i] and mi[i] and ln[i] else "" for i in idx]
    out = cols[order[0]].tolist() if order else [""] * n
    src = ["primary" if o else "" for o in out]
    s2id: Dict[str, str] = {}
    mi2id: Dict[str, str] = {}
    pair2ids: Dict[str, set] = {}
    for i in idx:
        if out[i]:
            if subj[i] and subj[i] != out[i]:
                s2id[subj[i]] = out[i]
            if pmi[i]:
                mi2id[pmi[i]] = out[i]
            if pair[i]:
                pair2ids.setdefault(pair[i], set()).add(out[i])
    for i in idx:
        if out[i]:
            continue
        if subj[i] in s2id:
            out[i], src[i] = s2id[subj[i]], "subject_id"
        elif pmi[i] and pmi[i] in mi2id:
            out[i], src[i] = mi2id[pmi[i]], "name+MI"
        elif pair[i] and len(pair2ids.get(pair[i], ())) == 1:
            out[i], src[i] = next(iter(pair2ids[pair[i]])), "name"
    for c in order[1:]:
        for i in idx:
            if not out[i] and cols[c].iloc[i]:
                out[i], src[i] = cols[c].iloc[i], c
    for i in idx:
        if not out[i] and pair[i]:
            out[i], src[i] = pair[i], "first+last"
    for i in idx:
        if not out[i]:
            out[i], src[i] = f"__nokey_{i}", "none"
    from collections import Counter
    return np.array(out, dtype=object), dict(Counter(src))


def composite_keys(ids: pd.Series, first: Optional[pd.Series], last: Optional[pd.Series], dob: Optional[pd.Series],
                   facility: Optional[pd.Series], sex: Optional[pd.Series] = None) -> Tuple[List[Optional[str]], Dict[str, int]]:
    """Hierarchical identity.
    0. An ID carried by PLACEHOLDER_MIN_NAMES or more different last+first names is a placeholder (e.g. 0, 999, NA): it identifies nobody,
       and its events are handled as if the ID were blank (steps 2-3).
    1. An event with an ID is that ID's resident (IDs are matched across facilities, as in v6).
    2. An event without an ID is matched on facility + last + first + DOB (+ sex when both sides record it) to the events that have an ID:
       exactly one matching ID -> it is that resident; several different IDs -> ambiguous, not forced; none -> no match.
    3. Unmatched ID-less events with the same facility + name + DOB (+ sex) are one new resident; otherwise each is its own resident.
    """
    cols_in = ids if isinstance(ids, (list, tuple)) else [ids]      # resident-ID columns in priority order (NOT survey/response IDs)
    n = len(cols_in[0])
    fac = facility.astype(str).str.strip().str.lower().tolist() if facility is not None else [""] * n
    id_cols = [[_idn(v) for v in c.tolist()] for c in cols_in]
    ln = [_tok(v) for v in last.tolist()] if last is not None else [""] * n
    fn = [_tok(v) for v in first.tolist()] if first is not None else [""] * n
    d = pd.to_datetime(dob, errors="coerce") if dob is not None else pd.Series(pd.NaT, index=range(n))
    ds = [x.date().isoformat() if pd.notna(x) else "" for x in d.tolist()]
    sx = [(str(v).strip().upper()[:1] if v is not None and str(v).strip().lower() not in ("", "nan", "none", "nat", "<na>") else "")
          for v in (sex.tolist() if sex is not None else [None] * n)]
    nd = [f"{fac[i]}|{ln[i]}|{fn[i]}|{ds[i]}" if (ln[i] and fn[i] and ds[i]) else "" for i in range(n)]
    # primary ID column (Resident ID #) is authoritative; any further column passed in is a fallback used only if its value is a verified primary ID (none is used in the study export)
    prim = id_cols[0]
    names_per_id: Dict[str, set] = {}
    for i in range(n):
        if prim[i] and ln[i] and fn[i]:
            names_per_id.setdefault(prim[i], set()).add((ln[i], fn[i]))
    ph = {k for k, v in names_per_id.items() if len(v) >= PLACEHOLDER_MIN_NAMES}
    n_ph_ids, n_ph_events = len(ph), sum(1 for v in prim if v in ph)
    idn = ["" if v in ph else v for v in prim]
    valid_ids = {v for v in idn if v}
    fallbacks = [[("" if v in ph else v) for v in c] for c in id_cols[1:]]
    n_disagree = sum(1 for i in range(n) if idn[i] and any(f[i] and f[i] != idn[i] for f in fallbacks))
    holders: Dict[str, Dict[str, set]] = {}                 # nd key -> id -> sexes seen with that id
    for i in range(n):
        if idn[i] and nd[i]:
            holders.setdefault(nd[i], {}).setdefault(idn[i], set()).add(sx[i])
    st = {"placeholder_ids_dropped": n_ph_ids, "events_under_placeholder_ids": n_ph_events, "rows_where_fallback_id_differs_from_primary": n_disagree, "fallback_id_verified_used": 0, "fallback_id_unverified_ignored": 0, "fallback_id_disagrees_with_name_match": 0, "id_columns_used": len(cols_in), "events_with_id": 0, "no_id_matched_to_existing_id": 0, "no_id_ambiguous_several_ids": 0, "no_id_new_resident_events": 0,
          "no_key": 0, "name_dob_with_more_than_one_id": sum(1 for v in holders.values() if len(v) > 1), "groups_split_by_sex": 0}
    keys: List[Optional[str]] = [None] * n
    pending: Dict[str, List[int]] = {}
    for i in range(n):
        if idn[i]:
            keys[i] = f"id|{idn[i]}"
            st["events_with_id"] += 1
            continue
        if not nd[i]:
            fb0 = next((f[i] for f in fallbacks if f[i]), "")
            if fb0 and fb0 in valid_ids:
                keys[i] = f"id|{fb0}"
                st["fallback_id_verified_used"] += 1
            else:
                st["no_key"] += 1
            continue
        cand = [k for k, sexes in holders.get(nd[i], {}).items() if (not sx[i]) or (not (sexes - {""})) or (sx[i] in sexes)]
        fb = next((f[i] for f in fallbacks if f[i]), "")
        if fb and fb in valid_ids:                              # fallback ID that exists as a real Resident ID #: verified
            if len(cand) == 1 and cand[0] != fb:
                st["fallback_id_disagrees_with_name_match"] += 1    # name+DOB+sex+facility wins over a typo-prone fallback
                keys[i] = f"id|{cand[0]}"
            else:
                keys[i] = f"id|{fb}"
                st["fallback_id_verified_used"] += 1
            continue
        if fb:
            st["fallback_id_unverified_ignored"] += 1
        if len(cand) == 1:
            keys[i] = f"id|{cand[0]}"
            st["no_id_matched_to_existing_id"] += 1
        else:
            if len(cand) > 1:
                st["no_id_ambiguous_several_ids"] += 1
            st["no_id_new_resident_events"] += 1
            pending.setdefault(nd[i], []).append(i)
    for k, mem in pending.items():                             # new residents: same facility+name+DOB, split by recorded sex
        vals = [sx[i] for i in mem if sx[i]]
        top = max(set(vals), key=vals.count) if vals else ""
        if len(set(vals)) > 1:
            st["groups_split_by_sex"] += 1
        for i in mem:
            keys[i] = f"nm|{k}|{sx[i] or top}"
    return keys, st


def id_collision_profile(ids: pd.Series, first, last, dob, top: int = 10) -> Dict[str, object]:
    """How many raw IDs are shared by more than one name+DOB (placeholder / reused IDs). Counts only, no ID values."""
    n = len(ids)
    ln = [_tok(v) for v in last.tolist()] if last is not None else [""] * n
    fn = [_tok(v) for v in first.tolist()] if first is not None else [""] * n
    d = pd.to_datetime(dob, errors="coerce") if dob is not None else pd.Series(pd.NaT, index=range(n))
    ds = [x.date().isoformat() if pd.notna(x) else "" for x in d.tolist()]
    per: Dict[str, set] = {}
    ev: Dict[str, int] = {}
    for i, v in enumerate(ids.tolist()):
        v = _idn(v)
        if v and ln[i] and fn[i] and ds[i]:
            per.setdefault(v, set()).add((ln[i], fn[i], ds[i]))
            ev[v] = ev.get(v, 0) + 1
    multi = sorted(((len(per[k]), ev[k]) for k in per if len(per[k]) > 1), reverse=True)
    return {"ids_with_name_dob": len(per), "ids_shared_by_more_than_one_name_dob": len(multi),
            "events_under_shared_ids": int(sum(e for _, e in multi)),
            "top_shared_ids_(distinct_people, events)": multi[:top]}


def _label(root: int, members: np.ndarray) -> str:
    return "R" + hashlib.sha1(str(int(root)).encode()).hexdigest()[:10]


def resolve_residents(ids: pd.Series, first: Optional[pd.Series], last: Optional[pd.Series], dob: Optional[pd.Series],
                      facility: Optional[pd.Series], rule: str = "composite", id_scope: str = "facility",
                      sex: Optional[pd.Series] = None, extra_ids: Optional[Dict[str, pd.Series]] = None,
                      middle: Optional[pd.Series] = None, subject: Optional[pd.Series] = None,
                      resident_id_cols: Optional[List[pd.Series]] = None) -> Tuple[np.ndarray, Dict[str, object]]:
    """Resident label per event plus an audit dict (counts only, no names)."""
    if rule not in RULES:
        raise ValueError(f"resident rule must be one of {RULES}, got {rule!r}")
    n = len(ids)
    id_key, nd_key = build_keys(ids, first, last, dob, facility, id_scope)
    id_key_g, _ = build_keys(ids, first, last, dob, facility, "global")

    def count(keys_used: List[List[Optional[str]]]) -> int:
        roots = _cluster(n, keys_used)
        # events with no key at all are their own resident
        nokey = np.array([all(not kl[i] for kl in keys_used) for i in range(n)]) if keys_used else np.ones(n, bool)
        return int(len(set(roots[~nokey])) + nokey.sum())

    extra_keys: List[List[Optional[str]]] = []
    fac_l = facility.astype(str).str.strip().str.lower().tolist() if facility is not None else [""] * n
    for c, ser in (extra_ids or {}).items():
        norm = ser.map(_idn).tolist()
        extra_keys.append([(f"{fac_l[i]}|{v}" if id_scope == "facility" else v) if v else None for i, v in enumerate(norm)])
    bridged, bridge_src = bridge_v6({**{"_ids": ids.map(_idn)}, **(extra_ids or {})}, first, last, middle, subject)
    bridge_key = [None if b.startswith("__nokey_") else b for b in bridged.tolist()]
    comp_key, comp_stats = composite_keys(resident_id_cols if resident_id_cols else ids, first, last, dob, facility, sex)
    counts = {
        "composite": count([comp_key]),
        "bridge_v6": count([bridge_key]),
        "union_all_id_columns": count([id_key, *extra_keys, nd_key]),
        "id_facility_scoped": count([id_key]),
        "id_global": count([id_key_g]),
        "name_dob": count([nd_key]),
        "union_facility_scoped": count([id_key, nd_key]),
        "union_global": count([id_key_g, nd_key]),
    }

    keys = {"id": [id_key], "name_dob": [nd_key], "union": [id_key, *extra_keys, nd_key], "bridge": [bridge_key], "composite": [comp_key]}[rule]
    roots = _cluster(n, keys)
    nokey = np.array([all(not kl[i] for kl in keys) for i in range(n)])
    labels = np.array([("__nokey_%d" % i) if nokey[i] else _label(roots[i], roots) for i in range(n)], dtype=object)

    # audit: conflicts inside the chosen clusters (kept to counts)
    df = pd.DataFrame({"res": labels, "fac": (facility.astype(str).str.strip().str.lower().to_numpy() if facility is not None else [""] * n)})
    if dob is not None:
        df["dob"] = pd.to_datetime(dob, errors="coerce").dt.date.astype(str).to_numpy()
    if first is not None and last is not None:
        df["name"] = (last.map(norm_name) + "|" + first.map(norm_name)).to_numpy()
    if sex is not None:
        df["sex"] = sex.astype(str).str.strip().str.upper().str[:1].to_numpy()
    g = df.groupby("res")
    conflicts: Dict[str, int] = {}
    for col in ("dob", "name", "sex"):
        if col in df.columns:
            valid = df[df[col].astype(str).str.lower().isin(["", "nan", "nat", "none", "<na>"]) == False]
            conflicts[f"clusters_with_more_than_one_{col}"] = int((valid.groupby("res")[col].nunique() > 1).sum())
    size = g.size()
    movers = int((g["fac"].nunique() > 1).sum())
    audit = {
        "rule": rule, "id_scope": id_scope, "n_events": int(n), "n_residents": int(len(size)),
        "n_residents_by_rule": counts,
        "bridge_v6_fill_sources": bridge_src,
        "composite_key_sources": comp_stats,
        "id_collisions": id_collision_profile(ids, first, last, dob),
        "id_columns_used": ["primary"] + list((extra_ids or {}).keys()),
        "events_with_id": int(sum(1 for k in id_key if k)),
        "events_with_name_and_dob": int(sum(1 for k in nd_key if k)),
        "events_with_no_linking_key": int(nokey.sum()),
        "residents_with_repeat_events": int((size > 1).sum()),
        "max_events_per_resident": int(size.max()) if len(size) else 0,
        "residents_seen_in_more_than_one_facility": movers,
        **conflicts,
        "fields_available": {"id": bool(any(id_key)), "firstname": first is not None, "lastname": last is not None,
                             "dob": dob is not None and bool(pd.to_datetime(dob, errors="coerce").notna().any()),
                             "facility": facility is not None},
    }
    return labels, audit
