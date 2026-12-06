"""Phrase-prevalence check for candidate PROCESS indicators (insistence on transfer, provider access, delay, capability limits ...).

Cheap, no LLM: regex flags per note -> how often does each phrase group occur, and does the avoidable rate differ between flagged and
unflagged notes?  Use it BEFORE deciding to extract a new indicator with an LLM.  Exploratory; events from one resident are not independent."""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from .metrics import auroc

_ACTOR = r"(famil\w*|daughter|son|wife|husband|spouse|sister|brother|poa|power of attorney|guardian|resident|patient|pt|res)"
_REQ = r"(insist\w*|demand\w*|request\w*|want(?:s|ed)?|ask(?:s|ed)?|prefer\w*|adamant|wish\w*)"
_SEND = r"(hospital|er|ed|emergency|sent out|send(?:ing)? (?:him|her|out)|transfer\w*|ambulance|911)"
_CLIN = r"(md|m\.d\.|doctor|dr\.?|physician|provider|np|aprn|pa|nurse practitioner)"

PHRASE_GROUPS: Dict[str, str] = {
    "insist_family_resident": rf"\b{_ACTOR}\b[^.\n]{{0,60}}\b{_REQ}\b[^.\n]{{0,60}}\b{_SEND}\b|\binsist\w*\b",
    "insist_clinician": rf"\b{_CLIN}\b[^.\n]{{0,40}}\b(order\w*|want\w*|request\w*|direct\w*|advis\w*|recommend\w*|decid\w*)\b[^.\n]{{0,40}}\b{_SEND}\b",
    "provider_unavailable": r"unable to reach|could ?n[o']t reach|couldn'?t get (a )?hold|no (answer|response|call ?back|return call)|waiting (for|on) (a )?(call ?back|return call|response|order)|\bon[- ]call\b|covering (md|physician|provider|doctor)|(md|physician|provider|np|doctor) (is |was )?(not|n't) (available|on[- ]?site|in the (building|facility))|after[- ]hours|off[- ]hours|weekend|holiday",
    "delayed_recognition": r"last seen (normal|well|at baseline)|found (him|her|resident|patient|res)\b|noticed (that )?(he|she|resident|res|patient)|hours ago|days ago|for the (past|last) (few |several |\d+ )?(hours|days)|since (yesterday|last night|this morning|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|ongoing for|worsen\w* over",
    "onsite_capability_limit": r"(unable|cannot|can'?t|could not|not able|no way) to (obtain|draw|get|start|do|perform|complete)[^.\n]{0,30}(lab|blood|x-?ray|imaging|\biv\b|line|stat)|\bno (iv|lab|x-?ray|labs)\b|short[- ]?staff\w*|under[- ]?staffed|(lab|x-?ray|mobile x-?ray) (not|unavailable|cannot|won'?t|will not)|\biv (access )?(difficult|unable|failed|not able)",
    "recent_admission": r"recent(ly)? (admit\w*|hospital\w*|discharg\w*|readmi\w*)|readmi\w*|just (returned|came back|admitted)|new admission|admitted (on|from|yesterday|last|within)|return(ed)? from (the )?hospital|within (24|48) hours of admission",
    "staff_concern_ref": r"not (acting|looking|himself|herself)|doesn'?t (look|seem|appear) (right|well)|something (is |was )?(off|wrong)|\bconcern\w*|\bworr\w*|gut feeling|\bnot right\b",
}
_COMPILED = {k: re.compile(v, re.I) for k, v in PHRASE_GROUPS.items()}


def flag(text: str, group: str) -> bool:
    return bool(text) and _COMPILED[group].search(text) is not None


def flag_matrix(texts: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({g: [flag(t, g) for t in texts] for g in PHRASE_GROUPS})


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def prevalence_table(texts_by_corpus: Dict[str, Sequence[str]], y: np.ndarray, min_share: float = 0.03, min_diff: float = 0.05) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    views = dict(texts_by_corpus)
    n = len(y)
    views["ANY_CORPUS"] = [" \n ".join(v[i] for v in texts_by_corpus.values() if v[i]) for i in range(n)]
    rows = []
    for corpus, texts in views.items():
        F = flag_matrix(texts)
        present = np.array([bool(t) for t in texts])
        for g in PHRASE_GROUPS:
            f = F[g].to_numpy()
            nf = int(f.sum())
            a = int((f & (y == 1)).sum())
            b = nf - a
            c = int((~f & (y == 1)).sum())
            d = int((~f).sum()) - c
            p = fisher_exact([[a, b], [c, d]])[1] if nf and (~f).sum() else np.nan
            pf = a / nf if nf else np.nan
            pn = c / max(int((~f).sum()), 1)
            rows.append({"corpus": corpus, "group": g, "n_notes": int(present.sum()), "n_flagged": nf, "share_flagged": nf / n,
                         "avoidable_if_flagged": pf, "avoidable_if_not": pn, "diff": pf - pn if nf else np.nan,
                         "AUROC_flag_alone": auroc(y, f.astype(float)) if 0 < nf < n else np.nan, "p_fisher": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p_fisher.fillna(1.0).to_numpy())
    df["candidate"] = (df.share_flagged >= min_share) & (df["diff"].abs() >= min_diff) & (df.p_holm < 0.05)
    return df.sort_values(["corpus", "p_fisher"]).reset_index(drop=True)


def sample_matches(texts_by_corpus: Dict[str, Sequence[str]], y: np.ndarray, per_group: int = 15, width: int = 70, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows = []
    for g, rx in _COMPILED.items():
        hits: List[Tuple[str, int, str]] = []
        for corpus, texts in texts_by_corpus.items():
            for i, t in enumerate(texts):
                m = rx.search(t) if t else None
                if m:
                    hits.append((corpus, i, t[max(0, m.start() - width): m.end() + width].replace("\n", " ")))
        for j in rng.permutation(len(hits))[:per_group]:
            corpus, i, s = hits[j]
            rows.append({"group": g, "corpus": corpus, "event_idx": i, "avoidable": int(y[i]), "context": s})
    return pd.DataFrame(rows)
