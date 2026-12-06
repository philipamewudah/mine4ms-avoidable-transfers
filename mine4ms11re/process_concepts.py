"""PROCESS concepts: how the transfer decision came about, as opposed to the clinical state (which the structured data, TF-IDF and the 4Ms cover).

Same machinery as the 4M concepts - prototype phrases embedded with the SAME encoder as the notes - but scored at SENTENCE level: a note's
score for a concept is the maximum cosine similarity of any of its sentences to the concept anchor (a note either contains the thing or not;
averaging over a whole note would dilute it).

Concepts were chosen from the root-cause-analysis literature on avoidable transfers (clinician / resident-family insistence, provider access,
delay in recognition, on-site capability limits, recent admission, staff concern) and screened with `scripts/phrase_prevalence.py`
(only insistence by family/resident and provider unavailability showed a label difference; the others stay in the bank and are reported by the
drop-one ablation rather than dropped by hand).  The embedding mean used for centring is computed over ALL sentences and uses no labels.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from .audit import split_sentences
from .encoders import EmbeddingStore

PROCESS_BANK: List[Dict[str, Any]] = [
    {"signal_id": "pr_insist_family_resident", "name": "Family or resident insists on transfer",
     "description": "Family member, POA or resident requests, demands or insists on being sent to the hospital.",
     "prototypes": ["family insisted resident be sent to the hospital", "daughter demanded transfer to the ER", "resident requests to go to the hospital",
                    "POA wants her sent out", "family adamant about hospital transfer"]},
    {"signal_id": "pr_insist_clinician", "name": "Clinician directs transfer",
     "description": "Physician or provider orders or recommends sending the resident out.",
     "prototypes": ["MD ordered transfer to the emergency room", "provider advised sending resident to the hospital", "NP gave order to send out",
                    "doctor wants resident evaluated at the ER"]},
    {"signal_id": "pr_provider_unavailable", "name": "Provider not reachable or not on site",
     "description": "Provider could not be reached, call back delayed, covering provider, after hours or weekend.",
     "prototypes": ["unable to reach the physician", "no call back from the provider", "waiting for a return call from the doctor",
                    "covering physician on call", "after hours, provider not in the building"]},
    {"signal_id": "pr_delayed_recognition", "name": "Change noticed late",
     "description": "Change in condition found after hours or days; last seen normal long before.",
     "prototypes": ["last seen normal several hours ago", "symptoms have been present for the past few days", "found resident this morning in this state",
                    "has been worsening since yesterday"]},
    {"signal_id": "pr_onsite_capability_limit", "name": "Facility cannot do the work-up or treatment",
     "description": "Labs, imaging or IV access could not be obtained on site; short staffing limits what can be done.",
     "prototypes": ["unable to obtain stat labs at the facility", "no IV access, unable to start IV", "mobile x-ray not available",
                    "short staffed, cannot monitor closely"]},
    {"signal_id": "pr_recent_admission", "name": "Recent hospital stay",
     "description": "Recently admitted, discharged or readmitted.",
     "prototypes": ["recently returned from the hospital", "readmission within days of discharge", "new admission to the facility",
                    "discharged from hospital last week"]},
    {"signal_id": "pr_staff_concern", "name": "Staff concern about the resident",
     "description": "Nurse voices concern that the resident is not acting like themselves or something is wrong.",
     "prototypes": ["nurse concerned, resident not acting like herself", "something is not right with him", "does not look well",
                    "staff worried about resident"]},
]
PROCESS_IDS = [s["signal_id"] for s in PROCESS_BANK]
K_PROCESS = len(PROCESS_BANK)
MAX_SENTENCES = 60


def process_anchor_embeddings(store: EmbeddingStore) -> Dict[str, Any]:
    lists = [[f"{s['name']}. {s['description']}"] + list(s["prototypes"]) for s in PROCESS_BANK]
    vecs, _, _ = store.get([p for ps in lists for p in ps])
    C, c = [], 0
    for ps in lists:
        C.append(vecs[c:c + len(ps)].astype(np.float64).mean(axis=0))
        c += len(ps)
    return {"C": np.vstack(C), "ids": PROCESS_IDS}


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def sentence_max_sim(texts: Sequence[str], store: EmbeddingStore, anchors: Dict[str, Any]) -> np.ndarray:
    """(n_texts, K) max over each text's sentences of cosine(sentence, concept anchor), after centring on the mean sentence embedding."""
    sents = [split_sentences(t)[:MAX_SENTENCES] if t else [] for t in texts]
    uniq = sorted({s for ss in sents for s in ss})
    out = np.zeros((len(texts), K_PROCESS), dtype=np.float32)
    if not uniq:
        return out
    V = store.get(uniq)[0].astype(np.float64)
    mu = V.mean(axis=0)
    Vn, Cn = _l2(V - mu), _l2(anchors["C"] - mu)
    S = Vn @ Cn.T
    pos = {s: i for i, s in enumerate(uniq)}
    for i, ss in enumerate(sents):
        if ss:
            out[i] = S[[pos[s] for s in ss]].max(axis=0)
    return out


def top_sentences(texts: Sequence[str], store: EmbeddingStore, anchors: Dict[str, Any], n: int = 8):
    """For manual validation: the n highest-scoring sentences per concept (concept_id, score, sentence)."""
    sents = sorted({s for t in texts if t for s in split_sentences(t)[:MAX_SENTENCES]})
    V = store.get(sents)[0].astype(np.float64)
    mu = V.mean(axis=0)
    S = _l2(V - mu) @ _l2(anchors["C"] - mu).T
    rows = []
    for k, cid in enumerate(PROCESS_IDS):
        for i in np.argsort(-S[:, k])[:n]:
            rows.append((cid, float(S[i, k]), sents[i]))
    return rows
