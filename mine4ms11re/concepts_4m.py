"""Optional interpretable channel: Age-Friendly 4Ms concept anchors (34 signals / 4 domains), embedded by the SAME encoder as the narratives."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ._signal_bank import SIGNAL_BANK
from .encoders import EmbeddingStore

DOMAIN_ORDER = ["what_matters", "medication", "mentation", "mobility"]


def concept_anchor_embeddings(store: EmbeddingStore) -> Dict[str, Any]:
    sig_ids, sig_dom, phrase_lists = [], [], []
    for dom in DOMAIN_ORDER:
        for sig in SIGNAL_BANK[dom]:
            sig_ids.append(sig["signal_id"])
            sig_dom.append(dom)
            phrase_lists.append([f"{sig['name']}. {sig['description']}"] + list(sig["prototypes"]))
    assert len(sig_ids) == 34, f"expected 34 4M signals, found {len(sig_ids)}"
    flat = [p for ps in phrase_lists for p in ps]
    vecs, _, _ = store.get(flat)
    C34, c = [], 0
    for ps in phrase_lists:
        v = vecs[c:c + len(ps)].mean(axis=0)
        C34.append(v / max(float(np.linalg.norm(v)), 1e-12))
        c += len(ps)
    C34 = np.vstack(C34).astype(np.float32)
    C4 = []
    for dom in DOMAIN_ORDER:
        idx = [i for i, d in enumerate(sig_dom) if d == dom]
        v = C34[idx].mean(axis=0)
        C4.append(v / max(float(np.linalg.norm(v)), 1e-12))
    return {"C34": C34, "C4": np.vstack(C4).astype(np.float32), "signal_ids": sig_ids, "signal_domains": sig_dom,
            "domain_names": DOMAIN_ORDER, "domain_index": [[i for i, d in enumerate(sig_dom) if d == dom] for dom in DOMAIN_ORDER]}
