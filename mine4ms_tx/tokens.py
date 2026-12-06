"""
Fold-independent token inputs per event (built once per text variant) + fold-wise reduction and batching.

`EventInputs`   note-field vectors (frozen encoder), concept hits (top-K per event), pooled message vector + timing.
`FoldTensors`   for one fold: PCA of the encoder vectors fitted on the TRAINING events only, the preprocessed structured matrix, group indices.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.decomposition import PCA

from .concepts import ConceptHit


@dataclass
class EventInputs:
    note_fields: List[str]
    note_vec: np.ndarray            # n x F x E   (zeros where absent)
    note_mask: np.ndarray           # n x F bool
    c_node: np.ndarray              # n x K long (-1 pad)
    c_m: np.ndarray
    c_assert: np.ndarray
    c_src: np.ndarray               # 0 note, 1 message
    c_conf: np.ndarray              # n x K float
    c_hours: np.ndarray
    c_field: np.ndarray             # n x K: index into note_fields, F for 'message' (evidence trace)
    c_ref: List[List[Optional[ConceptHit]]]    # evidence layer: the hit behind each concept slot
    msg_vec: np.ndarray             # n x E (mean of message vectors)
    msg_mask: np.ndarray            # n bool
    msg_hours: np.ndarray           # n (median hours before T0)
    msg_count: np.ndarray
    info: Dict[str, object] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.msg_mask)

    def without_messages(self) -> "EventInputs":
        keep = self.c_src != 1
        return replace(self, c_node=np.where(keep, self.c_node, -1), msg_mask=np.zeros_like(self.msg_mask))

    def without_concepts(self) -> "EventInputs":
        return replace(self, c_node=np.full_like(self.c_node, -1))

    def permuted(self, perm: np.ndarray) -> "EventInputs":
        """Shuffled-text control: all text-derived inputs of event i come from event perm[i]."""
        f = lambda a: a[perm]
        return replace(self, note_vec=f(self.note_vec), note_mask=f(self.note_mask), c_node=f(self.c_node), c_m=f(self.c_m), c_assert=f(self.c_assert),
                       c_src=f(self.c_src), c_conf=f(self.c_conf), c_hours=f(self.c_hours), c_field=f(self.c_field), c_ref=[self.c_ref[j] for j in perm],
                       msg_vec=f(self.msg_vec), msg_mask=f(self.msg_mask), msg_hours=f(self.msg_hours), msg_count=f(self.msg_count))


def build_event_inputs(note_texts: Dict[str, List[str]], note_embed, hits: List[List[ConceptHit]], event_messages: Optional[List[List[dict]]],
                       msg_embed, k_max: int = 32, k_msg_max: int = 16) -> EventInputs:
    """note_embed / msg_embed: callables list[str] -> (m x E) array (cached frozen encoder)."""
    fields = list(note_texts)
    n = len(note_texts[fields[0]])
    E = None
    note_vec, note_mask = None, np.zeros((n, len(fields)), bool)
    for j, f in enumerate(fields):
        idx = [i for i, t in enumerate(note_texts[f]) if t]
        if idx:
            V = note_embed([note_texts[f][i] for i in idx])
            if note_vec is None:
                E = V.shape[1]
                note_vec = np.zeros((n, len(fields), E), np.float32)
            note_vec[idx, j] = V
            note_mask[idx, j] = True
    if note_vec is None:
        E = note_embed(["x"]).shape[1]
        note_vec = np.zeros((n, len(fields), E), np.float32)
    msg_vec, msg_mask = np.zeros((n, E), np.float32), np.zeros(n, bool)
    msg_hours, msg_count = np.zeros(n, np.float32), np.zeros(n, np.int32)
    if event_messages is not None:
        flat = [(i, m["text"]) for i, ms in enumerate(event_messages) for m in ms]
        if flat:
            V = msg_embed([t for _, t in flat])
            for (i, _), v in zip(flat, V):
                msg_vec[i] += v
                msg_count[i] += 1
            for i, ms in enumerate(event_messages):
                if ms:
                    msg_vec[i] /= len(ms)
                    msg_vec[i] /= max(np.linalg.norm(msg_vec[i]), 1e-12)
                    msg_mask[i] = True
                    msg_hours[i] = float(np.median([m["hours_before"] for m in ms]))
    K = k_max
    c = {k: np.full((n, K), -1, np.int64) for k in ("node", "m", "assert", "src", "field")}
    c_conf, c_hours = np.zeros((n, K), np.float32), np.zeros((n, K), np.float32)
    refs: List[List[Optional[ConceptHit]]] = [[None] * K for _ in range(n)]
    n_trunc = 0
    for i, hs in enumerate(hits):
        if event_messages is None:
            hs = [h for h in hs if h.source != "message"]
        best: Dict[tuple, ConceptHit] = {}
        for h in hs:                                                     # one token per (node, assertion, source): highest confidence kept
            key = (h.node, h.assertion, h.source)
            if key not in best or h.conf > best[key].conf:
                best[key] = h
        notes = sorted([h for h in best.values() if h.source == "note"], key=lambda h: -h.conf)
        msgs = sorted([h for h in best.values() if h.source == "message"], key=lambda h: -h.conf)[:k_msg_max]
        chosen = (msgs + notes)[:K] if len(msgs) + len(notes) > K else msgs + notes
        n_trunc += int(len(best) > len(chosen))
        for s, h in enumerate(chosen):
            c["node"][i, s], c["m"][i, s], c["assert"][i, s] = h.node, h.m, h.assertion
            c["src"][i, s] = int(h.source == "message")
            c["field"][i, s] = fields.index(h.field) if h.field in fields else len(fields)
            c_conf[i, s], c_hours[i, s] = h.conf, h.hours_before
            refs[i][s] = h
    info = {"k_max": K, "events_truncated": n_trunc, "mean_concepts_per_event": float((c["node"] >= 0).sum(1).mean()),
            "events_with_messages": int(msg_mask.sum()), "note_fields": fields, "encoder_dim": int(E)}
    return EventInputs(fields, note_vec, note_mask, c["node"], c["m"], c["assert"], c["src"], c_conf, c_hours, c["field"], refs,
                       msg_vec, msg_mask, msg_hours, msg_count, info)


class VecReducer:
    """PCA of encoder vectors (note fields + messages) fitted on the TRAINING events of a fold; k components, whitened scale kept."""

    def __init__(self, k: int, seed: int):
        self.k, self.seed = int(k), seed

    def fit(self, ev: EventInputs, tr: np.ndarray) -> "VecReducer":
        rows = [ev.note_vec[tr][ev.note_mask[tr]], ev.msg_vec[tr][ev.msg_mask[tr]]]
        X = np.vstack([r for r in rows if len(r)]) if any(len(r) for r in rows) else np.zeros((2, ev.note_vec.shape[2]), np.float32)
        k = max(1, min(self.k, X.shape[0] - 1, X.shape[1]))
        self.pca = PCA(n_components=k, random_state=self.seed).fit(X)
        self.scale = float(np.sqrt(self.pca.explained_variance_[:1].mean())) or 1.0
        self.dim = k
        return self

    def __call__(self, V: np.ndarray) -> np.ndarray:
        sh = V.shape
        Z = self.pca.transform(V.reshape(-1, sh[-1])) / self.scale
        return Z.reshape(*sh[:-1], self.dim).astype(np.float32)


def batch_tensors(ev: EventInputs, idx: np.ndarray, Fd: Dict[str, np.ndarray], red: VecReducer, fac_idx: np.ndarray, res_idx: np.ndarray,
                  offset: Optional[np.ndarray], device: str) -> Dict[str, torch.Tensor]:
    """Fd: FieldTokenizer.transform output (num_x, num_miss, cat) for ALL events."""
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    note = red(ev.note_vec[idx]) * ev.note_mask[idx][..., None]
    msg = red(ev.msg_vec[idx]) * ev.msg_mask[idx][:, None]
    b = {"num_x": t(Fd["num_x"][idx]), "num_miss": t(Fd["num_miss"][idx]), "cat": t(Fd["cat"][idx], torch.long), "note": t(note), "note_mask": t(ev.note_mask[idx], torch.bool),
         "c_node": t(ev.c_node[idx], torch.long), "c_m": t(ev.c_m[idx], torch.long), "c_assert": t(ev.c_assert[idx], torch.long),
         "c_src": t(ev.c_src[idx], torch.long), "c_conf": t(ev.c_conf[idx]), "c_hours": t(ev.c_hours[idx]), "c_mask": t(ev.c_node[idx] >= 0, torch.bool),
         "msg": t(msg), "msg_mask": t(ev.msg_mask[idx], torch.bool), "msg_hours": t(ev.msg_hours[idx]),
         "fac": t(fac_idx[idx], torch.long), "res": t(res_idx[idx], torch.long)}
    if offset is not None:
        b["offset"] = t(offset[idx])
    return b


class DeviceData:
    """All events of one fold-arm as device tensors (PCA applied once); `batch(idx)` is plain indexing."""

    def __init__(self, ev: EventInputs, Fd: Dict[str, np.ndarray], red: VecReducer, fac_idx: np.ndarray, res_idx: np.ndarray, offset: Optional[np.ndarray],
                 device: str):
        allidx = np.arange(ev.n)
        self.t = batch_tensors(ev, allidx, Fd, red, fac_idx, res_idx, offset, device)
        self.device = device

    def batch(self, idx: np.ndarray) -> Dict[str, torch.Tensor]:
        j = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=self.device)
        return {k: v[j] for k, v in self.t.items()}
