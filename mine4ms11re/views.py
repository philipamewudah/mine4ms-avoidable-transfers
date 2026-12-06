"""
Text views for framework v3.  A VIEW is one way of turning a narrative into numbers:
  tfidf       TF-IDF -> SVD            (lexical; the strongest view in the v9 results)
  concept     Age-Friendly 4M concept similarity (interpretable; needs an embedding encoder)
  process     sentence-level similarity to 7 process concepts (how the transfer came about; separate from the 4Ms)
  embedding   SVD of an encoder embedding (optional challenger, e.g. Clinical ModernBERT)

`ViewInputs` holds the raw per-event inputs of every (view, corpus).  `FoldViews` fits one reducer per (view, corpus) on the TRAINING events
and produces, for any event subset, a matrix per corpus laid out as [view blocks ... | presence flag].  Shuffled-text controls permute the
events of the inputs (text decoupled from the label, structure preserved).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .encoders import EmbeddingStore, resolve_encoder
from .process_concepts import PROCESS_IDS, process_anchor_embeddings, sentence_max_sim
from .text_reps import Reducer, ReducerUnavailable, make_reducer

VIEW_NAMES = ("tfidf", "concept", "process", "embedding")


class ViewInputs:
    def __init__(self, texts: Dict[str, List[str]], views: Sequence[str], cfg: Dict[str, Any], allow_synthetic_encoder: bool = False,
                 embedding_cache_dir: Optional[str] = None, device: Optional[str] = None):
        bad = [v for v in views if v not in VIEW_NAMES]
        if bad:
            raise ValueError(f"unknown views {bad}; available {VIEW_NAMES}")
        self.cfg, self.views, self.corpora = dict(cfg), list(views), list(texts)
        self.n = len(next(iter(texts.values())))
        self.text_present = {c: np.array([bool(t) for t in texts[c]], dtype=float) for c in self.corpora}
        self.E: Dict[Tuple[str, str], np.ndarray] = {}
        self.P: Dict[Tuple[str, str], np.ndarray] = {}
        self.anchors = None
        self._p_anchors = None
        self._store = None
        self.qc: Dict[str, Any] = {}
        stores: Dict[str, EmbeddingStore] = {}

        def store(enc: str) -> EmbeddingStore:
            if enc not in stores:
                from pathlib import Path

                spec = resolve_encoder(enc, allow_synthetic=allow_synthetic_encoder)
                stores[enc] = EmbeddingStore(spec, cache_dir=Path(embedding_cache_dir) if embedding_cache_dir else None, device=device)
            return stores[enc]

        self._store = store

        def embed(enc: str, c: str) -> np.ndarray:
            spec = resolve_encoder(enc, allow_synthetic=allow_synthetic_encoder)
            E = np.zeros((self.n, spec.dim), dtype=np.float32)
            idx = np.where(self.text_present[c] == 1.0)[0]
            if len(idx):
                E[idx] = store(enc).get([texts[c][i] for i in idx])[0]
            return E

        for c in self.corpora:
            for v in self.views:
                present = self.text_present[c].copy()
                if v == "tfidf":
                    E = np.array(texts[c], dtype=object)
                elif v == "concept":
                    E = embed(cfg["concept_encoder"], c)
                elif v == "embedding":
                    E = embed(cfg["embedding_encoder"], c)
                else:                                                   # process: sentence-level max similarity to the process anchors
                    E = np.zeros((self.n, len(PROCESS_IDS)), dtype=np.float32)
                    idx = np.where(present == 1.0)[0]
                    if len(idx):
                        E[idx] = sentence_max_sim([texts[c][i] for i in idx], store(cfg["process_encoder"]), self.process_anchors())
                self.E[(v, c)], self.P[(v, c)] = E, present
        if "concept" in self.views:
            from .concepts_4m import concept_anchor_embeddings

            self.anchors = concept_anchor_embeddings(store(cfg["concept_encoder"]))

    def process_anchors(self) -> Dict[str, Any]:
        if self._p_anchors is None:
            self._p_anchors = process_anchor_embeddings(self._store(self.cfg["process_encoder"]))
        return self._p_anchors

    def permuted(self, perm: np.ndarray) -> "ViewInputs":
        o = object.__new__(ViewInputs)
        o.cfg, o.views, o.corpora, o.n, o.anchors, o.qc = self.cfg, self.views, self.corpora, self.n, self.anchors, self.qc
        o._p_anchors, o._store = self._p_anchors, self._store
        o.text_present = {c: v[perm] for c, v in self.text_present.items()}
        o.E = {k: v[perm] for k, v in self.E.items()}
        o.P = {k: v[perm] for k, v in self.P.items()}
        return o


class FoldViews:
    """One reducer per (view, corpus), fit on the training events only."""

    def __init__(self, inputs: ViewInputs):
        self.inp = inputs
        self.red: Dict[Tuple[str, str], Optional[Reducer]] = {}
        self.disabled_: List[str] = []

    def fit(self, tr: np.ndarray) -> "FoldViews":
        self.disabled_ = []
        for c in self.inp.corpora:
            for v in self.inp.views:
                r = make_reducer(v, self.inp.cfg, self.inp.anchors)
                m = self.inp.P[(v, c)][tr]
                if int((m == 1.0).sum()) < r.min_present:
                    self.red[(v, c)] = None
                    self.disabled_.append(f"{v}:{c}")
                    continue
                try:
                    r.fit(self.inp.E[(v, c)][tr], m)
                    self.red[(v, c)] = r
                except ReducerUnavailable:
                    self.red[(v, c)] = None
                    self.disabled_.append(f"{v}:{c}")
        return self

    def _block(self, v: str, c: str, idx: np.ndarray, out_dim: int) -> np.ndarray:
        r = self.red.get((v, c))
        if r is None:
            return np.zeros((len(idx), out_dim), dtype=np.float32)
        H = r.transform(self.inp.E[(v, c)][idx], self.inp.P[(v, c)][idx])
        return np.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _dim(self, v: str) -> int:
        cfg = self.inp.cfg
        return {"tfidf": int(cfg["tfidf_dim"]), "concept": int(cfg["concept_k"]), "process": len(PROCESS_IDS),
                "embedding": int(cfg["embedding_dim"])}[v]

    def corpus_matrix(self, idx: np.ndarray, corpus: str, views: Sequence[str]) -> np.ndarray:
        parts = [self._block(v, corpus, idx, self._dim(v)) for v in views]
        parts.append(self.inp.text_present[corpus][idx].reshape(-1, 1).astype(np.float32))      # presence flag
        return np.hstack(parts)

    def matrix(self, idx: np.ndarray, views: Sequence[str], corpora: Optional[Sequence[str]] = None) -> np.ndarray:
        return np.hstack([self.corpus_matrix(idx, c, views) for c in (corpora or self.inp.corpora)])

    def presence(self, idx: np.ndarray, corpus: str) -> np.ndarray:
        return self.inp.text_present[corpus][idx]

    def column_names(self, views: Sequence[str], corpora: Optional[Sequence[str]] = None) -> List[str]:
        names = []
        for c in (corpora or self.inp.corpora):
            for v in views:
                if v == "process":
                    names += [f"{c}|{n}" for n in PROCESS_IDS]
                elif v == "concept":
                    ids = (self.inp.anchors["signal_ids"] if int(self.inp.cfg["concept_k"]) == 34 else self.inp.anchors["domain_names"])
                    names += [f"{c}|concept_{i}" for i in ids]
                else:
                    names += [f"{c}|{v}_{k}" for k in range(self._dim(v))]
            names.append(f"{c}|text_present")
        return names
