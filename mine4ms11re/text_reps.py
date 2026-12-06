"""
Text reducers for the framework-v3 views.  Every reducer is fit on the TRAINING rows that have the text (and only those); rows without the
text are forced to exactly 0 after the transformation.

  tfidf       TfidfRed       TF-IDF (vocabulary fit on the training fold) -> SVD d
  concept     ConceptSim     cosine to the 34 (or 4) Age-Friendly 4M concept anchors (needs an embedding encoder)
  process     StdFeat        sentence-level similarity to the 7 PROCESS concepts (mine4ms11re/process_concepts.py; insistence, provider access ...)
  embedding   SVDRed         unsupervised SVD of an encoder embedding (optional challenger, e.g. Clinical ModernBERT)
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .encoders import EncoderSpec


def _safe_sd(std: np.ndarray) -> np.ndarray:
    """Standard deviations below 1e-6 (degenerate components) are replaced by 1 so that scaling can never blow noise up."""
    std = np.asarray(std, dtype=np.float64)
    return np.where(std > 1e-6, std, 1.0)

def _l2(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)

class ReducerUnavailable(Exception):
    """Raised when a reducer cannot be fit on this fold's data (e.g. a corpus with no usable vocabulary). The corpus is switched off for
    the fold and the event is recorded in the cell diagnostics (never silent)."""

class Reducer:
    name = "base"
    out_dim = 0
    learned_dim: Optional[int] = None       # set => the fusion net learns Linear(out_dim -> learned_dim)
    min_present = 20
    text_input = False

    def fit(self, E_tr, m_tr) -> "Reducer":
        raise NotImplementedError

    def transform(self, E, m) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _mask(H: np.ndarray, m: np.ndarray) -> np.ndarray:
        return H * (np.asarray(m) == 1.0)[:, None]

    def describe(self) -> Dict[str, Any]:
        return {"rep": self.name, "out_dim": self.out_dim}

class SVDRed(Reducer):
    name = "S_svd"

    def __init__(self, d: int):
        self.d, self.out_dim = d, d
        self.mu = self.V = self.sd = None

    def fit(self, E_tr, m_tr):
        X = E_tr[m_tr == 1.0].astype(np.float64)
        self.mu = X.mean(axis=0)
        k = int(min(self.d, max(X.shape[0] - 1, 1), X.shape[1]))
        _, _, Vt = np.linalg.svd(X - self.mu, full_matrices=False)
        self.V = np.zeros((X.shape[1], self.d))
        self.V[:, :k] = Vt[:k].T
        Z = (X - self.mu) @ self.V
        self.sd = _safe_sd(Z.std(axis=0))
        self.sd[k:] = 1.0
        return self

    def transform(self, E, m):
        return self._mask(((E.astype(np.float64) - self.mu) @ self.V) / self.sd, m)

class TfidfRed(Reducer):
    name = "T_tfidf_svd"
    text_input = True

    def __init__(self, d: int, max_features: int = 1500):
        assert d > 0
        self.d, self.out_dim, self.max_features = d, d, max_features
        self.vec = self.svd = self.sd = None

    def fit(self, E_tr, m_tr):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        docs = [str(t) for t, a in zip(E_tr, m_tr) if a == 1.0]
        self.vec = TfidfVectorizer(min_df=2, max_df=0.9, ngram_range=(1, 2), sublinear_tf=True, stop_words="english", max_features=self.max_features)
        try:
            X = self.vec.fit_transform(docs)
        except ValueError:
            self.vec = TfidfVectorizer(min_df=1, max_df=1.0, ngram_range=(1, 2), sublinear_tf=True, max_features=self.max_features)
            try:
                X = self.vec.fit_transform(docs)
            except ValueError as e:
                raise ReducerUnavailable(str(e))
        if X.shape[1] < 2 or X.shape[0] < 3:
            raise ReducerUnavailable("TF-IDF vocabulary too small for SVD")
        k = int(max(1, min(self.d, X.shape[1] - 1, X.shape[0] - 1)))
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.svd = TruncatedSVD(n_components=k, random_state=42).fit(X)
        Z = self.svd.transform(X)
        self.sd = np.ones(self.d)
        self.sd[:k] = _safe_sd(Z.std(axis=0))
        return self

    def transform(self, E, m):
        docs = [str(t) if a == 1.0 else "" for t, a in zip(E, m)]
        Z = np.zeros((len(docs), self.d))
        Z[:, : self.svd.n_components] = self.svd.transform(self.vec.transform(docs))
        return self._mask(Z / self.sd, m)

class ConceptSim(Reducer):
    name = "C_4M_concept_similarity"
    min_present = 5

    def __init__(self, anchors: Dict[str, Any], k: int = 34):
        assert k in (34, 4)
        self.k = k
        self.C = anchors["C34"] if k == 34 else anchors["C4"]
        self.dim = self.C.shape[1]
        self.out_dim = k
        self.mu, self.s_mu, self.s_sd = np.zeros(self.dim), np.zeros(k), np.ones(k)

    def _sims(self, E):
        return _l2(E.astype(np.float64) - self.mu) @ _l2(self.C.astype(np.float64) - self.mu).T

    def fit(self, E_tr, m_tr):
        act = m_tr == 1.0
        self.mu = E_tr[act].astype(np.float64).mean(axis=0)
        S = self._sims(E_tr[act])
        self.s_mu, self.s_sd = S.mean(axis=0), _safe_sd(S.std(axis=0))
        return self

    def transform(self, E, m):
        return self._mask((self._sims(E) - self.s_mu) / self.s_sd, m)

class StdFeat(Reducer):
    """Pre-computed per-note features of ONE corpus (E is n x K), e.g. the process-concept scores. Centred/scaled on the training rows that have
    the corpus; the scale has a floor and the result is clipped so a rare feature cannot dominate."""
    name = "P_process_concept_similarity"
    min_present = 20

    def __init__(self, k: int, sd_floor: float = 1e-3, clip: float = 5.0):
        self.out_dim, self.sd_floor, self.clip = k, sd_floor, clip
        self.mu, self.sd = np.zeros(k), np.ones(k)

    def fit(self, E_tr, m_tr):
        X = E_tr[m_tr == 1.0].astype(np.float64)
        self.mu = X.mean(axis=0)
        self.sd = _safe_sd(np.maximum(X.std(axis=0), self.sd_floor))
        return self

    def transform(self, E, m):
        return self._mask(np.clip((E.astype(np.float64) - self.mu) / self.sd, -self.clip, self.clip), m)


def make_reducer(view: str, cfg: Dict[str, Any], anchors: Optional[Dict[str, Any]] = None):
    """view in {'tfidf','concept','process','embedding'}; `cfg` is the common config (tfidf_dim, concept_k, embedding_dim)."""
    if view == "tfidf":
        return TfidfRed(int(cfg["tfidf_dim"]))
    if view == "concept":
        assert anchors is not None, "view 'concept' needs concept anchors"
        return ConceptSim(anchors, k=int(cfg["concept_k"]))
    if view == "process":
        from .process_concepts import K_PROCESS

        return StdFeat(K_PROCESS)
    if view == "embedding":
        return SVDRed(int(cfg["embedding_dim"]))
    raise ValueError(f"unknown view '{view}'")
