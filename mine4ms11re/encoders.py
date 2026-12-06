"""
Text encoders for the survey narrative corpora (v9).

Design rules (all motivated by the package review):
  * FAIL LOUD. If torch / transformers / the model cannot be loaded, an exception is raised.
    There is NO silent fallback to another model and NO hash-based "embeddings" unless the caller
    explicitly passes allow_synthetic=True (software tests only).
  * Every embedding table records which encoder produced it (spec.key, HF id, library versions).
  * The cache is CONTENT-KEYED (sha1 of encoder-params + message text), so a change of linkage rule,
    window, or encoder settings can never silently reuse stale vectors.
  * Messages are embedded individually (short, never truncated by 512-token models) and aggregated to the
    event level afterwards ("mean_msgs"). "concat_doc" (one long document per event) is available for the
    8k-context models only.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .paths import EMBEDDING_CACHE_DIR, RANDOM_SEED

DOMAIN_ORDER = ["what_matters", "medication", "mentation", "mobility"]


@dataclass(frozen=True)
class EncoderSpec:
    key: str
    hf_id: str
    pooling: str                       # "mean" | "cls" | "last" (last non-pad token; left padding)
    max_length: int
    dim: int
    mrl_trained: bool = False          # trained with Matryoshka loss (prefix truncation is meaningful)
    mrl_dims: Tuple[int, ...] = ()     # dimensions documented by the model authors
    layernorm_before_truncation: bool = False   # nomic-embed-text-v1.5 recipe: layer_norm -> slice -> L2
    text_prefix: str = ""              # e.g. "search_document: " for nomic models
    trust_remote_code: bool = False
    end_token: str = ""                # appended if missing (Qwen3-Embedding uses the final <|endoftext|> token)
    is_synthetic: bool = False
    kind: str = "neural"               # "neural" | "lexical" (TF-IDF: no embedding model)
    note: str = ""


ENCODER_REGISTRY: Dict[str, EncoderSpec] = {
    # --- modern clinical encoders (MLM checkpoints; mean-pooled hidden states) -----------------------
    "clinical_modernbert": EncoderSpec(
        "clinical_modernbert", "Simonlee711/Clinical_ModernBERT", "mean", 8192, 768,
        note="Lee et al. 2025 (arXiv:2504.03964). MLM checkpoint, NOT Matryoshka-trained."),
    "bioclinical_modernbert": EncoderSpec(
        "bioclinical_modernbert", "thomas-sounack/BioClinical-ModernBERT-base", "mean", 8192, 768,
        note="Sounack et al. 2025 (arXiv:2506.10896). MLM checkpoint, NOT Matryoshka-trained."),
    # --- Matryoshka (MRL) trained embedding models: the only valid backbones for Track A prefix slicing -----
    "qwen3_embedding_mrl": EncoderSpec(
        "qwen3_embedding_mrl", "Qwen/Qwen3-Embedding-0.6B", "last", 8192, 1024,
        mrl_trained=True, mrl_dims=(32, 64, 128, 256, 512, 768, 1024), end_token="<|endoftext|>",
        note="DEFAULT Track A backbone. Native transformers (>=4.51), no remote code, Apache-2.0. MRL documented 32-1024. "
             "General-domain, not clinical. Documents are embedded without an instruction."),
    # --- historical / ontology-oriented baselines ---------------------------------------------------------
    "minilm": EncoderSpec(
        "minilm", "sentence-transformers/all-MiniLM-L6-v2", "mean", 256, 384,
        note="Historic baseline used in earlier notebooks (384-d)."),
    "sapbert": EncoderSpec(
        "sapbert", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext", "cls", 512, 768,
        note="UMLS-aligned entity encoder; best suited to short concept strings."),
    "tfidf": EncoderSpec(
        "tfidf", "sklearn/TfidfVectorizer", "mean", 0, 0, kind="lexical",
        note="Sparse lexical baseline (no neural encoder). Vocabulary is fit on the training fold only."),
    # --- software tests only ----------------------------------------------------------------------------
    "SYNTHETIC_HASH": EncoderSpec(
        "SYNTHETIC_HASH", "synthetic/hash-bag-of-words", "mean", 8192, 768, is_synthetic=True,
        note="Deterministic hashed bag-of-words. NOT a language model. Tests only."),
}


def resolve_encoder(key: str, allow_synthetic: bool = False) -> EncoderSpec:
    if key not in ENCODER_REGISTRY:
        raise KeyError(f"Unknown encoder '{key}'. Available: {sorted(ENCODER_REGISTRY)}")
    spec = ENCODER_REGISTRY[key]
    if spec.is_synthetic and not allow_synthetic:
        raise PermissionError(
            f"Encoder '{key}' is a synthetic test stand-in and is disabled. "
            "It can only be used with allow_synthetic=True (software tests)."
        )
    return spec


# ------------------------------------------------------------------------------------------------------
# synthetic stand-in (tests only)
# ------------------------------------------------------------------------------------------------------
def _hash_embed(texts: Sequence[str], dim: int) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in re.findall(r"[a-z0-9]+", str(t).lower()):
            h = int(hashlib.sha256(tok.encode()).hexdigest()[:8], 16)
            out[i, h % dim] += 1.0
            out[i, (h >> 11) % dim] += 0.5
        n = np.linalg.norm(out[i])
        out[i] = out[i] / max(n, 1e-12)
    return out


def append_end_token(texts, tok, end_token: str):
    """Append `end_token` to every text whose tokenisation does not already end with it."""
    end_id = tok.convert_tokens_to_ids(end_token)
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=True)["input_ids"]
        out.append(t if (len(ids) and ids[-1] == end_id) else t + end_token)
    return out


# ------------------------------------------------------------------------------------------------------
# embedding store
# ------------------------------------------------------------------------------------------------------
HEAD_PREFIXES = ("cls.", "head.", "decoder.", "lm_head.", "predictions.", "pooler.")


def load_encoder_model(hf_id: str, trust_remote_code: bool, device: str):
    """Loads tokenizer + encoder with a VERIFIED, quiet load report.

    Checkpoints of BERT-style models contain a masked-language-model head ('cls.predictions.*', 'head.*', 'decoder.*') that a plain
    encoder does not use ('UNEXPECTED' keys) and often no pooler ('pooler.*' 'MISSING'). Both are harmless here because we pool the last
    hidden states ourselves (CLS / mean / last token) and never read `pooler_output`. For BERT models the unused pooler is not built at all.
    Anything else is NOT harmless and raises: missing encoder weights would mean randomly initialised layers; mismatched shapes likewise."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from transformers import logging as hf_logging

    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust_remote_code)
    cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=trust_remote_code)
    kwargs = {"add_pooling_layer": False} if getattr(cfg, "model_type", "") == "bert" else {}
    prev = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        model, info = AutoModel.from_pretrained(hf_id, trust_remote_code=trust_remote_code, output_loading_info=True, **kwargs)
    finally:
        hf_logging.set_verbosity(prev)
    missing = [k for k in info.get("missing_keys", []) if not k.startswith("pooler.")]
    if missing or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"Encoder '{hf_id}' did not load cleanly: missing={missing[:8]} (n={len(missing)}), "
                           f"mismatched={list(info.get('mismatched_keys', []))[:4]}, errors={list(info.get('error_msgs', []))[:2]}. "
                           "Layers would be randomly initialised, so the run is stopped.")
    unexpected = info.get("unexpected_keys", [])
    other = [k for k in unexpected if not k.startswith(HEAD_PREFIXES)]
    note = f"{len(unexpected) - len(other)} unused language-model-head keys ignored (expected)"
    if other:
        note += f"; WARNING {len(other)} other unexpected keys, e.g. {other[:3]}"
    print(f"[encoder] {hf_id}: loaded cleanly; {note}")
    return tok, model.to(device).eval()


class EmbeddingStore:
    """Content-keyed persistent cache of L2-normalised message embeddings for ONE encoder spec."""

    def __init__(self, spec: EncoderSpec, cache_dir: Optional[Path] = None, device: Optional[str] = None,
                 batch_size: Optional[int] = None):
        if spec.kind != "neural" and not spec.is_synthetic:
            raise ValueError(f"'{spec.key}' is a {spec.kind} reference, not a neural encoder: there is nothing to embed.")
        self.spec = spec
        self.cache_dir = Path(cache_dir) if cache_dir is not None else EMBEDDING_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.path_npz = self.cache_dir / f"{spec.key}.npz"
        self.path_meta = self.cache_dir / f"{spec.key}.meta.json"
        self.device_request = device
        self.batch_size = batch_size
        self._model = None
        self._tok = None
        self._device = None
        self.index: Dict[str, int] = {}
        self.vecs = np.zeros((0, spec.dim), dtype=np.float32)
        self.ntok_full = np.zeros(0, dtype=np.int32)
        self.ntok_used = np.zeros(0, dtype=np.int32)
        self._load_disk()

    # -- keys / persistence -------------------------------------------------------------------------
    def fingerprint(self, text: str) -> str:
        s = self.spec
        payload = f"{s.hf_id}|{s.pooling}|{s.max_length}|{s.text_prefix}|{s.layernorm_before_truncation}|{text}"
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def _load_disk(self) -> None:
        if not self.path_npz.exists():
            return
        z = np.load(self.path_npz, allow_pickle=False)
        keys = [str(k) for k in z["keys"]]
        self.index = {k: i for i, k in enumerate(keys)}
        self.vecs = z["vecs"].astype(np.float32)
        self.ntok_full = z["ntok_full"].astype(np.int32)
        self.ntok_used = z["ntok_used"].astype(np.int32)
        assert self.vecs.shape[1] == self.spec.dim, "cached embedding dim differs from spec.dim"

    def _save_disk(self) -> None:
        keys = np.array(list(self.index.keys()), dtype="U40")
        # keep rows aligned with index order
        order = np.array(list(self.index.values()), dtype=np.int64)
        np.savez_compressed(self.path_npz, keys=keys, vecs=self.vecs[order], ntok_full=self.ntok_full[order],
                            ntok_used=self.ntok_used[order])
        meta = {"spec": asdict(self.spec), "n_vectors": int(len(order)), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "library_versions": library_versions()}
        self.path_meta.write_text(json.dumps(meta, indent=2, default=str))
        # re-index to the saved order
        self.index = {k: i for i, k in enumerate(keys.tolist())}
        self.vecs = self.vecs[order]
        self.ntok_full = self.ntok_full[order]
        self.ntok_used = self.ntok_used[order]

    # -- model loading (no fallbacks) ---------------------------------------------------------------
    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from .device import describe_device, resolve_device

        dev = resolve_device(self.device_request)
        self._device = dev
        self._tok, self._model = load_encoder_model(self.spec.hf_id, self.spec.trust_remote_code, dev)
        if self.spec.pooling == "last":
            self._tok.padding_side = "left"        # last-token pooling needs the real last token at position -1
        if self.batch_size is None:
            self.batch_size = 64 if dev.startswith("cuda") else (32 if dev == "mps" else 16)
        print(f"[encoder] loaded {self.spec.hf_id} on {describe_device(dev)} (batch={self.batch_size})")

    def _embed_new(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = self.spec
        if s.is_synthetic:
            v = _hash_embed([s.text_prefix + t for t in texts], s.dim)
            nt = np.array([len(re.findall(r"[a-z0-9]+", t.lower())) for t in texts], dtype=np.int32)
            return v, nt, nt
        import torch
        import torch.nn.functional as F

        self._ensure_model()
        tok, model, dev = self._tok, self._model, self._device
        prefixed = [s.text_prefix + t for t in texts]
        if s.end_token:
            prefixed = append_end_token(prefixed, tok, s.end_token)
        full = tok(prefixed, truncation=False, add_special_tokens=True)["input_ids"]
        ntok_full = np.array([len(x) for x in full], dtype=np.int32)
        order = np.argsort([-len(t) for t in prefixed])
        out = np.zeros((len(texts), s.dim), dtype=np.float32)
        ntok_used = np.zeros(len(texts), dtype=np.int32)
        use_amp = dev.startswith("cuda")
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            enc = tok([prefixed[i] for i in idx], padding=True, truncation=True, max_length=s.max_length,
                      return_tensors="pt")
            inputs = {k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            with torch.inference_mode():
                if use_amp:
                    with torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                        hs = model(**inputs).last_hidden_state
                else:
                    hs = model(**inputs).last_hidden_state
                hs = hs.float()
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                if s.pooling == "cls":
                    v = hs[:, 0]
                elif s.pooling == "last":
                    assert tok.padding_side == "left"
                    v = hs[:, -1]
                else:
                    v = (hs * mask).sum(1) / mask.sum(1).clamp(min=1.0)
                if s.layernorm_before_truncation:
                    v = F.layer_norm(v, (v.shape[1],))
                v = F.normalize(v, p=2, dim=1)
            out[idx] = v.cpu().numpy()
            ntok_used[idx] = enc["attention_mask"].sum(1).cpu().numpy().astype(np.int32)
        assert out.shape[1] == s.dim, f"encoder produced dim {out.shape[1]} but spec says {s.dim}"
        assert np.isfinite(out).all(), "non-finite embeddings produced"
        return out, ntok_full, ntok_used

    # -- public API -----------------------------------------------------------------------------------
    def get(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        texts = [str(t).strip() for t in texts]
        keys = [self.fingerprint(t) for t in texts]
        missing = {}
        for k, t in zip(keys, texts):
            if k not in self.index and k not in missing:
                missing[k] = t
        if missing:
            m_keys = list(missing.keys())
            m_texts = [missing[k] for k in m_keys]
            print(f"[encoder:{self.spec.key}] embedding {len(m_texts)} new unique texts (cache hit: {len(set(keys)) - len(m_texts)})")
            v, nf, nu = self._embed_new(m_texts)
            base = len(self.index)
            for j, k in enumerate(m_keys):
                self.index[k] = base + j
            self.vecs = np.vstack([self.vecs, v]) if len(self.vecs) else v
            self.ntok_full = np.concatenate([self.ntok_full, nf])
            self.ntok_used = np.concatenate([self.ntok_used, nu])
            self._save_disk()
        rows = np.array([self.index[k] for k in keys], dtype=np.int64)
        return self.vecs[rows], self.ntok_full[rows], self.ntok_used[rows]


def library_versions() -> Dict[str, str]:
    import importlib.metadata as md
    out = {}
    for p in ("torch", "transformers", "numpy", "scikit-learn", "pandas"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "not-installed"
    return out




def preflight(key: str, device: Optional[str] = None) -> Dict[str, Any]:
    """Loads the encoder and embeds three probe strings. Raises on any failure."""
    spec = resolve_encoder(key, allow_synthetic=False)
    store = EmbeddingStore(spec, cache_dir=Path("/tmp") / "mine4ms_preflight_cache", device=device)
    t0 = time.time()
    v, nf, nu = store._embed_new([
        "Resident had acute confusion today; UTI suspected, treating on site.",
        "Goals of care reviewed with daughter; family prefers to treat in place.",
        "Fall with no injury; neuro checks normal.",
    ])
    cos = v @ v.T
    return {"encoder": key, "hf_id": spec.hf_id, "dim": int(v.shape[1]), "device": store._device,
            "seconds": round(time.time() - t0, 2), "mean_offdiag_cosine": float((cos.sum() - 3) / 6),
            "norms_ok": bool(np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3)),
            "library_versions": library_versions()}
