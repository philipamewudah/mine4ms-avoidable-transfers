"""
StudyData: everything that is computed ONCE per run and does not depend on the outcome or on a fold:
survey + resident linkage (v11-RE rules), structured block (+4M extension), note fields (raw + hindsight-masked), message linkage,
taxonomy variants, field->4M tags, frozen-encoder embeddings (disk cache), 4M concept extraction (disk cache), and the per-variant EventInputs.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from mine4ms11re import encoders as ENC
from mine4ms11re.survey import load_survey

from .concepts import PLACEHOLDER_MARK, ConceptMapper, ConceptPipeline, ExtractionResult, HFSpanExtractor, LexiconSpanExtractor
from .config import Aim3Config
from .field_4m import build_structured_4m, check_field_map, read_field_map, tags_for_columns
from .linkage import LinkResult, link_messages, read_messages
from .notes import NoteSet, build_notes
from .ontology import Taxonomy, audit_taxonomy, load_variants, random_graph
from .tokens import EventInputs, build_event_inputs

NER_ENCODER_KEY = "bioclinicalbert_4m"


def register_ner_encoder(path: str, allow_synthetic: bool) -> None:
    """The Aim 1 checkpoint as an embedding model (mean-pooled last hidden states, 512 tokens). Placeholder path + tests -> hash stand-in."""
    if PLACEHOLDER_MARK in str(path) or not Path(path).exists():
        if allow_synthetic:
            ENC.ENCODER_REGISTRY[NER_ENCODER_KEY] = ENC.EncoderSpec(NER_ENCODER_KEY, "synthetic/ner-standin", "mean", 512, 768, is_synthetic=True,
                                                                    note="TEST stand-in for the 4M NER checkpoint")
        return
    ENC.ENCODER_REGISTRY[NER_ENCODER_KEY] = ENC.EncoderSpec(NER_ENCODER_KEY, str(path), "mean", 512, 768,
                                                            note="Fine-tuned BioClinicalBERT 4M recogniser (Aim 1), encoder layers only")


class StudyData:
    def __init__(self, cfg: Aim3Config, cache_dir: Path, survey_csv: Optional[Path] = None, messages_csv: Optional[Path] = None, log=print):
        self.cfg, self.cache_dir, self.log = cfg, Path(cache_dir), log
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        sv = load_survey(Path(survey_csv or cfg.path("survey_csv")), allow_fixture=bool(cfg.allow_synthetic))
        self.sv = sv
        self.y = sv.y.astype(int)
        self.resident = np.asarray(sv.groups).astype(str)
        self.facility = np.asarray(sv.facility).astype(str)
        self.t0 = sv.t0
        self.n = len(self.y)
        # structured
        self.block = build_structured_4m(sv.df, sv.t0, cfg.structured_set, bool(cfg.include_q31))
        self.fmap = read_field_map(cfg.path("field_map"))
        # taxonomies
        self.tax: Dict[str, Taxonomy] = load_variants(cfg.path("owl"), cfg.path("taxonomy_corrections"))
        probs = check_field_map(self.fmap, self.tax["original"], bool(cfg.include_q31))
        if probs:
            raise ValueError("field_4m_map problems: " + "; ".join(probs))
        # notes
        self.notes: NoteSet = build_notes(sv.df, include_pain_fields=bool(cfg.include_pain_fields))
        # messages
        mpath = Path(messages_csv) if messages_csv else cfg.path("messages_csv")
        self.link: Optional[LinkResult] = None
        self.links: Dict[int, LinkResult] = {}                     # message window (days) -> linkage
        self.primary_window = int(cfg.msg_window_days)
        self._msgs = None
        if mpath is not None and mpath.exists():
            xw = cfg.path("facility_crosswalk")
            self._xw = pd.read_csv(xw, dtype=str) if (xw is not None and xw.exists()) else None
            self._msgs = read_messages(mpath, cfg.message_columns or {})
            self.link = self.link_for(self.primary_window)
            for w in (cfg.window_compare or []):
                self.link_for(int(w))
        else:
            log(f"[messages] no message file at {mpath}: message tokens are off for every arm")
        # encoders
        register_ner_encoder(str(cfg.ner_model_path), bool(cfg.allow_synthetic))
        self._stores: Dict[str, Any] = {}
        self._ev: Dict[Tuple[str, str, bool, int], EventInputs] = {}
        self._concepts: Dict[Tuple[str, bool, int], ExtractionResult] = {}
        self._node_basis: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------------------------------------
    def link_for(self, window: Optional[int]) -> Optional[LinkResult]:
        """Message linkage for a window (days before the transfer day); None = primary window. None if there is no message file."""
        if self._msgs is None:
            return None
        w = self.primary_window if window is None else int(window)
        if w not in self.links:
            c = self.cfg
            self.links[w] = link_messages(self._msgs, self.sv.df, self.resident, self.t0, w, float(c.fuzzy_threshold), self._xw,
                                          int(c.transfer_date_tolerance_days), use_facility=bool(c.link_use_facility))
            self.log(f"[messages] window {w} d: {self.links[w].audit['n_events_with_messages']} of {self.n} events have linked pre-transfer messages")
        return self.links[w]

    def messages_for(self, window: Optional[int] = None) -> Optional[List[List[Dict[str, Any]]]]:
        lk = self.link_for(window)
        return lk.event_messages if lk is not None else None

    @property
    def event_messages(self) -> Optional[List[List[Dict[str, Any]]]]:
        return self.messages_for(None)

    def store(self, key: str):
        if key not in self._stores:
            spec = ENC.resolve_encoder(key, allow_synthetic=bool(self.cfg.allow_synthetic))
            self._stores[key] = ENC.EmbeddingStore(spec, cache_dir=self.cache_dir / "embeddings", device=None if self.cfg.train.get("device") == "auto" else self.cfg.train.get("device"))
        return self._stores[key]

    def embedder(self, key: str):
        st = self.store(key)
        return lambda texts: st.get(list(texts))[0]

    def extractor(self, tax: Taxonomy):
        p = str(self.cfg.ner_model_path)
        if (PLACEHOLDER_MARK in p or not Path(p).exists()):
            if not self.cfg.allow_lexicon_standin:
                raise FileNotFoundError(f"ner_model_path {p!r} is a placeholder or missing. Set it to the local 4M NER checkpoint "
                                        "(or, for a clearly labelled stand-in run only, allow_lexicon_standin: true).")
            return LexiconSpanExtractor(tax)
        if not hasattr(self, "_hf"):
            self._hf = HFSpanExtractor(p, dict(self.cfg.ner_label_map), min_score=float(self.cfg.ner_min_score),
                                       batch_size=int(self.cfg.ner_batch_size or 32))
        return self._hf

    def release_gpu(self) -> None:
        """Unload the encoders / NER model once their outputs are cached (they reload automatically if new texts appear); frees GPU memory."""
        for st in self._stores.values():
            st._model, st._tok = None, None
        if hasattr(self, "_hf"):
            self._hf._pipe = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def concepts(self, tax_name: str, masked: bool, window: Optional[int] = None) -> ExtractionResult:
        w = self.primary_window if window is None else int(window)
        k = (tax_name, masked, w)
        if k not in self._concepts:
            tax = self.tax[tax_name]
            mapper = ConceptMapper(tax, self.store(self.cfg.mapper_encoder), float(self.cfg.map_threshold))
            pipe = ConceptPipeline(self.extractor(tax), mapper, self.cache_dir / "concepts")
            self._concepts[k] = pipe.run(self.notes.texts(masked), self.messages_for(w))
            self.log(f"[concepts] taxonomy={tax_name} masked={masked} window={w}: {json.dumps(self._concepts[k].stats['hits_per_m'])}")
        return self._concepts[k]

    def event_inputs(self, tax_name: str, enc: str, masked: bool, window: Optional[int] = None) -> EventInputs:
        w = self.primary_window if window is None else int(window)
        k = (tax_name, enc, masked, w)
        if k not in self._ev:
            emb = self.embedder(enc)
            self._ev[k] = build_event_inputs(self.notes.texts(masked), emb, self.concepts(tax_name, masked, w).hits, self.messages_for(w), emb,
                                             int(self.cfg.k_concepts), int(self.cfg.k_msg_concepts))
            self.node_basis(tax_name)
            self.release_gpu()
        return self._ev[k]

    def node_basis(self, tax_name: str, dim: int = 64) -> np.ndarray:
        """Taxonomy-initialised concept basis: primary-encoder embedding of each node's text, PCA to `dim` (taxonomy only: no event data)."""
        if tax_name not in self._node_basis:
            tax = self.tax[tax_name]
            V = self.embedder(self.cfg.primary_encoder)([tax.node_text(i) for i in range(tax.n)])
            k = int(min(dim, V.shape[0] - 1, V.shape[1]))
            Z = PCA(n_components=k, random_state=0).fit_transform(V)
            self._node_basis[tax_name] = (Z / max(Z.std(), 1e-6)).astype(np.float32)
        return self._node_basis[tax_name]

    def v11_texts(self) -> Dict[str, List[str]]:
        """Corpora for the previous best model. source 'aim3' (default): EXACTLY the transformer's text -
          survey_notes        every note field the transformer uses, hindsight-masked as in TX (one document per event, fields labelled)
          care_team_messages  the linked pre-transfer messages of the primary window, in time order (empty when the event has none)
        source 'v11': the original v11 corpora (raw Q28 + Q33), to reproduce the earlier package exactly."""
        v = dict(self.cfg.v11_views)
        if v.get("source", "aim3") == "v11":
            from mine4ms11re.narratives import build_corpora

            corp = build_corpora(self.sv.df)
            return {c: corp[c] for c in v["corpora"]}
        nt = self.notes.texts(bool(self.cfg.hindsight_mask))
        notes = [" ".join(f"[{f}] {nt[f][i]}" for f in self.notes.fields if nt[f][i]) for i in range(self.n)]
        out = {"survey_notes": notes}
        em = self.event_messages
        if em is not None:
            out["care_team_messages"] = [" ".join(m["text"] for m in ms) for ms in em]
        return out

    def v11_concepts_from_aim3(self) -> bool:
        v = dict(self.cfg.v11_views)
        return v.get("source", "aim3") == "aim3" and v.get("concept_source", "aim3") == "aim3"

    def v11_view_list(self) -> List[str]:
        """v11 views computed by the v11 code; 'concept' is dropped when the transformer's 4M concepts replace it."""
        views = list(self.cfg.v11_views["views"])
        return [x for x in views if not (x == "concept" and self.v11_concepts_from_aim3())]

    def v11_inputs(self):
        """v11 views (TF-IDF, BioClinical-ModernBERT SVD, 34 Age-Friendly 4M concept signals, 7 process concepts) over `v11_texts()`.
        Built once; the reducers are fitted per fold on the training events."""
        if getattr(self, "_v11", None) is None:
            from mine4ms11re.views import ViewInputs

            v = dict(self.cfg.v11_views)
            texts = self.v11_texts()
            view_cfg = {k: v[k] for k in ("tfidf_dim", "concept_k", "concept_encoder", "embedding_encoder", "embedding_dim", "process_encoder")}
            dev = None if self.cfg.train.get("device") == "auto" else self.cfg.train.get("device")
            self._v11 = ViewInputs(texts, self.v11_view_list(), view_cfg, allow_synthetic_encoder=bool(self.cfg.allow_synthetic),
                                   embedding_cache_dir=str(self.cache_dir / "embeddings"), device=dev)
            for cell in (self._v11._store.__closure__ or []):           # unload the v11 encoders from the GPU (anchors are computed)
                if isinstance(cell.cell_contents, dict):
                    for st in cell.cell_contents.values():
                        st._model, st._tok = None, None
            self.release_gpu()
            self.log(f"[v11 views] source {v.get('source', 'aim3')}: corpora {list(texts)} x views {self.v11_view_list()}"
                     f"{' + transformer 4M concepts' if self.v11_concepts_from_aim3() else ''}; "
                     f"present {[int(sum(bool(t) for t in x)) for x in texts.values()]}")
        return self._v11

    def summary(self) -> Dict[str, Any]:
        out = {"n_events": self.n, "prevalence": float(self.y.mean()), "n_residents": int(len(set(self.resident))), "n_facilities": int(len(set(self.facility))),
               "structured_columns": int(self.block.X.shape[1]), "structured_set": self.cfg.structured_set,
               "taxonomies": {k: {kk: vv for kk, vv in audit_taxonomy(t).items() if kk != "duplicate_surface_forms"} for k, t in self.tax.items()},
               "note_fields": self.notes.fields, "hindsight_lexicon": self.notes.lexicon_version,
               "messages": self.link.audit if self.link is not None else None,
               "messages_by_window": {w: lk.audit for w, lk in sorted(self.links.items())}, "survey_meta": {k: v for k, v in self.sv.meta.items() if k != "resident_linkage"}}
        return out
