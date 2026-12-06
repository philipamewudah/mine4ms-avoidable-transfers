"""
4M concept extraction = Aim 1 span finder + interim Aim 2 span->concept mapper + assertion status.

  1. SPANS      `HFSpanExtractor`: the fine-tuned BioClinicalBERT 4M entity recogniser (local checkpoint; path in the config, a placeholder
                until the real path is filled in). Hugging Face token-classification, long texts in overlapping 512-token windows.
                Its labels are mapped to the four Ms by `ner_label_map` (preflight prints the model's own labels so the map can be checked).
                `LexiconSpanExtractor` (taxonomy surface forms) exists for the software tests and is refused on real runs unless
                `allow_lexicon_standin: true` is set explicitly (it is then reported as a stand-in in every table).
  2. ASSERTION  rule-based ConText-style status per span: affirmed | negated | uncertain | other_person (family member etc.), unless the NER
                labels already carry it.
  3. MAPPING    INTERIM Aim 2 stand-in (`ConceptMapper`): exact surface-form match to a taxonomy node (label or synonym, same M first);
                otherwise nearest node by cosine similarity of encoder embeddings (SapBERT by default, built for entity linking), restricted to
                the span's M; below `map_threshold` the span is kept as an M-level concept (the M root) and counted as 'unmapped'.
                The Aim 2 ontology-learning step will replace this class; nothing downstream depends on how a node was chosen.
Confidence of a concept = NER score x mapping confidence.  Results are cached per (extractor, taxonomy, mapper, text).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .ontology import M_ORDER, Taxonomy

ASSERTIONS = ["affirmed", "negated", "uncertain", "other_person"]
PLACEHOLDER_MARK = "PLACEHOLDER"


@dataclass
class Span:
    start: int
    end: int
    text: str
    m: int                      # M index, -1 if the extractor gives none
    score: float
    assertion: str = ""         # filled by the NER labels or by `assert_status`


@dataclass
class ConceptHit:
    node: int
    m: int
    assertion: int
    conf: float
    source: str                 # 'note' | 'message'
    field: str                  # note field (Q28 ...) or 'message'
    start: int
    end: int
    span_text: str
    map_method: str             # exact | embedding | m_level
    hours_before: float = 0.0   # messages only
    msg_index: int = -1


# ------------------------------------------------------------------------------------------------------ assertion status (ConText-lite)
_NEG = r"\b(?:no|not|denies|denied|deny|without|negative\s+for|free\s+of|absence\s+of|never|resolved|ruled\s+out|nor)\b"
_UNC = r"(?:\b(?:possible|possibly|suspected|suspect|suspicion|r/o|rule\s+out|may|might|could|concern\s+for|questionable|likely|probable|unclear|query|\?)\b|\?)"
_OTHER = r"\b(?:family|daughter|son|wife|husband|mother|father|sister|brother|spouse|roommate|poa|guardian)(?:'s)?\b"
_OTHER_HAS = r"\b(?:has|had|with|history\s+of|reports?\s+(?:she|he)\s+has)\b"
_TERM = re.compile(r"\b(?:but|however|although|except|which|who)\b|[;:]", re.I)


def assert_status(text: str, start: int, end: int, window: int = 6) -> str:
    """Status of the span text[start:end] from triggers in the same clause (up to `window` tokens before the span)."""
    s0 = max(text.rfind(".", 0, start), text.rfind("\n", 0, start)) + 1
    pre = text[s0:start]
    cut = list(_TERM.finditer(pre))
    if cut:
        pre = pre[cut[-1].end():]
    pre_toks = pre.split()[-window:]
    pre = " ".join(pre_toks).lower()
    e0 = min([x for x in (text.find(".", end), text.find("\n", end)) if x >= 0] or [len(text)])
    post = text[end:e0]
    pc = _TERM.search(post)
    post = " ".join((post[:pc.start()] if pc else post).split()[:3]).lower()
    if re.search(_OTHER, pre, re.I) and (re.search(_OTHER_HAS, pre, re.I) or len(pre_toks) <= 3):
        return "other_person"
    if re.search(_NEG, pre, re.I):
        return "negated"
    if re.search(_UNC, pre, re.I) or re.search(r"\?|\b(?:suspected|possible|likely)\b", post, re.I):
        return "uncertain"
    return "affirmed"


# ------------------------------------------------------------------------------------------------------ span extractors
class SpanExtractor:
    name = "base"
    is_standin = False

    def extract(self, texts: Sequence[str]) -> List[List[Span]]:
        raise NotImplementedError

    def fingerprint(self) -> str:
        return self.name


class LexiconSpanExtractor(SpanExtractor):
    """Taxonomy surface forms (labels + synonyms, >= 4 characters) as whole-word matches; longest match wins. SOFTWARE TESTS / explicit stand-in."""
    is_standin = True

    def __init__(self, tax: Taxonomy):
        self.name = f"lexicon_standin[{tax.name}]"
        forms = []
        for i in range(tax.n):
            if tax.parent[i] < 0:
                continue
            for s in tax.surface_forms(i):
                s = s.strip().lower()
                if len(s) >= 4:
                    forms.append((s, tax.m_of[i]))
        forms.sort(key=lambda x: -len(x[0]))
        self.forms = forms
        self.rx = re.compile(r"\b(" + "|".join(re.escape(f) for f, _ in forms) + r")\b", re.I) if forms else None
        self.m_of = {}
        for f, m in forms:
            self.m_of.setdefault(f, m)

    def extract(self, texts: Sequence[str]) -> List[List[Span]]:
        out = []
        for t in texts:
            spans = []
            if t and self.rx is not None:
                for mt in self.rx.finditer(t):
                    spans.append(Span(mt.start(), mt.end(), mt.group(0), self.m_of.get(mt.group(0).lower(), -1), 1.0))
            out.append(spans)
        return out


class HFSpanExtractor(SpanExtractor):
    """Local Hugging Face token-classification checkpoint (the Aim 1 4M encoder). `label_map`: model label (without B-/I-) -> 'm' or 'm|assertion'
    with m in {what_matters, medication, mentation, mobility} and assertion in ASSERTIONS; labels mapped to '' are ignored (e.g. 'O')."""

    def __init__(self, path: str, label_map: Dict[str, str], device: Optional[str] = None, max_length: int = 512, stride: int = 128,
                 batch_size: int = 32, min_score: float = 0.5):
        if PLACEHOLDER_MARK in str(path) or not Path(path).exists():
            raise FileNotFoundError(f"4M NER checkpoint not found at {path!r}. Set `ner_model_path` in config/aim3.yaml to the local folder of the "
                                    "fine-tuned BioClinicalBERT 4M recogniser (software tests use the lexicon stand-in instead).")
        self.path, self.label_map, self.max_length, self.stride, self.bs, self.min_score = str(path), dict(label_map), max_length, stride, batch_size, min_score
        self.device = device
        self.name = "hf_ner:" + Path(path).name
        self._pipe = None

    def _ensure(self):
        if self._pipe is not None:
            return
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        from mine4ms11re.device import resolve_device

        dev = resolve_device(self.device)
        tok = AutoTokenizer.from_pretrained(self.path)
        model = AutoModelForTokenClassification.from_pretrained(self.path)
        if not getattr(tok, "is_fast", False):
            raise RuntimeError("the 4M NER tokenizer must be a fast tokenizer (tokenizer.json) to split long notes into overlapping windows")
        # many fine-tuned checkpoints do not record a maximum length (model_max_length = 1e30): then the pipeline never splits long notes
        # and BERT fails past 512 positions. Cap it at the model's position limit so every text is cut into overlapping 512-token windows.
        pos = int(getattr(model.config, "max_position_embeddings", 512) or 512)
        tok.model_max_length = min(int(self.max_length), pos, int(tok.model_max_length) if tok.model_max_length < 1e9 else pos)
        self.stride = min(int(self.stride), tok.model_max_length // 4)
        labels = sorted({re.sub(r"^[BIES]-", "", l) for l in model.config.id2label.values()})
        unknown = [l for l in labels if l not in self.label_map]
        if unknown:
            raise KeyError(f"NER labels {unknown} are not in ner_label_map {sorted(self.label_map)}. Map each to an M (or '' to ignore).")
        self._pipe = pipeline("token-classification", model=model, tokenizer=tok, aggregation_strategy="simple",
                              device=0 if dev.startswith("cuda") else -1, stride=self.stride)
        self.model_labels = labels

    def labels(self) -> List[str]:
        self._ensure()
        return self.model_labels

    def extract(self, texts: Sequence[str]) -> List[List[Span]]:
        """All non-empty texts go to the pipeline in one batched call (GPU batches of `batch_size`); results are returned in input order."""
        self._ensure()
        idx = [i for i, t in enumerate(texts) if t]
        res = self._pipe([texts[i] for i in idx], batch_size=self.bs) if idx else []
        by_i = dict(zip(idx, res))
        out: List[List[Span]] = []
        for i, t in enumerate(texts):
            ents = by_i.get(i, [])
            spans = []
            for e in ents:
                lab = self.label_map.get(re.sub(r"^[BIES]-", "", str(e.get("entity_group", e.get("entity", "")))), "")
                if not lab or float(e["score"]) < self.min_score:
                    continue
                m_name, _, a = lab.partition("|")
                spans.append(Span(int(e["start"]), int(e["end"]), t[int(e["start"]):int(e["end"])], M_ORDER.index(m_name), float(e["score"]), a))
            out.append(spans)
        return out

    def fingerprint(self) -> str:
        return self.name + "|" + json.dumps(self.label_map, sort_keys=True) + f"|{self.min_score}"


# ------------------------------------------------------------------------------------------------------ interim Aim 2 mapper
def _norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9&/ ]+", " ", s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"(?<=[a-z]{3})s\b", "", s)        # crude plural folding: 'falls' -> 'fall'


class ConceptMapper:
    def __init__(self, tax: Taxonomy, store, threshold: float = 0.80, restrict_to_m: bool = True):
        self.tax, self.store, self.threshold, self.restrict = tax, store, float(threshold), restrict_to_m
        self.exact: Dict[str, List[Tuple[int, int]]] = {}       # normalised form -> [(node, is_synonym)]
        for i in range(tax.n):
            for k, s in enumerate(tax.surface_forms(i)):
                self.exact.setdefault(_norm(s), []).append((i, int(k > 0)))
        vecs = store.get([tax.node_text(i) for i in range(tax.n)])[0]
        self.node_vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        self.name = f"mapper[{tax.name}|{getattr(store.spec, 'key', 'enc')}|{threshold}]"

    def map(self, spans: Sequence[Span]) -> List[Tuple[int, float, str]]:
        res: List[Optional[Tuple[int, float, str]]] = [None] * len(spans)
        todo = []
        for j, sp in enumerate(spans):
            cands = self.exact.get(_norm(sp.text), [])
            if cands:
                same = [c for c in cands if sp.m < 0 or self.tax.m_of[c[0]] == sp.m] or (cands if not self.restrict else [])
                if same:
                    best = sorted(same, key=lambda c: (c[1], -self.tax.depth(c[0])))[0][0]
                    res[j] = (best, 1.0, "exact")
                    continue
            todo.append(j)
        if todo:
            q = self.store.get([spans[j].text for j in todo])[0]
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            S = q @ self.node_vecs.T
            for r, j in enumerate(todo):
                m = spans[j].m
                cand = np.array([i for i in range(self.tax.n) if (m < 0 or self.tax.m_of[i] == m)]) if (self.restrict and m >= 0) else np.arange(self.tax.n)
                k = cand[int(np.argmax(S[r, cand]))]
                sim = float(S[r, k])
                if sim >= self.threshold:
                    res[j] = (int(k), sim, "embedding")
                else:
                    mm = m if m >= 0 else self.tax.m_of[k]
                    res[j] = (self.tax.root_of_m(mm), max(sim, 0.0), "m_level")
        return res  # type: ignore[return-value]


# ------------------------------------------------------------------------------------------------------ orchestration with cache
@dataclass
class ExtractionResult:
    hits: List[List[ConceptHit]]                 # per event
    stats: Dict[str, Any] = field(default_factory=dict)


def _key(*parts: str) -> str:
    return hashlib.sha256("||".join(parts).encode()).hexdigest()


class ConceptPipeline:
    def __init__(self, extractor: SpanExtractor, mapper: ConceptMapper, cache_dir: Optional[Path] = None):
        self.ex, self.mp = extractor, mapper
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._cache: Dict[str, Any] = {}
        self._cache_file = None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._cache_file = self.cache_dir / ("concepts_" + _key(extractor.fingerprint(), mapper.name)[:16] + ".pkl")
            if self._cache_file.exists():
                self._cache = pickle.loads(self._cache_file.read_bytes())

    def _text_hits(self, texts: List[str]) -> List[List[Tuple[Span, Tuple[int, float, str]]]]:
        keys = [_key(t) for t in texts]
        new = sorted({(k, t) for k, t in zip(keys, texts) if k not in self._cache and t})
        if new:
            spans = self.ex.extract([t for _, t in new])
            for (k, t), sp in zip(new, spans):
                for s in sp:
                    if not s.assertion:
                        s.assertion = assert_status(t, s.start, s.end)
                maps = self.mp.map(sp) if sp else []
                self._cache[k] = [(s, m) for s, m in zip(sp, maps)]
            if self._cache_file:
                self._cache_file.write_bytes(pickle.dumps(self._cache))
        return [self._cache.get(k, []) if t else [] for k, t in zip(keys, texts)]

    def run(self, note_texts: Dict[str, List[str]], event_messages: Optional[List[List[Dict[str, Any]]]] = None) -> ExtractionResult:
        n = len(next(iter(note_texts.values())))
        hits: List[List[ConceptHit]] = [[] for _ in range(n)]
        for f, texts in note_texts.items():
            for i, lst in enumerate(self._text_hits(list(texts))):
                for s, (node, mconf, how) in lst:
                    hits[i].append(ConceptHit(node, self.mp.tax.m_of[node], ASSERTIONS.index(s.assertion), float(s.score * mconf), "note", f,
                                              s.start, s.end, s.text, how))
        if event_messages is not None:
            flat = [(i, j, m["text"], m["hours_before"]) for i, ms in enumerate(event_messages) for j, m in enumerate(ms)]
            res = self._text_hits([x[2] for x in flat]) if flat else []
            for (i, j, _, hb), lst in zip(flat, res):
                for s, (node, mconf, how) in lst:
                    hits[i].append(ConceptHit(node, self.mp.tax.m_of[node], ASSERTIONS.index(s.assertion), float(s.score * mconf), "message", "message",
                                              s.start, s.end, s.text, how, float(hb), j))
        allh = [h for e in hits for h in e]
        stats = {"extractor": self.ex.fingerprint(), "extractor_is_standin": bool(self.ex.is_standin), "mapper": self.mp.name,
                 "n_hits": len(allh), "events_with_hits": int(sum(bool(e) for e in hits)),
                 "hits_per_m": {M_ORDER[m]: int(sum(h.m == m for h in allh)) for m in range(4)},
                 "assertion": {a: int(sum(h.assertion == k for h in allh)) for k, a in enumerate(ASSERTIONS)},
                 "map_method": {k: int(sum(h.map_method == k for h in allh)) for k in ("exact", "embedding", "m_level")},
                 "source": {k: int(sum(h.source == k for h in allh)) for k in ("note", "message")},
                 "distinct_nodes": int(len({h.node for h in allh}))}
        return ExtractionResult(hits, stats)


def hits_table(res: ExtractionResult, tax: Taxonomy) -> "pd.DataFrame":  # noqa: F821
    import pandas as pd

    rows = [dict(event=i, node=tax.nodes[h.node], label=tax.labels[h.node], m=M_ORDER[h.m], assertion=ASSERTIONS[h.assertion], conf=round(h.conf, 4),
                 source=h.source, field=h.field, span_text=h.span_text, map_method=h.map_method, hours_before=h.hours_before)
            for i, e in enumerate(res.hits) for h in e]
    return pd.DataFrame(rows)
