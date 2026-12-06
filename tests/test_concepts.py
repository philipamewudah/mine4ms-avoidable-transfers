from pathlib import Path

import pytest

from mine4ms11re.encoders import EmbeddingStore, resolve_encoder
from mine4ms_tx.concepts import ASSERTIONS, ConceptMapper, ConceptPipeline, HFSpanExtractor, LexiconSpanExtractor, Span, assert_status


@pytest.mark.parametrize("text,s,e,exp", [("denies pain", 7, 11, "negated"), ("possible pneumonia", 9, 18, "uncertain"),
                                          ("daughter has dementia", 13, 21, "other_person"), ("confused today", 0, 8, "affirmed"),
                                          ("no fever but confused", 13, 21, "affirmed"), ("daughter has dementia; possible fall", 13, 21, "other_person")])
def test_assertion(text, s, e, exp):
    assert assert_status(text, s, e) == exp


def test_placeholder_ner_path_refused():
    with pytest.raises(FileNotFoundError):
        HFSpanExtractor("PLACEHOLDER/path/to/model", {})


def test_mapper_and_pipeline(tax, tmp_root):
    t = tax["corrected"]
    st = EmbeddingStore(resolve_encoder("SYNTHETIC_HASH", allow_synthetic=True), cache_dir=tmp_root / "emb")
    mp = ConceptMapper(t, st, 0.8)
    (n, c, how), = mp.map([Span(0, 5, "Lasix", 1, 1.0)])
    assert t.nodes[n] == "diuretics" and how == "exact"
    (n2, _, how2), = mp.map([Span(0, 9, "zxqv blorp", 2, 1.0)])
    assert t.m_of[n2] == 2                      # restricted to the span's M (an M-level token if nothing is close)
    pl = ConceptPipeline(LexiconSpanExtractor(t), mp, tmp_root / "cc")
    r = pl.run({"Q28": ["No confusion. Daughter has dementia. Unsteady gait."]}, [[{"text": "waiting on Lasix", "hours_before": 20.0}]])
    got = {(t.labels[h.node], ASSERTIONS[h.assertion], h.source) for h in r.hits[0]}
    assert ("confusion", "negated", "note") in got and ("dementia", "other_person", "note") in got and ("diuretics", "affirmed", "message") in got
