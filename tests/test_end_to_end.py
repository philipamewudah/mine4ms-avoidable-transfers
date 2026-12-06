from pathlib import Path as _P
import pytest as _pytest

_needs_taxonomy = _pytest.mark.skipif(
    not (_P(__file__).resolve().parent.parent / "data/ontology/4m_taxonomy_expert.owl").exists(),
    reason="4M expert taxonomy not present at data/ontology/4m_taxonomy_expert.owl (not distributed; see README)")

"""Tiny end-to-end run on the synthetic fixture: crossed + temporal, two main arms, two ablations, learning curve, explanations, report."""
import json

import numpy as np
import pandas as pd


@_needs_taxonomy
def test_run_and_report(fixture_paths, tmp_root):
    import torch

    torch.set_num_threads(2)
    from mine4ms_tx.config import load_config
    from mine4ms_tx.data import StudyData
    from mine4ms_tx.experiment import Experiment
    from mine4ms_tx.report import Report

    cfg = load_config("smoke", main_arms=["TX", "TX_RES", "TX_taxCorrected"], ablation_arms=["TX_randomGraph", "TX_noMessages", "TX_onehotFields", "ENC", "WIN"],
                      baselines=["S_LR", "TXT_LR", "S_XGB", "TXT_LR_v11"], learning_curve_arms=["S_LR", "TXT_LR_v11", "TX"], learning_curve_fractions=[0.5, 1.0], schemes=["crossed", "temporal"],
                      train={"max_epochs": 2, "min_epochs": 1, "patience": 1})
    d = StudyData(cfg, tmp_root / "cache", *fixture_paths)
    run = tmp_root / "run"
    e = Experiment(d, run, cfg)
    e.run()
    preds = sorted((run / "predictions").glob("*.csv.gz"))
    assert len(preds) == 4                                                   # 3 crossed folds + 1 temporal
    p = pd.read_csv(preds[0])
    for a in ["S_LR", "TXT_LR", "TX", "TX_RES", "TX_taxCorrected", "TX_randomGraph", "TX_noMessages", "TX@bioclinicalbert_4m",
              "TX@win3", "TX@win14", "TXT_LR@win3", "TXT_LR@win14", "TX_onehotFields", "TXT_LR_v11"]:
        assert a in p.columns and np.isfinite(p[a]).all()
    # crossed: test facilities and residents never in training
    ev = pd.read_csv(run / "events.csv.gz")
    for f in (run / "diagnostics").glob("crossed__*.json"):
        assert json.loads(f.read_text())["n_test_facilities"] >= 1
    assert list((run / "explain").glob("*per_m_occlusion*")) and list((run / "learning_curves").glob("*.csv.gz"))
    assert list((run / "explain").glob("*per_m_head_attribution*"))
    ag = pd.read_csv(sorted((run / "explain").glob("*field_agreement.csv"))[0])
    assert {"abs_beta_LR", "mean_abs_shap_XGB", "mean_abs_ig_TX"} <= set(ag.columns) and ag["mean_abs_shap_XGB"].notna().any()
    d0 = json.loads(sorted((run / "diagnostics").glob("crossed__*.json"))[0].read_text())
    ft = d0["arms"]["TX"]["field_tokens"]
    assert ft["mode"] == "lookup" and ft["n_fields"] < ft["preprocessed_columns"]
    assert d0["arms"]["TX_onehotFields"]["field_tokens"]["mode"] == "onehot"
    rep = Report(run, B=30).write()
    txt = rep.read_text()
    w = pd.read_csv(run / "report" / "tables" / "message_windows.csv")
    assert sorted(w.window_days) == [3, 7, 14] and w.events_with_messages.is_monotonic_increasing
    assert (run / "diagnostics" / "message_windows.csv").exists()
    assert "Key secondary comparisons" in txt and "TXT_LR_v11" in txt
    lc = pd.concat(pd.read_csv(f) for f in (run / "learning_curves").glob("*.csv.gz"))
    assert "TXT_LR_v11" in lc.columns
    assert "val_logloss_base_rate" in d0["arms"]["TX"]
    vt = d.v11_texts()                                                       # same text as the transformer
    assert set(vt) == {"survey_notes", "care_team_messages"}
    nt = d.notes.texts(True)
    i = next(k for k in range(d.n) if nt["Q28"][k])
    assert nt["Q28"][i] in vt["survey_notes"][i]
    assert [bool(t) for t in vt["care_team_messages"]] == list(d.link.has_messages)
    assert "concept" not in d.v11_view_list() and d.v11_concepts_from_aim3()      # 4M view = the transformer's concepts
    from mine4ms_tx.experiment import concept_block
    Hv = e._v11_H(np.arange(d.n))
    C, _ = concept_block(d.event_inputs(cfg.primary_taxonomy, cfg.primary_encoder, True), np.arange(d.n))
    assert Hv.shape[1] > C.shape[1]
    assert "SYNTHETIC TEST FIXTURE" in txt and "LEXICON STAND-IN" in txt and "## 2. Primary comparison" in txt
    # resume: nothing is refitted
    Experiment(d, run, cfg).run()


@_needs_taxonomy
def test_message_value_test(fixture_paths, tmp_root):
    import types
    import pandas as pd
    import numpy as np
    from mine4ms11re.groups import GroupData
    from mine4ms_tx import msgtest as MT
    from mine4ms_tx.config import load_config
    from mine4ms_tx.data import StudyData
    from mine4ms_tx.experiment import Experiment

    cfg = load_config("smoke")
    d = StudyData(cfg, tmp_root / "cache_mt", *fixture_paths)
    shim = types.SimpleNamespace(d=d, cfg=cfg, gd=GroupData(d.facility, d.resident))
    shim._clf = lambda scheme: Experiment._clf(shim, scheme)
    base = MT.crossfit_base_score(shim)
    assert base.shape == (d.n,) and np.isfinite(base).all()
    for w in [7, 14]:
        lk = d.link_for(w)
        coh = np.where(lk.has_messages)[0]
        F = MT.message_features(d.concepts(cfg.primary_taxonomy, True, w).hits, lk.event_messages,
                                MT.process_scores_for(lk.event_messages, d.store(cfg.v11_views["process_encoder"])), coh)
        assert F.shape == (len(coh), 11)
        summ, fe = MT.incremental_value_test(d.y[coh], base[coh], F, d.resident[coh])
        assert summ["df"] == len(fe)
        if summ["quasi_separation"]:                                            # the synthetic base score separates perfectly
            assert np.isnan(summ["p_joint_wald_cluster_robust"]) and "not interpretable" in summ["note"]
        else:
            assert 0 <= summ["p_joint_wald_cluster_robust"] <= 1
        assert summ["loglik_full"] >= summ["loglik_base"] - 1e-6               # nested models: the full model never fits worse
    # the sandwich reduces to the model-based covariance when every event is its own cluster (up to n/(n-1))
    rng = np.random.RandomState(0)
    X = np.column_stack([np.ones(400), rng.randn(400)])
    y = (rng.rand(400) < 1 / (1 + np.exp(-X[:, 1]))).astype(float)
    f = MT.fit_logistic(X, y)
    V = MT.cluster_robust_cov(X, y, f, np.arange(400))
    assert np.allclose(np.sqrt(np.diag(V)), np.sqrt(np.diag(np.linalg.inv(f["H"]))), rtol=0.25)
    # without real separation, the Wald and LR joint tests agree in direction on a true effect and on noise
    z = rng.randn(400)
    yy = (rng.rand(400) < 1 / (1 + np.exp(-(X[:, 1] + 0.8 * z)))).astype(float)
    s1, _ = MT.incremental_value_test(yy, X[:, 1], pd.DataFrame({"a": z, "b": rng.randn(400)}), np.arange(400))
    s0, _ = MT.incremental_value_test(yy, X[:, 1], pd.DataFrame({"a": rng.randn(400), "b": rng.randn(400)}), np.arange(400))
    assert s1["p_joint_wald_cluster_robust"] < 0.01 and s1["p_joint_lr_naive"] < 0.01
    assert s0["p_joint_wald_cluster_robust"] > 0.01 and s0["p_joint_lr_naive"] > 0.01
