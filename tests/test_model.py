import numpy as np
import torch

from mine4ms_tx.model import AvoidableTransferTransformer, TxConfig, T_FIELD
from mine4ms_tx.ontology import REL


def _toy(tax, ontology_bias=True, n_domain=4):
    t = tax["original"]
    p, F, K, E = 5, 2, 3, 6
    field_M = np.zeros((p, 4), np.float32)
    field_M[0, 0] = field_M[1, 3] = 1
    anchor = np.array([t.root_of_m(0), t.index()["Falls"], -1, -1, -1])
    cfg = TxConfig(d_model=16, n_heads=8, n_domain_heads=n_domain, layers_early=1, layers_late=1, dropout=0.0, attn_dropout=0.0, ontology_bias=ontology_bias)
    m = AvoidableTransferTransformer(cfg, 3, 2, 6, field_M, anchor, F, E, np.random.randn(t.n, 4).astype(np.float32), t.relation_matrix(),
                                     np.array([t.root_of_m(k) for k in range(4)]), 3, 5)
    B = 4
    b = {"num_x": torch.randn(B, 3), "num_miss": torch.zeros(B, 3), "cat": torch.tensor([[0, 3], [1, 4], [2, 5], [1, 3]]), "note": torch.randn(B, F, E), "note_mask": torch.tensor([[1, 0]] * B, dtype=torch.bool),
         "c_node": torch.tensor([[t.index()["benzodiazepines"], t.index()["confusion"], -1]] * B), "c_m": torch.tensor([[1, 2, -1]] * B),
         "c_assert": torch.zeros(B, K, dtype=torch.long), "c_src": torch.tensor([[0, 1, -1]] * B), "c_conf": torch.ones(B, K), "c_hours": torch.ones(B, K) * 10,
         "c_mask": torch.tensor([[1, 1, 0]] * B, dtype=torch.bool), "msg": torch.randn(B, E), "msg_mask": torch.tensor([1, 0, 1, 0], dtype=torch.bool),
         "msg_hours": torch.ones(B) * 30, "fac": torch.tensor([0, 1, -1, 2]), "res": torch.tensor([0, -1, 2, 3])}
    return m, b, t


def test_forward_backward_and_domain_mask(tax):
    m, b, t = _toy(tax)
    z, attn, meta = m(b, need_attn=True)
    assert z.shape == (4,) and torch.isfinite(z).all()
    (z.sum() + m.re_offset(b["fac"], b["res"]).sum()).backward()
    assert m.f_w.grad is not None and m.cat_emb.weight.grad is not None and m.early[0].attn.rel_bias.grad is not None
    assert int((meta["type"][0] == T_FIELD).sum()) == 5                    # one token per field (3 numerical + 2 categorical)
    a = attn[0]                                          # early layer: attention of [SUM], (B, H, T)
    M = meta["M"]
    for h in range(4):                                   # domain head h only looks at tokens tagged with M h
        assert torch.all(a[:, h, :][M[:, :, h] == 0] == 0)
        assert torch.allclose(a[:, h, :].sum(-1), torch.ones(4))
    assert (a[:, 4:, :][:, :, (meta["type"][0] == T_FIELD)].sum() > 0)       # shared heads see untagged fields


def test_relations(tax):
    m, b, t = _toy(tax)
    E, meta = m.embed(b)
    R = m.relations(meta)
    nd = meta["node"][0]
    i_benzo = int((nd == t.index()["benzodiazepines"]).nonzero()[0])
    i_falls = int((nd == t.index()["Falls"]).nonzero()[0])
    assert int(R[0, i_benzo, i_falls]) == REL["cross_m"]
    assert int(R[0, 0, 1]) == REL["none"]                # [SUM] has no node / M


def test_message_dropout_and_no_domain_heads(tax):
    m, b, t = _toy(tax, n_domain=0)
    E, meta = m.embed(b, drop_messages=torch.tensor([True, False, True, False]))
    assert not meta["valid"][0, -1] and not meta["valid"][2, -1]          # message token hidden
    z = m(b)
    assert torch.isfinite(z).all()


def test_head_ablation_changes_logit(tax):
    m, b, t = _toy(tax)
    m.eval()
    with torch.no_grad():
        z = m(b)
        assert not torch.allclose(z, m(b, head_off=1))


def test_field_tokenizer_one_token_per_field():
    import pandas as pd
    from mine4ms_tx.fields import FieldTokenizer

    colmeta = pd.DataFrame({"column": ["age", "goal=1", "goal=2", "goal=3", "dnr_flag", "spo2"], "feature": ["age", "goal", "goal", "goal", "dnr_flag", "spo2"],
                            "kind": ["cont", "bin", "bin", "bin", "bin", "cont"]})
    names = ["age", "goal=1", "goal=2", "goal=3", "dnr_flag", "spo2", "spo2__miss"]
    rng = np.random.RandomState(0)
    n = 60
    g = rng.randint(0, 4, n)                                               # 0 = none of the levels
    X = np.column_stack([rng.randn(n), g == 1, g == 2, g == 3, rng.rand(n) > 0.5, rng.randn(n), rng.rand(n) < 0.2]).astype(np.float32)
    X[X[:, 6] > 0.5, 5] = 0.0
    tok = FieldTokenizer("lookup", min_count=1).fit(names, colmeta, X, np.arange(n))
    assert tok.features == ["age", "spo2", "goal", "dnr_flag"] and tok.n_num == 2 and tok.n_cat == 2
    Fd = tok.transform(X)
    assert Fd["num_x"].shape == (n, 2) and (Fd["num_miss"][:, 1] == X[:, 6]).all()
    goal = Fd["cat"][:, 0]
    assert len(set(goal)) == 4 and len(set(Fd["cat"][:, 1])) == 2 and set(goal).isdisjoint(set(Fd["cat"][:, 1]))
    oh = FieldTokenizer("onehot").fit(names, colmeta, X, np.arange(n))
    assert oh.features == names and oh.n_cat == 0


def test_residual_head_starts_at_offset(tax):
    from dataclasses import replace
    m, b, t = _toy(tax)
    cfg = replace(m.cfg, zero_init_head=True)
    m2 = AvoidableTransferTransformer(cfg, 3, 2, 6, m.field_M.numpy(), m.field_anchor.numpy(), 2, 6, m.node_basis.numpy(), m.R.numpy(),
                                      m.root_of_m.numpy(), 3, 5)
    b["offset"] = torch.tensor([0.3, -1.2, 2.0, 0.0])
    m2.eval()
    with torch.no_grad():
        assert torch.allclose(m2(b), b["offset"])                      # the residual transformer starts exactly at the GLMM logit
    z = m2(b).sum()
    z.backward()
    assert m2.head[-1].weight.grad.abs().sum() > 0                      # and can still learn
