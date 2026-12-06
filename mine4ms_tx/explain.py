"""
Explanation outputs of the transformer (computed on HELD-OUT events with the fold model that did not see them).

  per_m_head_attribution  per-M attribution FROM THE DOMAIN HEADS (design): change in the fixed logit when the domain-dedicated head of one M is
                       switched off in the early layers (its output zeroed before 'concat heads + linear')
  per_m_occlusion      per-M attribution by input removal: change in the fixed logit when every token of one M is removed (its concept tokens and
                       its tagged structured-field tokens masked); the not-documented token of that M stays, as when nothing is documented
  sum_attention        where the [SUM] token looks: share of its attention on each token group (each M, note fields, messages), per layer
  relation_weights     the learned ontology bias b(relation) per layer x head x relation type (an interpretable finding in itself)
  integrated_gradients token-level attributions (IG on the token embeddings, zero baseline) traced back to evidence: structured feature name,
                       note field, or the concept's source span (field / message, text, character offsets) = the Evidence Layer
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from .concepts import ASSERTIONS
from .model import T_CONCEPT, T_FIELD, T_MSG, T_NOTDOC, T_NOTE, T_SUM
from .ontology import M_ORDER, REL_TYPES, Taxonomy


def _batches(idx: np.ndarray, bs: int = 256):
    for s in range(0, len(idx), bs):
        yield idx[s:s + bs]


@torch.no_grad()
def per_m_head_attribution(model, dd, idx: np.ndarray) -> pd.DataFrame:
    """Logit change when the domain head of each M is switched off in every early layer (empty if the model has no domain heads)."""
    model.eval()
    nd = min(model.cfg.n_domain_heads, 4)
    if nd == 0 or not len(model.early):
        return pd.DataFrame()
    rows = []
    for j in _batches(idx):
        b = dd.batch(j)
        base = model(b).cpu().numpy()
        out = {"event": j, "logit": base}
        for m in range(nd):
            out["delta_" + M_ORDER[m]] = base - model(b, head_off=m).cpu().numpy()
        rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True)


@torch.no_grad()
def per_m_occlusion(model, dd, idx: np.ndarray) -> pd.DataFrame:
    model.eval()
    fm = model.field_M.bool()
    rows = []
    for j in _batches(idx):
        b = dd.batch(j)
        base = model(b).cpu().numpy()
        out = {"event": j, "logit": base}
        for m in range(4):
            bb = dict(b)
            if fm.shape[0]:
                bb["field_mask"] = ~fm[:, m][None, :].expand(len(j), -1)
            bb["c_mask"] = b["c_mask"] & (b["c_m"] != m)
            out["delta_" + M_ORDER[m]] = base - model(bb).cpu().numpy()
        rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


@torch.no_grad()
def sum_attention(model, dd, idx: np.ndarray) -> pd.DataFrame:
    """Mean share of the [SUM] token's attention (over heads and events) on: each M's tokens, note-field tokens, message token, untagged fields."""
    model.eval()
    acc, n = None, 0
    for j in _batches(idx):
        z, attn, meta = model(dd.batch(j), need_attn=True)
        M, tt = meta["M"], meta["type"]
        groups = {M_ORDER[m]: (M[:, :, m] > 0).float() for m in range(4)}
        groups["note_fields"] = (tt == T_NOTE).float()
        groups["message"] = (tt == T_MSG).float()
        groups["untagged_fields"] = ((tt == T_FIELD) & (M.sum(-1) == 0)).float()
        res = []
        for li, a in enumerate(attn):                                           # a: (B, H, T)
            for h in range(a.shape[1]):
                res.append([float((a[:, h, :] * g).sum(-1).sum()) for g in groups.values()])
        res = np.array(res)
        acc = res if acc is None else acc + res
        n += len(j)
    L = len(model.early) + len(model.late)
    H = model.cfg.n_heads
    rows = []
    k = 0
    for li in range(L):
        for h in range(H):
            kind = ("domain:" + M_ORDER[h] if (li < len(model.early) and h < min(model.cfg.n_domain_heads, 4)) else "shared")
            rows.append({"layer": li, "stage": "early" if li < len(model.early) else "late", "head": h, "head_kind": kind,
                         **{g: acc[k, gi] / n for gi, g in enumerate(["what_matters", "medication", "mentation", "mobility", "note_fields", "message", "untagged_fields"])}})
            k += 1
    return pd.DataFrame(rows)


def relation_weights(model) -> pd.DataFrame:
    rows = []
    for li, blk in enumerate(list(model.early) + list(model.late)):
        rb = blk.attn.rel_bias
        if rb is None:
            continue
        W = rb.detach().cpu().numpy()
        for h in range(W.shape[0]):
            for r, name in enumerate(REL_TYPES):
                rows.append({"layer": li, "stage": "early" if li < len(model.early) else "late", "head": h, "relation": name, "bias": float(W[h, r])})
    return pd.DataFrame(rows)


def integrated_gradients(model, dd, idx: np.ndarray, ev, field_names: Sequence[str], tax: Taxonomy, steps: int = 32, top: int = 12) -> pd.DataFrame:
    """Top tokens per event by |IG| with their evidence. The baseline sets every token embedding except [SUM] to zero."""
    model.eval()
    rows = []
    for i in idx:
        b = dd.batch(np.array([i]))
        with torch.no_grad():
            E, meta = model.embed(b)
        E = E.detach()
        E0 = E.clone()
        E0[:, 1:] = 0.0
        grads = torch.zeros_like(E)
        for a in torch.linspace(1.0 / steps, 1.0, steps, device=E.device):
            Ea = (E0 + a * (E - E0)).requires_grad_(True)
            z = model.fixed_logit_from_E(Ea, meta, b.get("offset"))
            g, = torch.autograd.grad(z.sum(), Ea)
            grads += g
        ig = ((E - E0) * grads / steps).sum(-1)[0].cpu().numpy()
        tt = meta["type"][0].cpu().numpy()
        valid = meta["valid"][0].cpu().numpy()
        # token -> evidence
        f_i = n_i = c_i = d_i = 0
        ev_rows = []
        for t in range(len(tt)):
            ty = tt[t]
            desc = dict(kind="", evidence="", field="", span="", m="", assertion="")
            if ty == T_SUM:
                desc.update(kind="sum")
            elif ty == T_FIELD:
                desc.update(kind="structured_field", evidence=field_names[f_i])
                f_i += 1
            elif ty == T_NOTE:
                desc.update(kind="note_field", field=ev.note_fields[n_i], evidence="whole note field " + ev.note_fields[n_i])
                n_i += 1
            elif ty == T_CONCEPT:
                h = ev.c_ref[i][c_i]
                if h is not None:
                    desc.update(kind="concept_" + h.source, evidence=tax.labels[h.node], field=h.field, span=f"{h.span_text} [{h.start}:{h.end}]",
                                m=M_ORDER[h.m], assertion=ASSERTIONS[h.assertion])
                c_i += 1
            elif ty == T_NOTDOC:
                desc.update(kind="not_documented", m=M_ORDER[d_i], evidence="not documented: " + M_ORDER[d_i])
                d_i += 1
            elif ty == T_MSG:
                desc.update(kind="message_pooled", evidence=f"{int(ev.msg_count[i])} messages, median {ev.msg_hours[i]:.0f} h before transfer")
            if valid[t] and ty != T_SUM:
                ev_rows.append({"event": int(i), "token": t, "ig": float(ig[t]), **desc})
        ev_rows.sort(key=lambda r: -abs(r["ig"]))
        rows += ev_rows[:top]
    return pd.DataFrame(rows)


def to_feature(name: str) -> str:
    """'stay_goal_type=2' / 'vital_spo2_min__miss' / 'x__proxy' column names -> the survey-derived feature they belong to."""
    n = name[:-6] if name.endswith("__miss") else name
    n = n.split("=")[0]
    return n[:-7] if n.endswith("__proxy") else n


def field_ig_importance(ig_df: pd.DataFrame) -> pd.Series:
    """Mean |IG| per structured FEATURE over explained events (summed over a feature's tokens when one-hot tokens are used)."""
    d = ig_df[ig_df["kind"] == "structured_field"]
    if not len(d):
        return pd.Series(dtype=float)
    d = d.assign(feature=d["evidence"].map(to_feature), a=d["ig"].abs())
    return d.groupby(["event", "feature"])["a"].sum().groupby("feature").mean()


def xgb_shap_importance(learner, X_te: np.ndarray, names: Sequence[str]) -> pd.Series:
    """Mean |SHAP| (XGBoost TreeSHAP, pred_contribs) per FEATURE on the test events, for the structured gradient-boosting baseline."""
    import xgboost as xgb

    kind, mdl = learner.bundle.model.model_                          # BackfitTrees stores ("xgb", XGBClassifier)
    if kind != "xgb":
        raise ValueError(f"no XGBoost model to explain ({kind})")
    booster = mdl.get_booster()
    contrib = booster.predict(xgb.DMatrix(np.asarray(X_te, np.float32)), pred_contribs=True)[:, : len(names)]
    df = pd.DataFrame(np.abs(contrib), columns=list(names))
    per_col = df.T.groupby(df.columns.map(to_feature)).sum().T          # sum over a feature's columns, per event
    return per_col.mean(axis=0)
