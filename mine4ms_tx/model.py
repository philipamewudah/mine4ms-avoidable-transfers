"""
The Aim 3 avoidable-transfer prediction transformer (bottom to top, as in the design figure).

Tokens (no positional encoding; position is replaced by meaning):
  [SUM]                       one learned summary token
  field tokens   (one per field) FT-Transformer feature tokenizer (fields.FieldTokenizer): numerical fields x*w_j + b_j + miss*w_miss_j,
                              categorical / binary fields a lookup table E[category] (incl. 'missing'); + field-identity embedding + the sum of the
                              4M domain-type embeddings of every M the field touches
  note-field tokens (F)       frozen-encoder vector of one survey note field (fold-wise PCA) -> linear, + note-field embedding (replaces position)
  concept tokens (K)          taxonomy-initialised node embedding (encoder vector of the node text, fixed basis + learned delta) + M-type + assertion
                              + source (note / message) embeddings, + time-to-transfer encoding for message concepts, x confidence
  not-documented tokens (4)   one learned token per M, always present (every domain head always has something to attend to)
  message token (1)           pooled message vector + time-to-transfer encoding (only events with linked messages; modality dropout in training)
Early layers (x L1): 8 heads = 4 domain-dedicated heads (head m may only attend to tokens tagged with M m: its concepts, its mapped fields and its
  not-documented token; whole note-field tokens are excluded) + 4 shared heads. Later layers (x L2): all heads unrestricted.
Every head of every layer: score = QK^T / sqrt(d_h) + b_layer,head(relation(i, j)), relation = taxonomy relation type between the two tokens'
  nodes (ontology.REL_TYPES); learned, initialised at 0 ('soft'). Post-LN residual blocks (Add & Norm, FFN d -> 4d -> d, GELU).
Head: [SUM] -> Linear -> GELU -> Dropout -> Linear = fixed logit (+ optional offset = cross-fitted GLMM fixed logit for the residual arm).
Random effects: logit = fixed + u_facility + v_resident (Gaussian prior penalty with tau_f, tau_r from the structured GLMM of the fold);
  unseen groups get 0 and logistic-normal attenuation; group dropout in training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ontology import REL, REL_TYPES

T_SUM, T_FIELD, T_NOTE, T_CONCEPT, T_NOTDOC, T_MSG = range(6)


@dataclass
class TxConfig:
    d_model: int = 256
    n_heads: int = 8
    n_domain_heads: int = 4            # early layers; 0 = ablation 'no domain-dedicated heads'
    layers_early: int = 2
    layers_late: int = 2
    ffn_mult: int = 4
    dropout: float = 0.2
    attn_dropout: float = 0.1
    ontology_bias: bool = True
    n_time_freq: int = 8
    use_notes: bool = True
    use_concepts: bool = True
    use_messages: bool = True
    use_fields: bool = True
    zero_init_head: bool = False       # residual arm: last layer starts at 0, so the model starts exactly at the offset (the GLMM logit)


def time_features(hours: torch.Tensor, n_freq: int) -> torch.Tensor:
    """log-time sinusoidal encoding of hours-before-transfer (>= 0)."""
    x = torch.log1p(hours.clamp(min=0.0)).unsqueeze(-1)
    freqs = torch.arange(1, n_freq + 1, device=hours.device, dtype=hours.dtype) * 0.5
    return torch.cat([torch.sin(x * freqs), torch.cos(x * freqs), x], dim=-1)


class BiasedMHA(nn.Module):
    def __init__(self, d: int, h: int, n_rel: int, dropout: float, use_bias: bool):
        super().__init__()
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.rel_bias = nn.Parameter(torch.zeros(h, n_rel)) if use_bias else None

    def forward(self, x, rel, key_mask_per_head, need_sum_attn: bool = False, head_keep=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)                        # B H T T
        if self.rel_bias is not None:
            s = s + torch.einsum("btsr,hr->bhts", rel, self.rel_bias)            # rel = one-hot relation types (B, T, T, R)
        s = s.masked_fill(~key_mask_per_head[:, :, None, :], float("-inf"))   # every head always has >= 1 valid key ([SUM] / not-documented tokens)
        a = torch.softmax(s, dim=-1)
        o = self.drop(a) @ v                                                        # (B, H, T, d_h)
        if head_keep is not None:                                                   # head ablation (per-M attribution from the domain heads)
            o = o * head_keep[None, :, None, None]
        o = o.transpose(1, 2).reshape(B, T, D)                                      # concat heads -> linear
        return self.out(o), (a[:, :, 0, :] if need_sum_attn else None)            # attention OF the [SUM] token (B, H, T)


class Block(nn.Module):
    def __init__(self, d, h, n_rel, cfg: TxConfig):
        super().__init__()
        self.attn = BiasedMHA(d, h, n_rel, cfg.attn_dropout, cfg.ontology_bias)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, cfg.ffn_mult * d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.ffn_mult * d, d))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, rel, kmask, need, head_keep=None):
        a, att = self.attn(x, rel, kmask, need, head_keep)
        x = self.ln1(x + self.drop(a))
        x = self.ln2(x + self.drop(self.ffn(x)))
        return x, att


class AvoidableTransferTransformer(nn.Module):
    def __init__(self, cfg: TxConfig, n_num: int, n_cat: int, n_cat_total: int, field_M: np.ndarray, field_anchor: np.ndarray, n_note_fields: int,
                 vec_dim: int, node_basis: np.ndarray, rel_matrix: np.ndarray, root_of_m: np.ndarray, n_fac: int, n_res: int):
        super().__init__()
        d = cfg.d_model
        p = n_num + n_cat
        assert field_M.shape[0] == p and len(field_anchor) == p
        self.cfg, self.p, self.F, self.n_num, self.n_cat = cfg, p, n_note_fields, n_num, n_cat
        self.register_buffer("field_M", torch.tensor(field_M, dtype=torch.float32))              # p x 4
        self.register_buffer("field_anchor", torch.tensor(field_anchor, dtype=torch.long))       # p
        self.register_buffer("R", torch.tensor(rel_matrix, dtype=torch.long))                    # nodes x nodes
        self.register_buffer("root_of_m", torch.tensor(root_of_m, dtype=torch.long))             # 4
        self.register_buffer("node_basis", torch.tensor(node_basis, dtype=torch.float32))        # nodes x b (fixed taxonomy-initialised basis)
        n_nodes = node_basis.shape[0]
        self.sum_tok = nn.Parameter(torch.randn(d) * 0.02)
        self.type_emb = nn.Embedding(6, d)
        self.m_emb = nn.Parameter(torch.randn(4, d) * 0.02)
        # fields (FT-Transformer feature tokenizer)
        self.f_w = nn.Parameter(torch.randn(max(n_num, 1), d) * 0.02)          # numerical: value weight
        self.f_b = nn.Parameter(torch.zeros(max(n_num, 1), d))                  # numerical: bias
        self.f_miss = nn.Parameter(torch.randn(max(n_num, 1), d) * 0.02)       # numerical: missing-value vector
        self.cat_emb = nn.Embedding(max(n_cat_total, 1), d)                     # categorical / binary: lookup table
        nn.init.normal_(self.cat_emb.weight, std=0.02)
        self.f_id = nn.Parameter(torch.randn(max(p, 1), d) * 0.02)             # field identity
        # notes / messages
        self.vec_proj = nn.Linear(vec_dim, d)
        self.note_field_emb = nn.Parameter(torch.randn(max(n_note_fields, 1), d) * 0.02)
        self.time_proj = nn.Linear(2 * cfg.n_time_freq + 1, d)
        # concepts
        self.node_proj = nn.Linear(node_basis.shape[1], d)
        self.node_delta = nn.Embedding(n_nodes, d)
        nn.init.zeros_(self.node_delta.weight)
        self.assert_emb = nn.Embedding(4, d)
        self.src_emb = nn.Embedding(2, d)
        self.notdoc = nn.Parameter(torch.randn(4, d) * 0.02)
        n_rel = len(REL_TYPES)
        self.early = nn.ModuleList([Block(d, cfg.n_heads, n_rel, cfg) for _ in range(cfg.layers_early)])
        self.late = nn.ModuleList([Block(d, cfg.n_heads, n_rel, cfg) for _ in range(cfg.layers_late)])
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, 1))
        if cfg.zero_init_head:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.u = nn.Parameter(torch.zeros(max(n_fac, 1)))
        self.v = nn.Parameter(torch.zeros(max(n_res, 1)))

    # ------------------------------------------------------------------------------------------------
    def embed(self, b: Dict[str, torch.Tensor], drop_messages: Optional[torch.Tensor] = None):
        """Returns token embeddings E (B, T, d) and metadata (valid mask, node index, M multi-hot, token type)."""
        cfg = self.cfg
        B = b["fac"].shape[0]
        dev = b["fac"].device
        toks, valid, node, M, ttype = [], [], [], [], []

        def add(e, val, nd, mm, tt):
            toks.append(e); valid.append(val); node.append(nd); M.append(mm); ttype.append(tt)

        add(self.sum_tok.expand(B, 1, -1), torch.ones(B, 1, dtype=torch.bool, device=dev), torch.full((B, 1), -1, device=dev),
            torch.zeros(B, 1, 4, device=dev), torch.full((B, 1), T_SUM, device=dev))
        if cfg.use_fields and self.p:
            parts = []
            if self.n_num:
                parts.append(b["num_x"].unsqueeze(-1) * self.f_w[: self.n_num] + self.f_b[: self.n_num] + b["num_miss"].unsqueeze(-1) * self.f_miss[: self.n_num])
            if self.n_cat:
                parts.append(self.cat_emb(b["cat"]))
            e = torch.cat(parts, 1) + self.f_id[: self.p] + self.field_M @ self.m_emb
            fv = b["field_mask"] if "field_mask" in b else torch.ones(B, self.p, dtype=torch.bool, device=dev)
            add(e, fv, torch.where(fv, self.field_anchor.expand(B, -1), torch.full_like(fv, -1, dtype=torch.long)),
                self.field_M.expand(B, -1, -1) * fv.unsqueeze(-1), torch.full((B, self.p), T_FIELD, device=dev))
        if cfg.use_notes and self.F:
            e = self.vec_proj(b["note"]) + self.note_field_emb[: self.F]
            add(e, b["note_mask"], torch.full((B, self.F), -1, device=dev), torch.zeros(B, self.F, 4, device=dev), torch.full((B, self.F), T_NOTE, device=dev))
        if cfg.use_concepts and b["c_node"].shape[1]:
            nd = b["c_node"].clamp(min=0)
            e = self.node_proj(self.node_basis[nd]) + self.node_delta(nd) + self.m_emb[b["c_m"].clamp(min=0)] + self.assert_emb(b["c_assert"].clamp(min=0)) \
                + self.src_emb(b["c_src"].clamp(min=0))
            is_msg = b["c_src"] == 1
            e = e + self.time_proj(time_features(b["c_hours"], cfg.n_time_freq)) * is_msg.unsqueeze(-1)
            e = e * b["c_conf"].unsqueeze(-1)
            cm = b["c_mask"].clone()
            if not cfg.use_messages:
                cm = cm & ~is_msg
            elif drop_messages is not None:
                cm = cm & ~(is_msg & drop_messages.unsqueeze(1))
            add(e, cm, torch.where(cm, b["c_node"], torch.full_like(b["c_node"], -1)), F.one_hot(b["c_m"].clamp(min=0), 4).float() * cm.unsqueeze(-1),
                torch.full_like(b["c_node"], T_CONCEPT))
        add((self.notdoc + self.m_emb).expand(B, -1, -1), torch.ones(B, 4, dtype=torch.bool, device=dev), self.root_of_m.expand(B, -1),
            torch.eye(4, device=dev).expand(B, -1, -1), torch.full((B, 4), T_NOTDOC, device=dev))
        if cfg.use_messages:
            mm = b["msg_mask"].clone()
            if drop_messages is not None:
                mm = mm & ~drop_messages
            e = (self.vec_proj(b["msg"]) + self.time_proj(time_features(b["msg_hours"], cfg.n_time_freq))).unsqueeze(1)
            add(e, mm.unsqueeze(1), torch.full((B, 1), -1, device=dev), torch.zeros(B, 1, 4, device=dev), torch.full((B, 1), T_MSG, device=dev))
        E = torch.cat(toks, 1)
        tt = torch.cat(ttype, 1).long()
        E = E + self.type_emb(tt)
        meta = {"valid": torch.cat(valid, 1), "node": torch.cat(node, 1).long(), "M": torch.cat(M, 1), "type": tt}
        return E, meta

    def relations(self, meta) -> torch.Tensor:
        nd, M = meta["node"], meta["M"]
        has = nd >= 0
        ndc = nd.clamp(min=0)
        r_node = self.R[ndc[:, :, None], ndc[:, None, :]]
        hasM = M.sum(-1) > 0
        share = (M @ M.transpose(1, 2)) > 0
        r_m = torch.where(share, torch.full_like(r_node, REL["same_m"]), torch.full_like(r_node, REL["cross_m"]))
        both_nodes = has[:, :, None] & has[:, None, :]
        both_m = hasM[:, :, None] & hasM[:, None, :]
        return torch.where(both_nodes, r_node, torch.where(both_m, r_m, torch.full_like(r_node, REL["none"])))

    def encode(self, E, meta, need_attn: bool = False, head_off: Optional[int] = None):
        cfg = self.cfg
        valid, M = meta["valid"], meta["M"]
        rel = F.one_hot(self.relations(meta), len(REL_TYPES)).float() if cfg.ontology_bias else None
        B, T = valid.shape
        H = cfg.n_heads
        km = valid[:, None, :].expand(B, H, T).clone()
        early_km = km.clone()
        for m in range(min(cfg.n_domain_heads, 4)):
            early_km[:, m, :] = valid & (M[:, :, m] > 0)
        x = self.emb_drop(E)
        attn = []
        keep = None
        if head_off is not None:
            keep = torch.ones(H, device=E.device)
            keep[head_off] = 0.0
        for blk in self.early:
            x, a = blk(x, rel, early_km, need_attn, keep)
            attn.append(a)
        for blk in self.late:
            x, a = blk(x, rel, km, need_attn)
            attn.append(a)
        return x, attn

    def fixed_logit_from_E(self, E, meta, offset=None):
        x, _ = self.encode(E, meta)
        z = self.head(x[:, 0]).squeeze(-1)
        return z if offset is None else z + offset

    def forward(self, b: Dict[str, torch.Tensor], drop_messages=None, need_attn: bool = False, head_off: Optional[int] = None):
        E, meta = self.embed(b, drop_messages)
        x, attn = self.encode(E, meta, need_attn, head_off)
        z = self.head(x[:, 0]).squeeze(-1)
        if "offset" in b:
            z = z + b["offset"]
        return (z, attn, meta) if need_attn else z

    def re_offset(self, fac: torch.Tensor, res: torch.Tensor, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        o = torch.where(fac >= 0, self.u[fac.clamp(min=0)], torch.zeros_like(fac, dtype=self.u.dtype)) + \
            torch.where(res >= 0, self.v[res.clamp(min=0)], torch.zeros_like(res, dtype=self.v.dtype))
        return o if keep is None else o * keep
