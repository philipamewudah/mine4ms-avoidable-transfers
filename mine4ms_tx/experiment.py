"""
Aim 3 experiment: every outer split of every scheme, ALL fitting on the training events of that split.

Per split
  structured preprocessing (v11 FoldPreprocessor) -> tau_f, tau_r by Laplace-EM on the structured GLMM (shared by EVERY arm, baselines and transformers)
  baselines  S_LR, TXT_LR (penalised logistic GLMM), S_XGB, TXT_XGB (back-fitted XGBoost with random effects); TXT_* see the same text-derived
             information as the transformer, as a flat vector (note-vector PCA, message-vector PCA, 4M concept bag)
  main arms  TX (primary), TX_RES (transformer as a zero-initialised residual on the cross-fitted GLMM logit), TX_taxCorrected, TX__noRE
  ablations  (primary scheme, first `ablation_repeats` repeats) domain heads off, random graph (same nodes and number of links), no ontology bias,
             no concepts, structured only, no messages, raw (unmasked) notes, small model, within-facility shuffled text, other encoders
  learning curves (primary scheme, repeat 0): training residents subsampled to each fraction; same test events
  explanations (primary scheme, repeat 0, TX): per-M occlusion, [SUM] attention, relation weights, integrated gradients with evidence
Each split is written as a chunk; an interrupted run resumes where it stopped (configuration fingerprint checked).
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mine4ms11re.classifiers import ClfConfig, fit_bundle, fit_variance_components
from mine4ms11re.groups import GroupData, TaskSplitter, assert_no_leak, audit_group_structure
from mine4ms11re.learners import Inputs, Learner
from mine4ms11re.preprocess import FoldPreprocessor

from . import __version__
from . import explain as XP
from .config import SCHEME_TASK, Aim3Config
from .data import StudyData
from .field_4m import tags_for_columns
from .fields import FieldTokenizer
from .model import TxConfig
from .ontology import random_graph
from .tokens import EventInputs
from .train import FoldStatic, TrainConfig, fit_predict

BASELINE_SPEC = {"S_LR": ("lr", False), "TXT_LR": ("lr", True), "S_XGB": ("xgb", False), "TXT_XGB": ("xgb", True),
                 "TXT_LR_v11": ("lr", True)}          # TXT_LR_v11: the previous best model's text views (v11 corpora x TF-IDF / embedding / 4M / process)


# ------------------------------------------------------------------------------------------------------ splits
def make_splits(cfg: Aim3Config, y, resident, facility, t0: pd.Series, scheme: str) -> List[Dict[str, Any]]:
    task, out = SCHEME_TASK[scheme], []
    if scheme in ("crossed", "facility", "resident"):
        if scheme != "resident" and len(set(facility)) < 3:
            return []
        k = cfg.facility_folds if scheme == "facility" else cfg.n_outer_folds
        reps = cfg.facility_repeats if scheme == "facility" else cfg.repeats
        sp = TaskSplitter(y, resident, facility, int(k), int(cfg.seed))
        for r in range(int(reps)):
            for j, (tr, te) in enumerate(sp.folds(task, r)):
                if len(te) and len(tr) and len(np.unique(y[tr])) == 2:
                    assert_no_leak(tr, te, resident, facility, task)
                    out.append({"scheme": scheme, "repeat": r, "fold": j, "tr": tr, "te": te})
    elif scheme == "temporal":
        valid = np.where(t0.notna().to_numpy())[0]
        order = valid[np.argsort(t0.to_numpy()[valid], kind="stable")]
        n_te = int(round(float(cfg.temporal_test_fraction) * len(order)))
        te, tr = order[len(order) - n_te:], order[: len(order) - n_te]
        tr = tr[~np.isin(resident[tr], list(set(resident[te])))]           # no resident on both sides (list, not set: np.isin needs an array)
        if len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2:
            assert not set(resident[tr]) & set(resident[te])
            out.append({"scheme": "temporal", "repeat": 0, "fold": 0, "tr": tr, "te": te})
    return out


def within_facility_perm(facility: np.ndarray, has_text: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    perm = np.arange(len(facility))
    for f in np.unique(facility):
        idx = np.where((facility == f) & has_text)[0]
        perm[idx] = idx[rng.permutation(len(idx))]
    return perm


# ------------------------------------------------------------------------------------------------------ flat text features (baselines)
def text_features(ev: EventInputs, tr: np.ndarray, n_note: int = 16, n_msg: int = 8, min_node_share: float = 0.02, max_nodes: int = 40,
                  seed: int = 0) -> Tuple[np.ndarray, List[str]]:
    from sklearn.decomposition import PCA

    n = ev.n
    cnt = np.maximum(ev.note_mask.sum(1, keepdims=True), 1)
    note_mean = (ev.note_vec * ev.note_mask[..., None]).sum(1) / cnt
    has_note = ev.note_mask.any(1)
    blocks, names = [], []
    trn = tr[has_note[tr]]
    if len(trn) > n_note + 1:
        p = PCA(n_components=n_note, random_state=seed).fit(note_mean[trn])
        blocks.append(p.transform(note_mean) * has_note[:, None])
        names += [f"note_pc{i}" for i in range(n_note)]
    trm = tr[ev.msg_mask[tr]]
    if len(trm) > n_msg + 1:
        p = PCA(n_components=n_msg, random_state=seed).fit(ev.msg_vec[trm])
        blocks.append(p.transform(ev.msg_vec) * ev.msg_mask[:, None])
        names += [f"msg_pc{i}" for i in range(n_msg)]
    blocks.append(ev.msg_mask[:, None].astype(float))
    names.append("has_messages")
    C, cn = concept_block(ev, tr, min_node_share, max_nodes)
    blocks.append(C)
    names += cn
    return _zscore(np.hstack(blocks), tr), names


def _zscore(H: np.ndarray, tr: np.ndarray) -> np.ndarray:
    H = H.astype(np.float64)
    mu, sd = H[tr].mean(0), H[tr].std(0)
    sd[sd < 1e-9] = 1.0
    return ((H - mu) / sd).astype(np.float32)


def concept_block(ev: EventInputs, tr: np.ndarray, min_node_share: float = 0.02, max_nodes: int = 40) -> Tuple[np.ndarray, List[str]]:
    """The transformer's 4M concepts (Aim 1 recogniser -> taxonomy nodes, assertion, confidence; notes + messages) as a flat vector:
    confidence-weighted counts per M x assertion (16) + presence of the most frequent affirmed nodes (>= min_node_share of training events)."""
    n = ev.n
    bag = np.zeros((n, 16))
    valid = ev.c_node >= 0
    for i, j in zip(*np.where(valid)):
        bag[i, ev.c_m[i, j] * 4 + ev.c_assert[i, j]] += ev.c_conf[i, j]
    blocks = [bag]
    names = [f"concepts_{m}_{a}" for m in ("wm", "med", "ment", "mob") for a in ("aff", "neg", "unc", "oth")]
    aff = valid & (ev.c_assert == 0)
    nodes, counts = np.unique(ev.c_node[tr][aff[tr]], return_counts=True)
    ev_share = {nd: len({i for i in tr if ((ev.c_node[i] == nd) & aff[i]).any()}) / len(tr) for nd in nodes[np.argsort(-counts)][:max_nodes * 2]}
    keep = [nd for nd, s in sorted(ev_share.items(), key=lambda x: -x[1]) if s >= min_node_share][:max_nodes]
    if keep:
        blocks.append(np.stack([((ev.c_node == nd) & aff).any(1) for nd in keep], 1).astype(float))
        names += [f"node_{nd}" for nd in keep]
    return np.hstack(blocks), names


# ------------------------------------------------------------------------------------------------------ experiment
class Experiment:
    def __init__(self, data: StudyData, run_dir: Path, cfg: Aim3Config):
        self.d, self.cfg, self.run_dir = data, cfg, Path(run_dir)
        for sub in ("predictions", "learning_curves", "diagnostics", "explain"):
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)
        meta_p = self.run_dir / "run_meta.json"
        if meta_p.exists():
            old = json.loads(meta_p.read_text()).get("fingerprint")
            if old and old != cfg.fingerprint():
                raise RuntimeError(f"{self.run_dir} was produced with a different configuration ({old} vs {cfg.fingerprint()}); use a new run name.")
        self.y, self.res, self.fac = data.y, data.resident, data.facility
        self.gd = GroupData(self.fac, self.res)
        has_text = data.notes.present(True).any(1) | (data.link.has_messages if data.link is not None else False)
        self.perm = within_facility_perm(self.fac, has_text, int(cfg.seed) + 99)
        self.structure = audit_group_structure(self.res, self.fac, self.y)
        self._write_meta()

    def _write_meta(self):
        import torch

        meta = {"package": "mine4ms_tx", "version": __version__, "fingerprint": self.cfg.fingerprint(), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "config": dict(self.cfg), "data": self.d.summary(), "group_structure": self.structure, "python": platform.python_version(),
                "torch": torch.__version__, "cuda": bool(torch.cuda.is_available()),
                "concept_extractor_is_standin": bool(self.cfg.allow_lexicon_standin) and ("PLACEHOLDER" in str(self.cfg.ner_model_path)
                                                                                            or not Path(str(self.cfg.ner_model_path)).exists())}
        (self.run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
        import hashlib

        hsh = lambda v: hashlib.sha256(("mine4ms|" + str(v)).encode()).hexdigest()[:10]
        pd.DataFrame({"event_idx": np.arange(self.d.n), "y": self.y, "facility": [hsh(v) for v in self.fac], "resident": [hsh(v) for v in self.res],
                      "has_messages": self.d.link.has_messages if self.d.link is not None else False,
                      "n_messages": [len(m) for m in self.d.link.event_messages] if self.d.link is not None else 0,
                      "n_note_fields": self.d.notes.present(True).sum(1),
                      **{f"has_messages_w{w}": lk.has_messages for w, lk in sorted(self.d.links.items())}}).to_csv(self.run_dir / "events.csv.gz", index=False)
        if self.d.links:
            pd.DataFrame([{"window_days": w, "primary": w == self.d.primary_window, "events_with_messages": a["n_events_with_messages"],
                           "share_events": a["share_events_with_messages"], "residents_with_messages": a["n_residents_with_messages"],
                           "messages_assigned": a["message_assignment"]["assigned"], "median_messages_per_event": a["messages_per_linked_event_median"]}
                          for w, a in ((w, lk.audit) for w, lk in sorted(self.d.links.items()))]).to_csv(
                self.run_dir / "diagnostics" / "message_windows.csv", index=False)
        self.d.notes.summary.to_csv(self.run_dir / "diagnostics" / "note_fields_hindsight_summary.csv", index=False)
        self.d.notes.audit.to_csv(self.run_dir / "diagnostics" / "hindsight_review_LOCAL_ONLY.csv.gz", index=False)
        if self.d.link is not None:
            self.d.link.resident_table.to_csv(self.run_dir / "diagnostics" / "message_linkage_residents_hashed.csv", index=False)
            self.d.link.learned_crosswalk.to_csv(self.run_dir / "diagnostics" / "facility_crosswalk_learned.csv", index=False)
        pd.DataFrame([{"feature": k, "m_tags": ";".join(str(m) for m in v.m_tags), "anchors": "|".join(v.anchors), "rationale": v.rationale}
                      for k, v in self.d.fmap.items()]).to_csv(self.run_dir / "diagnostics" / "field_4m_map_used.csv", index=False)

    # -------------------------------------------------------------------------------------------------
    def _clf(self, scheme: str) -> ClfConfig:
        levels = tuple(self.cfg.re_levels)
        known = ("facility",) if (SCHEME_TASK[scheme] == "new_resident" and "facility" in levels) else ()
        return ClfConfig(seed=int(self.cfg.seed), n_jobs=int(self.cfg.n_jobs), calibrate=True, tune="none", re_levels=levels, known_levels=known,
                         tau_grid=tuple(self.cfg.tau_grid), tau_method=self.cfg.tau_method, c_grid=tuple(self.cfg.c_grid))

    def _static(self, tax_name: str, tok: FieldTokenizer, rel_override: Optional[np.ndarray] = None) -> FoldStatic:
        tax = self.d.tax[tax_name]
        M, A, _ = tags_for_columns(tok.features, self.d.block.columns, self.d.fmap, tax)
        return FoldStatic(M, A, self.d.node_basis(tax_name), rel_override if rel_override is not None else tax.relation_matrix(),
                          np.array([tax.root_of_m(m) for m in range(4)]), tok.n_num, tok.n_cat, tok.n_cat_total)

    def _tokenizer(self, mode: str, names: List[str], X: np.ndarray, tr: np.ndarray) -> FieldTokenizer:
        return FieldTokenizer(mode, int(self.cfg.field_min_count or 5)).fit(names, self.d.block.columns, X, tr)

    def _txcfg(self, small: bool = False, **kw) -> TxConfig:
        base = dict(self.cfg.small_model if small else self.cfg.model)
        base.update(kw)
        return TxConfig(**base)

    def _trcfg(self) -> TrainConfig:
        return TrainConfig(**dict(self.cfg.train))

    # -------------------------------------------------------------------------------------------------
    MAIN = {"TX": {}, "TX_RES": dict(offset=True, tx=dict(zero_init_head=True)), "TX_taxCorrected": dict(tax="corrected"), "TX__noRE": dict(re=False)}
    ABL = {"TX_noDomainHeads": dict(tx=dict(n_domain_heads=0)), "TX_randomGraph": dict(rel="random"),
           "TX_noOntologyBias": dict(tx=dict(ontology_bias=False)), "TX_noConcepts": dict(tx=dict(use_concepts=False), concepts=False),
           "TX_structOnly": dict(tx=dict(use_notes=False, use_concepts=False, use_messages=False), msgs=False),
           "TX_noMessages": dict(msgs=False), "TX_rawNotes": dict(masked=False), "TX_small": dict(small=True), "TX__shuf": dict(perm=True),
           "TX_onehotFields": dict(fields="onehot")}

    def _base_spec(self) -> Dict[str, Any]:
        c = self.cfg
        return dict(tax=c.primary_taxonomy, enc=c.primary_encoder, masked=bool(c.hindsight_mask), tx={}, small=False, re=True, offset=False,
                    fields=c.field_tokenizer or "lookup",
                    msgs=self.d.link is not None, rel=None, perm=False, concepts=True, win=None)

    def spec_of(self, name: str) -> Dict[str, Any]:
        """Spec of any transformer arm by name (also those not listed in main_arms / ablation_arms; used by the learning curves)."""
        if name.startswith("TX@win"):
            return {**self._base_spec(), "win": int(name[6:])}
        if name.startswith("TX@"):
            return {**self._base_spec(), "enc": name[3:]}
        return {**self._base_spec(), **{**self.MAIN, **self.ABL}[name]}

    def arm_specs(self, ablation: bool, repeat: int) -> Dict[str, Dict[str, Any]]:
        c = self.cfg
        has_msgs = self.d.link is not None
        S: Dict[str, Dict[str, Any]] = {}
        base, main, abl = self._base_spec(), self.MAIN, self.ABL
        for k in c.main_arms:
            if k == "TX_taxCorrected" and "corrected" not in self.d.tax:
                continue
            S[k] = {**base, **main[k]}
        if ablation:
            for k in c.ablation_arms:
                if k == "ENC":
                    for e in c.compare_encoders:
                        S[f"TX@{e}"] = {**base, "enc": e}
                elif k == "WIN":
                    if has_msgs:
                        for w in c.window_compare or []:
                            if int(w) != int(c.msg_window_days):
                                S[f"TX@win{int(w)}"] = {**base, "win": int(w)}
                elif k in abl:
                    if k == "TX_noMessages" and not has_msgs:
                        continue
                    S[k] = {**base, **abl[k]}
        return S

    def _ev(self, spec) -> EventInputs:
        ev = self.d.event_inputs(spec["tax"], spec["enc"], spec["masked"], spec.get("win"))
        if not spec["msgs"]:
            ev = ev.without_messages()
        if spec["perm"]:
            ev = ev.permuted(self.perm)
        return ev

    def run_tx(self, name: str, spec: Dict[str, Any], X, names, tr, te, scheme, tau, offset, seed, repeat):
        tx_kw = dict(spec["tx"])
        if not spec["msgs"]:
            tx_kw["use_messages"] = False
        txc = self._txcfg(spec["small"], **tx_kw)
        rel = random_graph(self.d.tax[spec["tax"]], int(self.cfg.seed) + 1000 + repeat).relation_matrix() if spec["rel"] == "random" else None
        tok = self._tokenizer(spec["fields"], names, X, tr)
        st = self._static(spec["tax"], tok, rel)
        ev = self._ev(spec)
        r = fit_predict(txc, self._trcfg(), st, ev, tok.transform(X), self.y, tr, te, self.fac, self.res, SCHEME_TASK[scheme],
                        tau if spec["re"] else (0.0, 0.0), offset if spec["offset"] else None, seed=seed)
        r.info["field_tokens"] = tok.summary()
        r.field_names = tok.features
        return r

    # -------------------------------------------------------------------------------------------------
    def run_split(self, sp: Dict[str, Any], ablation: bool, lc: bool, explain: bool) -> None:
        c, scheme, tr, te = self.cfg, sp["scheme"], sp["tr"], sp["te"]
        tag = f"{scheme}__r{sp['repeat']}__f{sp['fold']}"
        task, clf = SCHEME_TASK[scheme], self._clf(scheme)
        t_start = time.time()
        pre = FoldPreprocessor(self.d.block.columns, seed=int(c.seed))
        pre.fit(self.d.block.X.iloc[tr], self.y[tr], self.res[tr])
        X = pre.transform(self.d.block.X)
        X[tr] = pre.transform(self.d.block.X.iloc[tr], train=True)
        names = list(pre.names_)
        g_in, level = TaskSplitter.inner_groups(task, self.res, self.fac, tr)
        gd_tr, gd_te = self.gd.take(tr), self.gd.take(te)
        vc = fit_variance_components(X[tr], self.y[tr], gd_tr, g_in, clf)
        tau = (float(vc["tau_f"]), float(vc["tau_r"]))
        diag: Dict[str, Any] = {"scheme": scheme, "repeat": sp["repeat"], "fold": sp["fold"], "n_train": int(len(tr)), "n_test": int(len(te)),
                                "n_test_facilities": int(len(set(self.fac[te]))), "variance_components": vc, "inner_level": level, "arms": {}}
        L: Dict[str, np.ndarray] = {}
        ev0 = self.d.event_inputs(c.primary_taxonomy, c.primary_encoder, bool(c.hindsight_mask))
        if self.d.link is None:
            ev0 = ev0.without_messages()
        H, hnames = text_features(ev0, tr, seed=int(c.seed))
        Hs = {"TXT_LR_v11": self._v11_H(tr)} if "TXT_LR_v11" in c.baselines else {}
        lr_model, xgb_model = None, None
        for nm in c.baselines:
            kind, use_text = BASELINE_SPEC[nm]
            Hb = Hs.get(nm, H)
            inp = Inputs(X[tr], Hb[tr] if use_text else None), Inputs(X[te], Hb[te] if use_text else None)
            m = Learner(kind, clf, use_text=use_text, name=nm, re=True).fit(inp[0], self.y[tr], g_in, gd_tr, tau)
            L[nm] = m.logit(inp[1], gd_te)
            diag["arms"][nm] = m.params()
            if nm == "S_LR":
                lr_model = m
            if nm == "S_XGB":
                xgb_model = m
        # message-window comparison: the flat-text logistic baseline with the same window as TX@win<w>
        if ablation and "WIN" in (c.ablation_arms or []) and self.d.link is not None:
            for w in c.window_compare or []:
                if int(w) == int(c.msg_window_days):
                    continue
                Hw, _ = text_features(self.d.event_inputs(c.primary_taxonomy, c.primary_encoder, bool(c.hindsight_mask), int(w)), tr, seed=int(c.seed))
                mw = Learner("lr", clf, use_text=True, name=f"TXT_LR@win{int(w)}", re=True).fit(Inputs(X[tr], Hw[tr]), self.y[tr], g_in, gd_tr, tau)
                L[f"TXT_LR@win{int(w)}"] = mw.logit(Inputs(X[te], Hw[te]), gd_te)
        # cross-fitted GLMM fixed logit = offset of the residual arm
        b = fit_bundle("LR", X[tr], self.y[tr], g_in, clf, want_oof=True, gd=gd_tr, tau=tau)
        offset = np.zeros(self.d.n, np.float32)
        offset[tr] = b.fixed_oof
        offset[te] = b.fixed_logit(X[te])
        seed = int(c.seed) * 7 + sp["repeat"] * 101 + sp["fold"]
        main_fit = None
        for nm, spec in self.arm_specs(ablation, sp["repeat"]).items():
            r = self.run_tx(nm, spec, X, names, tr, te, scheme, tau, offset, seed, sp["repeat"])
            L[nm] = r.test_logit
            diag["arms"][nm] = r.info
            if nm == "TX":
                main_fit = (r, spec)
            print(f"   {tag} {nm}: {r.info['seconds']}s", flush=True)
        if explain and main_fit is not None:
            self._explain(tag, main_fit, te, names, lr_model, xgb_model, X)
        if lc:
            self._learning_curve(tag, sp, X, names, H, g_in, tau, offset, clf, seed)
        diag["seconds"] = round(time.time() - t_start, 1)
        diag["structured_columns"] = names
        diag["text_feature_columns"] = hnames
        (self.run_dir / "diagnostics" / f"{tag}.json").write_text(json.dumps(diag, indent=2, default=str))
        # written last: its existence marks a finished split
        pd.DataFrame({"event_idx": te, "y": self.y[te], **L}).to_csv(self.run_dir / "predictions" / f"{tag}.csv.gz", index=False)

    # -------------------------------------------------------------------------------------------------
    def _v11_H(self, tr: np.ndarray) -> np.ndarray:
        """Previous-architecture text matrix for ALL events, everything fitted on the training events `tr`:
        v11 views (TF-IDF/SVD, embedding SVD, process) of the shared corpora + the 4M concept block. With concept_source 'aim3' (default)
        the 4M block is THE TRANSFORMER'S concepts (concept_block), replacing v11's 34-signal similarity view."""
        from mine4ms11re.views import FoldViews

        inp = self.d.v11_inputs()
        fv = FoldViews(inp).fit(tr)
        H = fv.matrix(np.arange(self.d.n), self.d.v11_view_list())
        if self.d.v11_concepts_from_aim3():
            c = self.cfg
            ev = self.d.event_inputs(c.primary_taxonomy, c.primary_encoder, bool(c.hindsight_mask))
            if self.d.link is None:
                ev = ev.without_messages()
            C, _ = concept_block(ev, tr)
            H = np.hstack([H, _zscore(C, tr)])
        return H

    def _learning_curve(self, tag, sp, X, names, H, g_in, tau, offset, clf, seed):
        c, tr, te, scheme = self.cfg, sp["tr"], sp["te"], sp["scheme"]
        rng = np.random.RandomState(seed + 5)
        rs = np.unique(self.res[tr])
        rows = []
        for frac in c.learning_curve_fractions:
            if frac >= 1.0:
                continue
            keep = set(rng.choice(rs, max(2, int(round(frac * len(rs)))), replace=False))
            sub = tr[np.isin(self.res[tr], list(keep))]
            if len(np.unique(self.y[sub])) < 2:
                continue
            g_sub, _ = TaskSplitter.inner_groups(SCHEME_TASK[scheme], self.res, self.fac, sub)
            gd_sub = self.gd.take(sub)
            P = {}
            for nm in c.learning_curve_arms:
                if nm in BASELINE_SPEC:
                    kind, use_text = BASELINE_SPEC[nm]
                    Hb = self._v11_H(sub) if nm == "TXT_LR_v11" else H
                    m = Learner(kind, clf, use_text=use_text, re=True).fit(Inputs(X[sub], Hb[sub] if use_text else None), self.y[sub], g_sub, gd_sub, tau)
                    P[nm] = m.logit(Inputs(X[te], Hb[te] if use_text else None), self.gd.take(te))
                else:
                    spec = self.spec_of(nm)
                    off = offset
                    if spec.get("offset"):
                        b = fit_bundle("LR", X[sub], self.y[sub], g_sub, clf, want_oof=True, gd=gd_sub, tau=tau)
                        off = offset.copy()
                        off[sub] = b.fixed_oof
                        off[te] = b.fixed_logit(X[te])
                    P[nm] = self.run_tx(nm, spec, X, names, sub, te, scheme, tau, off, seed, sp["repeat"]).test_logit
            rows.append(pd.DataFrame({"event_idx": te, "y": self.y[te], "fraction": frac, "n_train": len(sub), **P}))
        if rows:
            pd.concat(rows).to_csv(self.run_dir / "learning_curves" / f"{tag}.csv.gz", index=False)

    def _explain(self, tag, main_fit, te, names, lr_model, xgb_model, X):
        r, spec = main_fit
        c = self.cfg
        out = self.run_dir / "explain"
        model, dd = r.model, r.data
        XP.per_m_head_attribution(model, dd, te).to_csv(out / f"{tag}__per_m_head_attribution.csv.gz", index=False)
        occ = XP.per_m_occlusion(model, dd, te)
        occ.to_csv(out / f"{tag}__per_m_occlusion.csv.gz", index=False)
        XP.sum_attention(model, dd, te).to_csv(out / f"{tag}__sum_attention.csv", index=False)
        XP.relation_weights(model).to_csv(out / f"{tag}__relation_weights.csv", index=False)
        k = int(c.explain_events)
        order = te[np.argsort(-r.test_logit)]
        rng = np.random.RandomState(int(c.seed))
        pick = np.unique(np.concatenate([order[: k // 2], rng.choice(te, min(len(te), k - k // 2), replace=False)]))
        ev = self._ev(spec)
        ig = XP.integrated_gradients(model, dd, pick, ev, r.field_names, self.d.tax[spec["tax"]], steps=int(c.ig_steps), top=None)
        ig.to_csv(out / f"{tag}__ig_all_tokens_LOCAL_ONLY.csv.gz", index=False)
        top = ig.assign(a=ig["ig"].abs()).sort_values(["event", "a"], ascending=[True, False]).groupby("event").head(12).drop(columns="a")
        top.to_csv(out / f"{tag}__ig_top_evidence_LOCAL_ONLY.csv.gz", index=False)
        # agreement of the transformer's field attributions with the Step 1 regression (|beta|) and gradient boosting (SHAP), per FEATURE
        feats = sorted({XP.to_feature(n) for n in names})
        agree = pd.DataFrame({"feature": feats})
        if lr_model is not None:
            beta = pd.Series(np.abs(np.asarray(lr_model.bundle.model.beta_)[: len(names)]), index=names)
            agree["abs_beta_LR"] = agree["feature"].map(beta.groupby(beta.index.map(XP.to_feature)).sum())
        if xgb_model is not None:
            try:
                agree["mean_abs_shap_XGB"] = agree["feature"].map(XP.xgb_shap_importance(xgb_model, X[te], names))
            except Exception as e:                                   # SHAP is a check, never a reason to lose the split
                print(f"   SHAP skipped: {e}")
        agree["mean_abs_ig_TX"] = agree["feature"].map(XP.field_ig_importance(ig))
        agree.to_csv(out / f"{tag}__field_agreement.csv", index=False)

    # -------------------------------------------------------------------------------------------------
    def run(self, schemes: Optional[List[str]] = None, force: bool = False) -> None:
        c = self.cfg
        for scheme in (schemes or c.schemes):
            sps = make_splits(c, self.y, self.res, self.fac, self.d.t0, scheme)
            if not sps:
                print(f"[{scheme}] no valid splits - skipped")
            for i, sp in enumerate(sps, 1):
                tag = f"{scheme}__r{sp['repeat']}__f{sp['fold']}"
                if (self.run_dir / "predictions" / f"{tag}.csv.gz").exists() and not force:
                    print(f"[{scheme} {i}/{len(sps)}] {tag}: done (skipped)")
                    continue
                prim = scheme == c.primary_scheme
                t = time.time()
                self.run_split(sp, ablation=prim and sp["repeat"] < int(c.ablation_repeats), lc=prim and sp["repeat"] == 0 and bool(c.learning_curve_fractions),
                               explain=prim and sp["repeat"] == 0 and bool(c.explain))
                print(f"[{scheme} {i}/{len(sps)}] {tag}: {time.time() - t:.0f}s", flush=True)
        stats = {f"{k[0]}|masked={k[1]}|window={k[2]}": v.stats for k, v in self.d._concepts.items()}
        (self.run_dir / "diagnostics" / "concept_extraction_stats.json").write_text(json.dumps(stats, indent=2, default=str))
