"""
Framework-v3-RE experiment.

For every outer split (train, test) of every evaluation scheme ALL fitting happens on the training events:
  structured preprocessing -> tau_f, tau_r (Laplace-EM on the structured model, shared by every arm of the split)
  S_LR / S_XGB / S_GPB   structured only, with facility + resident random effects          (+ S_LR__noRE, S_XGB__noRE: same without random effects)
  TXT_LR / XGB_T / GPB_T structured + three text views, with random effects                (+ TXT_LR__noRE, XGB_T__noRE)
  <arm>__shuf           the same text arms on SHUFFLED text (within facility, only events that have text)
  ablation (first repeats of the primary scheme): drop-one view, single view, presence flags only (logistic arms, with random effects)
and, when `interpret` is on, the held-out interpretation tables (see interpret.py) for TXT_LR, TXT_LR__noRE, XGB_T and GPB_T.
Finished splits are written as chunks, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import __version__
from . import interpret as I
from . import metrics as M
from .classifiers import ClfConfig, fit_variance_components, sigmoid
from .config import KIND, LEARNER_ARMS, NO_RE, SCHEME_TASK, STRUCT_ARMS, Config
from .encoders import library_versions
from .features import build_structured
from .groups import GroupData, TaskSplitter, assert_no_leak, audit_group_structure
from .learners import Inputs, Learner
from .narratives import build_corpora
from .preprocess import FoldPreprocessor
from .survey import SurveyData
from .views import FoldViews, ViewInputs


class Experiment:
    def __init__(self, survey: SurveyData, run_dir: Path, cfg: Config):
        self.sv, self.cfg, self.run_dir = survey, cfg, Path(run_dir)
        for sub in ("predictions/chunks", "diagnostics", "metrics", "interpretation/chunks"):
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)
        self._check_fingerprint()
        self.y = survey.y.astype(int)
        self.groups = np.asarray(survey.groups).astype(str)                # resident ids
        self.facility = np.asarray(survey.facility).astype(str)
        self.n = len(self.y)
        self.gd = GroupData(self.facility, self.groups)
        self.t0 = survey.t0
        blk = build_structured(survey.df, survey.t0)
        if not cfg.facility_te:                                              # the facility random effect replaces the fixed target-encoded feature
            keep = blk.columns["kind"] != "te"
            cols = blk.columns.loc[keep].reset_index(drop=True)
            blk = type(blk)(X=blk.X[cols["column"].tolist()], columns=cols, absent_columns=blk.absent_columns,
                            fill_report=blk.fill_report[blk.fill_report["column"].isin(cols["column"])].reset_index(drop=True))
        self.block = blk
        corp = build_corpora(survey.df)
        self.texts = {c: corp[c] for c in cfg.corpora}                      # RAW notes: no hindsight filtering in v3
        self.inputs = ViewInputs(self.texts, cfg.views, cfg.view_cfg, allow_synthetic_encoder=cfg.allow_synthetic_encoder,
                                 embedding_cache_dir=cfg.embedding_cache_dir, device=cfg.device)
        has_text = np.any([self.inputs.text_present[c] == 1.0 for c in cfg.corpora], axis=0)
        self.perm = self._perm(np.random.RandomState(cfg.seed + 99), has_text)
        self.inputs_shuf = self.inputs.permuted(self.perm)
        self.structure = audit_group_structure(self.groups, self.facility, self.y)
        self._write_meta()

    # ------------------------------------------------------------------------------------------------------
    def _perm(self, rng, has_text: np.ndarray) -> np.ndarray:
        """Negative-control permutation: only events that have text move; within facility by default (site-specific writing style survives, only the
        event-level content is destroyed), globally otherwise (which also destroys the site signal and can therefore hide a style-driven gain)."""
        perm = np.arange(self.n)
        ok = np.asarray(has_text, bool)
        if self.cfg.shuffle_scope == "global":
            idx = np.where(ok)[0]
            perm[idx] = idx[rng.permutation(len(idx))]
            return perm
        for f in np.unique(self.facility):
            idx = np.where((self.facility == f) & ok)[0]
            perm[idx] = idx[rng.permutation(len(idx))]
        return perm

    def _clf(self, scheme: str) -> ClfConfig:
        levels = self.cfg.re_levels
        known = ("facility",) if (SCHEME_TASK[scheme] == "new_resident" and "facility" in levels) else ()
        return ClfConfig(seed=self.cfg.seed, n_jobs=self.cfg.n_jobs, calibrate=True, tune=self.cfg.tune_trees, re_levels=levels, known_levels=known,
                         tau_grid=tuple(self.cfg.tau_grid), backfit_iter=self.cfg.backfit_iter, tau_method=self.cfg.tau_method,
                         gpb_max_rounds=self.cfg.gpb_max_rounds, c_grid=tuple(self.cfg.c_grid))

    def _check_fingerprint(self) -> None:
        p = self.run_dir / "run_meta.json"
        if p.exists():
            old = json.loads(p.read_text()).get("fingerprint")
            if old and old != self.cfg.fingerprint():
                raise RuntimeError(f"{self.run_dir} was produced with a different configuration (fingerprint {old} vs {self.cfg.fingerprint()}). "
                                   "Use a new --run-name (changing views, learners, random-effect settings or grids invalidates finished splits).")

    def _write_meta(self) -> None:
        meta = {"package_version": __version__, "fingerprint": self.cfg.fingerprint(), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "python": platform.python_version(), "libraries": library_versions(), "data": self.sv.meta, "config": asdict(self.cfg),
                "n_structured_columns_raw": int(self.block.X.shape[1]), "group_structure": self.structure}
        (self.run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
        self.block.columns.to_csv(self.run_dir / "structured_columns.csv", index=False)
        self.block.fill_report.to_csv(self.run_dir / "structured_fill_report.csv", index=False)
        pd.DataFrame({"event_idx": np.arange(self.n), "resident": self.groups, "facility": self.facility, "y": self.y,
                      "t0": self.t0.astype(str)}).to_csv(self.run_dir / "events.csv", index=False)

    # ------------------------------------------------------------------------------------------------------
    def audit_features(self, sensitivity: bool = True, mechanism: bool = True) -> Dict[str, pd.DataFrame]:
        """Raw export -> model input audit (funnel, lineage, missingness mechanism, imputation, text presence) + figures."""
        from .feature_audit import run_feature_audit
        return run_feature_audit(self.sv, self.block, self.y, self.groups, self.facility, self.run_dir / "feature_audit", self.cfg,
                                 sensitivity=sensitivity, mechanism=mechanism)

    def splits(self, scheme: str) -> List[Dict[str, Any]]:
        cfg, out = self.cfg, []
        task = SCHEME_TASK[scheme]
        if scheme in ("crossed", "facility", "resident"):
            nfac = len(set(self.facility))
            if scheme != "resident" and nfac < 3:
                print(f"[{scheme}] only {nfac} distinct facilities - scheme skipped")
                return []
            k = cfg.facility_folds if scheme == "facility" else cfg.n_outer_folds
            reps = cfg.facility_repeats if scheme == "facility" else cfg.repeats
            sp = TaskSplitter(self.y, self.groups, self.facility, k, cfg.seed)
            for r in range(reps):
                for j, (tr, te) in enumerate(sp.folds(task, r)):
                    if len(te) == 0 or len(tr) == 0:
                        continue
                    assert_no_leak(tr, te, self.groups, self.facility, task)
                    out.append({"scheme": scheme, "repeat": r, "fold": j, "tr": tr, "te": te})
        elif scheme == "temporal":
            valid = np.where(self.t0.notna().to_numpy())[0]
            if len(valid) < 50:
                print("[temporal] too few dated events - scheme skipped")
                return []
            order = valid[np.argsort(self.t0.to_numpy()[valid], kind="stable")]
            n_te = int(round(cfg.temporal_test_fraction * len(order)))
            te, tr = order[len(order) - n_te:], order[: len(order) - n_te]
            tr = tr[~np.isin(self.groups[tr], list(set(self.groups[te])))]    # no resident on both sides (np.isin needs a list, not a set)
            if len(np.unique(self.y[te])) < 2 or len(np.unique(self.y[tr])) < 2:
                print("[temporal] a side has a single class - scheme skipped")
                return []
            out.append({"scheme": "temporal", "repeat": 0, "fold": 0, "tr": tr, "te": te})
        return out

    def chunk_path(self, sp: Dict[str, Any]) -> Path:
        return self.run_dir / "predictions" / "chunks" / f"{sp['scheme']}__r{sp['repeat']}__f{sp['fold']}.csv.gz"

    # ------------------------------------------------------------------------------------------------------
    @staticmethod
    def _inputs(fv: FoldViews, idx: np.ndarray, Xs: np.ndarray, views: List[str]) -> Inputs:
        return Inputs(Xs, H=fv.matrix(idx, views))

    def run_split(self, scheme: str, tr: np.ndarray, te: np.ndarray, ablation: bool, tag: str = "") -> Tuple[Dict[str, np.ndarray], Dict[str, Any], Dict[str, pd.DataFrame]]:
        cfg, y_tr = self.cfg, self.y[tr]
        t_start = time.time()
        task, clf = SCHEME_TASK[scheme], self._clf(scheme)
        gd_tr, gd_te = self.gd.take(tr), self.gd.take(te)
        g_in, level = TaskSplitter.inner_groups(task, self.groups, self.facility, tr)
        pre = FoldPreprocessor(self.block.columns, seed=cfg.seed)
        Xs_tr = pre.fit_transform_train(self.block.X.iloc[tr], y_tr, self.groups[tr])
        Xs_te = pre.transform(self.block.X.iloc[te])
        S_tr, S_te = Inputs(Xs_tr), Inputs(Xs_te)
        vc = fit_variance_components(Xs_tr, y_tr, gd_tr, g_in, clf)
        tau = (float(vc["tau_f"]), float(vc["tau_r"]))
        L: Dict[str, np.ndarray] = {}
        diag: Dict[str, Any] = {"params": {}, "variance_components": vc, "inner_level": level, "tau": tau}
        interp: Dict[str, pd.DataFrame] = {}
        fitted_main: Dict[str, Tuple[Learner, Inputs, Inputs]] = {}

        for l in cfg.learners:
            for re in ([True, False] if (cfg.no_re_controls and l != "gpb") else [True]):
                nm = STRUCT_ARMS[l] + ("" if re else NO_RE)
                m = Learner(l, clf, use_text=False, name=nm, re=re).fit(S_tr, y_tr, g_in, gd_tr, tau)
                L[nm] = m.logit(S_te, gd_te)
                diag["params"][nm] = m.params()

        variants = [("", self.inputs)] + ([("__shuf", self.inputs_shuf)] if cfg.controls else [])
        fvs: Dict[str, FoldViews] = {}
        for sfx, vin in variants:
            fv = FoldViews(vin).fit(tr)
            fvs[sfx] = fv
            diag[f"disabled_views{sfx}"] = list(fv.disabled_)
            T_tr, T_te = self._inputs(fv, tr, Xs_tr, cfg.views), self._inputs(fv, te, Xs_te, cfg.views)
            for l in cfg.learners:
                for re in ([True, False] if (cfg.no_re_controls and l != "gpb" and not sfx) else [True]):
                    nm = LEARNER_ARMS[l] + sfx + ("" if re else NO_RE)
                    m = Learner(l, clf, use_text=True, name=nm, re=re).fit(T_tr, y_tr, g_in, gd_tr, tau)
                    L[nm] = m.logit(T_te, gd_te)
                    diag["params"][nm] = m.params()
                    if not sfx:
                        fitted_main[nm] = (m, T_tr, T_te)

        if ablation and cfg.ablation and "lr" in cfg.learners:
            sets = dict(cfg.ablation_sets)
            sets["presence"] = []
            drop = {f"DROP_{v}": [u for u in cfg.views if u != v] for v in cfg.views if len(cfg.views) > 1}
            for sfx, vin in variants:
                fv = fvs[sfx]
                for pref, group in (("ABL_", sets), ("", drop)):
                    for name, views in group.items():
                        if name == "presence" and sfx:
                            continue
                        A_tr, A_te = self._inputs(fv, tr, Xs_tr, views), self._inputs(fv, te, Xs_te, views)
                        h = Learner("lr", clf, use_text=True, name=f"{pref}{name}{sfx}").fit(A_tr, y_tr, g_in, gd_tr, tau)
                        L[f"{pref}{name}{sfx}"] = h.logit(A_te, gd_te)

        if cfg.interpret:
            interp = self._interpret(scheme, tr, te, pre, fvs[""], fitted_main, gd_tr, gd_te, tau, vc)
        diag["seconds"] = round(time.time() - t_start, 1)
        return {k: sigmoid(v) for k, v in L.items()}, diag, interp

    # ------------------------------------------------------------------------------------------------------
    def _interpret(self, scheme, tr, te, pre, fv: FoldViews, fitted: Dict[str, Tuple[Learner, Inputs, Inputs]], gd_tr: GroupData, gd_te: GroupData,
                   tau: Tuple[float, float], vc: Dict[str, float]) -> Dict[str, pd.DataFrame]:
        cfg, y_tr, y_te = self.cfg, self.y[tr], self.y[te]
        fmap = I.build_feature_map(pre.names_, self.block.columns, fv.column_names(cfg.views))
        out: Dict[str, List[pd.DataFrame]] = {k: [] for k in ("perm", "coef", "vardec", "blup", "shap", "local", "vc")}
        seed = cfg.seed + 17 * len(tr)
        out["vc"].append(pd.DataFrame([{**{k: v for k, v in vc.items()}, "n_train_facilities": len(set(gd_tr.fac)), "n_train_residents": len(set(gd_tr.res)),
                                        "n_train": len(tr), "n_test": len(te)}]))
        for nm, (lrn, T_tr, T_te) in fitted.items():
            if nm.endswith("__shuf"):
                continue
            Xte, Xtr = lrn.X(T_te), lrn.X(T_tr)
            gd_use = gd_te if lrn.re else None
            score = lambda Xm, _l=lrn, _g=gd_use: _l.bundle.logit(Xm, _g)
            subset = None
            if lrn.kind == "XGB" and cfg.shap:
                sh = I.xgb_shap(lrn.bundle, Xte)
                if sh is not None:
                    ma = np.abs(sh).mean(axis=0)
                    shd = fmap.assign(mean_abs_shap=ma, mean_shap=sh.mean(axis=0), model=nm)
                    bl = I.block_columns(fmap)
                    shd["block_mean_abs_shap"] = shd["block"].map({b: float(np.abs(sh[:, c].sum(axis=1)).mean()) for b, c in bl.items()})
                    out["shap"].append(shd)
                    subset = list(np.argsort(-ma)[:30])
            feats = cfg.perm_features and lrn.kind in ("LR", "XGB")
            if lrn.kind == "XGB" and subset is None:
                subset = list(range(min(30, Xte.shape[1])))
            pi = I.permutation_importance(score, Xte, y_te, fmap, gd_te.fac, cfg.perm_repeats, seed, features=feats, feature_subset=subset if lrn.kind != "LR" else None)
            if len(pi):
                out["perm"].append(pi.assign(model=nm, base_auroc=pi.attrs["base_auroc"], base_logloss=pi.attrs["base_logloss"]))
            if lrn.kind != "LR" or lrn.model is None or not hasattr(lrn.model, "beta_"):
                continue
            mdl = lrn.model
            se = I.laplace_se(mdl, Xtr, y_tr, gd_tr) if (lrn.re and hasattr(mdl, "gi_")) else self._plain_se(mdl, Xtr, y_tr)
            ct = I.coefficient_table(mdl, fmap, se).assign(model=nm)
            out["coef"].append(ct)
            if nm == LEARNER_ARMS["lr"] and lrn.re:
                Ctr = I.linear_contributions(np.asarray(mdl.beta_), Xtr, Xtr.mean(axis=0))
                vd = I.variance_decomposition(I.block_contributions(Ctr, fmap), mdl.tau_f, mdl.tau_r)
                out["vardec"].append(vd.assign(model=nm, **{k: v for k, v in I.summary_stats(vd).items()}))
                if hasattr(mdl, "gi_"):
                    fac_t, res_t = I.re_effect_table(mdl, gd_tr, y_tr, se)
                    out["blup"].append(fac_t.assign(model=nm, resident_sd=float(res_t.sd_blup.iloc[0]) if len(res_t) else np.nan))
                Cte = I.linear_contributions(np.asarray(mdl.beta_), Xte, Xtr.mean(axis=0))
                fi, ri = mdl.gi_.encode(gd_te)
                re_f = np.where(fi >= 0, mdl.u_[np.clip(fi, 0, None)] if len(mdl.u_) else 0.0, 0.0)
                re_r = np.where(ri >= 0, mdl.v_[np.clip(ri, 0, None)] if len(mdl.v_) else 0.0, 0.0)
                out["local"].append(I.local_explanations(te, Cte, I.block_contributions(Cte, fmap), fmap, re_f, re_r,
                                                         float(mdl.b0_ + Xtr.mean(axis=0) @ np.asarray(mdl.beta_)), lrn.logit(T_te, gd_te), 3, cfg.explain_events))
        return {k: pd.concat(v, ignore_index=True) for k, v in out.items() if v}

    @staticmethod
    def _plain_se(mdl, X: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
        """Standard errors of a plain ridge logistic fit (no random effects) from the penalised Hessian."""
        p = X.shape[1]
        out = {"se_b0": np.nan, "se_beta": np.full(p, np.nan), "se_u": np.zeros(0), "se_v": np.zeros(0)}
        if getattr(mdl, "m_", None) is None or p > 4000:
            return out
        Z = np.hstack([np.ones((len(X), 1)), X])
        eta = mdl.fixed_logit(X)
        pr = 1 / (1 + np.exp(-eta))
        W = np.clip(pr * (1 - pr), 1e-6, None)
        H = (Z * W[:, None]).T @ Z + np.diag(np.concatenate([[0.0], np.full(p, 1.0 / mdl.C)]))
        try:
            sd = np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
        except np.linalg.LinAlgError:
            return out
        out["se_b0"], out["se_beta"] = float(sd[0]), sd[1:]
        return out

    # ------------------------------------------------------------------------------------------------------
    def run(self, schemes: Optional[List[str]] = None, force: bool = False) -> None:
        for scheme in (schemes or self.cfg.schemes):
            sps = self.splits(scheme)
            for i, sp in enumerate(sps, 1):
                path = self.chunk_path(sp)
                tag = f"{sp['scheme']}__r{sp['repeat']}__f{sp['fold']}"
                if path.exists() and not force:
                    print(f"[{scheme} {i}/{len(sps)}] {tag}: done (skipped)")
                    continue
                ablation = sp["scheme"] == self.cfg.primary_scheme and sp["repeat"] < self.cfg.ablation_repeats
                t = time.time()
                P, diag, interp = self.run_split(scheme, sp["tr"], sp["te"], ablation, tag)
                for k, df in interp.items():
                    df.assign(scheme=scheme, repeat=sp["repeat"], fold=sp["fold"]).to_csv(
                        self.run_dir / "interpretation" / "chunks" / f"{tag}__{k}.csv.gz", index=False)
                df = pd.DataFrame({"event_idx": sp["te"], **{k: v for k, v in P.items()}})
                diag.update({"scheme": sp["scheme"], "repeat": sp["repeat"], "fold": sp["fold"], "n_train": int(len(sp["tr"])), "n_test": int(len(sp["te"])),
                             "n_test_facilities": int(len(set(self.facility[sp["te"]]))), "n_train_facilities": int(len(set(self.facility[sp["tr"]])))})
                (self.run_dir / "diagnostics" / f"{tag}.json").write_text(json.dumps(diag, indent=2, default=str))
                df.to_csv(path, index=False)                                     # written last: its existence marks a finished split
                print(f"[{scheme} {i}/{len(sps)}] {tag}: {time.time() - t:.0f}s", flush=True)

    # ------------------------------------------------------------------------------------------------------
    def explain(self) -> Dict[str, pd.DataFrame]:
        """Interpretation of the core model fitted on ALL events (never used for performance numbers): coefficients with Laplace SE, facility BLUPs
        with SE, variance decomposition, back-projected TF-IDF terms and (if XGBoost is a learner) TreeSHAP."""
        cfg = self.cfg
        idx = np.arange(self.n)
        task = "both_crossed" if cfg.re_levels else "new_resident"
        clf = self._clf("crossed")
        g_in, _ = TaskSplitter.inner_groups(task, self.groups, self.facility, idx)
        pre = FoldPreprocessor(self.block.columns, seed=cfg.seed)
        Xs = pre.fit_transform_train(self.block.X, self.y, self.groups)
        fv = FoldViews(self.inputs).fit(idx)
        T = self._inputs(fv, idx, Xs, cfg.views)
        vc = fit_variance_components(Xs, self.y, self.gd, g_in, clf)
        tau = (float(vc["tau_f"]), float(vc["tau_r"]))
        fmap = I.build_feature_map(pre.names_, self.block.columns, fv.column_names(cfg.views))
        res: Dict[str, pd.DataFrame] = {}
        d = self.run_dir / "interpretation"
        pd.DataFrame([vc]).to_csv(d / "variance_components_full.csv", index=False)
        for nm, re in ((LEARNER_ARMS["lr"], True), (LEARNER_ARMS["lr"] + NO_RE, False)):
            if "lr" not in cfg.learners or (not re and not cfg.no_re_controls):
                continue
            lrn = Learner("lr", clf, use_text=True, name=nm, re=re).fit(T, self.y, g_in, self.gd, tau)
            mdl, X = lrn.model, lrn.X(T)
            if not hasattr(mdl, "beta_"):
                continue
            se = I.laplace_se(mdl, X, self.y, self.gd) if (re and hasattr(mdl, "gi_")) else self._plain_se(mdl, X, self.y)
            ct = I.coefficient_table(mdl, fmap, se)
            ct.to_csv(d / ("core_model_coefficients.csv" if re else "core_model_coefficients_noRE.csv"), index=False)
            res[nm + "_coef"] = ct
            if not re:
                continue
            C = I.linear_contributions(np.asarray(mdl.beta_), X, X.mean(axis=0))
            Cb = I.block_contributions(C, fmap)
            vd = I.variance_decomposition(Cb, mdl.tau_f, mdl.tau_r)
            vd.assign(**I.summary_stats(vd)).to_csv(d / "variance_decomposition_full.csv", index=False)
            res["vardec"] = vd
            if hasattr(mdl, "gi_"):
                fac_t, res_t = I.re_effect_table(mdl, self.gd, self.y, se)
                fac_t.to_csv(d / "facility_effects.csv", index=False)
                res_t.to_csv(d / "resident_effects_summary.csv", index=False)
                pd.DataFrame({"resident": list(mdl.gi_.res_levels), "blup": mdl.v_}).to_csv(d / "resident_effects.csv.gz", index=False) if len(mdl.v_) else None
                res["facility_effects"] = fac_t
            terms = []
            for c in cfg.corpora:
                red = fv.red.get(("tfidf", c))
                cols = [j for j, n in enumerate(fmap["name"]) if n.startswith(f"{c}|tfidf_")]
                if red is not None and cols:
                    terms.append(I.tfidf_term_effects(red, np.asarray(mdl.beta_)[cols]).assign(corpus=c))
            if terms:
                pd.concat(terms, ignore_index=True).to_csv(d / "tfidf_term_effects.csv", index=False)
        if "xgb" in cfg.learners and cfg.shap:
            lrn = Learner("xgb", clf, use_text=True, name="XGB_T", re=True).fit(T, self.y, g_in, self.gd, tau)
            sh = I.xgb_shap(lrn.bundle, lrn.X(T))
            if sh is not None:
                bl = I.block_columns(fmap)
                shd = fmap.assign(mean_abs_shap=np.abs(sh).mean(axis=0), mean_shap=sh.mean(axis=0))
                shd["block_mean_abs_shap"] = shd["block"].map({b: float(np.abs(sh[:, c].sum(axis=1)).mean()) for b, c in bl.items()})
                shd.sort_values("mean_abs_shap", ascending=False).to_csv(d / "shap_xgb_full.csv", index=False)
                res["shap"] = shd
        return res
