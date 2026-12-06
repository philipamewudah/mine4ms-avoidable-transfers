"""
Interpretation and variable importance for framework v3-RE.

What a reviewer needs from a model with random effects is not only "which features matter" but "which of that is the SITE":

  1. coefficients            fixed-effect log-odds per SD of each (preprocessed) column, with Laplace standard errors (conditional on tau);
  2. variance decomposition  share of the latent-score variance carried by each structured domain, each text view, the facility effect, the
                             resident effect and the logistic residual (pi^2/3).  Nakagawa-style marginal / conditional R^2 and the ICCs;
  3. permutation importance  on HELD-OUT folds, per feature and per block (structured domain, text view x corpus), computed two ways:
                               global          permute the column across all held-out events (classical);
                               within_facility permute inside each facility only, which keeps the facility-level distribution of the column intact.
                             Their gap is the part of a feature's importance that rides on between-facility differences (what the facility random
                             effect would otherwise absorb); a feature that only matters globally is a site proxy, not a clinical signal;
  4. TreeSHAP                for the XGBoost arm (fixed-effect part);
  5. stability               everything above is computed in every outer fold, so importance carries a spread across folds/repeats;
  6. local explanations      out-of-fold block contributions + facility/resident random-effect offsets + top features for each high-risk event;
  7. text terms              TF-IDF/SVD components are back-projected to the original words (effect of one unit of tf-idf weight of a term).

Everything here is READ-ONLY with respect to the models: it never changes a prediction.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import metrics as M

PI2_3 = np.pi ** 2 / 3.0


# ------------------------------------------------------------------------------------------------------
# column bookkeeping
# ------------------------------------------------------------------------------------------------------
def view_of(name: str) -> str:
    """View label of a text column name '<corpus>|<...>'."""
    tail = name.split("|", 1)[1] if "|" in name else name
    if tail == "text_present":
        return "presence"
    if tail.startswith("pr_"):
        return "process"
    if tail.startswith("concept_"):
        return "concept"
    if tail.startswith("tfidf_"):
        return "tfidf"
    if tail.startswith("embedding_"):
        return "embedding"
    return "text"


def short_corpus(name: str) -> str:
    c = name.split("|", 1)[0]
    return {"nursing_shift_notes": "Q28", "sbar_condition_change": "Q33"}.get(c, c[:8])


def build_feature_map(struct_names: Sequence[str], struct_meta: pd.DataFrame, text_names: Sequence[str]) -> pd.DataFrame:
    """One row per model column: name, source (structured|text), block label, view, domain.  `struct_meta` is StructuredBlock.columns."""
    dom = dict(zip(struct_meta["column"], struct_meta["domain"])) if len(struct_meta) else {}
    feat = dict(zip(struct_meta["column"], struct_meta["feature"])) if len(struct_meta) else {}
    rows = []
    for n in struct_names:
        base = n[:-6] if n.endswith("__miss") else (n[:-4] if n.endswith("__te") else n)
        d = str(dom.get(base, dom.get(n, "other")))
        rows.append({"name": n, "source": "structured", "view": "structured", "domain": d, "feature": str(feat.get(base, base)),
                     "block": f"S:{d}", "is_missing_flag": n.endswith("__miss")})
    for n in text_names:
        v = view_of(n)
        rows.append({"name": n, "source": "text", "view": v, "domain": short_corpus(n), "feature": n.split("|", 1)[-1],
                     "block": f"T:{v}:{short_corpus(n)}", "is_missing_flag": False})
    return pd.DataFrame(rows)


def block_columns(fmap: pd.DataFrame) -> Dict[str, np.ndarray]:
    return {b: np.where(fmap["block"].to_numpy() == b)[0] for b in dict.fromkeys(fmap["block"])}


# ------------------------------------------------------------------------------------------------------
# permutation importance (held-out data)
# ------------------------------------------------------------------------------------------------------
def _score(y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    p = np.clip(1 / (1 + np.exp(-z)), 1e-6, 1 - 1e-6)
    return M.auroc(y, p), float(M._event_logloss(y, p).mean())


def _permute_cols(X: np.ndarray, cols: np.ndarray, strata: Optional[np.ndarray], rng: np.random.RandomState) -> np.ndarray:
    """Rows of `cols` are permuted TOGETHER (keeps the block's internal correlation); inside each stratum when given."""
    Xp = X.copy()
    if strata is None:
        idx = rng.permutation(len(X))
        Xp[:, cols] = X[idx][:, cols]
        return Xp
    for s in np.unique(strata):
        rows = np.where(strata == s)[0]
        if len(rows) > 1:
            Xp[np.ix_(rows, cols)] = X[np.ix_(rng.permutation(rows), cols)]
    return Xp


def permutation_importance(score_fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray, y: np.ndarray, fmap: pd.DataFrame, facility: np.ndarray,
                           repeats: int = 5, seed: int = 0, features: bool = True, feature_subset: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """Importance = loss of AUROC (and rise of log-loss) when a unit is scrambled in the held-out fold.  `score_fn(X) -> logits`.
    Units: every block (always) and, if `features`, every column (or `feature_subset`).  Both permutation schemes are reported."""
    if len(np.unique(y)) < 2:
        return pd.DataFrame()
    base_auc, base_ll = _score(y, score_fn(X))
    blocks = block_columns(fmap)
    units: List[Tuple[str, str, np.ndarray]] = [("block", b, c) for b, c in blocks.items()]
    if features:
        cols = range(X.shape[1]) if feature_subset is None else feature_subset
        units += [("feature", fmap["name"].iloc[j], np.array([j])) for j in cols]
    rng = np.random.RandomState(seed)
    rows = []
    for kind, label, cols in units:
        if X[:, cols].std() == 0:
            continue
        for mode, strata in (("global", None), ("within_facility", facility)):
            da, dl = [], []
            for _ in range(repeats):
                a, l = _score(y, score_fn(_permute_cols(X, cols, strata, rng)))
                da.append(base_auc - a)
                dl.append(l - base_ll)
            rows.append({"unit_kind": kind, "unit": label, "mode": mode, "dAUROC": float(np.mean(da)), "dLogLoss": float(np.mean(dl)),
                         "n_cols": int(len(cols))})
    out = pd.DataFrame(rows)
    out.attrs["base_auroc"], out.attrs["base_logloss"] = base_auc, base_ll
    return out


# ------------------------------------------------------------------------------------------------------
# linear-model contributions, variance decomposition
# ------------------------------------------------------------------------------------------------------
def linear_contributions(beta: np.ndarray, X: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Per-column additive contributions to the fixed-effect logit relative to the training-mean event: beta_j * (x_j - mean_j)."""
    return (X - centre[None, :]) * beta[None, :]


def block_contributions(C: np.ndarray, fmap: pd.DataFrame) -> pd.DataFrame:
    blocks = block_columns(fmap)
    return pd.DataFrame({b: C[:, c].sum(axis=1) for b, c in blocks.items()})


def variance_decomposition(Cb: pd.DataFrame, tau_f: float, tau_r: float) -> pd.DataFrame:
    """Latent-scale variance budget.  Blocks overlap (their contributions covary), so the block variances do not add exactly to the fixed-part
    variance; the row `fixed_covariance` carries the remainder so the shares always sum to one."""
    fixed = Cb.sum(axis=1).to_numpy()
    v_fixed = float(np.var(fixed))
    total = v_fixed + tau_f ** 2 + tau_r ** 2 + PI2_3
    rows = [{"component": b, "kind": "fixed", "variance": float(np.var(Cb[b])), "share": float(np.var(Cb[b]) / total)} for b in Cb.columns]
    rows.append({"component": "fixed_covariance", "kind": "fixed", "variance": v_fixed - sum(r["variance"] for r in rows),
                 "share": (v_fixed - sum(r["variance"] for r in rows)) / total})
    rows += [{"component": "facility_random_effect", "kind": "random", "variance": tau_f ** 2, "share": tau_f ** 2 / total},
             {"component": "resident_random_effect", "kind": "random", "variance": tau_r ** 2, "share": tau_r ** 2 / total},
             {"component": "logistic_residual", "kind": "residual", "variance": PI2_3, "share": PI2_3 / total}]
    out = pd.DataFrame(rows)
    out.attrs.update({"R2_marginal": v_fixed / total, "R2_conditional": (v_fixed + tau_f ** 2 + tau_r ** 2) / total,
                      "ICC_facility": tau_f ** 2 / total, "ICC_resident": tau_r ** 2 / total, "var_fixed": v_fixed, "total": total})
    return out


def summary_stats(vd: pd.DataFrame) -> Dict[str, float]:
    return {k: float(v) for k, v in vd.attrs.items()}


# ------------------------------------------------------------------------------------------------------
# Laplace standard errors for the penalised logistic mixed model
# ------------------------------------------------------------------------------------------------------
def laplace_se(model, X: np.ndarray, y: np.ndarray, gd, max_dim: int = 5000) -> Dict[str, np.ndarray]:
    """Standard errors of (intercept, beta, u, v) from the inverse penalised Hessian at the fitted values, CONDITIONAL on C, tau_f, tau_r
    (variance-component uncertainty is not propagated).  Returns NaN arrays when the system is too large for a dense inverse."""
    p = X.shape[1]
    nf, nr = len(model.u_), len(model.v_)
    use_f, use_r = model.tau_f > 0 and nf > 0, model.tau_r > 0 and nr > 0
    q = 1 + p + (nf if use_f else 0) + (nr if use_r else 0)
    out = {"se_b0": np.nan, "se_beta": np.full(p, np.nan), "se_u": np.full(nf, np.nan), "se_v": np.full(nr, np.nan)}
    if q > max_dim or getattr(model, "m_", None) is None:
        return out
    cols = [np.ones((len(X), 1)), np.asarray(X, float)]
    prec = [np.zeros(1), np.full(p, 1.0 / model.C)]
    fi, ri = model.gi_.encode(gd)
    if use_f:
        F = np.zeros((len(X), nf)); ok = fi >= 0; F[np.where(ok)[0], fi[ok]] = 1.0
        cols.append(F); prec.append(np.full(nf, 1.0 / model.tau_f ** 2))
    if use_r:
        R = np.zeros((len(X), nr)); ok = ri >= 0; R[np.where(ok)[0], ri[ok]] = 1.0
        cols.append(R); prec.append(np.full(nr, 1.0 / model.tau_r ** 2))
    Z = np.hstack(cols)
    eta = model.fixed_logit(X) + model.blup(gd)[0]
    pr = 1 / (1 + np.exp(-eta))
    W = np.clip(pr * (1 - pr), 1e-6, None)
    H = (Z * W[:, None]).T @ Z + np.diag(np.concatenate(prec))
    try:
        sd = np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
    except np.linalg.LinAlgError:
        return out
    out["se_b0"], out["se_beta"] = float(sd[0]), sd[1: 1 + p]
    k = 1 + p
    if use_f:
        out["se_u"] = sd[k: k + nf]; k += nf
    if use_r:
        out["se_v"] = sd[k: k + nr]
    return out


def coefficient_table(model, fmap: pd.DataFrame, se: Dict[str, np.ndarray]) -> pd.DataFrame:
    beta = np.asarray(model.beta_, float)
    d = fmap.copy().reset_index(drop=True)
    d["coef"], d["se"] = beta, se["se_beta"][: len(beta)]
    d["z"] = d["coef"] / d["se"].replace(0, np.nan)
    d["odds_ratio_per_sd"] = np.exp(d["coef"])
    d["or_lo"], d["or_hi"] = np.exp(d["coef"] - 1.96 * d["se"]), np.exp(d["coef"] + 1.96 * d["se"])
    d["abs_coef"] = d["coef"].abs()
    return d.sort_values("abs_coef", ascending=False).reset_index(drop=True)


def re_effect_table(model, gd_train, y: np.ndarray, se: Dict[str, np.ndarray]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Facility BLUPs with SE (caterpillar data) and a per-resident summary."""
    fac = pd.DataFrame({"facility": list(model.gi_.fac_levels)})
    if len(model.u_):
        fac["blup"], fac["se"] = model.u_, se["se_u"][: len(model.u_)]
    else:
        fac["blup"], fac["se"] = 0.0, np.nan
    st = pd.DataFrame({"facility": np.asarray(gd_train.fac).astype(str), "y": y}).groupby("facility")["y"].agg(["size", "mean"])
    fac = fac.merge(st.rename(columns={"size": "n_events", "mean": "base_rate"}), left_on="facility", right_index=True, how="left")
    fac["lo"], fac["hi"] = fac["blup"] - 1.96 * fac["se"], fac["blup"] + 1.96 * fac["se"]
    res = pd.DataFrame({"blup": model.v_}) if len(model.v_) else pd.DataFrame({"blup": []})
    summ = pd.DataFrame([{"n_residents": len(res), "sd_blup": float(res.blup.std()) if len(res) > 1 else np.nan,
                          "p05": float(res.blup.quantile(.05)) if len(res) else np.nan, "p95": float(res.blup.quantile(.95)) if len(res) else np.nan}])
    return fac.sort_values("blup").reset_index(drop=True), summ


# ------------------------------------------------------------------------------------------------------
# TreeSHAP for the XGBoost arm
# ------------------------------------------------------------------------------------------------------
def xgb_of(bundle):
    m = getattr(bundle, "model", None)
    fitted = getattr(m, "model_", None)
    if isinstance(fitted, tuple) and fitted[0] == "xgb":
        return fitted[1]
    return None


def xgb_shap(bundle, X: np.ndarray) -> Optional[np.ndarray]:
    """(n, p) SHAP values on the fixed-effect margin (the last 'bias' column is dropped).  None when the arm is not a fitted XGBoost."""
    mdl = xgb_of(bundle)
    if mdl is None:
        return None
    import xgboost as xgb

    contrib = mdl.get_booster().predict(xgb.DMatrix(np.asarray(X, np.float32)), pred_contribs=True)
    return np.asarray(contrib)[:, :-1]


# ------------------------------------------------------------------------------------------------------
# text: TF-IDF/SVD components back to words
# ------------------------------------------------------------------------------------------------------
def tfidf_term_effects(reducer, coef_cols: np.ndarray, top: int = 25) -> pd.DataFrame:
    """Effect on the fixed logit of one unit of tf-idf weight of each term, through the SVD:  w_term = sum_k coef_k / sd_k * V[k, term]."""
    if reducer is None or getattr(reducer, "svd", None) is None:
        return pd.DataFrame()
    k = reducer.svd.n_components
    w = (np.asarray(coef_cols, float)[:k] / reducer.sd[:k]) @ reducer.svd.components_
    terms = reducer.vec.get_feature_names_out()
    d = pd.DataFrame({"term": terms, "effect": w, "idf": reducer.vec.idf_})
    d["abs_effect"] = d.effect.abs()
    d = d.sort_values("abs_effect", ascending=False)
    return pd.concat([d[d.effect > 0].head(top), d[d.effect < 0].head(top)]).drop(columns="abs_effect").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------
# local (per event) explanations
# ------------------------------------------------------------------------------------------------------
def local_explanations(event_idx: np.ndarray, C: np.ndarray, Cb: pd.DataFrame, fmap: pd.DataFrame, re_fac: np.ndarray, re_res: np.ndarray,
                       fixed_intercept: float, logit_final: np.ndarray, top_n: int, keep: int) -> pd.DataFrame:
    """Block contributions, random-effect offsets and the top +/- columns for the `keep` highest-risk events."""
    order = np.argsort(-logit_final)[:keep]
    names = fmap["name"].to_numpy()
    rows = []
    for i in order:
        c = C[i]
        pos, neg = np.argsort(-c)[:top_n], np.argsort(c)[:top_n]
        rows.append({"event_idx": int(event_idx[i]), "logit_final": float(logit_final[i]), "intercept": fixed_intercept, "re_facility": float(re_fac[i]),
                     "re_resident": float(re_res[i]), **{f"blk|{b}": float(Cb.iloc[i][b]) for b in Cb.columns},
                     "top_up": "; ".join(f"{names[j]} ({c[j]:+.2f})" for j in pos if c[j] > 0),
                     "top_down": "; ".join(f"{names[j]} ({c[j]:+.2f})" for j in neg if c[j] < 0)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------
# aggregation across outer folds (used by the report)
# ------------------------------------------------------------------------------------------------------
def aggregate_importance(perm: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread over splits for each (model, scheme, unit, mode); `share_positive` = fraction of splits with a positive AUROC loss."""
    if perm.empty:
        return perm
    g = perm.groupby(["model", "scheme", "unit_kind", "unit", "mode"])
    out = g.agg(dAUROC=("dAUROC", "mean"), dAUROC_sd=("dAUROC", "std"), dLogLoss=("dLogLoss", "mean"), n_splits=("dAUROC", "size"),
                share_positive=("dAUROC", lambda v: float((v > 0).mean()))).reset_index()
    out["dAUROC_se"] = out.dAUROC_sd / np.sqrt(out.n_splits.clip(lower=1))
    return out


def site_confounding(agg: pd.DataFrame) -> pd.DataFrame:
    """For every unit: importance with global vs within-facility permutation.  `site_share` = 1 - within/global (clipped to [0,1]) is the fraction of the
    unit's apparent importance that comes from between-facility differences."""
    if agg.empty:
        return agg
    w = agg.pivot_table(index=["model", "scheme", "unit_kind", "unit"], columns="mode", values="dAUROC").reset_index()
    if not {"global", "within_facility"} <= set(w.columns):
        return pd.DataFrame()
    w["site_share"] = np.where(w["global"] > 1e-4, 1 - w["within_facility"] / w["global"], np.nan)
    w["site_share"] = w["site_share"].clip(0, 1)
    return w.sort_values("global", ascending=False).reset_index(drop=True)


def coefficient_stability(coef: pd.DataFrame) -> pd.DataFrame:
    """Per column across outer fits: mean/sd of the coefficient, sign consistency and the share of fits in which |z| > 2."""
    if coef.empty:
        return coef
    g = coef.groupby(["model", "scheme", "name", "block", "view", "feature"])
    out = g.agg(coef_mean=("coef", "mean"), coef_sd=("coef", "std"), n_fits=("coef", "size"),
                sign_consistency=("coef", lambda v: float(max((v > 0).mean(), (v < 0).mean()))),
                share_abs_z_gt2=("z", lambda v: float((v.abs() > 2).mean()))).reset_index()
    out["abs_mean"] = out.coef_mean.abs()
    return out.sort_values("abs_mean", ascending=False).reset_index(drop=True)


def rank_agreement(a: pd.Series, b: pd.Series) -> float:
    """Spearman rank correlation between two importance vectors indexed by unit."""
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    return float(j.iloc[:, 0].rank().corr(j.iloc[:, 1].rank())) if len(j) > 2 else float("nan")
