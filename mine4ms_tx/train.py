"""
Training of the transformer inside ONE outer training fold (nothing here sees the outer test events except `predict`).

  inner validation split  20% of the training events, grouped like the outer task (facilities for crossed/facility, residents otherwise)
  early stopping          on the validation log-loss of the attenuated (marginal) logit; best epoch remembered
  refit                   (refit_full) a fresh model on ALL training events for the best number of epochs
  seeds                   n_seeds models (different initialisation / dropout / batch order); logits averaged (small-data variance reduction)
  random effects          u_facility, v_resident with Gaussian prior penalty (tau_f, tau_r from the fold's structured GLMM, shared with the baselines);
                          group dropout; unseen groups -> 0 and logistic-normal attenuation 1/sqrt(1 + 0.346 * unknown variance)
  modality dropout        message token and message-derived concepts hidden for a random share of the training events that have messages
  calibration             Platt scaling fitted on the validation logits of the early-stopping models (held-out data), applied to the test logits
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from mine4ms11re.groups import TaskSplitter

from .model import AvoidableTransferTransformer, TxConfig
from .tokens import DeviceData, EventInputs, VecReducer

LOGIT_C2 = 0.346


@dataclass
class TrainConfig:
    lr: float = 1e-4
    weight_decay: float = 0.1
    warmup_epochs: int = 3                 # linear warm-up of the learning rate
    schedule: str = "cosine"               # cosine decay to 0 over max_epochs after warm-up | constant
    batch_size: int = 64
    max_epochs: int = 80
    min_epochs: int = 10
    patience: int = 10
    modality_dropout: float = 0.3
    group_dropout: float = 0.3
    n_seeds: int = 3
    refit_full: bool = True
    grad_clip: float = 1.0
    pca_dim: int = 64
    val_folds: int = 5
    calibrate: bool = True
    device: str = "auto"


@dataclass
class FoldStatic:
    """Everything the model constructor needs that does not change between arms of a fold (field tags are per FIELD, in tokenizer order)."""
    field_M: np.ndarray
    field_anchor: np.ndarray
    node_basis: np.ndarray
    rel_matrix: np.ndarray
    root_of_m: np.ndarray
    n_num: int = 0
    n_cat: int = 0
    n_cat_total: int = 0


def _device(d: str) -> str:
    if d != "auto":
        return d
    return "cuda" if torch.cuda.is_available() else "cpu"


class Groups:
    def __init__(self, facility: np.ndarray, resident: np.ndarray, fit_idx: np.ndarray):
        self.fac_levels = {k: i for i, k in enumerate(np.unique(facility[fit_idx]))}
        self.res_levels = {k: i for i, k in enumerate(np.unique(resident[fit_idx]))}
        self.fi = np.array([self.fac_levels.get(k, -1) for k in facility])
        self.ri = np.array([self.res_levels.get(k, -1) for k in resident])

    def seen(self, idx: np.ndarray, sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Which of idx have their facility / resident present among the events `sub` (the events the model was fitted on)."""
        fs, rs = set(self.fi[sub]), set(self.ri[sub])
        return np.array([self.fi[i] in fs for i in idx]), np.array([self.ri[i] in rs for i in idx])


def _atten(tau: Tuple[float, float], fseen: np.ndarray, rseen: np.ndarray) -> np.ndarray:
    var = (tau[0] ** 2) * (~fseen) + (tau[1] ** 2) * (~rseen)
    return 1.0 / np.sqrt(1.0 + LOGIT_C2 * var)


def _bce(z, y):
    return F.binary_cross_entropy_with_logits(z, y)


def _logloss(y, z) -> float:
    p = np.clip(1 / (1 + np.exp(-z)), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _new_model(txc: TxConfig, st: FoldStatic, ev: EventInputs, red: VecReducer, gr: Groups, seed: int, dev: str) -> AvoidableTransferTransformer:
    torch.manual_seed(seed)
    m = AvoidableTransferTransformer(txc, st.n_num, st.n_cat, st.n_cat_total, st.field_M, st.field_anchor, len(ev.note_fields), red.dim, st.node_basis,
                                     st.rel_matrix, st.root_of_m, len(gr.fac_levels), len(gr.res_levels))
    return m.to(dev)


def _predict(model, dd: DeviceData, idx, gr, tau, fit_sub, dev, bs=256) -> Tuple[np.ndarray, np.ndarray]:
    """(marginal logit = (fixed + known RE) x attenuation, fixed logit) for events idx; RE 'known' = group present in fit_sub."""
    model.eval()
    fseen, rseen = gr.seen(idx, fit_sub)
    fi = np.where(fseen, gr.fi[idx], -1)
    ri = np.where(rseen, gr.ri[idx], -1)
    out_f, out_c = [], []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            j = idx[s:s + bs]
            b = dd.batch(j)
            z = model(b)
            re = model.re_offset(torch.as_tensor(fi[s:s + bs], device=dev), torch.as_tensor(ri[s:s + bs], device=dev))
            out_f.append(z.cpu().numpy())
            out_c.append((z + re).cpu().numpy())
    zf, zc = np.concatenate(out_f), np.concatenate(out_c)
    return zc * _atten(tau, fseen, rseen), zf


def _train(model, dd: DeviceData, msg_mask, fit_idx, y, gr, tau, trc: TrainConfig, dev, seed, epochs: Optional[int] = None,
           val_idx: Optional[np.ndarray] = None) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=trc.lr, weight_decay=trc.weight_decay)
    # the schedule is always laid out over max_epochs, so a refit for best_epoch epochs sees the same learning rates as the early-stopping run
    steps_per_ep = max(1, int(np.ceil(len(fit_idx) / trc.batch_size)))
    total, warm = trc.max_epochs * steps_per_ep, max(0, trc.warmup_epochs) * steps_per_ep

    def lr_factor(step: int) -> float:
        if warm and step < warm:
            return (step + 1) / warm
        if trc.schedule == "cosine":
            prog = min(1.0, (step - warm) / max(1, total - warm))
            return 0.5 * (1 + np.cos(np.pi * prog))
        return 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    use_f, use_r = tau[0] > 0, tau[1] > 0
    model.u.requires_grad_(use_f)
    model.v.requires_grad_(use_r)
    n_fit = len(fit_idx)
    best = {"loss": np.inf, "epoch": 0, "state": None, "val_logit": None}
    history = []
    n_ep = epochs if epochs is not None else trc.max_epochs
    bad = 0
    for ep in range(1, n_ep + 1):
        model.train()
        perm = fit_idx[rng.permutation(n_fit)]
        tot = 0.0
        for s in range(0, n_fit, trc.batch_size):
            j = perm[s:s + trc.batch_size]
            if len(j) < 2:
                continue
            b = dd.batch(j)
            drop = torch.as_tensor((rng.rand(len(j)) < trc.modality_dropout) & msg_mask[j], device=dev)
            keep = torch.as_tensor((rng.rand(len(j)) >= trc.group_dropout).astype(np.float32), device=dev)
            z = model(b, drop_messages=drop)
            z = z + model.re_offset(b["fac"], b["res"], keep)
            loss = _bce(z, torch.as_tensor(y[j], dtype=torch.float32, device=dev))
            pen = 0.0
            if use_f:
                pen = pen + (model.u ** 2).sum() / (2 * tau[0] ** 2)
            if use_r:
                pen = pen + (model.v ** 2).sum() / (2 * tau[1] ** 2)
            loss = loss + pen / n_fit
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), trc.grad_clip)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(j)
        rec = {"epoch": ep, "train_loss": tot / n_fit}
        if val_idx is not None and len(val_idx):
            zv, _ = _predict(model, dd, val_idx, gr, tau, fit_idx, dev)
            vl = _logloss(y[val_idx], zv)
            rec["val_logloss"] = vl
            if vl < best["loss"] - 1e-5:
                best.update(loss=vl, epoch=ep, state=copy.deepcopy(model.state_dict()), val_logit=zv)
                bad = 0
            else:
                bad += 1
                if ep >= trc.min_epochs and bad >= trc.patience:
                    history.append(rec)
                    break
        history.append(rec)
    if val_idx is not None and best["state"] is not None:
        model.load_state_dict(best["state"])
    return {"best_epoch": best["epoch"] or n_ep, "val_logloss": best["loss"], "val_logit": best["val_logit"], "history": history}


def _platt(z: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if z is None or len(np.unique(y)) < 2:
        return 1.0, 0.0
    lr = LogisticRegression(C=1e4, max_iter=2000).fit(z.reshape(-1, 1), y)
    a = float(lr.coef_[0, 0])
    if not (0.25 <= a <= 4.0):                     # degenerate validation scores (near-constant logits): refit the intercept only
        b = float(LogisticRegression(C=1e4, max_iter=2000, fit_intercept=True).fit(np.zeros((len(z), 1)), y).intercept_[0] - np.mean(z))
        return 1.0, b
    return a, float(lr.intercept_[0])


@dataclass
class TxFit:
    test_logit: np.ndarray            # calibrated marginal logit on the outer test events
    test_fixed: np.ndarray            # fixed-part logit (no random effects), uncalibrated
    info: Dict[str, Any]
    model: Any = None                 # last seed's final model (for explanation)
    reducer: Any = None
    groups: Any = None
    platt: Tuple[float, float] = (1.0, 0.0)
    data: Any = None                  # DeviceData of the fold (explanations)


def fit_predict(txc: TxConfig, trc: TrainConfig, st: FoldStatic, ev: EventInputs, Fd: Dict[str, np.ndarray], y: np.ndarray, tr: np.ndarray, te: np.ndarray,
                facility: np.ndarray, resident: np.ndarray, task: str, tau: Tuple[float, float], offset: Optional[np.ndarray] = None, seed: int = 0) -> TxFit:
    t_start = time.time()
    dev = _device(trc.device)
    y = np.asarray(y).astype(np.float32)
    g_inner, level = TaskSplitter.inner_groups(task, resident, facility, tr)
    sgk = StratifiedGroupKFold(n_splits=min(trc.val_folds, len(np.unique(g_inner))), shuffle=True, random_state=seed)
    a, bv = next(iter(sgk.split(np.zeros(len(tr)), y[tr].astype(int), g_inner)))
    tr_fit, va = tr[a], tr[bv]
    red = VecReducer(trc.pca_dim, seed).fit(ev, tr)
    gr = Groups(facility, resident, tr)
    dd = DeviceData(ev, Fd, red, gr.fi, gr.ri, offset, dev)
    zv_seeds, zt_seeds, zf_seeds, infos = [], [], [], []
    model = None
    for s in range(trc.n_seeds):
        sd = seed * 1000 + s
        m1 = _new_model(txc, st, ev, red, gr, sd, dev)
        h = _train(m1, dd, ev.msg_mask, tr_fit, y, gr, tau, trc, dev, sd, val_idx=va)
        zv_seeds.append(h["val_logit"] if h["val_logit"] is not None else _predict(m1, dd, va, gr, tau, tr_fit, dev)[0])
        if trc.refit_full:
            model = _new_model(txc, st, ev, red, gr, sd + 7, dev)
            _train(model, dd, ev.msg_mask, tr, y, gr, tau, trc, dev, sd + 7, epochs=max(h["best_epoch"], trc.min_epochs))
            fit_sub = tr
        else:
            model, fit_sub = m1, tr_fit
        zt, zf = _predict(model, dd, te, gr, tau, fit_sub, dev)
        zt_seeds.append(zt)
        zf_seeds.append(zf)
        infos.append({"seed": sd, "best_epoch": h["best_epoch"], "val_logloss": h["val_logloss"], "epochs_run": len(h["history"])})
    zv = np.mean(zv_seeds, 0)
    a_, b_ = _platt(zv, y[va].astype(int)) if trc.calibrate else (1.0, 0.0)
    zt = np.mean(zt_seeds, 0)
    info = {"inner_level": level, "n_fit": int(len(tr_fit)), "n_val": int(len(va)), "platt_a": a_, "platt_b": b_, "seeds": infos,
            "n_params": int(sum(p_.numel() for p_ in model.parameters())), "device": dev, "seconds": round(time.time() - t_start, 1),
            "val_logloss_ensemble": _logloss(y[va], zv),
            "val_logloss_base_rate": _logloss(y[va], np.full(len(va), float(np.log(y[tr_fit].mean() / (1 - y[tr_fit].mean()))))), "u_rms": float(model.u.detach().pow(2).mean().sqrt()), "v_rms": float(model.v.detach().pow(2).mean().sqrt())}
    return TxFit(a_ * zt + b_, np.mean(zf_seeds, 0), info, model, red, gr, (a_, b_), dd)
