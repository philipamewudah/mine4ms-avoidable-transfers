"""
Fold-wise preprocessing of the structured matrix (everything is fit on the TRAINING fold only).

  bin            -> NaN -> training mode (0/1), plus a '<col>__miss' flag when >= `min_missing` of the training rows were missing
  cont/ord/count -> +/-inf treated as missing, optional log1p, NaN -> dictionary constant (or training median), z-score, plus a '<col>__miss' flag
                    when >= `min_missing` of the training rows were missing. The value column is dropped (flag kept) when >= `drop_missing` is missing.
  te             -> smoothed target encoding (facility); training rows are encoded out-of-fold inside the training fold
Constant columns in the training fold are dropped.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .missingness import to_float


class FoldPreprocessor:
    def __init__(self, colmeta: pd.DataFrame, min_missing: float = 0.01, te_smooth: float = 20.0, seed: int = 42, drop_missing: float = 0.95):
        self.colmeta = colmeta.reset_index(drop=True)
        self.min_missing, self.te_smooth, self.seed, self.drop_missing = min_missing, te_smooth, seed, drop_missing
        self.report_: List[dict] = []
        self.n_sanitized_ = 0
        self.names_: List[str] = []

    # -- helpers -----------------------------------------------------------------------------------------------
    @staticmethod
    def _x(col: pd.Series, xform: str) -> np.ndarray:
        return to_float(col, xform)

    def _te_map(self, lv: pd.Series, y: np.ndarray, prior: float):
        df = pd.DataFrame({"l": lv.to_numpy(), "y": y})
        g = df.groupby("l")["y"].agg(["sum", "count"])
        return ((g["sum"] + self.te_smooth * prior) / (g["count"] + self.te_smooth)).to_dict()

    def fit(self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> "FoldPreprocessor":
        self.spec_, self.names_, self.report_ = [], [], []
        self.prior_ = float(np.mean(y))
        for _, r in self.colmeta.iterrows():
            c, kind = r["column"], r["kind"]
            if kind == "te":
                lv = X[c].astype(str)
                full = self._te_map(lv, y, self.prior_)
                oof = np.full(len(y), self.prior_)
                skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=self.seed)
                for a, b in skf.split(np.zeros(len(y)), y, groups):
                    m = self._te_map(lv.iloc[a], y[a], float(np.mean(y[a])))
                    oof[b] = lv.iloc[b].map(m).fillna(float(np.mean(y[a]))).to_numpy()
                self.spec_.append(dict(column=c, kind="te", map=full, mu=oof.mean(), sd=max(oof.std(), 1e-6), train_te=oof))
                self.names_.append(c + "__te")
                self.report_.append(dict(column=c, kind="te", n_train=len(y), n_missing=int((lv.str.lower() == "unknown").sum()), rule="smoothed target encoding", fill=np.nan, flag=False, dropped=""))
                continue
            if kind == "bin":
                v = to_float(X[c], "")
                miss = np.isnan(v)
                mode = float(pd.Series(v[~miss]).mode().iloc[0]) if (~miss).any() else 0.0
                vv = np.where(miss, mode, v)
                if np.std(vv) < 1e-9:
                    self.report_.append(dict(column=c, kind="bin", n_train=len(v), n_missing=int(miss.sum()), rule="training mode", fill=mode, flag=False, dropped="constant"))
                    continue
                add_flag = bool(miss.mean() >= self.min_missing)
                self.spec_.append(dict(column=c, kind="bin", fill=mode, flag=add_flag))
                self.names_.append(c)
                if add_flag:
                    self.names_.append(c + "__miss")
                self.report_.append(dict(column=c, kind="bin", n_train=len(v), n_missing=int(miss.sum()), rule="training mode", fill=mode, flag=add_flag, dropped=""))
                continue
            v = self._x(X[c], r["xform"])
            miss = np.isnan(v)
            fill = r["fill"]
            if fill == "median" or fill is None or isinstance(fill, str):
                fv = float(np.nanmedian(v)) if (~miss).any() else 0.0
            elif fill == "zero":
                fv = 0.0
            else:
                fv = float(np.log1p(max(float(fill), 0.0))) if r["xform"] == "log1p" else float(fill)
            vv = np.where(miss, fv, v)
            sd = float(vv.std())
            rule = "training median" if (fill == "median" or fill is None or isinstance(fill, str) and fill != "zero") else ("0" if fill == "zero" else f"dictionary constant {fill}")
            add_flag = bool(miss.mean() >= self.min_missing)
            drop_val = bool(miss.mean() >= self.drop_missing)
            if drop_val or not np.isfinite(sd) or sd < 1e-9:
                why = f">={self.drop_missing:.0%} missing" if drop_val else "constant"
                if add_flag and 0 < miss.mean() < 1:
                    self.spec_.append(dict(column=c, kind="flagonly"))
                    self.names_.append(c + "__miss")
                self.report_.append(dict(column=c, kind=r["kind"], n_train=len(v), n_missing=int(miss.sum()), rule=rule, fill=fv, flag=bool(add_flag and 0 < miss.mean() < 1), dropped=why))
                continue
            self.spec_.append(dict(column=c, kind="num", xform=r["xform"], fill=fv, mu=float(vv.mean()), sd=sd, flag=add_flag))
            self.names_.append(c)
            if add_flag:
                self.names_.append(c + "__miss")
            self.report_.append(dict(column=c, kind=r["kind"], n_train=len(v), n_missing=int(miss.sum()), rule=rule, fill=fv, flag=add_flag, dropped=""))
        return self

    def transform(self, X: pd.DataFrame, train: bool = False) -> np.ndarray:
        cols: List[np.ndarray] = []
        for sp in self.spec_:
            c = sp["column"]
            if sp["kind"] == "te":
                if train:
                    t = sp["train_te"]
                else:
                    t = X[c].astype(str).map(sp["map"]).fillna(self.prior_).to_numpy(dtype=float)
                cols.append((t - sp["mu"]) / sp["sd"])
            elif sp["kind"] == "flagonly":
                cols.append((~np.isfinite(to_float(X[c], ""))).astype(float))
            elif sp["kind"] == "bin":
                v = to_float(X[c], "")
                miss = np.isnan(v)
                cols.append(np.where(miss, sp["fill"], v))
                if sp["flag"]:
                    cols.append(miss.astype(float))
            else:
                v = self._x(X[c], sp["xform"])
                miss = np.isnan(v)
                cols.append((np.where(miss, sp["fill"], v) - sp["mu"]) / sp["sd"])
                if sp["flag"]:
                    cols.append(miss.astype(float))
        out = np.column_stack(cols).astype(np.float64) if cols else np.zeros((len(X), 0))
        bad = ~np.isfinite(out)
        if bad.any():                                  # last line of defence: never hand NaN/inf to a classifier (0 = training mean after z-scoring)
            self.n_sanitized_ += int(bad.sum())
            out = np.where(bad, 0.0, out)
        return out.astype(np.float32)

    def fit_transform_train(self, X, y, groups):
        self.fit(X, y, groups)
        return self.transform(X, train=True)
