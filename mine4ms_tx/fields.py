"""
Structured fields -> field tokens (design: "one token per field, FT-Transformer embedding: numerical fields via a linear projection, categorical
fields via a lookup table, + 4M domain-type embedding + field ID, no positional encoding").

Input is the v11 FoldPreprocessor output of the fold (so imputation, scaling and missing flags are fitted on the training events and are the
same as the baselines'). `FieldTokenizer` regroups its columns into FIELDS (one per survey-derived feature):

  numerical  cont / ord / count features: z-scored value + its missing flag  ->  token = x*w + b + miss*w_miss
             (a feature whose value column was dropped for missingness keeps a token driven by its missing flag alone)
  categorical  one-hot groups ('stay_goal_type=1', '=2', ...) and binary flags  ->  token = E[category]
             categories: 'missing' (the preprocessor's missing flag), 'none of the listed levels' (one-hot group all 0), each level / 0 / 1.
             Categories seen fewer than `min_count` times in the training events share one 'rare' vector (with 'none' for one-hot groups).
mode='onehot' reproduces the earlier behaviour (every preprocessed column is its own numerical token) for the TX_onehotFields ablation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class FieldSpec:
    feature: str
    kind: str                      # 'num' | 'cat'
    value_col: int = -1            # num: column index of the value (-1 if dropped)
    miss_col: int = -1             # column index of the missing flag (-1 if none)
    level_cols: List[int] = field(default_factory=list)   # cat: one column per level (one-hot) or the single 0/1 column
    one_hot: bool = False
    level_names: List[str] = field(default_factory=list)
    offset: int = 0                # cat: first row of this field in the shared embedding table
    n_cat: int = 0
    remap: np.ndarray = None       # cat: raw category -> table category (rare ones folded)


class FieldTokenizer:
    def __init__(self, mode: str = "lookup", min_count: int = 5):
        if mode not in ("lookup", "onehot"):
            raise ValueError("field_tokenizer must be 'lookup' or 'onehot'")
        self.mode, self.min_count = mode, int(min_count)

    # ------------------------------------------------------------------------------------------------
    def fit(self, names: Sequence[str], colmeta: pd.DataFrame, X: np.ndarray, tr: np.ndarray) -> "FieldTokenizer":
        names = list(names)
        col2feat = dict(zip(colmeta["column"], colmeta["feature"]))
        col2kind = dict(zip(colmeta["column"], colmeta["kind"]))
        self.names = names
        if self.mode == "onehot":
            self.specs = [FieldSpec(nm, "num", value_col=j) for j, nm in enumerate(names)]
            self.num_specs, self.cat_specs, self.n_cat_total = self.specs, [], 0
            return self
        groups: Dict[str, Dict[str, List[Tuple[int, str]]]] = {}
        order: List[str] = []
        for j, nm in enumerate(names):
            is_miss = nm.endswith("__miss")
            base = nm[:-6] if is_miss else nm
            feat = col2feat.get(base, base.split("=")[0])
            if feat not in groups:
                groups[feat] = {"val": [], "miss": []}
                order.append(feat)
            groups[feat]["miss" if is_miss else "val"].append((j, base))
        specs: List[FieldSpec] = []
        for feat in order:
            g = groups[feat]
            kinds = {col2kind.get(b, "bin") for _, b in g["val"] + g["miss"]}
            miss = g["miss"][0][0] if g["miss"] else -1
            if kinds & {"cont", "ord", "count"} and not (len(g["val"]) > 1):
                specs.append(FieldSpec(feat, "num", value_col=g["val"][0][0] if g["val"] else -1, miss_col=miss))
            else:
                cols = [j for j, _ in g["val"]]
                specs.append(FieldSpec(feat, "cat", miss_col=miss, level_cols=cols, one_hot=len(cols) > 1 or "=" in (g["val"][0][1] if g["val"] else ""),
                                       level_names=[b for _, b in g["val"]]))
        # categorical tables: raw categories 0 = missing, 1 = none/zero, 2.. = levels (one-hot) or 2 = value 1 (binary)
        off = 0
        for sp in specs:
            if sp.kind != "cat":
                continue
            n_raw = 2 + (len(sp.level_cols) if sp.one_hot else 1)
            raw = self._raw_cat(sp, X[tr])
            cnt = np.bincount(raw, minlength=n_raw)
            remap = np.arange(n_raw)
            rare = [c for c in range(n_raw) if cnt[c] < self.min_count]
            if rare:
                tgt = 1                                                     # fold rare categories into 'none / rare'
                for c in rare:
                    remap[c] = tgt
            uniq = sorted(set(remap.tolist()))
            dense = {u: i for i, u in enumerate(uniq)}
            sp.remap = np.array([dense[r] for r in remap])
            sp.n_cat, sp.offset = len(uniq), off
            off += sp.n_cat
        self.specs = specs
        self.num_specs = [s for s in specs if s.kind == "num"]
        self.cat_specs = [s for s in specs if s.kind == "cat"]
        self.n_cat_total = off
        return self

    @staticmethod
    def _raw_cat(sp: FieldSpec, X: np.ndarray) -> np.ndarray:
        n = len(X)
        out = np.ones(n, dtype=np.int64)
        if sp.one_hot:
            L = X[:, sp.level_cols] if sp.level_cols else np.zeros((n, 0))
            has = L.max(1) > 0.5 if L.shape[1] else np.zeros(n, bool)
            out[has] = 2 + L[has].argmax(1)
        elif sp.level_cols:
            out[X[:, sp.level_cols[0]] > 0.5] = 2
        if sp.miss_col >= 0:
            out[X[:, sp.miss_col] > 0.5] = 0
        return out

    # ------------------------------------------------------------------------------------------------
    @property
    def features(self) -> List[str]:
        """Field names in token order (numerical fields first, then categorical)."""
        return [s.feature for s in self.num_specs] + [s.feature for s in self.cat_specs]

    @property
    def n_num(self) -> int:
        return len(self.num_specs)

    @property
    def n_cat(self) -> int:
        return len(self.cat_specs)

    def transform(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        n = len(X)
        nx = np.zeros((n, self.n_num), np.float32)
        nm = np.zeros((n, self.n_num), np.float32)
        for k, s in enumerate(self.num_specs):
            if s.value_col >= 0:
                nx[:, k] = X[:, s.value_col]
            if s.miss_col >= 0:
                nm[:, k] = X[:, s.miss_col]
        cat = np.zeros((n, self.n_cat), np.int64)
        for k, s in enumerate(self.cat_specs):
            cat[:, k] = s.offset + s.remap[self._raw_cat(s, X)]
        return {"num_x": nx, "num_miss": nm, "cat": cat}

    def summary(self) -> Dict[str, object]:
        return {"mode": self.mode, "n_fields": len(self.specs), "numerical": self.n_num, "categorical": self.n_cat, "category_vectors": self.n_cat_total,
                "preprocessed_columns": len(self.names)}
