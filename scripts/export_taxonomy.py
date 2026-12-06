"""Both taxonomy variants as flat CSV (node, label, synonyms, M, parent, depth, provenance) for expert review.
python scripts/export_taxonomy.py  ->  results/review/taxonomy_original.csv, taxonomy_corrected.csv"""
import _bootstrap  # noqa: F401
from pathlib import Path

import pandas as pd

from mine4ms_tx.config import load_config
from mine4ms_tx.ontology import M_ORDER, load_variants

cfg = load_config("full")
out = Path("results/review")
out.mkdir(parents=True, exist_ok=True)
for k, t in load_variants(cfg.path("owl"), cfg.path("taxonomy_corrections")).items():
    pd.DataFrame([{"node": t.nodes[i], "label": t.labels[i], "synonyms": "; ".join(t.synonyms[i]), "M": M_ORDER[t.m_of[i]],
                   "parent": t.nodes[t.parent[i]] if t.parent[i] >= 0 else "", "depth": t.depth(i), "provenance": t.provenance[i]}
                  for i in range(t.n)]).to_csv(out / f"taxonomy_{k}.csv", index=False)
    print(k, t.summary())
