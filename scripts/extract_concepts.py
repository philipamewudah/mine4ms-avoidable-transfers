"""Run 4M concept extraction once (fills the cache) and write review tables (LOCAL ONLY: span text):
  results/review/concepts_<taxonomy>.csv          every concept hit (event, node, M, assertion, confidence, source, span)
  results/review/concepts_<taxonomy>_by_node.csv  hits per node and mapping method; m_level rows = spans the mapper could not place
Covers everything the full run needs: both taxonomies, masked and raw notes, the primary and every compared message window.
python scripts/extract_concepts.py"""
import _bootstrap  # noqa: F401
from pathlib import Path

from mine4ms_tx.concepts import hits_table
from mine4ms_tx.config import load_config
from mine4ms_tx.data import StudyData

cfg = load_config("full")
d = StudyData(cfg, Path("results/cache"))
out = Path("results/review")
out.mkdir(parents=True, exist_ok=True)
windows = [None] + [int(w) for w in (cfg.window_compare or [])]          # primary window first; extra windows only add their new messages
for w in windows[1:]:
    for tax_name in d.tax:
        d.concepts(tax_name, bool(cfg.hindsight_mask), w)
for tax_name in d.tax:
    d.concepts(tax_name, False)                                             # raw notes (TX_rawNotes ablation)
for tax_name in d.tax:
    r = d.concepts(tax_name, bool(cfg.hindsight_mask))
    h = hits_table(r, d.tax[tax_name])
    h.to_csv(out / f"concepts_{tax_name}.csv", index=False)
    h.groupby(["m", "label", "map_method"]).size().rename("hits").reset_index().sort_values("hits", ascending=False).to_csv(
        out / f"concepts_{tax_name}_by_node.csv", index=False)
    print(tax_name, r.stats)
