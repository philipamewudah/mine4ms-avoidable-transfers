# Aim 3 package vs v11-RE

## Reused unchanged (vendored as `mine4ms11re/`)
- survey loading and Section 4-5 quarantine
- resident linkage (`composite` rule, Resident ID # only)
- the 61-feature dictionary and `FoldPreprocessor`
- `TaskSplitter` (crossed / facility / resident) with leak checks
- variance components (Laplace-EM)
- `MixedLR` and back-fitted XGBoost learners
- metrics, including the two-stage cluster bootstrap and facility meta-AUROC
- the encoder registry and embedding cache

## Fixed in the vendored copy
- **Temporal split leaked residents.** `np.isin(groups[tr], set(groups[te]))` returns all False, because NumPy treats a set as a single object,
  so residents could appear on both sides of the v11/v11-RE temporal split. It now passes a list. **The same line is in the v11-RE package you
  ran: temporal-scheme results from it should be re-run.** The Aim 3 package builds its own temporal split, with the same fix and an assertion.

## New
- Messages are back (`linkage.py`). The resident is resolved by the message ID verified against name or facility, then by name + facility
  initials, then by a fuzzy name match. A message belongs to the next transfer when its date falls in [T0-7d, T0 day). The linkage audit and a
  learned facility crosswalk are written to the run.
- 4M concepts: Aim 1 NER (placeholder path), interim Aim 2 mapper, assertion status (`concepts.py`).
- Expert taxonomy plus a corrected variant (`ontology.py`, `config/taxonomy_corrections.csv`) and the random-graph control.
- Strict hindsight masking with written review criteria (`hindsight.py`, `docs/HINDSIGHT_REVIEW_CRITERIA.md`).
- The transformer (`model.py`, `train.py`), explanations (`explain.py`), experiment (`experiment.py`) and report (`report.py`).
- Structured set `v11_plus_4m`: 4M checkbox items used by the domain heads. The baselines get them too, so `S_LR` here differs slightly from
  v11-RE's `S_LR`. Set `structured_set: v11` to reproduce v11-RE's inputs.
- The facility target-encoded feature is removed, as in v11-RE: the facility random effect replaces it.

## v0.2 (16 Nov 2026)
- Message file read as UTF-8 or Windows cp1252.
- Linkage on v11 residents by ID + name (IDs are shared between residents), then name only; facility comparison off by default.
- NER label map set to the Aim 1 checkpoint's lowercase labels.
- Message-window comparison: `window_compare`, arms `TX@win<w>` / `TXT_LR@win<w>`, `diagnostics/message_windows.csv`, report section.
- New scripts: `window_check.py`, `diagnose_linkage.py`.

## v0.2.1
- 4M recogniser: long notes are split into overlapping 512-token windows even when the checkpoint's tokenizer records no maximum length (fixes "size of tensor a (1483) must match ... (512)").
- 4M recogniser: texts go to the GPU in batches (`ner_batch_size`, default 32) instead of one at a time.

## v0.3 (design conformance)
- Structured fields: one token per FIELD (FT-Transformer feature tokenizer: numerical -> linear projection with a missing vector, categorical and
  binary -> lookup table with a 'missing' category); the earlier one-token-per-column version is the `TX_onehotFields` ablation.
- Per-M attributions from the domain heads (head switched off in the early layers); occlusion kept as a second view.
- Agreement check against Step 1 regression AND SHAP (XGBoost TreeSHAP), per feature.
- Ablations compared on learning curves (domain heads, random graph, ontology bias, concepts, structured only, raw notes).
- Encoders and the NER model are unloaded from the GPU once their outputs are cached (frees memory between steps).
- `extract_concepts.py` now precomputes everything the full run needs (both taxonomies, masked + raw notes, all message windows).
- docs/ARCHITECTURE_AIM3.md is now a design-conformance table.

## v0.4 (after the v0.2 crossed results)
- **Bug fix: `TX_RES` now starts exactly at the GLMM.** Its last layer is zero-initialised. Before v0.4 it started at a random value, which
  added noise on top of the GLMM logit; the v0.2 TX_RES results are therefore not valid.
- Training settings for small data: learning rate 1e-4 with a 3-epoch warm-up and cosine decay, weight decay 0.1, at least 10 epochs.
  Reason: in v0.2, TX_structOnly, TX_noConcepts and TX__shuf stopped at epoch 2-3 with validation loss at the base rate. The refit sees the
  same learning-rate schedule as the early-stopping run.
- `tune` profile, `--set` overrides and `scripts/tune_summary.py`: training settings are compared on the INNER validation loss only, against
  the base-rate loss on the same validation events (`val_logloss_base_rate` in the diagnostics).
- New baseline `TXT_LR_v11`: the previous best architecture (logistic GLMM on structured fields + v11 text views: TF-IDF, embedding SVD,
  34 4M signals, 7 process concepts) fed the SAME data as the transformer: the same events, splits, tau and structured columns, the same
  hindsight-masked note fields (one corpus) and the same linked pre-transfer messages (one corpus). Only the model differs.
  Its 4M view is the transformer's own concepts (`concept_source: aim3`): the same recogniser, taxonomy mapping, assertion status and
  confidence, for notes and messages, as a flat vector (counts per M x assertion + the most frequent nodes). This replaces v11's 34-signal
  similarity view. `v11_views.source: v11` reproduces the original raw Q28 + Q33 inputs with v11's own 4M view instead. The arm is also on the learning curves, and appears in the
  report's key comparisons and net benefit.
- Pre-specified incremental-value test of the messages (`scripts/message_value_test.py`, `mine4ms_tx/msgtest.py`, plan fixed 2026-11-17 in
  docs/MESSAGE_VALUE_TEST_PLAN.md). In each window's message cohort: base = the cross-fitted GLMM score on structured fields + survey notes;
  full = base + 11 message features (4 M-level concept counts + 7 process concepts). Primary result: a joint cluster-robust Wald test. It
  flags quasi-separation and fewer than 10 events per parameter.
