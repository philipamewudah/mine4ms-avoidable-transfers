# MINE4Ms Aim 3: avoidable-transfer prediction transformer (package `mine4ms_tx`)

This package produces the **preliminary results for the Aim 3 proposal**. It predicts whether a nursing-home-to-hospital transfer was potentially
avoidable (label Q65) at the point of disposition. It uses the Aim 3 transformer from the design figure:
- one token per structured field, one per survey note field, one per 4M concept, plus messages when they are linked;
- domain-dedicated 4M attention heads;
- a soft, learned ontology attention bias;
- facility and resident random effects.

The transformer is compared with the v11-RE baselines on the same splits.

The Aim 2 ontology does not exist yet, so two things are interim:
- **Concepts** are mapped to the **expert 4M taxonomy** (`data/ontology/4m_taxonomy_expert.owl`) by an interim mapper.
- **The attention bias** uses taxonomy relations only. The R01 cross-domain relations are not available yet.

The v11-RE package is vendored unchanged as `mine4ms11re/`. It supplies survey loading, resident linkage, structured features, preprocessing, the
GLMM / XGBoost random-effects learners and the metrics. The only change is a fix to its temporal split (see `docs/CHANGES_FROM_V11_RE.md`).

## Before the first real run
| What | Where |
|---|---|
| Survey export | `data/raw/MOQI_Qualtrics_Survey.csv` |
| Mediprocity messages | `data/messages/Mediprocity_Text_Messages.csv` (column names configurable) |
| **4M NER checkpoint path** (currently a placeholder) | `config/aim3.yaml` -> `ner_model_path`; check `ner_label_map` against the labels `preflight.py` prints |
| Message window | `msg_window_days` (primary, default 7) and `window_compare` (default 14, 30, 60) |
| Field -> 4M tags (proposal, editable) | `config/field_4m_map.csv` |
| Taxonomy corrections (proposal, editable; every edit has a rationale) | `config/taxonomy_corrections.csv` |

## Run order (Windows / Anaconda, CUDA GPU)
```bash
pip install -r requirements.txt
python -m pytest tests -q                     # synthetic fixture + hash encoder + lexicon stand-in (software checks only)
python scripts/preflight.py                   # encoders load on the GPU, NER labels vs label map, mapper probes, linkage summary
python scripts/link_messages.py               # message linkage audit (resident matching, cutoff, cohort size)
python scripts/window_check.py                # message cohort size for 7/14/30/60/90-day windows (no models)
python scripts/review_hindsight.py            # removed / kept-borderline sentences for the team to review (LOCAL ONLY)
python scripts/export_taxonomy.py             # original vs corrected taxonomy as CSV for expert review
python scripts/extract_concepts.py            # 4M concept extraction once (cached) + review tables (LOCAL ONLY)
# training-settings check on the INNER validation loss (crossed repeat 0, TX / TX_RES / TX_structOnly / S_LR; ~1-2 h each)
python scripts/run_aim3.py --profile tune --run-name tune_v04
python scripts/run_aim3.py --profile tune --run-name tune_v02 --set train.lr=0.0003 train.weight_decay=0.05 train.min_epochs=5 train.warmup_epochs=0 train.schedule=constant
python scripts/tune_summary.py tune_v04 tune_v02          # keep the setting with the lower validation loss; put it in config/aim3.yaml
python scripts/run_aim3.py --profile full  --run-name aim3_prelim  # the study (resumable)
python scripts/report_aim3.py --run aim3_prelim                    # results/runs/aim3_prelim/report/REPORT.md, tables/, figures/
python scripts/message_value_test.py                              # pre-specified incremental-value test of the messages, every window
                                                                  # (plan: docs/MESSAGE_VALUE_TEST_PLAN.md) -> results/message_value/msgtest/
```

## What is compared
**Primary, pre-specified comparison:** `TX` vs `S_LR` in the **crossed** scheme (new facility and new residents). Everything else is
exploratory, and all p-values are nominal.

| Group | Arms |
|---|---|
| Baselines (v11-RE learners, same tau and splits) | `S_LR`, `TXT_LR` (GLMM), `S_XGB`, `TXT_XGB` (XGBoost with back-fitted random effects). `TXT_*` see the same text-derived information as a flat vector. **`TXT_LR_v11`** = the previous best architecture fed the SAME data as the transformer: structured fields + v11 text views (TF-IDF, BioClinical-ModernBERT SVD, 7 process concepts) of the transformer's hindsight-masked note fields and linked pre-transfer messages + **the transformer's own 4M concepts** as a flat vector (`v11_views.source: v11` reproduces the original raw Q28 + Q33 version with v11's 34-signal 4M view). |
| Main transformer arms (every scheme) | `TX`, `TX_RES` (residual on the cross-fitted GLMM logit; last layer zero-initialised, so it starts exactly at the GLMM), `TX_taxCorrected`, `TX__noRE` |
| Message windows (primary scheme) | `TX@win<w>` and `TXT_LR@win<w>` for each `window_compare` entry; report section "Message window comparison" |
| Ablations and controls (primary scheme) | `TX_onehotFields`, `TX_noDomainHeads`, `TX_randomGraph` (**key control**: same nodes and links per M, random parents), `TX_noOntologyBias`, `TX_noConcepts`, `TX_structOnly`, `TX_noMessages`, `TX_rawNotes`, `TX_small`, `TX__shuf` (within-facility shuffled text), `TX@clinical_modernbert`, `TX@bioclinicalbert_4m` |
| Learning curves (design: ablations on learning curves) | `S_LR`, `TXT_LR`, `S_XGB`, `TX`, `TX_RES`, `TX_small`, `TX_noDomainHeads`, `TX_randomGraph`, `TX_noOntologyBias`, `TX_noConcepts`, `TX_structOnly`, `TX_rawNotes` at 25/50/75/100% of training residents |

Schemes: `crossed` (primary), `facility`, `resident`, `temporal`. The message (common) cohort is reported separately.

## Message linkage (v0.2)
Messages attach to v11 residents (`composite` rule), so a resident's events with a blank Resident ID # are reached too.
- **ID + name:** `resident_id_number` = `Resident ID #` (digits compared) and first + last name agree; IDs are shared between people, so the name decides.
- **Name only:** exact, then a unique close match, when there is no usable ID. An ID whose name disagrees is never linked.
- **Facility:** not used (`link_use_facility: false`).
- **Encoding:** the message file may be UTF-8 or Windows cp1252.

## Small data
The Aim 3 design (d=256, 2+2 layers) is built as specified. Six measures keep it usable at about 3.7k events:
1. **Frozen encoders.** Note and message vectors are computed once and reduced by a PCA fitted on each fold's training events.
2. **Fixed concept basis.** Concept embeddings start from a fixed taxonomy basis plus a small learned delta.
3. **Regularisation.** Heavy dropout and weight decay.
4. **Early stopping.** Uses a validation split grouped like the outer task, followed by a refit on all training events.
5. **Seed ensembling.** Three seeds are averaged.
6. **Two lighter variants.** `TX_RES` learns only what the GLMM misses (zero-initialised residual), and `TX_small` is a d=64, 1+1-layer model.

The learning curves show whether more data would still help.

## Outputs that contain text (keep local)
- `diagnostics/hindsight_review_LOCAL_ONLY.csv.gz`
- `explain/*LOCAL_ONLY*`
- `results/review/*`

Event and resident identifiers in the other outputs are salted hashes. Names are never written.

Docs:
- `docs/ARCHITECTURE_AIM3.md`: design conformance, element by element
- `docs/HINDSIGHT_REVIEW_CRITERIA.md`
- `docs/CHANGES_FROM_V11_RE.md`

## Data, privacy and third-party resources

This repository contains code only. No survey responses, care-team messages, model outputs or study
results are included, and none can be shared: the data are protected health information under the
University of Missouri IRB approval and data use agreement. The MOQI adaptation of the INTERACT
transfer-review form is a licensed instrument and is not distributed; `tests/real_column_headers.txt`
lists only the export's column names. The test fixtures are synthetic, and facilities are labeled
Facility A to P, the de-identified labels used in the preprints.

## Citation, license and funding

Please cite the preprint listed in `CITATION.cff` (https://doi.org/10.64898/2026.12.02.26369525). The code is released under the MIT License (`LICENSE`).
Research reported here was supported by the National Institute on Aging of the National Institutes of Health
under award number R01AG078281. The content is solely the responsibility of the authors and does not
necessarily represent the official views of the National Institutes of Health. Claude (Anthropic) assisted with
software development; the authors reviewed the code and take responsibility for it.
