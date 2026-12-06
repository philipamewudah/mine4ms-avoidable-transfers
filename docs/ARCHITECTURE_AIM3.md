# Design conformance: Aim 3 transformer (figure + specification) -> package v0.3

Status:
- **matches**: implemented as in the design.
- **decision**: changed on purpose, with the reason stated.
- **extension**: added on top of the design.
- **not yet**: needs something that does not exist yet.

## Inputs and tokens
| Design element | Implementation | Status |
|---|---|---|
| MOQI structured fields, Sections 1-3 | v11 61-feature dictionary + 4M checkbox items (`field_4m.EXTENSION`); baselines get the same columns | matches |
| One token per field, FT-Transformer embedding, no positional encoding | `fields.FieldTokenizer`. Numerical fields: x*w + b + miss*w_miss. Categorical and binary fields: lookup table E[category] with its own 'missing' category. Rare categories (< 5 in the training fold) share a vector. | matches (v0.3; was one token per one-hot column in v0.1-0.2, now the `TX_onehotFields` ablation) |
| + 4M domain-type embedding for every M the field touches + field ID | `field_M @ m_emb + f_id`; tags in `config/field_4m_map.csv` | matches |
| MOQI raw survey notes, Sec. 1-3 text; Q37, Q42, Q53 excluded | `notes.NOTE_FIELDS` / `EXCLUDED_FIELDS` | matches |
| Hindsight masking (Q33 masked + phrase lexicon) | Strict versioned lexicon on all acute-episode fields, Q33 included. History fields are never masked. | matches (applied to Q33 and the other acute fields) |
| One token per note field, Aim 1 encoder (mostly frozen), pooled, field embedding replaces position, avoids the 512 limit | One pooled vector per field + note-field embedding. **Primary encoder is BioClinical-ModernBERT, kept frozen**. The Aim 1 4M BioClinicalBERT is the comparison arm `TX@bioclinicalbert_4m`. | decision: encoder choice from the study team; frozen rather than "mostly frozen" because of the small sample |
| 4M concept extraction: Aim 1 encoder finds spans -> Aim 2 maps them to concepts, from masked notes + pre-cutoff messages | NER checkpoint (spans) + interim mapper (exact label/synonym, then SapBERT nearest node within the M, then M-level) | matches; the mapper is the interim stand-in for Aim 2 |
| One token per concept: taxonomy-initialised embedding + M-type + assertion embedding, x confidence | Node basis = encoder embedding of the node text + learned delta; + M + assertion (affirmed / negated / uncertain / other person) + source; x confidence | matches (+ source embedding: note vs message) |
| "Not documented" token per M, always present | `model.notdoc` | matches |
| Care-team messages only when linked (common cohort); time cutoff = only messages before disposition | v11 residents, ID + name; messages strictly before the transfer day; primary window 7 days, 14/30/60 compared | matches (+ window comparison) |
| Message tokens: concepts + pooled message vector + time-to-transfer encoding | Message concept tokens + one pooled vector, each with a log-time encoding | matches |
| [SUM] token at the start | `sum_tok`, position 0 | matches |
| Unified token set projected to d = 256 | d_model 256 | matches |
| Modality dropout: message tokens randomly hidden in training | 30% of training events that have messages | matches |
| (not in design) token-type embedding | Tells the six token families apart, since there is no position | extension |

## Layers
| Design element | Implementation | Status |
|---|---|---|
| Early layers x L1 = 2-3: MHSA with 8 heads = 4 domain-dedicated (masked to one M) + 4 shared | L1 = 2. Head m may only attend to tokens tagged with M m (its concepts, its mapped fields, its not-documented token). Note-field tokens are excluded. | matches (the mask restricts keys; every token may query) |
| Domain-head mask grid | `encode()` builds the per-head key mask | matches |
| Concat heads + Linear, Add & Norm, FFN 256 -> 1024 -> 256 GELU, Add & Norm, residuals | Post-LN blocks, ffn_mult 4 | matches |
| Ontology bias: score = QK^T / sqrt(d) + b(relation), soft and learned | One learned scalar per head x relation type in every layer, initialised at 0 | matches |
| "Now: expert 4M taxonomy" relations | Relation types: same node, parent/child, ancestor/descendant, siblings, same branch, same M, cross M, none | matches (the design names same-branch links; the finer types include them) |
| "R01: formal ontology" relations (affects, contributesToRiskOf, ...) | Not available | not yet (Aim 2) |
| Later layers x L2 = 2-3: unrestricted heads, ontology bias "same as early layers" | L2 = 2, same bias mechanism | matches; bias weights are learned per layer, not tied across layers |
| [SUM] -> MLP (Linear -> GELU -> Dropout -> Linear) -> sigmoid | `model.head` | matches |
| Calibration: Platt scaling or isotonic regression (held-out) | Platt on the held-out validation split | matches (Platt chosen: isotonic overfits small validation sets) |
| Loss: BCE on the Q65 avoidability label; resident- and facility-grouped splits | BCE (+ random-effect prior penalty); crossed (primary), facility, resident, temporal | matches |
| (not in design) facility + resident random effects | u_f + v_r with prior penalty; unseen groups get 0 + attenuation; `TX__noRE` control | extension (study decision) |
| (not in design) residual variant | `TX_RES` = transformer on top of the cross-fitted GLMM logit, last layer zero-initialised (starts exactly at the GLMM) | extension |

## Explanation outputs
| Design element | Implementation | Status |
|---|---|---|
| Per-M attributions from the domain heads | `explain.per_m_head_attribution`: logit change when one M's domain head is switched off. Plus `per_m_occlusion` (input removal) and the [SUM] attention shares. | matches (v0.3) |
| Learned ontology relation weights | `explain.relation_weights`, report table + heatmap | matches |
| Integrated gradients -> source text (Evidence Layer) | IG on token embeddings; concept tokens are traced to field or message, span text and character offsets | matches |
| Check against Step 1 regression + SHAP | Per feature, Spearman of the transformer's mean \|IG\| vs LR \|beta\| and vs XGBoost TreeSHAP | matches (v0.3; SHAP added) |

## Ablations (on learning curves) and metrics
| Design element | Implementation | Status |
|---|---|---|
| Without domain-dedicated heads | `TX_noDomainHeads` | matches |
| Ontology bias -> random graph, same number of links (key control) | `TX_randomGraph`: random tree per M, same nodes and link count | matches |
| Taxonomy-only vs full-ontology bias | Needs the Aim 2 ontology. Substitute: expert taxonomy (`TX`) vs corrected taxonomy (`TX_taxCorrected`). | not yet |
| Without 4M concept tokens | `TX_noConcepts` | matches |
| Structured only vs structured + text | `TX_structOnly` vs `TX`; also `S_LR` vs `TXT_LR` | matches |
| Raw vs hindsight-masked notes | `TX_rawNotes` vs `TX` | matches |
| Baselines: logistic regression, gradient boosting | `S_LR`, `TXT_LR`, `S_XGB`, `TXT_XGB` (all with random effects) + `TXT_LR_v11` (previous best model) | matches (+ previous best model) |
| Ablations compared **on learning curves** | Learning curves at 25/50/75/100% of training residents for the baselines, TX, TX_RES, TX_small and the ablations above | matches (v0.3) |
| Metrics: AUROC, AUPRC, calibration slope / intercept, Brier | All of these + facility-pooled AUROC (I^2), calibration-in-the-large by facility, ECE, net benefit | matches |
