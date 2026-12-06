# Pre-specified plan: incremental value of the care-team messages

**Date fixed: 2026-11-17, before the test was run on the study data.** Implemented in `mine4ms_tx/msgtest.py` and
`scripts/message_value_test.py`. Do not change this plan after seeing the results. If an analysis is added later, label it as post hoc.

**Context.** An earlier held-out comparison of the transformer with and without messages was imprecise. With
nested models, a ΔAUROC test is also known to have low power and poor statistical properties. This test therefore asks the question directly:
do the message features carry information beyond the existing predictors?

**Question.** Do care-team messages written before the transfer day add information about potential avoidability, beyond the structured
survey fields and the survey notes, at the point of disposition?

**Windows (all reported).** Messages from T0 minus 7, 14, 30 and 60 days up to the day before the transfer day. The 7-day window is listed
first because it is the package's primary window, but no window is chosen by its result. The cohorts of wider windows contain the narrower
ones, so the results are not independent replications. Interpretation rests on the direction and consistency across windows as well as on
each p-value.

**Cohort (per window).** Transfer events with at least one linked message in that window. Linkage: v11 residents, ID + name, then name only.

**Base score.** The cross-fitted conditional logit of the logistic GLMM (facility and resident random effects) on the structured fields and
the survey-note features: note-vector PCA plus the 4M concepts extracted from the notes. It is fitted on all events with 5 resident-grouped
folds, so no event is scored by a model that saw it. It enters as one covariate, which adjusts for everything the existing predictors
capture, including the facility effect, without spending a degree of freedom per facility.

**Models.** Unpenalised logistic regression in the cohort.
- Base: `y ~ base_score`
- Full: `y ~ base_score + 11 message features`, standardised within the cohort:
  - `msg_4M_what_matters`, `msg_4M_medication`, `msg_4M_mentation`, `msg_4M_mobility`: confidence-weighted counts of affirmed 4M concepts
    in the messages (Aim 1 recogniser, expert taxonomy as delivered).
  - `msg_process_*` (7): maximum sentence similarity of the messages to each process concept (v11 process view).

**Primary result.** The joint Wald test of the 11 message coefficients, with a cluster-robust covariance (clusters = residents) and 11
degrees of freedom. A nominal p < 0.05 is read as evidence that the messages add information.

**Secondary results.** For each feature: the odds ratio per 1 SD, its cluster-robust 95% CI and p, all exploratory. The naive
likelihood-ratio test, which ignores clustering, is reported as a check.

**Fixed rules.**
- A feature that is constant within a cohort is dropped, and this is reported.
- A ridge of 1e-6 is used only if the information matrix is singular, and this is reported.
- Events per parameter (the smaller outcome class / 13) is reported. Below 10, results are flagged as unstable.
- Results are reported whatever their direction or significance.
