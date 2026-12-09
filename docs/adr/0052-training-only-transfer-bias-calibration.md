# ADR 0052: Training-only bias, beta and business-group calibration

Status: preregistered bounded comparison; results below when completed.

## Hypothesis, not established diagnosis

The earlier transfer cohort showed negative average forecasts across issuers. This alone does not prove beta or industry causes the errors. We separate an overall residual offset from beta-associated and business-group-associated residual corrections, using only the original eight training companies. No test-company outcome enters fitting or calibration.

## Frozen design

Source cohort: CSCO, MCD, UNP, PNC, January 2024–September 2026. These names were not in prior study configs. They are a convenience selection spanning technology, consumer, industrial and financial businesses, not a random sample; their market eras are already known. SEC Item 2.02 events are retained regardless of successful numerical statement extraction.

Existing seven-session active-return target, first full reaction session, close+30min decision and next-open execution remain fixed. Outer training labels must end strictly before quarter start minus seven calendar days. Train only the original eight issuers.

Five arms on identical event rows:

- Full-training fixed Ridge alpha=100.
- Split-training same Ridge without calibration.
- The identical split model plus a median residual intercept.
- The identical split model plus intercept, beta slope and shrunk business-group residual medians.
- Full-training median active-return prior.

The last 25% of training events by entry date form a calibration set; fitting labels end before calibration start minus seven days. Fit support must be at least 40, calibration support at least 10. The split model is **not refit after calibration**, avoiding an otherwise hidden mismatch between the model calibrated and the model applied. The split arm isolates loss of fitting data from the effect of calibration.

Beta is the existing 126-session historical estimate available before execution. Its calibration inputs are bounded at calibration-only 1%/99% quantiles. Residual slope uses denominator `sum(x*x)+20`, fixed without a grid. Business-group residual medians shrink by `n/(n+20)`. Groups without calibration support get zero group correction, retaining global/beta terms. Corrections are bounded by calibration residual 1%/99% quantiles. Result forecasts remain within fit-target bounds.

Groups are explicitly frozen coarse business categories, **not** a historical GICS database, sector-index return adjustment, causal attribution or removal of all factor risk. UNP's industrial group is absent from original training issuers; the fallback is disclosed rather than borrowing its outcomes.

Registration: `artifacts/transfer_calibration/new_issuers_v1_20261109/registration.json`; code/config hashes pinned before source collection and target construction. Source and price snapshots are hashed, predictions saved/sealed before new-company labels are constructed.

Primary gate: calibrated model beats full Ridge, split Ridge and median prior with paired whole-quarter interval upper bounds below zero, and beats median prior in each calendar year. Global-only comparison diagnoses whether beta/group terms add value. No threshold tuning, model search, company removal, horizon change or SFT promotion based on an attractive subgroup. With few quarters and four companies, even a passing comparison would not establish stable profit.

## Executed result: hypothesis not confirmed

All **47 SEC events** were captured with **120 SEC requests**, plus four company price snapshots and SPY. The 11 quarterly fits and calibration audits are saved. Output: `artifacts/transfer_calibration/new_issuers_v1_20261109/evaluation/`; read-only issuer/support review: sibling `review/diagnostic.json`.

| Arm | Pooled active-return MAE, pp | Mean prediction error, pp |
| --- | ---: | ---: |
| Full fixed Ridge | 2.4837 | −1.0852 |
| Split fixed Ridge, no calibration | 2.4790 | −1.2657 |
| Same split model, global residual offset | 2.4057 | −1.0565 |
| Same split model, global + beta + business group | 2.5113 | −0.9357 |
| Full-training median prior | **2.3442** | −0.3798 |

The beta/group model reduces average negative bias but worsens MAE relative to global-only calibration. Correcting signed average error does not guarantee better individual predictions. Beta/group minus prior MAE is +0.1671 pp, quarter-block interval [−0.1679,+0.4629] pp. The preregistered gate failed. Global-only provides a small descriptive error reduction versus the split control but still loses to the prior; do not select it as a proven winner after inspection.

These results reject promotion of this particular correction, not the possibility that industry-aware features could ever help. No causal diagnosis was established. Industrial observations use the explicit no-training-support fallback. No SFT, threshold changes or evaluation-company fitting took place. The cohort is now development data for future work, not a reusable untouched holdout.

The empirical bottleneck is broader than a missing intercept: a simple prior remains competitive/better on two additional company/event cohorts. Further work needs genuinely new predictive inputs with a predeclared executable clock, or a differently justified target, rather than larger models trained on the current labels. Preserve every arm and the null result. Do not represent company business groups as historical sector-index exposure or claim beta-neutral realized returns.

## Source repair limits the original comparison; saved-weight replay

The original comparison had only **22/47** complete revenue extractions: all MCD and UNP quarterly statements used unsupported quarter headers. This is a material data limitation, so do not attribute all original errors to the calibration mechanism. Added source-cited quarter-first MCD/UNP parsing, retaining original numeric cells and header quotes and rejecting annual-first/future/stale periods. Coverage becomes **44/47**. The three remaining PNC records are conference presentations (March 5, 2024; November 8, 2024; November 7, 2025), explicitly described as not full business/financial reviews, rather than new complete quarterly reports; keep their numerical quarter data missing.

Source repair is saved separately in `source_repair_v1/`. `source_repair_replay_v1/` applies **saved weights and saved calibration parameters** to corrected feature inputs. No model or calibration was refit. Original predictions and failure remain unchanged. This is post-inspection diagnostic reevaluation, not a second untouched experiment.

| Corrected-input arm | MAE, pp |
| --- | ---: |
| Full fixed Ridge | 2.4585 |
| Split fixed Ridge | 2.4263 |
| Global residual offset | 2.3900 |
| Global + beta + group | 2.5908 |
| Median prior | **2.3442** |

The corrected-input comparison still provides no basis for promotion. Bias reduction and some source-driven MAE reduction occurred, but beta/group calibration did not add value here and even global-only failed to beat the prior. Do not restore holdout status, train SFT, tune shrinkage constants or select companies from these results. Current transfer data/features and training population remain limiting; the next incremental-information experiment needs a separately frozen sample and a source-complete pipeline before target opening.
