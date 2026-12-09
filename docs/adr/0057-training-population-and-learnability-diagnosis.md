# ADR 0057 — Diagnose training population before another model version

Date: 2026-11-13. Status: implemented and executed; development results only.

## What was actually wrong

The original 20-company study had only 165 initial 2021–2023 event examples. Four companies had no initial examples and eight lacked 2021 history. Capturing 91 additional disclosures increases the initial population to 256, but does not itself improve pooled forecasting. Missing history is a real limitation, not a demonstrated explanation for every error.

The market component was also trained only on earnings dates, although its ordinary price features are available every session. This unnecessarily restricts its training population. Separate market learning from event-information learning: retain the event target, but fit the market model on regular seven-session windows from the same price snapshots. This is the one change with consistent matched-learner improvement in this audit.

## Fixed protocol and controls

Keep the original 218 event evaluations, 2024–2026, quarterly expanding refits, target stock-minus-SPY next-open to seventh-session close, maturity purge, and fixed estimator settings. Background windows are spaced seven sessions apart within each company. Initial training contains 2,140 issuer-windows across 107 calendar entry dates; these are not 2,140 independent events. All companies share a common snapshot end of 2026-07-15. No fresh price downloads, GPU runs, SFT or LLM inference were used.

All 506 materialized event feature vectors and labels agree with the vectorized price calculation. New tests verify that changing future prices changes labels without changing decision-time features. Save/reload checks reproduce fitted predictions. Training IDs, source hashes, predictions, registrations and fitted models are retained.

The fixed CatBoost family uses MAE, 300 iterations, depth 3, learning rate .03, L2 10, ordered boosting and chronological input. Ridge alpha remains 100; numerical transforms fit on training rows only. No parameter search was conducted. The rationale for ordered boosting follows the [CatBoost paper](https://papers.neurips.cc/paper/7898-catboost-unbiased-boosting-with-categorical-features.pdf); it does not establish financial predictability.

## Measured results

MAE is in percentage points on the same 218 event outcomes:

| Fixed learner | Event-only training | Regular-window training | Relative reduction |
|---|---:|---:|---:|
| Ridge, same seven market inputs | 3.2789 | 3.1823 | 2.94% |
| CatBoost, same seven market inputs | 3.3561 | 3.2196 | 4.07% |

The paired issuer/quarter bootstrap intervals for CatBoost's training-population change exclude zero; Ridge's quarter interval includes zero. These are descriptive, unadjusted intervals after many development experiments. On 1,800 regular-date evaluations the same training change also lowers both learners' MAE, but the best learned result, 3.6066, essentially ties the median prior, 3.6073. Cross-company dependence remains.

Crucially, the older enriched frozen model remains better on event MAE (3.1763); older expanding MAE is 3.1785. Background Ridge's event RMSE is 4.3911 versus old enriched 4.4886, but the zero-return prior has lower RMSE still. This is a useful matched-model improvement, not a new overall champion or trading edge.

## Other diagnoses and negative results retained

- Completed event history alone worsens expanding MAE from 3.1785 to 3.2069.
- Correctly matching forward guidance to known prior-year revenue supplies a previously absent growth signal, but does not beat the older model.
- Dated reported revenue expectations are joined only after company, fiscal period, source clock, numerical basis and SEC actual/prior checks. Updated articles after the decision are rejected. These are saved article extracts, not certified historical vendor snapshots. Nineteen evaluation events have a verified match. The final availability-only control shows that the small completed-history gain from actual surprise values is insufficient evidence of incremental predictive value.
- Earlier pre-open execution, with a separate target and conservative processing deadline, does not beat its own priors. Changing clocks is not automatically an improvement.
- Nonlinear event CatBoost does not beat priors. It learns a planted known-feature target with 81.2% error reduction; on real targets five of twelve shuffled-training controls beat its actual MAE. This supports a weak-signal diagnosis for these fixed features/models, not a proof that returns are inherently unpredictable.
- One fixed 50/50 background-market/event blend has MAE 3.1828 and fails to beat the old best. It is not adopted and its weight is not tuned further.

## Artifacts and decision

The index is `artifacts/event_training/diagnosis_and_repair_20261113/summary.json`. It links completed history, forward guidance, validated expectations, clock, nonlinear controls, background training and the rejected blend. Exact executed sources are retained in `runtime_snapshots`; original artifacts and previous reports remain intact.

Retain regular-window training as the market-component research default because its matched comparison improves both learners. Keep old enriched predictions as the overall event comparator. Do not start another SFT or claim improved profitability. Before a promotion, freeze the complete procedure and evaluate an untouched cohort with the same cash execution engine and transaction costs. The current 2024–2026 outcomes have been repeatedly inspected and cannot provide independent confirmation.

Notebook 44 opens the saved audit without downloads or retraining. This closes the bounded diagnostic scope rather than launching another series of outcome-driven model changes.
