# ADR 0055 — Matched frozen, expanding and rolling retraining comparison

Date: 2026-11-13. Status: implemented and executed, development diagnostic.

## Registered comparison
Use the same 218 matured event evaluations across 11 quarters of 2024–2026, the same seven-session stock-minus-SPY target, and identical model settings. Four model controls: training-median prior, market-only median regression, original market/revenue median regression, and enriched market/financial-change median regression. Hyperparameters and features are fixed; only training membership and scheduled refits change.

All policies start with 165 eligible events from 2021–2023. The earlier 32 events from 2020 are excluded from fitting for all policies, following the requested 2021–2023 reference. Historical 2020 information may still legitimately inform point-in-time features such as earlier growth; its return labels do not train these models. This differs from ADR 0054's 197-event initialization, so compare policies within this new experiment.

- Frozen: fit once at 2024-01-01. Reuse both weights and fitted preprocessing for all subsequent evaluation quarters.
- Expanding: refit each quarter on all events since 2021 whose labels ended strictly before quarter start minus seven calendar days.
- Rolling: same quarterly schedule and purge, restricted to event entry dates in the preceding three calendar years.

If any policy has fewer than 40 training events, stop rather than silently remove evaluation rows. This did not occur. By 2026 Q3, frozen/expanding/rolling use 165/371/239 events. Initial samples are identical; later expanding includes older matured evaluation outcomes, as an updating strategy would in operation. No later outcome alters an earlier prediction.

## Artifacts and verification
`artifacts/event_training/retraining_policies_v1_20261113` contains registration and code/input hashes, all training member IDs and label cutoffs, fitted estimators, predictions sealed before scoring, yearly/pooled results, paired issuer and quarter bootstrap diagnostics, and a recursive output manifest. All 12 policy/model arms predict exactly the same 218 IDs. Saved estimators reproduce predictions. Frozen per-quarter predictions agree with scoring all evaluation events in one batch.

Runner: `PYTHONPATH=src .venv-backtest/bin/python scripts/compare_retraining_policies.py --output <new-directory>`.

## Results: pooled MAE in percentage points
| Policy | Median prior | Market only | Original market/revenue | Enriched |
|---|---:|---:|---:|---:|
| Frozen | 3.2047 | 3.1989 | 3.1997 | 3.1763 |
| Expanding | 3.1915 | 3.2292 | 3.2277 | 3.1785 |
| Rolling three years | 3.1941 | 3.2837 | 3.2958 | 3.2490 |

For enriched regression, expanding minus frozen is +0.00212pp MAE; the quarter-bootstrap interval is [-0.04889,+0.06144]. Rolling minus expanding is +0.07059pp, interval [+0.01463,+0.12507]. This supports retaining historical samples rather than switching to a shorter window in this development comparison; it does not prove a universal best policy.

Enriched minus market-only MAE is -0.02254pp frozen, -0.05071pp expanding, and -0.03469pp rolling. Both issuer and quarter bootstrap intervals span zero for all three. Probability calibration, 7B SFT and economic superiority are not established. Enriched-model RMSE also remains worse than its corresponding median prior, despite slightly better pooled MAE.

2026 is a partial year represented by the available matured events, not a full-year forecast. No unmatched events or failed-model rows were omitted.

## Decision
Keep quarterly expanding retraining as the default research procedure and frozen weights as a required control. There is no demonstrated gain from changing to the three-year rolling policy. Frozen and expanding enriched MAE are effectively tied; do not declare a winner from their tiny observed difference.

All 2024–2026 outcomes have supported previous development decisions. The intervals are descriptive, unadjusted for repeated research and multiple comparisons; resampling either issuers or quarters does not eliminate all dependence. This study cannot establish independent superiority. Freeze the procedure before a subsequent untouched cohort or prospective evaluation.

This is a matched forecast backtest. It does not convert active-return predictions into a cash strategy or report portfolio returns. Any subsequent economic comparison must use one fixed exposure/threshold rule, the same cash execution engine, overlapping-position constraints, and costs across all policies.

Notebook 44 now includes the verified matched comparison and defaults to reviewing saved results without refitting or downloading data.
