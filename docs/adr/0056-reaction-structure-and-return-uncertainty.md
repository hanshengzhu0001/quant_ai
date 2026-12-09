# ADR 0056 — Restore reaction structure and model return uncertainty

Date: 2026-11-13. Status: implemented and executed; development diagnostic.

## Diagnosis and bounded changes
The seven-session stock-minus-SPY target remains fixed. Error review found large moves, including an INTC active return of about +27.8pp in 2026, dominating some squared errors. No event or tail outcome is excluded. Large errors alone do not prove bad labels or justify changing the target.

ADR 0055's expanded model uses many inputs with only 165 initial training events. Its MAE is close to the median prior, but RMSE is worse. The existing `reaction_features` function already calculates opening gap, intraday response and close location; those components were absent from the compact event-training feature allowlist. A combined daily reaction loses this decomposition. Restoring them is a feature hypothesis, not an established explanation of all earlier failures.

A first fixed follow-up used three compact market inputs, two financial changes and a stronger .1 median-regression penalty. Coefficients mostly shrank to zero, and the forecasts became nearly constant. Stock-volatility-scaled intervals also worsened pooled proper scores. Preserve this negative stage in `forecast_repair_v1_20261113` and its runnable `event_forecast_repair.py` module.

The next development stage restores the missing reaction decomposition directly from the same hashed price snapshots, using only bars through `market_as_of`. The market model has three inputs: SPY-relative opening gap and intraday return, normalized by pre-reaction active volatility, and close location within the day's range. The financial variant adds revenue-growth acceleration and source-cited prior-company-guidance gap. Median regression alpha=.01 matches the older estimator's regularization; it is a fixed candidate, not a tuned optimum. Compare a fixed 50% financial/prior blend as well.

For risk estimates, stock volatility is only a proxy for the target's volatility. Add historical daily stock-minus-SPY volatility, calculated on aligned observations through the decision day. Compare unconditional return quantiles, full stock-volatility scaling, full active-volatility scaling, and partial active-volatility scaling. Partial scaling is `sqrt(current_scale * median_training_scale)`, shrinking dispersion toward the training reference. Scale is daily volatility times sqrt(7), expressed in percentage points with a fixed .5pp floor. This is an empirical distribution model; it has no formal conformal-coverage guarantee.

## Training and selection
Same 218 events as ADR 0055, quarterly expanding training from 2021, seven-calendar-day maturity purge, and no hyperparameter search. Half-year forward folds within each quarter's eligible training events select the point arm by MAE and the risk arm by mean pinball score. Prefer the prior unless the training-only point improvement exceeds .01pp; prefer unconditional risk unless the training-only pinball improvement exceeds .005pp. The margins are development choices registered before this stage's evaluation, not statistical significance thresholds.

Point and risk selection are separate. Do not attach a high directional confidence to an interval model's better coverage. All 2024–2026 outcomes have been inspected in earlier development; these are not independent confirmation results.

## Actual pooled results
| Point forecast | MAE pp | RMSE pp |
|---|---:|---:|
| Median prior | 3.1915 | 4.3435 |
| Previous enriched model | 3.1785 | 4.4886 |
| Restored three-input reaction model | 3.1805 | 4.3559 |
| Reaction + financial inputs | 3.2072 | 4.3818 |
| Training-only selected point arm | 3.2023 | 4.3474 |

Restored reaction inputs reduce RMSE about 3% relative to the previous enriched model at almost unchanged MAE. They do not beat the prior consistently. Adaptive point selection also fails to improve pooled MAE, so it is not promoted.

| Risk forecast | Mean pinball pp | 80% interval score pp | Coverage | Width pp |
|---|---:|---:|---:|---:|
| Unconditional | 1.0333 | 15.0416 | 77.06% | 9.3520 |
| Full stock-volatility scale | 1.0742 | 16.2687 | 78.44% | 12.0605 |
| Full active-volatility scale | 1.0547 | 15.6848 | 82.57% | 12.1106 |
| Partial active-volatility scale | 1.0170 | 14.5509 | 80.73% | 10.0988 |

Training-only risk selection chooses partial active-volatility scaling in all 11 quarters. Mean pinball improves 1.58% and interval score improves 3.26% compared with the unconditional baseline. These proper scores penalize unnecessarily wide intervals, so coverage alone is not used to call a gain.

Partial-scaling pinball is slightly worse in 2024 (0.8204 versus 0.8116), and better in 2025 (0.9266 versus 0.9455) and 2026 (1.4665 versus 1.5189). The pooled difference is -0.01636pp, issuer-bootstrap interval [-0.04734,+0.00995], quarter-bootstrap [-0.04833,+0.01372]. Both span zero. This is a modest development improvement in uncertainty estimates; stable directional alpha or independent risk superiority is not proven.

## Artifacts, verification and decision
Canonical completed run: `artifacts/event_training/forecast_repair_v3_20261113`. V2 has identical numerical predictions; V3 adds explicit saved-model and saved-distribution replay checks and final source hashes. Earlier stages are retained. Each run contains reaction-feature provenance and price hashes, enriched records, all training member IDs, nested selection scores, fitted models and distribution parameters, sealed predictions, yearly scores, and a recursive output manifest.

Tests cover exclusion of execution/future bars, stock-minus-SPY volatility arithmetic, training-only distribution references, ordered quantiles, interval-score penalties, inference without future labels, and parity with ADR 0055's unchanged controls. Saved point models and risk parameters reproduce predictions after reload. Notebook 44 reviews completed results without API calls, downloads or GPU training.

Keep expanding training and the existing point baselines. Retain the restored reaction model and partial active-volatility distribution as research candidates. Do not promote the adaptive point selector, financial variant, 7B SFT or a cash strategy from these results. The useful addition is a verifiable return-distribution output alongside point estimates, rather than another unsupported action-confidence number.

Method context: [forecast combinations](https://otexts.com/fpp3/combinations.html) motivates a fixed blend control, and [official quantile regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html) documents the estimator. These sources support method choices, not expected trading performance. Bootstrap intervals remain descriptive and unadjusted for repeated development and multiple comparisons.
