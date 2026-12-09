# ADR 0059 — Correct chronological market errors with event information

Date: 2026-11-14. Status: implemented and executed; correction not adopted.

## Protocol

Keep the broad-window Ridge market model from ADR 0057: seven market features, alpha 100, quarterly expanding training from 2021, next-open to seventh-session-close stock-minus-SPY target. Reproduce its unchanged predictions on all 218 evaluation events before applying corrections.

For each historical event, fit the market model only on regular windows with label ends strictly earlier than that event quarter's start minus seven calendar days. Predict the event without fitting on its outcome. Save those chronological out-of-fold predictions and their training IDs. Skip early quarters with fewer than 200 eligible regular windows; never substitute in-sample predictions. At each outer quarter, only mature earlier event residuals enter correction training. Thus neither the event's own return nor later labels enter its market forecast or event correction.

The correction has two numerical inputs: source-matched reported revenue surprise and forward guidance growth acceleration. The latter is implied next-quarter revenue YoY growth minus current-quarter reported YoY growth, calculated using a known prior-year same-quarter actual. It is **not** a historical analyst-estimate revision feed or necessarily a same-target company-guidance revision. Missing values remain explicit flags and are filled with zero only alongside those flags.

Compare four fixed arms on identical observations:

1. Unchanged market forecast.
2. Market plus median historical OOF residual, clipped to ±1 percentage point.
3. Market plus correction using only the two availability flags.
4. Market plus correction using both numerical values and the same availability flags.

Correction model: train-only StandardScaler, Ridge alpha 100 without a fitted intercept, residuals centered on their training median. Add the median back and clip total correction to ±1pp. This is fixed shrinkage, not calibrated uncertainty. Minimum correction training size is 40. No feature, alpha, clipping or company search is performed. No rows are dropped for missing information. The first outer fold has 212 mature OOF events, only 30 matched surprise values and 37 guidance acceleration values.

## Executed results

Same 218 reused development events, MAE in percentage points:

| Arm | MAE | RMSE |
|---|---:|---:|
| Unchanged market | **3.1823** | 4.3911 |
| OOF residual median | 3.2457 | 4.3913 |
| Availability flags only | 3.2541 | 4.3802 |
| Actual event values + flags | 3.2428 | 4.3967 |
| Background median-return prior | 3.2103 | 4.3434 |

Event values minus availability-only MAE: -.01132pp, descriptive issuer-bootstrap interval [-.03949,+.01729], quarter-bootstrap [-.02999,+.00771]. Both include zero. Relative to unchanged market, event values worsen MAE by +.06049pp; the correction is worse in every reported year. A small improvement over the missingness control does not justify promotion when the unchanged forecast is better.

Median residual calibration also worsens performance. This warns against treating a historical intercept/bias estimate as a stable correction; it does not prove bias is constant or identify its causal source.

## Artifacts and checks

Run: `artifacts/event_training/event_residual_correction_v1_20261114`.
It contains registration and input hashes, quarter-by-quarter market OOF memberships and predictions, mature correction memberships and feature counts, fitted correction estimators, sealed predictions, yearly scores, paired comparisons and recursive output hashes. `executed_source.py` preserves the exact executed source before formatting cleanup. Saved-model inference reproduces corrections. Upstream price, event and guidance artifacts are unchanged.

Tests cover chronological exclusion of future/unmatured windows, missing-versus-zero representation, correction bounds, immunity to evaluation outcomes, and learning a planted event signal on separate examples. Notebook 44 reviews saved output without training or API calls.

## Decision

Keep the market forecast unchanged. No SFT, trading-policy change, position-sizing change or performance promotion follows from this experiment. All 2024–2026 event outcomes have already supported development choices and are not an independent test.

The proposed two-stage method is now implemented and tested; this particular input/model combination failed to improve. Before another outcome-driven model variant, the remaining evidence requirement is broader verified announcement innovations with consistent historical coverage. A new independent cohort must be frozen before its outcomes are inspected. Do not rerun clipping, shrinkage or feature searches on these same 218 outcomes to manufacture a winner.
