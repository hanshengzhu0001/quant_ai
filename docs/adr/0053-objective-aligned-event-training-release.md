# ADR 0053 — Objective-aligned event training release

Date: 2026-11-10. Status: implemented, CPU research training completed.

## Problem and scope
The previous four-new-company experiment did not beat its median prior. Beta/group correction worsened MAE. This does not establish that company transfer is the main failure mechanism. It also does not mean the training software cannot execute.

The archived decision SFT uses a weighted 3/7/15-day, volatility-normalized target. The recent event studies use seven-session stock-minus-SPY returns after observing the announcement reaction. These are distinct tasks; neither task's readiness or accuracy transfers to the other.

Ridge estimates a regularized conditional mean under squared error; the median prior and MAE comparison concern a conditional median. Keep Ridge/RMSE and add fixed median regression/MAE. This alignment is a hypothesis to test, not an explanation of all previous failures. See [Gneiting, Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902) and the [official quantile-regression example](https://scikit-learn.org/stable/auto_examples/linear_model/plot_quantile_regression.html).

## Data and frozen procedure
`artifacts/event_training/release_v4_20261110` consolidates 415 events across 20 companies, including missing actuals. Recompute market features and seven-session labels from the hashed original snapshots; verify SEC payload hashes, revenue arithmetic, clocks, old label parity, and source registrations. Preserve originals. Versions v1–v3 are incomplete build attempts, not usable releases.

197 events enter training before 2024, with label ends before 2023-12-25; 84 enter development validation in 2024, with label ends before 2024-12-25. The remaining 134 are explicitly `diagnostic_reused`, not independent test. There are 197 distinct training issuer/financial-period clusters; this does not imply statistically independent observations.

Ten allowed market/revenue-growth features, no uncertified consensus. Training-only winsorization, imputation, scaling, and class cutpoints. Fixed Ridge alpha=100, median regression quantile=.5/alpha=.01, logistic C=1. Five optional pooled training-quintile return codes A–E are versioned separately and are not BUY/HOLD/SELL actions. Continuous return remains the primary target. They are not permission to relabel old SFT success.

The market-only median ablation and issuer bootstrap were added after examining the first numerical run. No hyperparameter was changed. All results are development diagnostics, including the initial numerical run. Bootstrap intervals are descriptive and do not account for all temporal dependence or repeated research choices.

## Actual results on the same 84 development events
| Model | MAE (percentage points) | RMSE (percentage points) |
|---|---:|---:|
| Training median | 2.5907 | 3.1647 |
| Ridge | 2.5702 | 3.1611 |
| Market-only median regression | 2.5388 | 3.1500 |
| Market + revenue median regression | 2.5334 | 3.1487 |

MAE difference versus median prior is -0.0574pp, issuer-bootstrap interval [-0.1812,+0.0484]. Incremental revenue contribution versus market-only is -0.0055pp, interval [-0.0430,+0.0386]. Both span zero. Classification NLL=1.7625 versus training-prior NLL=1.6118; balanced accuracy=.1799. No robust incremental financial signal or classification advantage is established.

## Separate gates
- Data integrity and bounded CPU research training: passed and executed; saved estimators reproduce predictions after reload.
- Large-scale 7B SFT: not promoted; no GPU training launched or hardware success claimed. Only 197 training events in this distinct release, and the five-bin diagnostic remains weak.
- Independent predictive improvement, cash portfolio performance, and deployment: not established. Adjusted-price labels are not a cash/dividend/execution ledger.

Notebook 44 reviews verified outputs and permits an exact CPU rerun into a new directory. It defaults to reusing completed results, does not open diagnostic outcomes for scoring, and does not require API credentials. Future work should use an explicitly frozen confirmation cohort for continuous forecasts before spending on another large classifier. Do not tune the same development split until a promotion gate passes.
