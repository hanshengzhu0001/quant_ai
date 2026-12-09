# ADR 0054 — Improve financial inputs and compare robust return methods

Date: 2026-11-10. Status: implemented and executed, development results only.

## Question
ADR 0053's revenue-level feature added little to the market model. Test actual changes in fundamentals, source-cited company guidance gaps, nonlinear interactions, robust losses, and volatility normalization. Keep the same seven-session stock-minus-SPY target and source/price snapshots. Do not silently switch to an easier target.

## Data improvements actually implemented
Across the same 415 events, reconstruct adjacent-quarter revenue growth acceleration (383), actual revenue relative to prior company guidance (96), comparable annual capex revisions (11), and annual guidance direction (9). No comparable same-target revenue-guidance revision was found. These are company disclosures, not analyst consensus.

Add a conservative profitability extractor: accept only exact operating/net-income row labels, same source-verified revenue table, same row width and numeric columns, and matching revenue operands. Verify raw payload SHA-256. Reject adjusted rows, unanchored tables, unsupported currency/sign alignment and conflicting operands; retain missing values. Operating-margin change is available on 166 events, net-margin change on 150. Both carry current/prior income, revenue denominators, period, source clock, URL, hash and row quote. These mechanical checks are not a manually reviewed gold dataset.

All historical operands must predate the announcement. Growth lags require distinct earlier financial periods and 60–120-day adjacency. Normalize reaction and relative momentum using contemporaneous trailing volatility. No future returns enter any feature or fit transform.

## Bounded methods and selection
Eleven candidates: training median; median regression on market/base/enriched features; Huber regression; shallow absolute-error boosting on market/enriched inputs; volatility-scaled median regression; 50% shrinkage to the training median; median and shallow-tree variants with profitability. Fixed settings, no randomized early-stopping split. The scale-normalized absolute-error fit weights each row by its scale to preserve raw-return MAE as the estimand.

Four half-year training-only forward folds in 2022–2023 purge labels ending on or after seven calendar days before each fold. Training counts 65/96/131/164, evaluation 32/34/33/33. Select by pooled MAE with deterministic ties. The selector chooses the prior: 3.1720pp versus 3.6656pp for enriched median regression. It must not choose a 2024 winner after examining 2024.

Original nine-candidate stage is `method_study_v3_20261110`; profitability is a documented subsequent development extension in `method_study_v4_profit_20261110`. Earlier partial/error runs remain preserved. Follow-up on later years is an exploratory check registered after seeing 2024. The saved feature cache and full output hashes are verified before reuse.

## Results
Frozen pre-2024 training, same 84 development events:

| Method | MAE, percentage points |
|---|---:|
| Median prior | 2.5907 |
| Original market + revenue | 2.5334 |
| Growth/guidance/reaction enriched median | 2.4227 |
| Huber enriched | 2.4953 |
| Shallow tree enriched | 2.5388 |
| Volatility-scaled median | 2.5503 |
| Enriched median + profitability | 2.5982 |

The enriched model improves this year's MAE by 6.49% relative to the prior, but it was not chosen by training-only selection. Do not present it as a confirmed deployed method.

Quarterly expanding-training diagnostic, same methods without retuning:

| Year | Count | Median prior | Original features | Enriched features |
|---|---:|---:|---:|---:|
| 2024 | 84 | 2.5996 | 2.5638 | 2.4443 |
| 2025 | 81 | 2.9264 | 2.9399 | 2.9670 |
| 2026 | 53 | 4.5024 | 4.6054 | 4.7084 |
| All | 218 | 3.1836 | 3.1999 | 3.1890 |

Enriched-minus-prior pooled absolute-error difference is +0.00536pp, issuer-bootstrap interval [-0.08267,+0.09643]. Profitability variants also fail to improve pooled results. Issuer bootstrap does not resolve calendar dependence or repeated-development selection. All outcomes have been inspected before; none of these tables is a new independent holdout.

## Decision and deliverables
The requested method and data changes have been built and run. Financial changes have limited conditional development value; their stable seven-session predictive advantage remains unsupported. Keep the train-only selector's prior fallback and retain enriched regression as a research candidate. Do not promote a 7B SFT run on the basis of the best 2024 number or tune further to make an interval exclude zero.

Notebook 44 now includes source coverage, all candidate results and the expanding-training annual comparison. It reuses completed hashed outputs without downloads or repeated model training. Saved models reproduce predictions after reload. Numerical mechanics and the financial parser have targeted tests.

Method references: [official median/quantile regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html), [Huber regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.HuberRegressor.html), [absolute-error boosting and explicit early-stopping controls](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html). These documents support implementation choices, not expected trading performance.
