# ADR 0046: Issuer-held-out relative-return transportability

Status: completed historical experiment; promotion rejected.

## Decision and fixed design

Expand evaluation to IBM, ORCL, KO, PEP, XOM, CVX, CAT and HD: 91 SEC Item 2.02 events across 2024Q1–2026Q3. Train only on the original eight issuers, using labels matured before each quarter minus a seven-calendar-day gap. Exclude issuer identifiers from features. Compare identical fixed shallow forests trained on raw stock returns versus stock-minus-SPY returns, plus a historical active-return mean. Forecast all events before scoring. Convert raw to relative forecasts using past training SPY mean, never realized test SPY.

The preregistration and sealed predictions are in `artifacts/issuer_transfer/`. Two CVX filings had no Ex99 attachment; primary 8-K documents were captured with explicit provenance rather than silently omitting events. No financial extraction improvement is claimed from this repair.

## Observed result

| Seven-session active-return forecast | MAE | Direction accuracy |
| --- | ---: | ---: |
| Raw-target forest, causally converted | 3.4321 percentage points | 43.96% |
| Active-target forest | 3.4046 percentage points | 43.96% |
| Historical active-return mean | 3.3298 percentage points | 52.75% |

Active-minus-raw MAE difference: −0.0275 percentage points; whole-quarter paired bootstrap interval [−0.1408, +0.0699] percentage points. Improvement occurs in 7/11 quarters and 5/8 companies. Only the primary mean-improvement check passes; interval, consistency and raw-return non-degradation checks fail. The active model also loses to the historical mean baseline. No stable forecast improvement is established.

A fixed 50% event-notional stock-or-SPY allocation proxy has mean excess versus SPY of −0.2751% of sleeve capital per event for the active model, versus −0.2409% for the raw model. These are overlapping adjusted-return opportunity statistics, not compounded portfolio returns or cash-reconciled profit.

## Consequences and stop rule

Do not promote this target change, resume SFT, increase leverage, or tune this inspected cohort into a claimed confirmation set. Keep the simpler market model as a reference, not an endorsed profitable strategy. The next justified research input is verified announcement innovation (same-period GAAP changes, guidance revisions and timestamped expectations where available), tested as an incremental feature block. Existing document capture alone does not supply analyst expectations or earnings surprise. Broader company history and a frozen chronological comparison must precede any performance claim. Use equal information/execution clocks and training-only fitting; keep uncertainty distinct from a neutral-return label.

These company outcomes were held out, but their market eras were already used in development. Eleven dependent quarterly blocks and convenience-selected surviving issuers limit inference. This is neither independent live proof nor a replication of TradingAgents' agent workflow or monthly asset-pricing research. Repeated research choices remain a multiplicity concern.

## References

- [Gu, Kelly and Xiu, Empirical Asset Pricing via Machine Learning](https://www.nber.org/papers/w25398): motivates broad-panel comparisons, not evidence that this seven-day strategy works.
- [Scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html): training-only transformations and selection.
- Canonical result: `artifacts/issuer_transfer/result_v1_20261109/report.json`; fixed config: `configs/issuer_transfer_v1.json`.
