# ADR 0051: Historical confirmation fails; repair data without promoting SFT

Status: executed, no SFT promotion.

## Frozen comparison before opening the cohort outcomes

The 2024–2026 development comparison did not justify training a large decision model. We registered a bounded evaluation on the same eight transfer companies (IBM, ORCL, KO, PEP, XOM, CVX, CAT, HD) in a previously unused 2022–2023 event period. These are known historical eras and a convenience sample of surviving firms; this is not a genuinely future market regime or an unbiased universe.

Registration: `artifacts/event_confirmation/historical_2022_2023_v1_20261109/registration.json`; config `configs/fixed_ridge_confirmation_2022_2023_v1.json`. The fixed Ridge alpha=100, existing base features, seven-session target, full-reaction-session clock, train-only preprocessing, original-eight training issuers and strict quarter-start-minus-seven-calendar-days label maturity were retained. No consensus, hyperparameter grids, threshold changes or held-out-company training were added. The predeclared criterion required MAE below training-median prior in both years and a pooled whole-quarter paired interval wholly below zero.

Source collection captured all **66 Item 2.02 events**, with **167 bounded SEC requests** and zero failed source rows. Existing hashed price snapshots were reused. All eight quarterly model predictions were saved and sealed before evaluation outcomes were computed. Every source event remained in evaluation, including partial/nonquarterly disclosures. These are total-return-adjusted price forecast metrics, not a cash-reconciled portfolio-return claim.

## Result

| Cohort | Count | Fixed Ridge MAE, pp | Median-prior MAE, pp |
| --- | ---: | ---: | ---: |
| 2022 | 33 | 3.9224 | 3.8653 |
| 2023 | 33 | 2.4388 | 2.3212 |
| Pooled | 66 | 3.1806 | 3.0932 |

Pooled direction accuracy: 46.97%. Paired MAE delta +0.0874 pp, quarter-block interval [−0.2024,+0.3506] pp, eight blocks. Criterion failed in both years. Existing source extraction covered 62 events; source missingness was retained, not converted to zero and not used to delete difficult rows.

## Subsequent source-only improvement, explicitly diagnostic

Inspection of the four missing sources found two genuine complete Q4 statements with compact headers: CVX Q4 2021 and XOM Q4 2021. Added a narrow oil-company Q4 parser with original row/cell references, header/period/unit checks, raw hashes and ambiguity rejection. It distinguishes quarterly columns from adjacent annual totals. Coverage is now **64/66**. The two other records are a Chevron performance-highlights update and an Oracle cloud-business update; they remain missing full-quarter company revenue rather than receiving later actuals.

Replaying the saved eight Ridge models with these two repaired inputs, without refitting, reduces pooled MAE from **3.1806 to 3.1245 pp**. The prior remains **3.0932 pp**. This is a useful numerical data correction, not a new independent confirmation or demonstrated forecast edge. The original failure is preserved unchanged.

Canonical outputs:

- `artifacts/event_confirmation/historical_2022_2023_v1_20261109/evaluation/` — original frozen evaluation, models, sealed predictions and report.
- `artifacts/event_confirmation/historical_2022_2023_v1_20261109/oil_source_repair_v1/` — separate source repair and diagnostic replay.
- `scripts/confirm_fixed_ridge_history.py`, `scripts/repair_confirmation_oil_q4.py` — reproducible procedures.

## Consequence

Do not start 7B SFT. Numerical models were trained within each historical fold, but the signal gate required to justify large-model training did not pass. More compute will not establish missing predictive value.

The next method investigation should explicitly address transfer bias: all eight issuer-average forecasts in the original confirmation are negative, while six issuer-average realized active returns are positive. This supports checking residual/intercept calibration and industry/beta differences; it does not prove their cause or authorize correcting forecasts using test returns. Sector/beta-aware features and calibration must be fitted on training data and frozen before a further untouched cohort. Do not select new model settings using these now-inspected 66 outcomes. Retain the market comparator and median prior, keep source corrections, and treat this cohort as development from now on.
