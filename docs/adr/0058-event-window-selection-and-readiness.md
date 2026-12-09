# ADR 0058 — Test window relevance without selecting past winners

Date: 2026-11-13. Status: executed; weighting not adopted.

## Question and fixed method

Should regular company-windows be selected to resemble earnings-event windows? Keep company coverage and the same 218 evaluations. Estimate historical event-versus-background feature density with balanced logistic regression (C=.1), using only the seven numeric market features. Neither returns, evaluation features nor ticker identities enter the weighting model. Use only quarterly expanding training rows whose labels matured before the seven-calendar-day purge boundary.

Clip estimated density ratios to [.25,4], normalize their sum to the original row count, and keep Ridge alpha=100 and the existing train-only transform unchanged. Individual regression weights are supported by the [official Ridge API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html). The density interpretation additionally assumes conditional returns transfer across domains; that assumption is not established by this implementation.

Stage one registered an effective-sample-size floor of 50%, reverting to uniform weights below it. Every quarter hit that safeguard: initial proposed effective support was 685 of 2,140 rows. It reproduces the existing uniform comparator and is retained in `event_window_weighting_v1_20261113`.

Stage two addresses concentration analytically, rather than changing the floor based on forecast scores. For mean-one weights with variance v, mix with uniform using coefficient min(1,sqrt(1/v)). Effective support N/(1+variance) is then at least N/2. No grid or return-based weight selection is used. All training windows remain present, and Ridge's total training mass remains unchanged. This stage is separately retained in `event_window_weighting_shrunk_v1_20261113`.

## Diagnosis and actual results

The initial historical event sample has mean relative volume 2.276 versus regular-window mean .996. There is a real observed feature-distribution mismatch, but correcting it is not necessarily useful for return prediction.

Same 218 event observations, MAE in percentage points:

| Method | MAE |
|---|---:|
| Uniform background Ridge | 3.1823 |
| Event-similarity weighted Ridge | 3.2354 |
| Background median prior | 3.2103 |
| Zero active-return forecast | 3.2010 |
| Older expanding enriched comparator | 3.1785 |

Weighted-minus-uniform MAE is +.05315pp. Descriptive issuer-bootstrap interval [.00111,.10970]; quarter-bootstrap [-.01932,.12432]. Weighting is worse pooled and in 2024/2026, slightly better in 2025. No company/year is removed after seeing these outcomes. The mechanism proposed to address mismatch did not pass; keep uniform market training.

Do not conclude that all possible selection is ineffective. This rejects this bounded similarity-weighting candidate on reused development data. Repeated tuning of its weight, floor, companies or years would turn the result into another search on known outcomes.

## What is still not ready

1. **Return signal:** the broader training population improves matched learners, but reliable improvement over strong priors and the older overall comparator remains unproven. Volume similarity cannot manufacture information about a future seven-session return.
2. **Incremental event information:** validated reported expectations match 31 training and only 19 evaluation events. They are dated article extracts, not certified historical vendor snapshots. A source-complete expectation/guidance innovation study still needs materially broader comparable coverage and sufficient independent company-events.
3. **Independent validation:** 2024–2026 events have been reused for many choices. Freeze a complete method before evaluating a genuinely untouched historical company/time cohort. Training eligibility, not observed performance, should determine membership.
4. **Trading readiness:** forecast MAE is not costed profit. Any candidate that passes the forecast gate must then traverse the existing same-clock cash execution engine, costs, turnover, concentration and delayed-execution stress tests. This experiment changes neither trading eligibility nor position sizes.

## Next method and stop rule

Retain all valid nonoverlapping background windows for the market model. Be selective by data quality: known-at-cutoff inputs, mature labels, supported corporate actions and common price coverage. Do not select companies based on their past evaluation P&L.

For the next event-information study, define source eligibility before reading outcomes and keep source-missing events as a reported stratum rather than quietly dropping them. Use a separate event correction to the frozen market forecast, fit with chronological out-of-fold training residuals, and compare it with a missingness-only control on identical rows. Freeze source coverage, features and one shrinkage setting before evaluation. This residual study is a proposed next scope, not implemented or claimed successful here; the previous fixed blend already failed and must not be relabeled as evidence for it.

Do not run SFT, force fewer HOLD decisions or optimize position sizes until the signal gate passes. Both attempted weighting stages, source hashes, training memberships, exact weights, fitted estimators and sealed predictions remain available. Notebook 44 reads the executed report without retraining.
