# ADR 0049: Full event accounting, weekly forecasts and a robust research baseline

Status: implemented and evaluated; research baseline upgraded, production/SFT promotion rejected.

## Coverage and source quality

The fixed population remains **302 SEC disclosure events**. Public, dated weekly revenue/EPS forecasts were acquired for all 302, with FB/META historical-symbol handling. The final collection contains **1,764 forecast rows**, with zero unresolved batch failures after cached retry.

Original statement parsing and attachment recovery now identify **295 complete quarterly reports**. Every one of these 295 has a matching earlier weekly revenue forecast and a source-cited actual. The remaining seven records are preliminary/partial results, accounting/personnel or director disclosures; keep them in evaluation with missing actuals. Do not backfill their later final quarterly results. All 302 have forecast observations under the explicitly marked period-identity sensitivity path.

The seven cases and original source hashes/quotes are in `artifacts/event_consensus/final_review_20261109/event_classification.json`. Financial profiles preserve original numerical cells and source citations. Repairs support IBM comparative statements, PepsiCo fiscal dates, oil-company total revenue/other income, AMD financial statements and JPM's reported/managed tables. One omitted EX99.1 was recovered; other repairs reuse archived sources. Prior artifacts remain unchanged.

**This is not certified institutional PIT coverage or a final-announcement-consensus series.** The forecast database is a community-maintained dated history, fetched today. Historical commit queries could not certify all rows; current historical-record dates alone do not prove the values never changed. Use these forecasts conditionally in development. Preserve source dates and raw hashes, distinguish earlier weekly forecasts from announcement-day final consensus, and verify provider methodology before any production claim.

Primary references: [public database](https://www.dolthub.com/repositories/post-no-preference/earnings), [official read API](https://www.dolthub.com/docs/products/dolthub/api/v1alpha1/sql/), [history-query semantics](https://www.dolthub.com/docs/sql-reference/version-control/querying-history/). API history support did not imply successful certification here. [Meta's symbol-change disclosure](https://www.sec.gov/Archives/edgar/data/1326801/000132680122000070/may312022-exhibit991.htm) fixes the FB/META boundary at June 9, 2022.

## Metric alignment is essential

Do not subtract a forecast from an unrelated revenue definition. The original GAAP series stays unchanged for the baseline. Additional comparable operands are stored separately:

- GOOGL: original same-quarter revenue minus original same-quarter Total TAC. All 26 full-quarter cases carry both operand citations.
- JPM: original managed/FTE net revenue, kept distinct from reported GAAP revenue. All 26 cases carry original table/row citations.

If a comparable basis cannot be established, suppress the numerical gap while retaining within-series forecast revisions and the event. Oil-company comparisons explicitly use total revenues and other income. Community-feed methodology still needs independent verification; these profiles do not magically certify its definitions for all dates.

This fixes a real numerical error: comparing Alphabet's gross revenue with an ex-TAC estimate manufactures a positive surprise. Earlier `history_study_v1`–`v4` outputs are retained as data-debug records, not final performance results. Canonical aligned forest study: `history_study_v5_20261109`.

## Fixed comparisons and optimization

Keep the existing seven-session post-reaction clock, next-open execution and matured-label training boundary. Every model sees the same rows; the source/period/basis repairs apply to every relevant arm. Imputation, scaling, outlier bounds and fitting use train only. No SFT, LLM inference, grids or outcome-based event removal.

The aligned forest ablation still does not establish analyst-information value: its dated-information arm is worse on the 80 old-company temporal events and only slightly better on the 91 new-company events. Paired intervals cross zero. Therefore, a large data count does not justify more SFT.

One bounded follow-up uses fixed **Ridge alpha=100**, train-only 1%/99% feature bounds, median imputation and scaling. It adds a proper training-median reference for MAE. An additional shrinkage arm calibrates only on the final quarter of training rows, with an inner seven-day label purge; its weight is the clipped weighted-median minimizer of MAE. Zero-weight folds are disclosed rather than called learned alpha. No test outcomes choose that weight.

## Final observed results

| Active-return MAE, percentage points | Old-company temporal development: 80 | New-company development: 91 |
| --- | ---: | ---: |
| Previous market-only forest | 3.4776 | 3.4046 |
| Same-feature forest (market + YoY + reaction) | 3.5165 | 3.3935 |
| Fixed Ridge baseline (market + YoY + reaction) | **3.4760** | **3.2010** |
| Training-median prior | 3.5251 | 3.2802 |
| Ridge + dated forecast features | 3.5672 | 3.1894 |
| Shrunk Ridge + dated features | 3.5432 | 3.1622 |

Ridge baseline direction accuracy: 58.75% old-company and 59.34% new-company. The dated/shrinkage arm's better new-company figure does **not** compensate for its worse old-company result; do not choose that arm from the attractive subgroup alone.

Fixed Ridge versus previous market-only forest MAE delta:

- Old-company: −0.0016 pp, whole-quarter interval [−0.0892, +0.0839] pp: effectively unchanged/uncertain.
- New-company: −0.2036 pp, interval [−0.2982, −0.1081] pp.
- Pooled, with shared quarters grouped across companies: −0.1091 pp, interval [−0.1682, −0.0474] pp.

Against the median prior, pooled delta is −0.0652 pp with interval [−0.1328, +0.0027] pp. Thus reliable superiority to this simple prior remains unproven. The paired interval is descriptive: few quarterly blocks, convenience-selected surviving issuers and extensive reuse/multiplicity limit inference. All these outcomes were already used in development; no independent holdout status is restored by resealing forecasts.

## Consequence and next gate

Adopt **ridge_base as the next research comparator**, preserving the old forest and prior models. This is an observed baseline error improvement on reused history, not proof of stable forecast edge, an analyst-information premium or profitable trading. Ridge baseline itself uses primary market/SEC features rather than the uncertified community consensus fields.

Do not promote the attractive shrinkage subgroup, restart 7B SFT or claim an allocation/portfolio gain. A subsequent independently frozen historical company/event cohort must confirm improvement over both the old forest and median prior before further promotion. Historical unseen data can be used; waiting years is not required. No portfolio return was fabricated from these forecast metrics.

Canonical results:

- `artifacts/event_consensus/history_study_v5_20261109/`
- `artifacts/event_consensus/robust_followup_v2_basis_aligned_20261109/`
- `artifacts/event_consensus/baseline_comparison_v1_20261109.json`
- `artifacts/event_consensus/final_review_20261109/`
- `notebooks/43_consensus_coverage_and_baselines.ipynb` (executed, offline review).
