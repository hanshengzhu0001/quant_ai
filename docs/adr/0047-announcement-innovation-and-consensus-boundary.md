# ADR 0047: Announcement innovations, matched ablations and consensus boundary

Status: implemented diagnostic feature study; no training or strategy promotion.

## Problem and decision

ADR 0046 found no stable gain from changing market-only prediction targets. The next hypothesis concerns **new information in announcements**, rather than asking an LLM for another trading narrative. Three concepts must remain separate:

1. Current quarterly reported revenue minus the most recent earlier company revenue outlook for that exact fiscal quarter. Percentage difference is relative to the earlier outlook midpoint.
2. A current outlook minus an earlier outlook for the **same future target**, with equal metric, currency, unit and accounting basis. Consecutive outlooks for different quarters are not revisions. Annual capex revisions retain whether finance-lease principal is included. Higher capex is not hard-coded bullish or bearish.
3. Actual results minus **pre-announcement analyst consensus**. No verified historical consensus snapshot is available locally. Company guidance gaps must not be renamed analyst surprises or standardized unexpected earnings.

The implementation also captures explicit company statements raising/lowering/reaffirming annual guidance when the target year appears in the same compact clause. This categorical statement has no invented numerical revision magnitude. Reaffirmation is distinct from missing extraction.

## Source and extraction controls

Reuse the original 211 SEC event documents and 91 additional issuer event documents, with archived payload hashes, acceptance timestamps, source quotes, table/row/cell coordinates where numerical operands come from a table. Unsupported or conflicting operands remain missing. Sources and feature lineage are written separately from labels.

Expanded next-quarter revenue-range parsing covers shared denomination, explicit endpoints and plus/minus ranges. Annual capex comparison requires the same target year and financing-lease basis. Source dates must precede the decision, and a prior forecast must strictly precede the actual announcement. Original snapshots and experiments are preserved.

The first source pass exposed zero recognized quarterly numerical operands for the eight newer companies. Preserve `v1b_20261109` as a coverage failure, not a valid information ablation. Additional exact consolidated-statement layouts support net operating revenue and exclude percentage columns; unknown fiscal calendars remain unknown rather than guessed. The correction is based on source structure, not predictive scores. Two aborted pre-score directories are retained with reasons.

All extraction is mechanically checked and assistant-reviewed, not independently adjudicated gold. This is a deliberately limited set of source formats; annual EPS guidance, organic revenue growth and currencies must not be collapsed into reported-dollar quarterly revenue. Retail week-count differences remain a comparability limitation.

## Fixed experiment

Canonical config: `configs/announcement_innovation_v2.json`. Canonical run: `artifacts/announcement_innovation/v2b_datarepair_20261109/`.

Use the unchanged seven-session post-reaction execution clock, original seven market features, shallow forest parameters and training-only imputation. No grids, horizon search, issuer deletion, threshold tuning or SFT. Train only labels matured before the quarter minus seven calendar days. New-company evaluation excludes all their outcomes from fitting.

Compare the same events and targets in every arm:

- Market-only.
- Market plus quarterly revenue YoY.
- Market plus YoY and extraction-missingness indicators.
- Market plus YoY, earlier-company-guidance gap, same-target revisions and explicit annual action.
- Past training active-return mean reference.

The primary content comparison is full information minus YoY; compare with the coverage-only arm as well, because missingness can proxy for issuer/regime rather than economic information. Targets are stock-minus-SPY returns. Report event MAE, sign accuracy, paired whole-quarter intervals and company/quarter consistency. These are forecast diagnostics, not a portfolio backtest.

Every evaluation outcome has already supported research. Sealing this run prevents accidental fit/score plumbing leakage, but **does not restore independent holdout status**. Any gains require later frozen confirmation. Small dependent blocks and multiple research choices preclude claiming stable improvement or profitability.

## Results

| Active-return MAE (percentage points) | Old-company temporal diagnostic, 80 events | New-company diagnostic, 91 events |
| --- | ---: | ---: |
| Market | 3.4776 | 3.4046 |
| Market + revenue YoY | 3.5024 | 3.3966 |
| Market + YoY + coverage indicators | 3.5078 | 3.3944 |
| Market + full innovation block | 3.5327 | 3.3978 |
| Past active-return mean | 3.5359 | 3.3298 |

Full innovation minus YoY MAE: +0.0303 percentage points on old-company temporal diagnostics, quarter interval [+0.0019, +0.0625]; +0.0012 percentage points on new-company diagnostics, interval [−0.0106, +0.0142]. Negative would indicate improvement. Full information also fails to outperform the coverage-only control. These descriptive intervals do not correct research multiplicity or establish independent significance.

Coverage: old 211 events contain 195 quarterly revenue comparisons, 91 actual-versus-prior-company-guidance pairs and 11 same-year capex revision pairs (all META). The new 91 events contain 33 quarterly revenue comparisons (KO, ORCL, HD), five explicit annual guidance actions (HD), zero matched numerical guidance-revision pairs and zero analyst-consensus snapshots. Quarterly same-target revenue revision pairs are zero across this cache; the implemented matching path is unit-tested but supplies no empirical signal here. Consequently the new-company sample cannot establish transportability of numerical revisions.

Conclusion: do not promote the new feature block. Revenue growth is different from expectation innovation, and the limited available company-guidance features did not improve this fixed family on these reused data. This does not prove all announcement text or earnings surprises are unpredictable. No portfolio simulation or profit claim is made.

Next bounded source work is recorded separately in `artifacts/announcement_innovation/review_v2_20261109/`: 228 exact-period revenue-consensus collection requests, 74 unsupported-statement events and a 17-document first-two-per-issuer format pilot. These are queues, not acquired observations. Obtain/review genuine historical snapshots and improve missing-company statement coverage before another information-value experiment; do not replace consensus with current estimates or retune inspected outcomes.


## Consensus ingestion

[Historical consensus input contract](../data/point-in-time-consensus.md) documents normalized, archived historical snapshots. Both snapshot `as_of` and actual knowledge `available_at` must precede the announcement, with identical target period, metric, unit and accounting basis. Hash verification checks file integrity; source-field mapping still needs review. Missing consensus stays missing. No provider subscription or access was assumed.

Vendor reference: [FMP's estimate-drift documentation](https://site.financialmodelingprep.com/education/calendar/build-an-earnings-revision-pressure-signal-estimate-drift-monitor) explicitly distinguishes ordinary current-consensus responses from a versioned historical series. [Alpha Vantage's official documentation](https://www.alphavantage.co/documentation/) provides potential earnings/estimate interfaces, but historical timing semantics must be verified before use.
