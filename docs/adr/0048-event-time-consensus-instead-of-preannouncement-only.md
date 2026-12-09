# ADR 0048: Event-time consensus can serve post-announcement decisions

Status: implemented public-source pilot; coverage remains incomplete.

## Correct the clock requirement

A backtest cannot invent absent estimates, but historical data do not have to be collected live by this project. ADR 0047's strict pre-announcement estimate contract is appropriate for strategies trading **before** earnings. It was too restrictive as the sole data route for our post-reaction strategy.

An original provider's article published after earnings can record the actual result and the prior consensus. That **announcement-time surprise** can be a feature when the article is knowable before our decision. It is not an estimate-revision history or a preannouncement forecast available to an earlier trade. Keep those observation types distinct; retain the older strict matcher rather than weakening it globally.

## Acquired data, not just an interface

Public Zacks pages were downloaded directly, without credentials or a subscription. Five primary-provider articles yield five unique metric observations over three events:

| Event | Observation | Actual | Estimate | Feature |
| --- | --- | ---: | ---: | ---: |
| IBM, 2024-04-24 | Zacks announcement revenue, USD bn | 14.46 | 14.57 | provider surprise −0.75% |
| IBM, 2024-04-24 | Zacks adjusted EPS | 1.68 | 1.59 | provider surprise +5.66% |
| ORCL, 2024-03-11 | Zacks announcement revenue, USD bn | 13.28 | 13.27 | provider surprise +0.04% |
| ORCL, 2024-03-11 | Zacks adjusted EPS | 1.41 | 1.37 | provider surprise +2.92% |
| HD, 2024-05-14 | Earlier May 9 revenue preview, USD bn | 36.418 | 36.69 | earlier-estimate gap ≈−0.7413% |

The HD actual comes from the archived SEC statement. Its earlier forecast is not claimed to be the last consensus before earnings. Oracle's rounded revenue operands do not reproduce the provider's precise percentage: use the explicitly published +0.04%, not a falsely precise recalculation from two-decimal billion figures. EPS adjustments remain provider-specific, not GAAP. Different vendors' forecasts must not be mixed; for example an Oracle revenue beat against Zacks does not imply a beat against every provider's estimate.

All five observations pass the existing post-reaction decision clock; one is genuinely published earlier than the announcement. Publication metadata are date-only, so availability is bounded conservatively by the end of that date in the latest global civil timezone: next-day 12:00 UTC. This is an upper bound, not an invented publication timestamp. Later article-level modifications delay eligibility. Dynamic page-render timestamps are separate from the article's own publication/modification metadata.

## Limits and implementation

These are dated original-provider articles **retrieved today**, not independently archived historical HTTP responses. Unreported article edits cannot be ruled out. Mark them `certified_pit=False`, use for diagnostic research with this limitation, and do not claim institutionally certified PIT coverage. A certified preannouncement revision series remains a separate input requirement.

- Extractor/clock policy: `src/quant_ai/event_consensus.py`.
- Bounded, resumable collector: `scripts/collect_event_consensus.py`, `configs/event_consensus_pilot_v1.json`.
- Raw payloads, dates, hashes, operands and failures: `artifacts/event_consensus/zacks_v1_20261109/`.
- Same 302-event population with five features across three events: `artifacts/event_consensus/panel_v1_20261109/`. Missing events remain; no outcome-based deletion.
- New lineage distinguishes announcement surprise from an earlier preview; no return labels enter materialization.

The bottleneck is now scaling source coverage, rather than the claim that no historical consensus can be obtained. Three events cannot justify fitting a new model or asserting predictive improvement. Do not combine a selected three-event PnL with the earlier large cohort as proof. Next collection should be bounded by the already-fixed ticker/date queue, include misses and missing pages, and only then repeat the matched ablation.

## Primary sources

- [IBM metrics, April 24, 2024](https://www.zacks.com/stock/news/2261792/compared-to-estimates-ibm-ibm-q1-earnings-a-look-at-key-metrics).
- [IBM comparable EPS, April 24, 2024](https://www.zacks.com/stock/news/2261620/ibm-ibm-q1-earnings-top-estimates).
- [Oracle metrics, March 11, 2024](https://www.zacks.com/stock/news/2238870/oracle-orcl-q3-earnings-taking-a-look-at-key-metrics-versus-estimates).
- [Oracle comparable EPS, March 11, 2024](https://www.zacks.com/stock/news/2238861/oracle-orcl-q3-earnings-and-revenues-beat-estimates).
- [Home Depot preannouncement preview, May 9, 2024](https://www.zacks.com/stock/news/2271308/seeking-clues-to-home-depot-hd-q1-earnings-a-peek-into-wall-street-projections-for-key-metrics).
