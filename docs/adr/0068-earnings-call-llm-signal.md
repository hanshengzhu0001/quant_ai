# ADR 0068 — Earnings-call text read by an LLM, tested after the model's horizon

Accepted 2026-12-08. Registered before any transcript was scored. This follows ADR 0067: price-only signals are not live after costs. The question here is whether a language model reading the full earnings call adds information that EPS surprise and the announcement-day price reaction do not already carry.

## Events and universe

- **Events.** Capital IQ earnings calls (`ciq_transcripts`, event type 48). For each call, use one transcript: the Final presentation type if one exists, otherwise the latest copy.
- **Links.** Capital IQ company → gvkey (`ciq_common.wrds_gvkey`) → CRSP permno (CCM link types LU/LC, primary links P/C, valid on the call date).
- **Universe.** The ADR 0067 universe from the last CRSP month end before the call: common stock, price at least $5, market cap at or above the NYSE 20th percentile. 2026 calls use December 2025 membership, the latest available.

## Timing and target

- **Reaction day d0.** Convert the call time to US Eastern. A call before 16:00 on a session falls on that session; otherwise on the next session.
- **Entry and target.** Enter at the close of d0, after the market has seen the call. The target is the stock's return over sessions d0+1..d0+20 minus SPY's total return over the same sessions. Secondary target: d0+1..d0+60.
- **Return sources.** CRSP daily returns, which include delisting returns, for calls through 2025-11-15. yfinance adjusted closes for 2026 calls, using the CRSP ticker from December 2025. SPY comes from yfinance in both cases.

## Baselines the LLM must beat

- **SUE.** I/B/E/S actual minus the last median consensus before the announcement, divided by the prior month-end price. Matched only when the I/B/E/S announcement date is within 3 days before or 1 day after the call.
- **Reaction.** Stock minus SPY return from the close before d0 to the close of d0.

## LLM signal

The course `parcc/GLM` model, at temperature 0, reads the anonymized call.

- **What it reads:** prepared remarks, then Q&A. Q&A is kept whole; prepared remarks are truncated first, so the call fits in 60,000 characters.
- **Anonymization:** company names, tickers and speaker names are replaced; four-digit years are masked.
- **What it returns:** integer scores from −2 to 2 for guidance change, demand outlook, margin outlook, management confidence and analyst tone; Q&A evasiveness from 0 to 2; and the **primary registered signal**, `expected_relative_return_20d` (−2 to 2).
- **Fallback:** a schema failure is recorded and leaves the signal missing. Responses are cached per transcript in append-only storage.

## Samples

| Role | Calls | Size |
|---|---|---|
| Development | 2024-07-01 to 2025-11-15 | Random 2,000 eligible calls, seed 2026 |
| **Holdout** | **2026-01-01 to 2026-08-15** | **All eligible calls** |

The development sample probably lies inside GLM's pretraining, so anonymization only reduces leakage there. The holdout is after the period the model plausibly saw. It is also where I/B/E/S actuals still exist (through 2026-08-20).

## Test and decision

- **Main test.** Cross-sectional regression of the 20-day target on the LLM signal, controlling for SUE and reaction, with standard errors clustered by d0 week.
- **Portfolio view.** Each week, the top-minus-bottom tercile of events by the LLM signal.
- **Live** if the LLM coefficient in the holdout has t ≥ 2 and the same sign as in development, with SUE and reaction controlled.
- **Dead** if not. Nothing will be re-prompted or re-weighted on the holdout. A new prompt would need a new ADR and a later holdout.

## Implementation notes before full scoring, 2026-12-08

- **Event set** (`artifacts/call_study/v1/events-ca4db7305e38ebfe.parquet`):
  - Development: 2,000 calls, SUE on 1,976, 20-day target on all 2,000.
  - Holdout: 4,699 eligible calls with reaction days from 2026-01-07 to 2026-08-14. SUE on 4,625.
  - 646 holdout calls have no yfinance price under their December 2025 CRSP ticker, leaving 4,053 with a 20-day target. These are mostly renamed or delisted names, so the holdout slightly favours surviving names. Unscored targets are missing, not zero.
- **I/B/E/S link fix.** `wrdsapps.ibcrsphist` stops at its last refresh. The final link carries forward to later calls; without this the holdout had no SUE.
- **Pilot repairs.** No call was evaluated before these changes:
  - The model reasons before answering (about 2–5k output tokens), so the output cap is 16,000.
  - It wrote rationales longer than the first 400-character limit, so the limit is now 1,000 and longer text is clipped.
  - The reply is parsed by taking the last JSON object that matches the schema.
  - In the pilot, 1 of 24 calls hit the cap without an answer. Such calls remain missing.
  - Earlier pilot files are kept as `reads-pilot-*.jsonl`.
- **Leakage limit.** Anonymization cannot remove product names. One development rationale cited a product that identifies the company. The decisive test is therefore the 2026 holdout.
- **Cache.** Anonymized text is cached locally in `texts.jsonl`. Capital IQ content is licensed and stays out of git (`artifacts/` is ignored).

## Superseded, 2026-12-08

v1 was stopped before any holdout read and replaced by [ADR 0069](0069-call-reader-v2-clean-development.md), which uses post-horizon samples and a calibrated probability output. Its 2024–25 reads appear to be inflated by model memory: see the memory comparison in ADR 0069.
