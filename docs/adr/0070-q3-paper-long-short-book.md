# ADR 0070 — Q3-2026 paper long-short book on the frozen call reader, with costs

Status: registered 2026-12-08, before any Q3 call was fetched or read.

## Why

ADR 0069 found a relative-return signal in the frozen v2 call reader (holdout rank IC 0.080, controlled t = 3.43). It made no trading claim. This ADR registers the first trading test: a cost-charged, market-neutral paper book on a season none of the earlier work touched.

## Sample

- **Season.** Earnings calls with reaction days 2026-10-01..2026-11-30, the Q3-2026 reporting season, built by the ADR 0068 pipeline: Capital IQ transcripts, CCM link, the 2025-12 CRSP universe, I/B/E/S SUE, and yfinance prices.
- **Reader.** `call-reader-v2`, with the prompt, model settings and parser unchanged from ADR 0069. Failed reads get one uniform retry.
- **Two cuts, both registered:**
  - **Early:** calls whose whole holding window (entry plus 20 sessions) is complete on the last price day available at build time. Evaluated once, now.
  - **Full:** every season call, evaluated once after the last window completes (early January 2027). The full cut is the decisive one; the early cut is a first look.

## Book

- **Sides.** Thresholds are fixed from the 4,050 dev and holdout reads, before any Q3 read. Long if `outperform_probability` ≥ 57 (about 33% of past reads). Short if ≤ 53 (about 31%). Otherwise no position. These are absolute thresholds, not within-week ranks, so the book can trade in real time.
- **Timing.** Enter at the close of d0 + 1, one session after the reaction day, to leave time for the transcript and the read. Hold 20 sessions, then exit at the close.
- **Weights.** Equal weight within each leg across all active positions, rebalanced daily. Each leg carries 100% gross, so the book is dollar-neutral at 200% gross.
- **Minimum size.** The book is flat on any day either leg holds fewer than 5 names.
- **Costs.** 10 bp one-way on all turnover in both legs, with turnover measured against drifted weights and including the final close-out. Short borrow costs 1% a year on short gross.
- **Prices.** yfinance auto-adjusted closes. A missing return counts as 0.

## Registered decision

1. **Signal replication**, on calls with complete targets in the cut, under the ADR 0069 test unchanged: one-sided within-week permutation p < 0.05, controlled t ≥ 2, positive sign.
2. **Book feasibility:** cumulative net return > 0, and total costs below half of cumulative gross.
3. **Book significance** is **not** expected from one season. Over about 40–60 live days, t ≥ 2 requires an annualized net Sharpe of about 4–5. Both the Sharpe and the Sharpe needed for t ≥ 2 are reported. A significance claim waits for books pooled across seasons, each registered in advance.

**Verdict:** the book passes the season if conditions 1 and 2 both hold on the full cut. The early cut is reported against the same conditions but does not decide.

**Reported, not decisive:** the book entering at the d0 close (lag 0); the book at double costs (20 bp); beta to SPY; maximum drawdown; and names per leg.

## Known limits, accepted in advance

- **Universe and tickers** are frozen at 2025-12. Listings since then are missing, and ticker changes can drop names.
- **yfinance prices** have no delisting returns. A stock delisted mid-window earns 0 after its last price.
- **Short availability** beyond the 1% borrow charge is not modelled.

Code: `src/quant_ai/call_paper_q3.py`. Tests: `tests/test_call_paper_q3.py`.

## Data deviations found at build, recorded before any Q3 read was evaluated (2026-12-08)

- **No SUE.** I/B/E/S on WRDS (`statsum_epsus`) ends 2026-08-20, and the CRSP link ends 2026-01-31. No Q3 call has a SUE value. For condition 1, the permutation test, which is primary, is unchanged. The controlled regression keeps only the day-0 reaction as a control. Condition 1 is therefore weaker than in ADR 0069, because it cannot rule out that the signal restates the earnings surprise.
- **Transcripts end 2026-11-14 on WRDS.** The season as built covers reaction days 2026-10-01..11-13: 1,403 calls, of which 1,301 have a complete 20-day target. Calls after mid-November (mostly retailers) are missing until WRDS refreshes. The full cut is evaluated on what WRDS holds when the last window completes, and coverage is reported.
- **13 tickers have no yfinance prices** (for example BK and MMC, after renames or delistings). They drop out of the book and the targets.
