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

## Early-cut result, 2026-12-08

**Verdict: the early cut fails both conditions. The signal did not replicate in Q3, and the book lost money after costs.**

All 1,403 calls were read. 31 failed reads got one retry. 1,294 calls with complete windows form the cut: 445 long, 438 short.

| Condition 1: signal replication | Q3 early | ADR 0069 holdout |
|---|---|---|
| Calls / weeks | 1,279 / 6 | 2,627 / 20 |
| Minimum detectable IC | 0.078 | 0.055 |
| Rank IC | **0.004** | 0.080 |
| Permutation p, one-sided | **0.35** | 0.0002 |
| Controlled t (reaction only in Q3) | **0.08** | 3.43 |
| High minus low tercile | +0.49 pp | +2.35 pp |

| Condition 2: book, 2026-10-15..12-08 | Primary (d0+1 entry, 10 bp) | d0 entry | 20 bp |
|---|---|---|---|
| Live days; names long / short | 38; 234 / 230 | 38; 228 / 224 | 38; 234 / 230 |
| Gross cumulative | −3.41% | −5.08% | −3.41% |
| Costs | 2.46% | 2.67% | 4.78% |
| **Net cumulative** | **−5.77%** | −7.59% | −7.93% |
| Net Sharpe, annualized; Newey-West t | −2.05; −1.13 | −2.63; −1.28 | −2.85; −1.46 |
| Max drawdown; beta to SPY | −7.7%; 0.32 | −8.0%; 0.33 | −8.9%; 0.32 |

### Reading

- **The Q3 IC of 0.004 is far below the holdout's 0.080.** The 95% interval for 1,279 calls is about ±0.055, so 0.08 lies outside it. That points to a real shift rather than bad luck. Either the holdout edge was smaller than measured, or it does not persist into the next season. Both mean the signal is not reliable enough to trade.
- **Costs are material even with a working signal.** Daily turnover of about 0.6 (200% gross) costs about 2.5% over 38 days, roughly 16% a year at 10 bp. The holdout's 2.35 pp tercile spread per 20 days would have left a thin margin after costs.
- **The book carried positive beta (0.32)** in a period when, judging by the tercile means, all terciles beat SPY. The legs differ in market exposure, so a future book should be beta-neutral.
- **The close-out of the last windows** (2026-12-08) is not yet charged. That understates costs slightly.

### Decision

- The call reader is **not** promoted to any trading book.
- The full cut is still evaluated once in early January 2027, as registered. It decides the season, but it cannot rescue a failing early cut by itself.
- Further prompt iteration on Q3 data is ruled out, because Q3 is now a seen sample. Any v3 reader needs a new registration with development on Q3 and a holdout on Q4-2026.

Report: `artifacts/call_study/v1/report-q3-early-10ebc1272bcc.json`.

## Addendum: why 2026 Q3 failed (post-hoc, 2026-12-09)

This analysis comes after the result. It does not change any registered verdict. Data: 1,300 calls with complete 20-day targets.

1. **The signal was flat overall, and the overall number hides two halves.**
   - Within-week IC was 0.002, made of October −0.17 and November +0.18.
   - Apr–Aug had the same kind of month (June −0.18) and still came out at 0.06 overall.
   - Single-month swings of ±0.17 are normal here. A six-week season is too short to average them out.
2. **Small error bars.** The minimum detectable IC for n = 1,300 is about 2.8/√n ≈ 0.08. An IC near the expected 0.06 could not be seen here. The Q3 result sits about 1.5 standard errors below it and is consistent with noise as well as with decay.
3. **Large caps reversed.**
   - Small and mid caps: IC +0.09 in Q3 (Apr–Aug: +0.11).
   - Large caps: IC −0.08 in Q3 (Apr–Aug: +0.05).
   - The signal is concentrated where analysts cover least, and large caps are the least reliable part.
4. **Market regime.** SPY fell 5% during the window, against +11.7% in Apr–Aug. Every side had a positive mean abnormal return: long +3.5%, neutral +5.4%, short +2.6%. That is a broad rebound relative to SPY. Among calls with a negative reaction, the signal still worked (IC 0.07). Among calls with a positive reaction, it failed (−0.05).
5. **The old book made it worse.** The rebalanced book lost −5.8% net. The repaired book (ADR 0073) on the same calls makes +1.3% net, Sharpe 0.45, though its realized beta was 0.31.

**Conclusion:** mostly a too-short window with one bad month, concentrated in large caps, plus the old book design. There is no clear evidence of decay.

**Hypothesis for later, not adopted:** excluding large caps may strengthen the signal. It has to be registered and tested on new data; it does not change ADR 0075.
