# ADR 0076: Frozen v2 signal through the repaired book, 2026 Apr–Aug

Status: registered 2026-12-09, before the book is run. No book P&L on this sample has been seen for the v2 signal.

## Why

ADR 0074 used v3, whose features and thresholds were fitted on 2026 data. Here everything that touches the decision was fixed without 2026 Apr–Aug returns:
- **Signal:** the v2 `outperform_probability`, with its prompt frozen after the 2026 Jan–Mar dev period.
- **Sides:** ADR 0070 thresholds (long ≥ 57, short ≤ 53). They came from the distribution of reads only, not returns.
- **Book:** ADR 0073 repaired event book, designed from the H2-2025 diagnosis.

What has been seen: the v2 IC on this sample (ADR 0069), and the v3 book result here (ADR 0074, net +2.3%).

## Design

- **Events and prices:** `events-h26` and `daily-h26`, as in ADR 0074. Prices come from yfinance with survivorship from 2025-12 tickers; beta is from 2025-12.
- **Book:** `call_overlay.event_book` with 200 slots, the ex-ante beta hedge, d0-close entry where the call timing allows, and tiered costs of 5 or 10 bp.
- **Primary:** 20-day hold.
- **Secondary:** 60-day hold, to test whether a longer hold spreads the cost.
- **Stress cases:** double costs; every entry next day.

## Pass (primary)

Net > 0, and costs < half of hedged gross.

## Not tested here

The monthly factor integration cannot be tested on 2026: there are no 2026 CRSP or Compustat data. It goes into the ADR 0075 prospective design once that data arrives.

## Result (run once, 2026-12-09)

Report: `artifacts/call_study/v1/report-v2book-h26-aeb90c71ee78.json`. 2,661 calls: 932 long, 781 short.

**Primary, 20-day hold: PASS.**
- Gross 9.7%, hedged 5.7%, costs 1.5% (27% of hedged gross), **net +4.1%, Sharpe 1.09**, realized beta 0.04, max drawdown −4.6%.
- With double costs: net +2.8%. With every entry next day: net +2.5%.
- The frozen v2 signal beat the in-sample v3 (ADR 0074, +2.3%). The v3 refit added nothing.

**Secondary, 60-day hold: worse.**
- Net +4.3%, but Sharpe 0.47, realized beta 0.16 and max drawdown −15%. The beta hedge from 2025-12 decays over a longer hold. The extra gross is mostly market exposure.
- Costs did not fall: overlapping positions mean more names are held at once.
- Keep the 20-day hold.

**Decision:** ADR 0075 should use the frozen v2 signal and ADR 0070 thresholds instead of v3. This change is recorded now, before any prospective call exists.
