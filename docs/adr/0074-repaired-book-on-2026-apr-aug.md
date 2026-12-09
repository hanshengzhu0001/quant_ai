# ADR 0074: Repaired call book on 2026 Apr–Aug (supporting evidence only)

Status: registered 2026-12-09, before any book is run on this sample.

## Context

ADR 0073 passed on H1-2025, but its memory check came within 0.002 of the void line. The user asked for a quick test on 2026 calls, which GLM cannot have seen. Every 2026 sample has already been used, so this test cannot decide anything on its own:
- 2026 Apr–Aug was the ADR 0069 v2 holdout.
- The v3 features and the composite thresholds were fitted on every 2026 read up to 2026-11-30, this window included.
- So the signal is in-sample here. The new part is the ADR 0073 repaired book (fixed slots, ex-ante beta hedge, d0-close entry, tiered costs), which has never run on 2026 data.

## Design (frozen; same code as ADR 0073)

- **Events:** calls with d0 from 2026-04-01 to 2026-08-14 that already have an ok v2 read. No new reads.
- **Signal and sides:** the frozen v3 reference, `configs/call_reader_v3_reference.json`.
- **Book:** `call_overlay.event_book`, 200 slots, with the same costs and hedge.
- **Prices:** yfinance, mapped from 2025-12 CRSP tickers. Names delisted in 2026 are missing, so there is some survivorship bias.
- **Factor score and beta:** CRSP ends 2025-12, so every event uses the 2025-12 score. This is stale by 3–7 months.
- **SUE:** I/B/E/S through 2026-08-20.

## Reported, not judged

- Book net return, Sharpe, costs, and both stress cases (double costs; every entry next day).
- The partial test with factor, SUE and reaction controls. It is in-sample for the signal and is shown for completeness only.

## Reading the result

- **Net > 0, with costs under half of hedged gross:** consistent with ADR 0073. Capital still waits on the prospective paper book (ADR 0075).
- **Net ≤ 0:** a warning that the ADR 0073 book result came from H1-2025 conditions or memory.

## Result (run once, 2026-12-09)

Report: `artifacts/call_study/v1/report-overlay-h26-72f354ce24f2.json`. 2,661 read calls; 99% entered at the d0 close.

- **Book:** gross 7.2%, hedged 4.0%, costs 1.6%, **net +2.3%**, Sharpe 0.62, realized beta −0.02, max drawdown −3.9%.
  - With double costs: net +1.0%. With every entry next day: net +0.5%.
  - Costs are 41% of hedged gross, just under the 50% line. This is consistent with ADR 0073 but much weaker (H1-2025 was +11.0%, Sharpe 1.93).
- **Signal (in-sample):** partial IC 0.075, t 4.94 with factor, SUE and reaction controls. The stale 2025-12 factor score had IC 0.007 here.
- **Reading:** the repaired book stays positive on calls GLM cannot have seen, but the margin over costs is thin. A realistic expectation sits nearer this result than H1-2025. Capital waits on ADR 0075.
