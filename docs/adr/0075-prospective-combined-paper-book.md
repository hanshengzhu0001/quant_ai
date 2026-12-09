# ADR 0075: Prospective paper book for the call signal (the capital decision)

Status: registered 2026-12-09. No call in the window existed when this was written.

## Why

ADRs 0069–0074 show the call signal is real across three samples. They cannot rule out GLM memory, and every 2026 sample is now used. Only calls made after this date are clean, so this test alone decides whether to put capital behind the signal.

## Design (frozen; no parameter changes during the window)

- **Window:** calls with d0 from 2026-12-01 to 2027-03-31. This covers the full Q4 earnings season.
- **Pipeline:** `scripts/live_update.sh` refreshes events (WRDS and yfinance) and reads new calls with the unchanged v2 prompt.
  - It runs at least weekly.
  - It never prints returns, IC or P&L.
- **Signal and book:** frozen v2 `outperform_probability` with ADR 0070 thresholds (changed by ADR 0076 before any window call existed; was v3); `call_overlay.event_book` with 200 slots, the ex-ante beta hedge, d0-close entry and tiered costs. All of this is identical to ADRs 0073 and 0074.
- **Factor score:** the last stored CRSP month. Refresh it once the 2026 CRSP and Compustat annual update lands, before evaluation, without looking at returns.
- **Evaluation:** once, after the last event's 20-day target is complete (about early May 2027): `python -m quant_ai.call_overlay evaluate-v2 --sample live` (`evaluate_v2_book`: v2 signal test with factor, SUE and reaction controls, plus the 20-day book and its stress cases; switched from the v3 `evaluate` on 2026-12-09, before any window call existed).
- **Power:** at IC 0.064, about 1,900 events are needed. A full season gives about 3,000.

## Pass (both required)

1. **Signal:** partial test with factor, SUE and reaction controls; p < 0.05 and t ≥ 2, positive.
2. **Book:** net > 0, costs < half of hedged gross, and net > 0 with double costs.

## Decision

- **Pass:** a small live allocation may be proposed in a new ADR.
- **Fail:** the call line stops; the factor model (ADR 0072) continues on its own.
- **If fewer than 1,500 events are read by 2027-04-15:** extend the window once, to 2027-06-30, and record the extension before any evaluation.
