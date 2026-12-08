# ADR 0066 — Quick cross-sectional validation on a broad ETF universe

Accepted 2026-12-08. This follows ADR 0065, which retired the GLM arm. The point is to add breadth, not to keep reweighting two rules on one instrument.

## Design (fixed before download)

The universe is 49 ETFs, all listed before 2007, chosen by asset class:
- US size and sector funds;
- 23 country funds;
- rates and credit funds;
- commodities and real estate funds.

This limits survivorship bias compared with today's stock constituents. Four textbook signals are used without tuning: 12-1 month momentum, 1-week reversal, 63-day low volatility and price relative to its 200-day mean. Each week's last close ranks the universe. Returns run from the next open to the following week's next open, on total-return-adjusted prices. The portfolio is top tercile minus bottom tercile. Costs are 10 bp per side on each leg's turnover. Two registered periods, 2008–2016 and 2017–2026, are each scored with a circular 8-week block bootstrap. Snapshot: `artifacts/xs_study/etf_v1/inputs/f0b7d8ee….csv`. Report: `report-c214a872f0567e62.json`.

## Result

| Signal | Period | Rank IC (t) | Net top-minus-bottom, %/yr (95% CI) | Weekly turnover |
|---|---|---:|---:|---:|
| Momentum 12-1 | 2008–16 | +0.023 (1.32) | −0.1 (−10.2, +9.3) | 0.37 |
| | 2017–26 | +0.023 (1.61) | −0.1 (−7.3, +7.1) | 0.38 |
| Reversal 1w | 2008–16 | +0.019 (1.23) | −5.1 (−11.8, +2.0) | 2.64 |
| | 2017–26 | +0.014 (1.08) | −9.4 (−15.9, −2.9) | 2.59 |
| Low vol 63d | 2008–16 | −0.004 (−0.22) | +0.4 (−10.1, +11.1) | 0.19 |
| | 2017–26 | −0.031 (−2.00) | −7.2 (−14.5, +0.5) | 0.23 |
| Trend 200d | 2008–16 | −0.001 (−0.03) | −3.2 (−12.4, +5.5) | 0.48 |
| | 2017–26 | +0.002 (0.11) | −4.3 (−10.9, +2.4) | 0.49 |

No signal earns a positive net spread in both periods. Momentum has the only stable positive IC, about 0.02 in both periods, but individually insignificant. Its gross spread is about 2%/yr, and costs consume it. Reversal has a positive gross IC, but its turnover (about 2.6 per week) more than offsets it. With 49 highly correlated ETFs, breadth is too small to separate an IC of 0.02 from noise within a decade.

## Consequence

Asset-class ETF rotation with simple signals is not a promising main line. A test with real breadth needs a single-stock universe with point-in-time membership and delisting returns, for example CRSP via WRDS. It also needs monthly rebalancing to control costs. Using today's constituents would bias the result upward and is not acceptable.

`python -B -m quant_ai.xs_study fetch` / `evaluate`.
