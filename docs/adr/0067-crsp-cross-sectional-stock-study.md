# ADR 0067 — Cross-sectional US stock study on CRSP

Accepted 2026-12-08, registered before any return was downloaded. This follows ADR 0066: 49 ETFs gave too little breadth.

## Data

`crsp.msf_v2` (CIZ monthly) through WRDS, 1963-01 to 2025-12. `mthret` includes delisting returns. Common-stock filter, the CIZ equivalent of share codes 10/11 on NYSE/AMEX/NASDAQ: `sharetype='NS'`, `securitytype='EQTY'`, `securitysubtype='COM'`, `usincflg='Y'`, `issuertype in ('ACOR','CORP')`, `primaryexch in ('N','A','Q')`, `conditionaltype in ('RW','NW')`, `tradingstatusflg='A'`. The query result is stored content-addressed under `artifacts/crsp_study/v1/inputs/`. Credentials stay in the user's `~/.pgpass`.

## Universe at each month end t

Point-in-time members only. Price at least $5. Market cap at or above the 20th percentile of NYSE stocks in that month. A valid return is required at t. No survivorship conditioning on later data.

## Signals, fixed and textbook, no tuning

- `momentum_12_2`: cumulative return over months t−11..t−1, skipping month t. At least 10 of 11 returns are required.
- `reversal_1m`: −return in month t.
- `low_vol_36`: −standard deviation of monthly returns over t−35..t. At least 24 are required.
- `size`: −log market cap at t.

## Evaluation

The target is the return in month t+1. If a member's t+1 return is missing, it counts as zero, and the count of such cases is reported.

- **Monthly rank IC.**
- **Decile 10-minus-1 portfolios**, both equal- and value-weighted. Costs are 25 bp per side on each leg's turnover. Turnover accounts for weight drift from realized returns.
- **Inference:** Newey-West t (6 lags), and the CAPM alpha of the net spread against the value-weighted universe.

Three periods are fixed now:

| Period | Role |
|---|---|
| 1965–1999 | Before or around the publication of these signals |
| 2000–2014 | Validation |
| 2015–2025 | Holdout |

Nothing is selected or tuned. All periods are reported once, by one run.

## How it will be read

A signal counts as live for this project only if both of the following hold in the holdout:
- its value-weighted net spread is positive with Newey-West t ≥ 2;
- its rank IC has the same sign as in 1965–1999.

Equal-weighted results are reported as well. They can be dominated by small, costly stocks and are not decisive.

## Result, 2026-12-08

The input is 3,486,030 rows (`artifacts/crsp_study/v1/inputs/msf_v2-0708472f2a49e352.parquet`); the report is `report-26d482d9e0cf9d23.json`. On average 1,853 stocks are eligible each month. A missing next-month return was counted as zero 5,955 times.

The table shows the value-weighted decile 10-minus-1 spread, net of 25 bp per side. NW t is the Newey-West t statistic.

| Signal | Period | Rank IC (NW t) | Net %/yr (NW t) | CAPM alpha %/yr (t) |
|---|---|---:|---:|---:|
| Momentum 12-2 | 1965–99 | +0.046 (6.4) | +13.6 (3.67) | +12.9 (3.47) |
| | 2000–14 | +0.009 (0.8) | +3.3 (0.47) | +6.7 (1.06) |
| | **2015–25** | +0.006 (0.6) | +6.3 (0.92) | +12.0 (1.82) |
| Reversal 1m | 1965–99 | +0.037 (7.0) | −8.0 (−3.01) | −10.6 |
| | **2015–25** | +0.005 (0.6) | −19.2 (−3.02) | −23.6 |
| Low vol 36m | 1965–99 | +0.029 (2.6) | −1.1 (−0.25) | +10.3 (2.73) |
| | 2000–14 | +0.026 (1.7) | +5.7 (0.70) | +14.1 (2.70) |
| | **2015–25** | +0.029 (1.9) | −5.8 (−0.77) | +8.6 (1.38) |
| Size | **2015–25** | −0.027 (−2.8) | −9.2 (−2.10) | −12.8 (−3.14) |

**Under the registered rule no signal is live.** None has a holdout net spread with t ≥ 2.

- **Momentum** reproduces its classic pre-2000 result, then weakens. In the holdout its net spread has t = 0.92, though its CAPM alpha is +12%/yr (t = 1.82).
- **Reversal** has a positive gross IC, but at about 3.7 turnover per month costs dominate everywhere.
- **Low volatility** has a stable positive IC in all three periods and positive CAPM alpha. Its raw spread is negative because the low-minus-high book is short market beta. A beta-neutral construction could make it useful, but that would be a new registered test, not a rescue of this one.
- **Size** reversed in 2015–2025.

These four textbook signals are largely arbitraged away in large and mid caps after costs. That is the expected baseline. An edge, if one exists, must come from information these signals do not use, such as fundamentals, text or event data, tested on the same universe and in the same holdout.
