# ADR 0073 — Does the call signal add to the factor model? And a repaired standalone call book

Status: registered 2026-12-09, before any first-half-2025 call was read for this purpose.

## Why

ADR 0071 showed an out-of-sample call signal that could not pay its own costs as a standalone book. ADR 0072 built the factor base, which passes validation. Following Gu, Kelly and Xiu (2020) and Chen, Kelly and Xiu, the fair test of an AI signal is whether it adds to a strong base model. A second test checks whether repairing the three faults diagnosed in ADR 0071 makes the standalone book viable.

## Sample

- **Calls:** reaction days 2025-01-02..2025-06-30, built by the same pipeline (`call_reader_v3 build --sample h1_25`). Returns come from CRSP daily (including delisting returns), and membership is at the prior month-end.
- **Exclusions:** every call already read in any form (the ADR 0069 memory sample and all v1 reads).
- **Reader and score:** the v2 reader with the v3 composite, using the frozen reference and thresholds of ADR 0071, unchanged.
- **Memory:** the 2025 H1 memory reads gave a composite IC of 0.005 on 124 calls. As in ADR 0071, a composite IC above 0.15 voids the sample.

## Test A: incremental to the factor model (primary)

- **Controls:** the ADR 0072 equal-weight, industry-neutral factor score for the stock at the month-end before d0, plus SUE and the day-0 reaction. All variables, the call composite included, are within-week percentiles.
- **Statistic:** the coefficient on the call composite in a week-clustered OLS of the winsorized 20-day target (d0+1..d0+20 versus SPY). The p-value comes from a one-sided permutation test of the partial correlation, shuffling the residualized call score within weeks (5,000 draws).
- **Pass:** p < 0.05, t ≥ 2, positive.

## Test B: repaired standalone book

Each change follows directly from the ADR 0071 diagnosis.

| ADR 0071 fault | Repair |
|---|---|
| Fixed 0.42 hedge | Daily ex-ante beta hedge: SPY × Σ w·β, with each stock's 60-month beta from the ADR 0072 panel at the prior month-end (missing beta = 1) |
| Entry one day late | Calls starting before 14:00 ET on d0, or before d0, enter at the d0 close. Later calls enter at d0 + 1. Hold 20 sessions. |
| Costs | One-way costs tiered by size: 5 bp above the NYSE median cap, 10 bp below, plus 1% a year borrow. Each name trades only at entry and exit (fixed 1/200 slots). |

- **Pass:** net cumulative return > 0, and costs < half of beta-hedged gross.
- **Reported, not decisive:** double costs; every call entering at d0 + 1.

## Reading

- **Test A** decides whether the call signal goes into the factor model as a feature. A pass permits a registered prospective paper book of the combined model. A fail means the call signal carries no information beyond SUE, reaction and the standard characteristics.
- **Test B** decides only whether the standalone book is revived for the registered Q4-2026 season. A fail closes it for good.
- **Power:** about 3,000 calls give a minimum detectable IC of about 0.05. A combined-model Sharpe comparison over six months has no power, so it is not used.
- **A difficult period:** the factor model lost money in 2025 (ADR 0072). Test A measures information added, not profit in this period.

Code: `src/quant_ai/call_overlay.py`. Tests: `tests/test_call_overlay.py`.

## Result (evaluated once, 2026-12-09)

Report: `artifacts/call_study/v1/report-overlay-h1_25-63a25494d775.json`. 3,035 calls read (41 retried after errors); 99% entered at the d0 close.

**Memory check:** pooled composite IC 0.124 and mean within-week IC 0.148, both below the 0.15 void line, but only just. Month by month the IC was 0.17, 0.07, 0.30, 0.25, 0.14 and −0.15 (Jan–Jun). The sample is not voided. Still, the signal is more than double the H2-2025 holdout (0.064), so this result should be read as an upper bound.

**Test A (incremental over the factor model): PASS.** With factor_score, SUE and reaction as controls: coefficient 4.46%, t 5.20, partial IC 0.133, permutation p 0.0002, n 3,003. The factor score itself had IC 0.049 and t 0.91 in this sample. Adding the factor model barely changes the call coefficient (4.42% with reaction only), so the call signal is close to orthogonal to the factors.

**Test B (repaired standalone book): PASS.** Gross 26.4%, beta-hedged 13.3%, costs 2.06% (well under half of the hedged gross), net 11.0%, Sharpe 1.93, realized beta 0.01, max drawdown −6.8%. With double costs: net 9.4%. With every entry moved to the next day: net 5.1%.

**Next:** as registered, a pass permits a prospective paper book of the combined model. Given the weak H2-2025 result and how close the memory check came to the line, use the prospective book, not this sample, to decide on capital.
