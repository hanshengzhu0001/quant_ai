# ADR 0072 — Multi-factor stock model with risk control and costs

Status: registered 2026-12-09, before the model was first run.

## Why

ADR 0071 found an out-of-sample LLM call signal (rank IC 0.064, t 3.31) that could not pay its own trading costs. Every AI signal so far has been tested standalone. The project has no factor library, no combination model, no risk model and no cost model, which the literature treats as the base any new signal must add to (Gu, Kelly and Xiu 2020; Chen, Kelly and Xiu, "Expected Returns and Large Language Models"; Novy-Marx and Velikov 2016). This ADR builds that base. The next ADR tests whether the call signal adds to it.

## Specification

**Universe.** As in ADR 0067: CRSP common stocks with price ≥ $5 and market cap ≥ the NYSE 20th percentile, monthly. Months run from 2000-01 to 2025-12.

**Features.** Each is ranked within the month among members and centred; a missing value is set to 0.

| Group | Features |
|---|---|
| CRSP | momentum, 12-2 months (`mom`); one-month reversal (`strev`); log size (`size`); 12-month volatility (`vol`); 60-month market beta (`beta`) |
| Compustat annual, with a six-month reporting lag | book-to-market (`bm`); operating profitability (`op`); asset growth (`inv`); gross profitability (`gp`) |
| I/B/E/S | earnings surprise from the latest quarter announced within two months, scaled by price (`sue`); three-month change in the FY1 median estimate, scaled by price (`rev`) |

**Models.**

- **Equal weight:** the features combined with literature signs.
- **Ridge:** a ridge regression (alpha 10) on the next-month return rank, refit each January on all earlier months, with at least 60 months of training.

The score is made industry-neutral by subtracting the mean within each 2-digit SIC industry.

**Book.**

- **Banded deciles:** a stock enters the long leg at the top 10% and stays until it leaves the top 20%; the short leg mirrors this. Each leg is equal-weighted and the book is dollar-neutral.
- **Beta hedge:** the market is hedged at the book's ex-ante beta, using 60-month betas known at formation. The market is the cap-weighted universe return.
- **Costs:** 5 bp one-way above the NYSE median cap and 10 bp below it, charged on turnover measured against drifted weights.

## Registered rule

- **Model choice:** made on the development period 2000–2014 only, by net Sharpe.
- **Validation:** 2015–2024. The chosen model passes if the net (hedged, after costs) Newey-West t ≥ 2.
- **2025:** reported, not decisive. Its first half overlaps the call holdout of the next ADR.
- **Prior risk:** ADR 0067 found single CRSP signals dead after 2015, so the validation test is hard, and a fail there is a real result.

## If it fails

The call signal is still tested against this model as a control in the next ADR. The question there is whether the LLM signal adds information, which does not need the base model to be profitable on its own.

Code: `src/quant_ai/factor_inputs.py`, `src/quant_ai/factor_model.py`. Tests: `tests/test_factor_model.py`.

## Result, 2026-12-09

**Verdict: pass.** Development chose equal weight (net Sharpe 0.93 vs 0.62 for ridge), and it passes validation 2015–2024 with net Newey-West t = 3.38.

| Equal weight | Development 2000–14 | Validation 2015–24 | 2025 (11 months, not decisive) |
|---|---|---|---|
| Mean monthly rank IC (t) | 0.026 (3.7) | 0.015 (1.9) | −0.025 (−0.7) |
| Gross, dollar-neutral, % a year | 10.1 | 3.2 | −20.9 |
| After beta hedge | 13.7 | 12.8 | −8.4 |
| Costs | 1.3 | 1.2 | 1.1 |
| **Net, % a year (NW t)** | **12.5 (3.45)** | **11.7 (3.38)** | −9.6 (−1.23) |
| Net Sharpe | 0.93 | 1.01 | −0.63 |
| **Net CAPM alpha, % a year (t); beta** | 10.9 (3.05); 0.27 | **8.8 (2.50); 0.20** | −6.5 (−1.07); −0.20 |

The ridge model's validation net was 8.4% a year (t 2.18), with a CAPM alpha of 9.2% (t 2.43).

### Reading

- **The hedge is a large part of the raw net number.** The dollar-neutral book is short beta, because the long leg holds low-volatility and low-beta stocks. The ex-ante hedge therefore adds market exposure, and it overshoots: realized beta is 0.20. Net of the market, the CAPM alpha of 8.8% a year (t 2.50) is the fair number.
- **Unlike the single signals of ADR 0067, the combination survives after 2015.** Diversifying across eleven characteristics, with banding and industry neutrality, beats any one signal.
- **2025 is a large loss.** Its first half is the period of the call holdout in ADR 0073.
- **Coverage:** CRSP features 84–100%, Compustat about 72–75%, I/B/E/S 66–76%.
- **The alpha is not adjusted for Fama-French factors.** The model is built from those characteristics, so its alpha is largely the factor premia themselves.

Report: `artifacts/factor_model/v1/report-0892d603d0a3.json`.
