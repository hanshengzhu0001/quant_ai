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
