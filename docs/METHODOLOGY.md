# Methodology: an LLM earnings-call signal and how it was tested

This document explains what the strategy does, how each piece of evidence was produced, and what the evidence can and cannot show. Every decision references an Architecture Decision Record (ADR) in [docs/adr](adr/README.md). Each ADR was written and committed **before** the result it describes was computed.

## 1. The idea in one paragraph

After a company reports quarterly earnings, management holds a conference call. The transcript holds tone, guidance and answers to analyst questions that are not fully captured by the headline numbers. An LLM (GLM, accessed through a course proxy) reads each transcript and returns a probability that the stock will beat the market over the next 20 trading days. We go long the most optimistic reads and short the most pessimistic ones, hedge out market exposure, pay realistic costs, and hold each position for 20 days.

## 2. Pipeline

```mermaid
flowchart LR
    A[Capital IQ transcript<br/>via WRDS] --> B[GLM reader<br/>v2 prompt, ADR 0069]
    B --> C[outperform_probability<br/>0–100]
    C --> D{Side rule<br/>ADR 0070}
    D -- "≥ 57" --> L[Long 1/200]
    D -- "≤ 53" --> S[Short 1/200]
    D -- "54–56" --> N[No trade]
    L --> E[Event book<br/>ADR 0073]
    S --> E
    P[CRSP / yfinance prices] --> E
    F[Ex-ante beta<br/>CRSP] --> H[Daily SPY hedge]
    E --> H --> G[Net P&L after<br/>5/10 bp costs + borrow]
```

| Step | Rule | Where it was fixed |
|---|---|---|
| Universe | US common stocks in CRSP at the prior month-end, with a Capital IQ earnings-call transcript | ADR 0069 |
| Reaction day (d0) | First session whose close follows the call | ADR 0069 |
| Read | GLM reads the transcript and returns JSON with `outperform_probability` and other fields | ADR 0069 |
| Side | Long if ≥ 57; short if ≤ 53. Thresholds come from the distribution of reads, not returns | ADR 0070 |
| Entry | d0 close if the call ended before the prior close or before 14:00 ET on d0, otherwise next close (99% enter at d0) | ADR 0073 |
| Size | Fixed 1/200 of capital per event, no rebalancing; weights drift with prices | ADR 0073 |
| Exit | Close of the 20th trading day after entry | ADR 0069 |
| Hedge | Each day, short SPY against the book's ex-ante beta (CRSP, last month before the event) | ADR 0073 |
| Costs | 5 bp per side for large caps, 10 bp otherwise, 1%/yr borrow on shorts. Stress cases use 2× costs and next-day entry | ADR 0073 |

Code: [`call_study_v2.py`](../src/quant_ai/call_study_v2.py) (events, reads, signal tests) and [`call_overlay.py`](../src/quant_ai/call_overlay.py) (`event_book`, `evaluate_v2_book`). The frozen parameters are in [`configs/best_call_strategy_v1.json`](../configs/best_call_strategy_v1.json).

## 3. How the evidence was protected

There are two ways a backtest like this fools you. We built a defence against each.

**(a) The LLM may remember what happened.** GLM was trained on web text. For calls before its training cutoff, it may "know" how the stock moved afterwards.
- A memory probe was run first (ADR 0069): 400 old calls from 2024–2025. On these, the signal looked too good (IC 0.147).
- Every later test that uses 2025 calls is marked amber in the charts and carries a void rule: a composite IC above 0.15 voids the sample.
- The cleanest evidence comes from 2026 calls, which postdate the model.

**(b) We may fit the strategy to the data we test on.**
- Each sample was assigned one role before it was looked at: development, holdout or memory probe.
- Each holdout was evaluated once, by a command written into its ADR beforehand.
- When we later changed something, we moved to a new, unseen sample, and failures were recorded as failures.

![Sample timeline](img/method_timeline.png)

## 4. Statistics used

- **Rank IC:** the Spearman correlation between the read and the 20-day return relative to SPY, computed within each calendar week and then averaged. Comparing only calls from the same week removes market-wide moves.
- **Permutation test:** shuffle the reads within each week 5,000 times. The p-value is the share of shuffles that beat the real IC.
- **Partial test (ADR 0073):** a regression of the 20-day return on the within-week rank of the read. Controls are standardised unexpected earnings (SUE, from I/B/E/S), the d0 price reaction, and the score of an 11-factor stock model (momentum, short-term reversal, size, volatility, beta, book-to-market, operating profitability, investment, gross profitability, SUE, analyst revisions; ADR 0072). Standard errors are clustered by week.
  - This asks whether the call adds information beyond what a standard quant model already knows. It follows the approach of Gu, Kelly and Xiu (2020).
- **Power:** with n events the smallest IC we can reliably detect is about 2.8/√n. For example, 0.06 needs about 2,000 calls.

## 5. Results

![Signal strength by test](img/method_ic.png)

| Test | Calls | Clean? | Result |
|---|---|---|---|
| 2026 Jan–Mar development (v2) | 1,390 | used for development | IC 0.049, t 1.75 |
| **2026 Apr–Aug holdout (v2), ADR 0069** | 2,663 | **yes** | **IC 0.080, t 3.43, p 0.0002** |
| 2026 Q3 (v2), ADR 0070 | 1,300 | yes, but no SUE and a short window | IC 0.004, **fail** |
| 2025 H2 (v3), ADR 0071 | 2,947 | may carry memory | IC 0.064, t 3.31 |
| 2025 H1 (v3), beyond the factor model, ADR 0073 | 3,003 | may carry memory (IC 0.148 vs void line 0.15) | partial IC 0.133, t 5.20 |

The signal is nearly orthogonal to standard factors: adding the 11-factor score as a control changes the call coefficient by about 1%.

### Turning the signal into returns

The first two book designs lost money. One was a daily re-equal-weighted book (ADR 0070). The other added a beta hedge fixed at the sample average (ADR 0071). Both lost because of rebalancing costs and a poor hedge. The repaired event book (ADR 0073) fixes slots, hedges each day at ex-ante beta, and enters at the d0 close.

On 2026 Apr–Aug, the frozen v2 signal through the repaired book gives (ADR 0076):

![Cumulative return](img/best_call_book_2026.png)

![Return decomposition](img/method_waterfall.png)

| Case | Net return | Sharpe |
|---|---|---|
| Base (5/10 bp) | +4.1% | 1.09 |
| Double costs | +2.8% | 0.77 |
| Every entry the next day | +2.5% | 0.70 |
| 60-day hold (rejected) | +4.3% | 0.47 (drawdown −15%) |

![Returns by side](img/method_sides.png)

The P&L per trade looks one-sided: shorts earned and longs lost after the hedge. That is because in this window almost every stock lagged SPY, which rose 11.7% on a few mega-caps. The signal is the **ordering**:
- long calls lagged SPY by 0.7%;
- calls with no trade lagged by 1.8%;
- short calls lagged by 2.7%.

## 6. What failed and what we learned

| What | Outcome | Lesson |
|---|---|---|
| Q3 book, daily rebalancing (ADR 0070) | net −5.8% | Rebalancing cost exceeds the edge; trade each event once |
| v3 composite of four read fields (ADR 0071, 0074) | signal passed, book −3.1%; on 2026 no better than v2 | Extra fitting did not help out of sample |
| 2026 Q3 signal | IC 0.004 | Post-hoc: one bad month (Oct −0.17, Nov +0.18) and large caps reversed. A short window cannot average this out (ADR 0070 addendum) |
| 60-day hold | Sharpe 0.47 | A stale beta hedge leaks market risk over longer holds |
| 11-factor model alone (ADR 0072) | 2015–24 net 11.7%/yr, CAPM alpha 8.8% (t 2.5); 2025 −9.6% | A solid base, but in a bad year for factors |

## 7. Limitations

- **Short clean window.** The only fully clean book test spans 113 trading days, and much of its gain came in late May.
- **Survivorship.** 2026 prices come from yfinance, using tickers as of 2025-12. Names that delisted in 2026 are missing.
- **Stale inputs.** CRSP and Compustat end at 2025-12, so 2026 betas and factor scores are 3–8 months old.
- **The Q3 failure** is unexplained beyond post-hoc diagnosis.
- **Costs are modelled, not measured.** There is no fill data yet.
- **Transcripts reach WRDS about one month late,** which delays live use.

## 8. What decides capital

A prospective paper book (ADR 0075) runs on calls from 2026-12-01 to 2027-03-31. None of these existed when the design was frozen. It is evaluated once, with `python -m quant_ai.call_overlay evaluate-v2 --sample live`. Passing requires both:
- a signal t ≥ 2 after factor, SUE and reaction controls;
- positive net return, costs under half of hedged gross, and positive net with double costs.

## 9. Reproducing

```sh
pip install -e '.[research]'
python -m quant_ai.call_reader_v3 build --sample h26     # events + prices (needs WRDS)
python -m quant_ai.call_study_v2 score --sample holdout   # GLM reads (needs COURSE_API_KEY)
python -m quant_ai.call_overlay evaluate-v2 --sample h26  # signal test + book
```

WRDS data (Capital IQ, CRSP, Compustat, I/B/E/S) is licensed and not included in this repository.
