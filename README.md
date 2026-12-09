# QuantAI

## Headline result: an LLM earnings-call signal

**Current best strategy** (frozen 2026-12-09, tag `best-call-strategy-v1`, [config](configs/best_call_strategy_v1.json)):
- GLM reads each earnings-call transcript and gives an `outperform_probability`.
- Long if it is at least 57, short if it is at most 53.
- Each call gets a fixed 1/200 slot and is held 20 trading days.
- Entry is at the reaction-day close when the call timing allows.
- The book is hedged daily to its ex-ante beta with SPY.
- Costs are 5 bp per side for large caps and 10 bp for others, plus 1%/yr borrow.

![Cumulative return](docs/img/best_call_book_2026.png)

| Test (pre-registered, evaluated once) | Calls | Result |
|---|---|---|
| Signal, 2026 Apr–Aug ([ADR 0069](docs/adr/0069-call-reader-v2-clean-development.md)) | 2,663 | IC 0.080, t 3.43, p 0.0002 |
| Signal, 2025 H2 ([ADR 0071](docs/adr/0071-call-reader-v3-stable-composite.md)) | 2,947 | IC 0.064, t 3.31 |
| Signal beyond an 11-factor model, 2025 H1 ([ADR 0073](docs/adr/0073-call-signal-incremental-to-factor-model.md)) | 3,003 | partial IC 0.133, t 5.20 |
| **Book, 2026 Apr–Aug ([ADR 0076](docs/adr/0076-v2-signal-repaired-book-2026.md))** | 2,661 | **net +4.1%, Sharpe 1.09**; double costs +2.8%; next-day entry +2.5% |
| Signal, 2026 Q3 ([ADR 0070](docs/adr/0070-q3-paper-long-short-book.md)) | 1,300 | IC 0.002, fail (post-hoc: one bad month, large caps, short window) |

**How to read this:**
- The signal is positive in four of five out-of-sample tests, and it is nearly orthogonal to standard factors (momentum, value, quality, size, SUE and others).
- Turning it into money is the hard part. Earlier books lost their edge to rebalancing costs and a poor hedge. The repaired event book stays positive under stress, but the margin is thin, and most of its gain came in one stretch (late May).
- All 2026 data has now been used for research. So the capital decision rests on a prospective paper book over calls from 2026-12-01 to 2027-03-31 ([ADR 0075](docs/adr/0075-prospective-combined-paper-book.md)), evaluated once around May 2027.

**Caveats:**
- 2026 prices come from yfinance, mapped from 2025-12 tickers, so there is some survivorship bias.
- Beta and factor scores use the last CRSP month (2025-12).
- 2025 tests may carry LLM memory. ADR 0073 came within 0.002 of its void line.

Reproduce: `python -m quant_ai.call_overlay evaluate-v2 --sample h26`. This needs the WRDS-derived artifacts, which are not in the repository. How the strategy works and how each result was protected, with charts: [docs/METHODOLOGY.md](docs/METHODOLOGY.md). Full decision history: [docs/adr](docs/adr/README.md).

## Model desk (earlier line)

QuantAI tests whether a manager can improve a portfolio of quantitative trading models. The first book combines a SPY trend model and a short-term pullback model. A fixed equal-weight portfolio and an adaptive allocator share the same signals, long-only exposure limit and next-open execution.

## Run from the repository root

With the project's research environment active, replay the catalogued SPY snapshot on CPU.

```sh
python -B -m quant_ai.model_desk replay
```

For a fresh weekly paper target, run after the last XNYS close of the week and before the following open.

```sh
python -B -m quant_ai.model_desk shadow
```

Shadow fetches daily SPY bars and saves the input and timestamped targets under `artifacts/model_desk/spy-model-desk-v1/`. A local CSV can be supplied with `--spy-csv PATH`. It must contain complete XNYS sessions since 2018-01-02 and columns `Ticker` (SPY), `Date`, `Open`, `High`, `Low`, `Close`, and `Adj Close`. Replay defaults to the local research catalog. For a fresh checkout install `pip install -e '.[research]'` and supply your SPY CSV for replay. Shadow is a local target journal. The former GLM shadow challenger was retired by ADR 0065: offline replay showed it matched the deterministic adaptive rule on 95% of holdout weeks. The fourth paper book is now adaptive, and no GLM call is part of the weekly procedure. For audit only, the GLM challenger can still read that sealed snapshot and propose model weights. With the course credential supplied locally in `COURSE_API_KEY`, invoke it once inside the same close-to-open window, substituting the dated receipt.

```sh
python -B -m quant_ai.desk_manager artifacts/model_desk/spy-model-desk-v1/shadow/YYYY-MM-DD.json
```

To evaluate the GLM allocation policy on all historical disagreement packets instead of waiting for forward weeks (ADR 0065): `python -B -m quant_ai.desk_glm_policy plan`, then `collect` (needs `COURSE_API_KEY`, resumable), then `evaluate`. The daily close report also splits GLM-minus-router P&L into static exposure and timing.

Only the four model statistics are sent to the course proxy. An invalid response falls back to equal weights. Broker fill reconciliation is the next milestone.

The development replay earned 14.84% after costs with equal weights and 13.37% with the adaptive rule from January 2024 to November 6, 2026. Mean market exposures were 33.25% and 35.21%. See the full comparisons, assumptions and paper protocol in [ADR 0064](docs/adr/0064-quant-models-and-paper-allocation.md).

[Roadmap](PLAN.md) · [Notebook guide](notebooks/README.md) · [Decision records](docs/adr/README.md) · [Historical file inventory](archive/tradingagents/relocations.json)

After sealing the weekly model and GLM receipts, use `python -B -m quant_ai.desk_attribution seal --date YYYY-MM-DD` to freeze all four paper books before the open. Run `python -B -m quant_ai.desk_attribution forward` for raw-price simulated fills and weekly net P&L, or `python -B -m quant_ai.desk_attribution history` for the original historical diagnostic. See ADR 0064 for input and corporate-action limits.

Forward scoring downloads bars through the latest completed XNYS close and the US State Street distribution workbook. For offline replay supply both `--bars PATH.csv` and `--issuer-xlsx PATH.xlsx`. Inputs and daily cash receipts are under `artifacts/model_desk/spy-model-desk-v1/`. Weekly captures are manual. On this Mac the login LaunchAgent `edu.upenn.quant-ai.paper-close` runs the daily close comparison at 16:20, 17:20 and 19:20 local time on weekdays and on login. It reuses a completed score with matching decision hashes. The Mac must be logged in and have network access for new observations. To run on demand: `python -B -m quant_ai.desk_close`. Dated results are in `artifacts/model_desk/spy-model-desk-v1/daily_comparison/`; stdout and stderr go to `~/Library/Logs/quant-ai-paper/`. To disable the local job, boot it out with `launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/edu.upenn.quant-ai.paper-close.plist` and move its plist out of LaunchAgents.
