# QuantAI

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
