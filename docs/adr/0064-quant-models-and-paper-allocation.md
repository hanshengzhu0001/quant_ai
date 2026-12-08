# ADR 0064 — Quant models, portfolio allocation and a prospective paper book

Accepted 2026-12-06. Effective for new research. Supersedes paper reproduction as the project objective. Historical experiments retain their original protocols.

## Decision

Build a portfolio of separately testable quantitative models. Each model publishes a dated exposure target. A manager allocates capital across model IDs. The portfolio combines the targets before calculating a single net trade per instrument. A deterministic execution layer owns the cash, share quantities and costs. The engineering question is whether this chain works. The investment question is whether changing model weights adds net value at comparable exposure and risk.

The prior event study motivates this split. Over 204 matched development windows the direct-utility learner earned 0.399% and fixed 50% exposure earned 3.665%. Their use of capital differed. That result justifies testing model selection separately from market exposure. It does not determine which allocation will work on new dates. [Prior decision and cash comparison](0060-profit-objective-learning-and-sft-roadmap.md)

## Research behind the design

- DeMiguel, Martín-Utrera and Uppal study conditional weights across factor portfolios and explicitly account for netting trades and transaction costs. Our first comparator fixes the weights and uses exactly the same executable models as the manager. Their factor universe and empirical results differ from this SPY pilot. [A Multifactor Perspective on Volatility-Managed Portfolios](https://doi.org/10.1111/jofi.13395)
- Research on competitive reinforcement learning assigns a global manager to multiple local trading strategies. This is a direct precedent for strategy-level allocation. Our small, repeatedly inspected history makes a simple allocation rule a better first challenger than a trained RL policy. [Strategy allocation for financial trading using competitive reinforcement learning and fuzzy logic](https://www.sciencedirect.com/science/article/pii/S1568494625012402)
- AlphaForgeBench evaluates LLM strategy design with deterministic execution. That motivates using GLM to read model diagnostics and propose a bounded allocation whose effect we can replay. Its benchmark does not demonstrate an advantage for a GLM allocator on this book. [AlphaForgeBench preprint](https://arxiv.org/abs/2602.18481)

## First executable specification

One instrument, SPY, long-only. Starting capital $10,000. Each model targets either cash or 50% SPY. Trend takes exposure when close exceeds the trailing 200-session mean. Pullback takes exposure when trailing five-session return is negative. These deliberately simple rules can disagree on the same bar. No parameters were fitted in this pilot.

At the final XNYS close of each exchange week, equal weight assigns half of the model budget to each rule. The adaptive challenger assigns 60% to the model with the higher trailing 63-session net return in its own simulated book and 40% to the other. Ties receive equal weight. Both models must have 63 sessions of active history. The managed SPY target is the weighted sum. A model weight of 60% therefore contributes at most 30% of account NAV. The remaining NAV stays in cash.

Target changes execute at the next supplied session open with 5 bp fees and 5 bp slippage on each side. Compared books share decision dates, prices and costs. Cash and weekly fixed 50% SPY measure the benefit of simply owning the market. The historical simulator uses fractional adjusted-price units, marks at the close, earns zero cash interest and leaves the last target pending when the next open is unavailable. Broker reconciliation will require raw tradable prices, actual quantities and corporate-action cash events.

## Development replay and interpretation

January 2, 2024 through November 6, 2026, using a pinned snapshot with history from January 2018. Weekly rebalances net both models' desired positions before costs. Returns below are cumulative.

| Policy | Net return | Maximum close drawdown | Mean close exposure |
|---|---:|---:|---:|
| Cash | 0.00% | 0.00% | 0.00% |
| Fixed 50% SPY | 28.41% | −9.66% | 49.77% |
| Trend alone | 22.84% | −5.11% | 45.71% |
| Pullback alone | 6.99% | −7.29% | 20.78% |
| Equal model weights | 14.84% | −5.71% | 33.25% |
| Adaptive model weights | 13.37% | −6.33% | 35.21% |

The adaptive rule trailed equal weights by 1.47 percentage points despite greater average exposure. Keep equal weights as the reference. SPY alone, one price vendor and reused years limit inference. The daily marks reflect adjusted price movements and the snapshot may contain later revisions. The forward journal therefore freezes the input bytes and each decision before the intended execution.

## AI management and paper rollout

1. **Implemented** — replay, per-model and combined books, and a local forward target journal. The journal captures a timestamped SPY snapshot and code hashes after the final weekly close and before the following exchange open. The same session cannot receive a revised decision. A missed week remains missing. The user starts each capture explicitly.
2. **Next** — reconcile forward targets against the next raw open and subsequent fills, cash, distributions and marked NAV. Link every fill to its original decision. Use broker paper credentials only when adding a broker adapter. Alpaca separates paper and live accounts, simulates fills and omits effects including market impact and dividends. Compare the broker log with our own dividend-aware cash ledger. [Alpaca paper trading](https://docs.alpaca.markets/us/docs/paper-trading)
3. **Implemented GLM shadow challenger** — the optional course-proxy command takes the two sealed model targets and their 63-session net returns. GLM may propose trend weight 40%, 50% or 60%, name the supporting metrics and flag stale inputs. Derive the complementary weight in code. The validator rejects unknown model IDs, invalid weights and late responses. Use equal weights as the recorded fallback on a model failure. Preserve the prompt, registered model alias, validated proposal, timing, input hash and fallback status. A per-week file lock and exclusive receipt protect completed calls from duplication. Turnover and drawdown features are candidates for a separately versioned packet. Only the execution layer may create future broker instructions. Proxy integration for this arm has been tested with local responses.
4. **Evaluation** — register model versions before collecting new weeks. Compare equal, adaptive and GLM decisions on every common date, including failures. Report paired net return, exposure, drawdown, turnover and cost stress. Track time in cash and risk-adjusted results. Accumulate fresh periods and report uncertainty using time blocks before considering promotion. SFT may later learn from reviewed, dated manager decisions. Outcome hindsight cannot serve as a manager rationale.

## Migration

The root README and PLAN now describe this model-management project. Historical notebooks, old plans, the reproduction paper and recovery ZIPs were archived with original-path SHA-256 records. Notebook 25, 26 and 44 stay accessible for accounting regressions and prior results. Source snapshots, trained artifacts, vendored upstream, notebooks with saved outputs and prior ADRs remain available for audit. Run historical workflows from the repository root and consult the relocation map for retired entry points. [Migration inventory](../../archive/tradingagents/relocations.json)

## Follow-up on 2026-12-06 — test the manager separately

MetaPS learns strategy selection from counterfactual rollouts and evaluates a multi-asset trading task. We tested a smaller supervised analogue, using the same four inputs available to the GLM manager. For each training week when the two targets differed, the label identifies which target earned the higher gross payoff from the next open to the next rebalance open. Only 161 non-tied observations with mature pre-2024 outcomes entered the frozen standardized logistic regression. Costs depend on previous holdings and are charged in the full portfolio replay. [MetaPS preprint](https://arxiv.org/abs/2606.22385)

On 149 development weeks (86 disagreements), net returns were 16.83% for supervised selection, 16.42% for a constant 60% trend budget, 14.84% for equal weights and 13.37% for trailing-performance allocation. Mean exposures of the first two were 35.83% and 35.74%. Drawdowns were 6.18% and 5.40%. Keep the static tilt as an additional comparator. The benchmark period has already informed research choices. Run the diagnostic via `python -B -m quant_ai.desk_router_study`.

One genuine course GLM proposal was sealed on December 6 Eastern for the December 7 open, with 40% trend budget and a combined 30% SPY target. It matched the deterministic adaptive rule on this date. Pending forward observations and fill reconciliation will measure incremental performance.

### Weekly attribution and first four-book receipt

The research target is incremental net P&L over both equal weights and a constant trend tilt at comparable exposure, subject to drawdown and cost checks. No absolute annual return hurdle has been registered. Each book starts at $10,000. The numerical classifier's training target is the higher gross open-to-open payoff of the two models on disagreement weeks. The portfolio test charges fees and slippage.

The four targets for the December 7 open were sealed together before execution: equal 25%, constant tilt 20%, numerical router 20%, GLM 30% SPY. After each weekly shadow and GLM receipt, run from the repository root:

```sh
python -B -m quant_ai.desk_attribution seal --date YYYY-MM-DD
python -B -m quant_ai.desk_attribution forward --bars PATH_TO_COMPLETED_SPY_BARS.csv
python -B -m quant_ai.desk_attribution history
```

Forward uses raw SPY OHLC, complete exchange sessions, explicit Dividends, Stock Splits and Capital Gains fields, and dated four-book receipts. Fill estimates use next open plus simulated slippage and fees. Scoring stops for unresolved corporate actions. A last decision without an opening bar is pending. This is a manual local paper book; broker fill reconciliation is still open.

Historical attribution uses the original adjusted units. Each interval owns the entry fill costs and the holding P&L up to the next rebalance open before trading; the last open position is marked at the snapshot close. Per-week dollar differences sum to the account-level P&L difference including capital carried from prior weeks. On the reused 149-week study the router changed the executed target on 11 weeks versus constant tilt. Those windows added $43.94 net relative to tilt, falling to $40.25 across the entire replay. Across all 86 underlying-model disagreement weeks the corresponding contribution was $43.49. The largest absolute weekly difference was a loss of $120.04 relative to tilt for the March 28, 2025 decision. The report contains signed share differences and costs for each pair. Historical GLM weights are unavailable. Its scored history starts with actual forward receipts.

### Forward cash reconciliation

The manual `desk_attribution forward` command fetches raw US SPY bars through the latest completed XNYS close and checks distribution dates and amounts against the US issuer historical workbook, filtering ticker SPY and CUSIP 78462F103. Inputs are content-addressed. For offline replay pass the saved CSV and workbook. Weekly targets execute with the same fee and slippage assumptions as the historical control. Balances use raw fractional shares. Pre-trade opening NAV includes dividend receivables. Cash entitlement belongs to shares held entering the ex-date and remains outstanding after a sale until payment. Payments are available on the payable session in this simulator. Split events, capital gains, unsupported payment calendars and conflicting distribution data stop scoring for reconciliation. [State Street US distributions](https://www.ssga.com/us/en/individual/resources/documents/etf-dividend-distributions)

Reports under `forward_cash_v2` retain daily account balances and corporate events, verify source receipt hashes, and list weekly decisions missed after the execution deadline. With a missing decision, shares carry forward until the next recorded target. The next report checks posted daily ledgers and decision hashes against an earlier receipt before publication. Prior v1 reports remain available.

In a historical accounting drill two portfolios entered September 14 and exited September 21. The issuer's September 18 dividend of $1.888834 per share accrued $6.221456 and $7.465747 respectively. Both amounts became cash on October 30. Cash reconciliation errors were below $0.000001. The December forward book has its own records; it awaits the first actual execution-session bar.

### Daily forward comparison, December 7

After each completed XNYS session the local scoring job can refresh the existing four-book ledger and check each account’s daily net P&L. The identity is prior-close to pretrade-open NAV change (including ex-date entitlement), plus post-trade shares times close minus open, less fees and slippage. The report includes these components and their paired GLM-minus-router differences by session. A missing weekly seal remains visible in the cash receipt. Scoring can catch up on observed days and does not create retroactive targets.

At the first sealed targets the extra SPY exposure is $1,000 in GLM. From all cash and fractional shares, extra first-entry slippage is $0.50 and the additional commission is $0.50025. The first-day relative P&L is therefore $1,000 times the raw open-to-close return minus $1.00025, before rounding. This equation applies only to this paired first entry. The opening-session daily bar and subsequent observed results are stored separately from test fixtures.

The macOS login LaunchAgent schedules scoring only; weekly allocation, language-model requests and brokerage remain separate. Weekday runs at 16:20, 17:20 and 19:20 local time allow two retries for delayed data. A manual run uses the same command and archive. The first background invocation verified the current pre-open state.
