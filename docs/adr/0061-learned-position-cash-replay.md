# ADR 0061 — Execute sealed learned position sizes on a supported cash ledger

Date: 2026-11-14. Status: implemented and executed; learned policy not promoted.

## Scope and accounting

Replay ADR0060's sealed cash/25%/50% decisions without changing model weights, thresholds, exposures or company choices. Extend `simulate_cash` with optional per-order `target_fraction`: it is an all-in fraction of sleeve NAV including entry fee/slippage, capped by available cash. Existing orders without this field retain their previous sizing behavior. Reject nonfinite/out-of-range fractions and nonzero CASH allocations. No borrowing or shorting is permitted.

Entry quantity is `fraction * NAV / (open * (1+slippage) * (1+fee))`, subject to cash availability. Exit is at seventh-session close after exit slippage and fee. Held dividends become receivables on ex-date and cash on the verified pay date, including payment after position exit. Explicit budget sizing matches the offline learner's round-trip payoff on the no-action constant-price control.

This is eight fixed $1,250 issuer sleeves, $10,000 total. Idle capital is not reallocated across issuers. The same event windows are reserved for cash and invested policies. The one-session-delay stress shifts entry and exit together, retaining seven sessions. Reserve that extra session before choosing nonoverlapping windows, so all scenarios remain matched. There is no outcome-based event selection.

## Coverage boundary

There are 218 learned event decisions but raw cash price/action support covers only eight of the twenty issuers and a verified-action period beginning 2025-07-01. Retain 32 events. Exclusion reasons are explicitly reported: 138 events lack a supported raw-price issuer and 124 precede the supported action period; these reasons overlap. Do not sum them as separate event counts. The complete coverage file accounts for all 218 events.

Preflight checks price/source hashes, next-session/seven-session clocks, raw share-basis support, absence of later splits requiring reconstruction, and dividend amounts/payment schedules across both base and delayed windows. Split-normalized Yahoo prices are not treated as historical raw shares across unsupported splits. Unsupported rows are excluded and counted, not backfilled with adjusted-price accounting. This subset is not representative proof for all twenty companies.

## Actual portfolio results

| Scenario | Learned policy | Cash | Fixed25% | Fixed50% |
|---|---:|---:|---:|---:|
| Base: fee5bps + slippage5bps, each side | -0.4868% | 0% | +0.2146% | +0.4356% |
| Double costs | -0.5167% | 0% | +0.0143% | +0.0346% |
| One-session delay | -0.1941% | 0% | +1.5379% | +3.0932% |

Learned policy makes four complete round trips (eight fills). Base maximum daily-close drawdown is -0.4868%, versus -1.2106% for fixed25% and -2.4208% for fixed50%. Lower exposure and fewer fills do not establish risk-adjusted superiority. Cash identities reconcile within 1e-6 in every sleeve/scenario. There is no reliable sample size for a profitability or Sharpe claim.

The earlier average positive overlapping-event payoff did not imply a profitable account. The cash-supported subset has a different population and capital accounting; the difference is not evidence of a newly discovered cost bug. Preserve both diagnostics with their respective boundaries.

## Deliverables and decision

Canonical run: `artifacts/event_training/learned_policy_cash_replay_complete_20261114`. Save per-sleeve daily cash/shares/receivables/NAV, orders, trade quantities and prices, corporate actions, aggregate NAV, costs/delay scenarios, coverage and recursive hashes. The earlier aggregate-only receipt remains intact. Resume incomplete output only with unchanged input hashes; completed output is verified and reused.

Tests cover all-in quantity arithmetic, policy-payoff parity without actions, invalid fractions, legacy cash behavior, dividend entitlement/payment, identical evaluation windows across policies, summed sleeve NAV and cash identities. Notebook44 opens saved results without rerunning training or replay.

Independent validation remains **not completed**: the supported events have already been used in development. Do not designate them as a new test. The policy fails this execution screen and is not a validated SFT teacher. Extraction SFT and later distillation/RL remain in ADR0060's roadmap; no GPU/API training is launched. Before expanding the claim to all218 events, acquire and verify missing as-traded/action coverage rather than silently shrinking the denominator.

## Independent arithmetic follow-up — 2026-11-14

User requested a data check because the learned net return was negative. `policy_trade_audit.py` independently recomputes quantities and cash P&L without invoking the ledger or reward helper. It verifies all32 selected next-session/seven-session clocks against XNYS, decision-before-entry timestamps, sealed exposures and quarterly maturity boundaries.

The four actual trades produce JPM Oct2025 -$25.3731, JPM Jan2026 -$11.0014, WMT Feb2026 +$9.7715 and WMT May2026 -$22.0774. Total -$48.6804 / $10,000 = -0.4868%, matching the ledger. Three underlying seven-session price returns are negative. No dividend or split falls inside these four windows. Raw-price returns differ from their saved adjusted-return labels by at most about 1.24e-7 in decimal return, consistent with numerical/snapshot rounding here rather than a sign or horizon reversal.

Receipt: `artifacts/event_training/policy_trade_audit_20261114/report.json`. This passes the targeted accounting/clock/label checks; it does **not** certify the entire dataset, verify every price against an independent second vendor, close the186-event coverage gap, or establish historical point-in-time certification. Negative out-of-sample/development P&L is not itself a data-error test, and no rule requires a learned policy to beat cash.
