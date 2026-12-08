# ADR 0060 — Keep profit as the objective; separate policy learning and evidence SFT

Date: 2026-11-14. Status: research reviewed, offline action-value baseline implemented and executed. Sequential execution integration and new SFT training remain pending.

## Objective and research as of November 2026

The project objective remains a trading system with independently supported cost-adjusted profitability. Evidence extraction is a means to that objective. Better prose, forecast MAE, in-sample learning, or an average positive overlapping-event payoff is insufficient.

Keep learning, supervised fine-tuning and possible later reinforcement learning. Use contemporary research as hypotheses rather than claiming one globally best frontier method:

- [Tauric Trading-R1](https://arxiv.org/abs/2509.11420) combines financial SFT with reinforcement learning. Its September 2025 paper and [current repository](https://github.com/TauricResearch/Trading-R1/) are reference points, not a profitability guarantee for this implementation. The terminal repository is not evidence that equivalent training weights/data or performance are available here.
- [Trade-R1, January 2026](https://arxiv.org/abs/2601.03948) proposes verification of evidence, reasoning and decision consistency to mitigate noisy-return reward hacking. It is a separate paper from Tauric's Trading-R1. Borrow the requirement to verify process correctness; a verifier is not an alpha oracle.
- [GIFT, June 2026](https://arxiv.org/abs/2606.08450) uses LLM-guided state/reward interfaces and fixes the selected interface before evaluation. Borrow that separation between development and frozen evaluation rather than allowing test-time reward or feature redesign.
- [Realistic market-impact modeling, March 2026](https://arxiv.org/abs/2603.29086) studies how execution assumptions alter learned trading behavior and relative performance. Our small-account fixed-cost screen does not implement or validate that paper's market-impact model.

These primary sources were checked on 2026-11-14. No claim is made that every paper published in November has been exhaustively surveyed or that their results transfer to this dataset.

## Executed learning baseline

Implement a full-feedback offline contextual action-value learner. Every historical window supplies the same realized stock return to calculate counterfactual cash/25%/50% allocations under fixed execution assumptions. This is supervised action-value estimation, **not** PPO, GRPO, offline sequential RL, or a reproduced Trading-R1 training pipeline.

Use the existing regular-window population, quarterly expanding training from 2021, seven-calendar-day label maturity purge, and the same 218 event evaluations. Fit train-only market preprocessing and multi-output Ridge alpha=100 to three action utilities:

`utility = round_trip_net_return - 5 * exposure^2 * pretrade_daily_variance * 7`

For stock gross return G, fee c and slippage s on each side, the adjusted-price payoff is:

`exposure * (G * (1-c)*(1-s) / ((1+c)*(1+s)) - 1)`.

This accounts for entry-cost-funded share quantity and exit costs. Reward inputs use future outcomes only as historical training targets; decision features and inference use no evaluation outcomes. Select the highest predicted utility among fixed exposures. No reward coefficient, exposure grid or model search follows the scores. Base costs: fee5bps + slippage5bps on each side; stress both at10 and20bps. No leverage or shorting.

Target changes explicitly from SPY-relative return prediction to absolute stock-versus-cash utility. SPY-relative forecasting remains the old comparator task; do not compare their MAEs as if identical objectives.

## Actual diagnostic results and limitations

Actions: cash177, 25% exposure26, 50% exposure15. Average adjusted-price payoff per event:

| Fee and slippage, each per side | Learned policy | Always25% | Always50% |
|---|---:|---:|---:|
| 5bps each | +0.0474% | +0.1626% | +0.3252% |
| 10bps each | +0.0344% | +0.1123% | +0.2246% |
| 20bps each | +0.0087% | +0.0121% | +0.0242% |

This does not establish superiority over fixed exposure. The policies have different exposure/risk; no risk-adjusted outperformance is inferred from average payoff comparisons. Events overlap across companies and time. Returns must not be compounded into a fictitious account. The screen uses adjusted prices; as-traded share amounts, dividend receivables/payments, splits, execution delay, portfolio capital competition and drawdown must still pass the existing cash ledger on this specific cohort. The current experiment does not claim that integration is complete.

Run: `artifacts/event_training/cost_aware_policy_completed_20261114`. It contains source/input hashes, quarterly training IDs, saved models with reload parity, sealed exposure decisions, cost stress and learning readiness. The earlier `_v1_` directory preserves a reporting failure caused by a NumPy integer in JSON; a serialization-only retry used unchanged modeling settings and produced the completed run.

## SFT and RL remain explicit workstreams

1. **Extraction SFT:** train structured evidence extraction only on validated source spans, numeric operands, periods, units and cutoff clocks. Split by document/company/time to avoid shared-filing leakage. Test against deterministic extraction and the untrained model. Current price labels are not extraction targets.
2. **Policy learning:** this action-value learner is the first cost-aware baseline. Next integrate its sealed positions into matched stateful execution and compare cash, fixed exposure and the unchanged market strategy. Verify all policies use the same eligible windows, capital and price basis.
3. **Policy distillation SFT:** preserve this option, but only after a teacher policy has passed independent costed validation. Targets must come from chronological teacher predictions, never hindsight-best actions. Distilled policy must match teacher decisions and preserve its costed behavior on held-out data. Distillation cannot create alpha absent in the teacher.
4. **Reasoning verification/RL:** after validated extraction and a credible policy/execution environment, compare process-verification rewards plus net risk-adjusted reward with a matched non-RL baseline. Fix state, reward and verifier before evaluation. A single realized profitable return does not verify reasoning. No RL training is authorized merely by this design.

`learning_readiness.json` preserves all four directions and blocks automatic SFT launch while validated targets, teacher quality and cohort-specific cash execution are missing. This is not removing SFT; it is preventing a repeat of decision-label class collapse without evidence that training helps the profit objective.

No GPU/API call, model-weight download, paid inference or SFT run was performed for this baseline. Notebook44 reviews saved results. Older forecasts, SFT weights and failed experiments are retained.


## 2026-12-02 — Factorized learning and matched full-universe execution

Keep old decisions and input snapshots fixed. One candidate separates predicted absolute stock return from known execution costs and the existing variance penalty. Estimate issuer mean returns shrunk toward the pooled training mean with52 pseudo-windows; fit a numeric seven-feature residual Ridge(alpha100, no intercept). Use only earlier mature regular windows in quarterly refits. Standardization fits on train. Apply the same cash/25%/50% actions, gamma5 and5bps fee/slippage each side. No tuning or new horizon is introduced. Implementation uses the [official Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) and [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html) contracts; neither implies predictive value.

On the same218 development events, absolute-return MAE is3.3385pp for the shrunken issuer prior versus3.3886pp after numeric conditioning. Conditional-minus-prior error is+.05010pp, issuer interval[-.04603,.15354], quarter interval[-.07745,.17814]. Average overlapping-event payoff also does not improve. Reject promotion of this candidate; do not interpret a cleaner utility factorization as evidence of alpha.

The repaired full20-company catalog permits205 price/action-approved events; reserve one overlap consistently, leaving204 matched events. All policies use20 isolated$500 sleeves, $10,000 initial capital, no redistribution, no interest, and identical seven-session windows. Thirteen source-blocked events remain excluded. Base-cost cash returns: old direct learner+0.3988%, issuer-prior policy+0.2078%, conditional/factorized policy+0.1925%, cash0%, fixed25%+1.8271%, fixed50%+3.6646%. Old learner makes38 round trips and has-0.2445% maximum daily-close drawdown; fixed50% has204 round trips and-1.2770% drawdown. Different risk/exposure prevents inferring risk-adjusted superiority from raw return alone.

At double costs old learner returns+0.2705%, conditional+0.0985%, fixed50%+2.6141%; with one-session delay they return+0.6604%, +0.4755%, +6.4193%. Cash ledgers include actual shares, dividends/receivables, costs and delayed-entry/exit scenarios. No borrowing or shorts. Source and cash identities reconcile. Positive nominal return is not Treasury-relative alpha; idle cash earns zero and no tax/interest model is added.

This broader unchanged-learner result must not be compared with old eight-sleeve/32-event-0.4868% as a model improvement: population, time interval and allocation differ. All204 outcomes are reused development. No independent validation, profitability proof or SFT teacher is established. Retain old learner as research comparator; next useful model inputs are verified event innovations, not further tuning of this candidate. Extraction SFT and policy distillation stay in the roadmap with their existing gates.

Artifacts: `factorized_policy_20261202` and `full_policy_cash_compare_20261202` under `artifacts/event_training`. Store registrations, hashes, training IDs, saved models, sealed predictions/positions, exact same-window orders, individual cash ledgers and aggregate NAV. Notebook44 reads saved outputs without training/API calls.
