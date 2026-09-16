# ADR-0005：预测、执行、标签和 walk-forward 协议

- Status: Accepted
- Date: 2026-09-16

## Context

一次 HOLD 是否正确取决于预先固定的 horizon、执行价格和中性阈值。允许模型事后选择
3/7/14/15 日，或用决策日收盘同时作为输入与成交价，会造成目标漂移和泄漏。语言模型的
0.75 confidence 也不是未经校准的真实概率。

## Decision

- 主预测 horizon 固定为 7 个交易日；3/15 日只作诊断；
- 决策时间默认市场收盘，成交为下一可交易 session 的 open；
- 标签观察到第 7 个 session close；
- BUY/HOLD/SELL 的中性带为 `max(round-trip cost, 0.5 × vol20 × sqrt(7))`；
- HOLD 是“预测收益落在中性带”的方向类别，不代表已有多头仓位无盈亏；
- BUY/HOLD/SELL 用于忠实基线，五级 ordinal action 是后续独立实验；
- 置信度先按“所选类别正确的概率”计算 Brier/ECE，样本不足时只标为 provisional；
- 执行层将动作映射为目标 exposure，并单独计算成本、turnover、MAE/MFE、alpha 和 drawdown。

后续 Trading-R1 风格五分类是单独的 `paper_reimplementation`，不能替换三分类复现结果。
实现假设预注册为：仅用截至 `t` 的价格计算 EMA 与 20 期波动率；计算
`z_3/z_7/z_15`，合成 `s=0.3*z_3+0.5*z_7+0.2*z_15`；只在训练窗拟合
`q03/q15/q53/q85`，映射 strong-sell/sell/hold/buy/strong-buy，并在 validation/test
冻结。全局、按资产、滚动训练窗阈值只作为消融，不得按 test 表现选择。五类目标 exposure
初始候选为 `[-1,-0.5,0,0.5,1]`，最终需经成本和风险校准。

历史切分采用 chronological expanding walk-forward。重叠 7 日标签在 train/validation/test
边界 purge，并施加至少覆盖最大诊断 horizon 的 15-session embargo。阈值、prompt、奖励权重
和超参只能在 train/validation 确定；test fold 只运行预注册分析。

## Baselines and metrics

至少比较 always-HOLD、buy-and-hold、20 日动量、SMA/RSI、纯数值模型、单 agent 和原始
TradingAgents。分类报告 balanced accuracy、macro-F1 和混淆矩阵；校准报告 Brier/ECE；
投资报告成本后收益、Sharpe/Sortino、最大回撤、turnover 和相对 SPY alpha；推理报告 schema、
citation、abstain；系统报告 token、费用、延迟和失败率。主要指标使用 block/bootstrap 区间。

## Current status

单次评估及 walk-forward schedule/folds/baselines 已实现。首个 2025-01-10 样本的原模型
选择为 14 日，artifact 被原样保留，但按冻结后的 7 日协议评分为错误 HOLD。多样本校准、
完整组合会计和置信区间尚未完成。
