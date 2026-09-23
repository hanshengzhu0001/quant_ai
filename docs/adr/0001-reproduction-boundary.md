# ADR-0001：复现、方法再实现与原创增强的边界

- Status: Accepted
- Date: 2026-09-16

## Context

项目同时参考 TradingAgents v0.3.1 和 Trading-R1，但二者的可复现性不同。
TradingAgents 有可固定的公开源码；Trading-R1 的完整训练代码、数据和奖励实现
并不构成同等意义上的源码复现对象。如果混用“复现”一词，最终实验无法判断
提升来自忠实复现、合理补全，还是我们自己的方法。

## Decision

所有结果按三层来源标记：

1. `reproduction`：固定 TradingAgents v0.3.1 tag/commit 后可直接追溯的角色拓扑、
   工具与 BUY/HOLD/SELL 决策流程；
2. `paper_reimplementation`：依据公开论文重新实现、但没有原始代码/数据保证的
   Trading-R1 风格标签、课程训练和强化学习；
3. `original_extension`：本项目加入的 point-in-time ledger、引用约束、abstain、
   校准、动态路由、成本 gate 和其他改动。

冻结的上游参考是 TradingAgents `v0.3.1` peeled commit
`01477f9afb7a47b849ed4c9259d3a9a4738d9fda`。最终报告必须分别给出：上游基线、
逐项增强消融、组合系统；不能只报告最后版本。

## Consequences

- “TradingAgents-style”不等于声称逐 token 或逐结果复现原论文。
- Gemini 替代原配置中的模型属于 provider substitution，必须记录准确 model ID。
- 上游 v0.3.1 已有 Buy/Overweight/Hold/Underweight/Sell 五档评级。本项目按前瞻收益
  分位数生成的五分类训练目标、SFT、DPO/ORPO、GRPO 是独立实验，不能与这些评级混同。
- citation grounding 和时间审计属于原创增强，论文写作中必须明确归属。

## Current status

上游版本已固定，baseline runner 直接执行上游 graph。独立 grounded workflow
仅保留角色框架；protocols 2–4 缺少跨发言的 debate history，不能称为完整拓扑复现。
Protocol 5 已加入历史发言与 analyst context，详见 ADR-0022。正式消融尚未完成。
