# ADR-0011：Protocol v3 概率决策与趋势锚

- Status: Accepted
- Date: 2026-09-19

## Context

首个 protocol-v2 正式窗口包含四个 AAPL 决策，实际标签均为 BUY，而 Portfolio Manager
全部输出高置信度 HOLD。报告反复把缺失信息当作不交易理由，并把高 RSI 或突破 Bollinger
上轨单独解释成反转风险。该结果证明 point-in-time、引用和执行协议有效，但没有证明预测器有效。

本地 `trading_agents paper.pdf` 实际是 *Trading-R1: Financial Trading with LLM Reasoning via
Reinforcement Learning*，不是 *TradingAgents: Multi-Agents LLM Financial Trading Framework*。
两者不得作为同一个复现对象。

## Decision

冻结 protocol v2。Protocol v3 保留 TradingAgents 的 analyst → bull/bear debate → trader →
risk debate → portfolio manager 拓扑，但以下内容标记为 `original_extension`：

1. 最终决策必须给出总和为 1 的 BUY/HOLD/SELL 概率；action 是 argmax，confidence 等于该概率。
2. 确定性 trend anchor 使用 point-in-time 5/20 日收益、均线/VWMA、MACD histogram 和情境化
   RSI。RSI 超买或突破上轨本身不得作为反转证据。
3. 每个模态报告方向、归一化权重、理由和引用；权重总和为 1。
4. 保存各模态证据年龄。慢速 fundamentals/regulation 只有在存在新催化剂时才主导 7 日判断。
5. Missing data 只扩大不确定性，不自动支持 HOLD。
6. v3 写入独立的 `grounded_workflow.v3.json` / `evaluation.v3.json`，不得覆盖 v2。

趋势锚是透明先验，不是答案；模型可以基于新鲜且有引用的反证偏离。正式运行前只做离线 schema、
计算和回归测试，不产生 API 费用。

2024-11-14 至 2024-12-06 已被用于发现该失败模式，现属于开发/诊断集。不得用 v3 在这些日期上的
改善声称样本外提升；v3 阈值冻结后必须在未用于设计的新日期或后续 fold 上评价。

## Reproduction boundary

- TradingAgents reproduction：角色拓扑、debate/risk/portfolio-manager 顺序。
- Trading-R1 paper reimplementation：以后可能进行的五分类、波动率标签、SFT/RL。
- Original extension：概率校准、趋势锚、新鲜度、模态贡献和 citation constraints。

因此 protocol v3 只能称为 `TradingAgents-style + original extensions`，不能称为严格复现原论文。

## Gate before paid inference

- 概率、argmax、confidence 和仓位语义验证通过；
- 模态权重唯一且总和为 1；
- 趋势锚对高 RSI 的处理有单测；
- v2 artifacts 和旧 notebooks 不因默认版本变化而重新计费；
- 先输出离线 preflight，再由用户显式启动新的付费 notebook。

## Frozen prospective test

Fold 1 的五个 eligible 日期上，冻结前的离线锚输出为 HOLD、BUY、BUY、BUY、BUY，并与已知标签
一致；这是开发集诊断，不计为性能。自此冻结锚计算和 ±0.20 action threshold。下一阶段使用 fold 2，
offline preflight 不展示 realized labels；在看到 fold-2 outcomes 前不得修改锚或阈值。

## First prospective result and protocol defect

预注册的 2024-12-13 v3 决策为 BUY（0.85），实际 7 日标签 BUY；0.5 暴露的成本后收益为
+2.01%，multiclass Brier 为 0.035，估算成本 $0.364164。动作预测保留为真实 prospective
结果。但 attribution 仅包含 market、fundamentals、regulatory，遗漏 macro、news 和 sentiment
abstention，违反“报告每个模态”的原定要求。旧 artifact 不覆盖、不付费重跑；加强后的 audit
将其排除在严格 aggregation 之外。完整六模态 contract 从 protocol v4 开始强制执行。
