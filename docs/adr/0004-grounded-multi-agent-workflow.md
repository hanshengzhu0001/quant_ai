# ADR-0004：保留多智能体拓扑，增加共享证据与可验证输出

- Status: Accepted
- Date: 2026-09-16

## Context

TradingAgents 的价值之一是 specialist analysis、Bull/Bear debate、trader 和 risk debate
的组织方式，但自由文本 agent 会引入模型记忆、伪造引用、重复上下文和无法解析的动作。
完全改成单 agent 又无法公平比较上游框架。

## Decision

baseline 保留以下顺序：

`market/fundamentals/news-macro/sentiment analysts → bull/bear researchers → research manager
→ trader → aggressive/conservative/neutral risk → portfolio manager`。

所有生成阶段使用严格 schema。每个 claim 必须引用输入中存在的 `fact_id`；最终 decision
包含 action、confidence、固定 horizon、position fraction、thesis、claims、invalidation
和 missing data。未知 citation 使该阶段失败，不允许静默回退为 HOLD。模型不得从记忆
补齐 DOJ、情绪或其他缺失信息。

## Accepted innovations

1. **Shared evidence ledger**：agent 共享 compact fact IDs，避免各自抓取产生互相矛盾的快照。
2. **Counter-evidence**：Bull/Bear 和 risk 层必须处理最强反证，而非只生成平行摘要。
3. **Abstention**：证据不足是显式系统状态；与方向性 HOLD 区分。
4. **Citation verifier**：先做 ID 存在性，后续增加数值匹配、自然语言 entailment 和 citation recall。
5. **Conflict score**：以后按牛熊分歧、缺失率和数据陈旧度决定是否加深辩论。
6. **Dynamic topology**：低冲突样本跳过昂贵角色；高冲突样本才增加 debate/risk rounds。
7. **Calibrated sizing**：position size 最终由样本外校准概率和风险预算决定，不直接相信语言置信度。

## Current status

固定拓扑、结构化输出、fact-ID verifier、missing data 和 sentiment abstention 已实现。
entailment、显式 counter-evidence 字段、动态拓扑和校准仓位尚未实现，必须分别消融。
