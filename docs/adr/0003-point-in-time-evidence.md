# ADR-0003：Point-in-time evidence ledger

- Status: Accepted
- Date: 2026-09-16

## Context

原始 TradingAgents 工具适合当前分析，但历史预测若使用后来修订的页面、财季结束日、
当前新闻搜索结果或决策日之后的价格，会产生不可见的 look-ahead bias。LLM 长上下文
直接吞完整 10-K 和宏观表格还会增加成本并降低引用精度。

## Decision

每条 raw evidence 必须有稳定 ID，并记录：

- `event_time`：事件或观察发生时间；
- `published_at`：来源发布的时间；
- `available_at`：研究系统最早可使用的时间；
- `fetched_at`：本系统抓取时间；
- source URL、vendor ID、payload SHA-256、raw path、parser version。

进入决策包的硬条件是 `available_at <= decision_time`。不能证明可用时间、页面声明
在 cutoff 后更新、内容无法解析或 credential 缺失时，必须写入 `rejected`，不能默认为
“没有风险”。宏观数据优先使用 ALFRED vintage；市场指标在 cutoff 前截断后确定性计算。

raw ledger 之后增加 deterministic compact extraction：目标约 20–40 条 facts，每条
保留来源 IDs、as-of date、数值、单位和 calculation。LLM 只消费 compact facts；raw
payload 保留供审计，不塞进每个 agent prompt。

## Required coverage gate

付费预测前至少检查 market、fundamentals、macro、news/regulatory 的事实数、陈旧度、
拒绝原因和关键主题覆盖。缺少社交情绪时 sentiment agent 必须 abstain。关键来源缺失时
系统可输出 `ABSTAIN`（交易层为不新增风险），不能把缺失解释成中性。

## Innovation and limitations

这是相对上游的核心原创增强。当前 AAPL/2025-01-10 已实现，但 SEC compact extractor
年度事实已按 filing fiscal year 动态命名；季度 period/form 语义与 future-data canary
仍需补全。批量 Gemini 前必须先通过逐日期 coverage/staleness gate。
