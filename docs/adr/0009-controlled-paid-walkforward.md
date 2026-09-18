# ADR-0009：受控付费 walk-forward 执行协议

- Status: Accepted
- Date: 2026-09-16

## Context

首个 evidence replay fold 有 6 个日期，其中 5 个通过 coverage gate，2024-10-31 因
fundamentals 数量和 iPhone 主题缺失被阻断。直接运行全部 eligible dates 会在尚未验证
token 成本、恢复行为和新 7 日协议时扩大费用与错误。已有 2025-01-10 workflow 是在模型
可选择 1–60 日的旧 schema 下生成，模型选择 14 日；后来按 7 日观察窗评分只可用于诊断。

## Decision

第一轮付费 replay 固定选择 `2024-11-07`，默认 `max_dates=1`。单日流程为：

1. 从 evidence replay manifest 读取日期，要求状态为 `eligible`；
2. 重新检查 decision date、compact hash、extractor version、facts cutoff、fiscal year、
   fundamental source IDs 和 coverage；
3. 使用固定 `gemini-3.1-pro-preview` 与 7-trading-day decision schema；
4. 最多进行 11 个实际模型请求，sentiment abstention 不调用模型；
5. 每次响应记录 role、input/output/thinking/cached/total tokens，每个有效 stage 立即 checkpoint；
6. 中断后恢复已通过 schema/citation 验证的 stages；相同 model + compact hash 的成功结果直接复用；
7. 以显式 token 单价估算成本并保存 pricing assumption；实际费用以 provider bill 为准；
8. 成功后按下一交易日 open、固定第 7 个 session close 自动评分，并列出同日简单基线；
9. 单日输出和成本通过审计后，才提高 `max_dates` 扩展到剩余 4 个 eligible dates。

当前 Gemini 3.1 Pro Preview、单次上下文低于 200k tokens 的估算参数为输入 $2/M、输出
（含 thinking）$12/M。单日期默认估算费用上限为 $5；达到上限后不启动下一 stage。价格
可能变化，因此 notebook 参数和 manifest 必须同时保存，不能把估算冒充账单。

## Selection-bias rule

被 coverage gate 阻断的日期保留在总体 coverage denominator，并单独调查。模型准确率只在
eligible subset 上计算时必须同时报告 coverage rate；不得删除 2024-10-31 或用未来 10-K
回填。需要检查该日 FY2023 10-K 的 iPhone 表格是否因 parser 格式差异漏提取。

## Legacy artifact rule

2025-01-10 的 14 日选择保留为 `legacy_diagnostic`，不进入符合新协议的正式 7 日 Gemini
test sample。只有原始生成时 schema 已强制 `horizon_trading_days=7` 的新 workflow 才进入
正式聚合统计。

## Current status

2024-11-07 已完成：11 次请求、估算费用 $0.341508，SELL 对实际 HOLD，分类错误；同时发现
SELL/zero-position 语义冲突和 unsupported regulatory strength。原结果保留为 protocol-v1
diagnostic；后续处理由 ADR-0010 的 protocol v2 接替。
