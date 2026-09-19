# ADR-0012：Protocol v4 完整模态归因

- Status: Accepted
- Date: 2026-09-19

## Context

首个 prospective protocol-v3 决策在 2024-12-13 正确预测 BUY，但只输出 market、
fundamentals 和 regulatory 三个 modality contributions。Macro、news 和无证据的 sentiment
abstention 被遗漏；旧 audit 没有捕获该 schema 语义缺陷。

## Decision

保留 v3 artifact 和结果，不覆盖、不根据已知 outcome 重跑。加强后的 audit 将其标记为
`MISSING_MODALITY_CONTRIBUTION` 并排除严格 aggregation。Protocol v4 保持模型、证据、
趋势锚、阈值、horizon、执行与成本规则不变，只增加以下 contract：

- 必须各输出一次 market、fundamentals、macro、news、regulatory、sentiment；
- 没有证据或不重要的模态使用零权重 abstention，不得省略；
- 所有权重合计为 1；正权重 contribution 必须引用 compact fact IDs；
- 缺失、重复或额外 modality 在生成阶段失败，在 aggregation audit 中也失败。

下一预注册测试日期为 fold 2 的第二个日期 `2024-12-20`，通过 notebook 11 单日期运行。

该日期已完成：六模态 contract 与 audit 均通过；模型以 0.85 概率预测 BUY，实际为 SELL。
资产收益 -4.29%，0.15 暴露的成本后收益 -0.66%，multiclass Brier 1.635。该失败不用于
修改已冻结的锚、阈值或 prompt；notebook 12 将以相同 v4 协议完成剩余四个日期。

## Consequences

v3 的正确方向预测可作为真实 prospective 诊断结果报告，但不进入严格 attribution-complete
统计。v4 与 v3 的差异必须标为 protocol correction，而不是在同一版本中静默修改 prompt。
