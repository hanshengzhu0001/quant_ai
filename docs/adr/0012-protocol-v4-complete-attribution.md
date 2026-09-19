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

Fold 2 现已完成。五个 v4 正式样本的真实标签全部为 SELL；预测为 BUY、HOLD、SELL、SELL、
SELL，accuracy/SELL recall 为 0.60。两个非重叠窗口成本后累计收益 +1.26%，最大回撤 -0.66%。
该窗口支持“v4 在趋势确认后能跟随下跌且 sizing 限制早期错误”的诊断，但不能支持三分类
balanced-accuracy 或跨 regime 泛化结论。协议继续冻结，下一阶段只对未见 fold 3 做免费 preflight。

Fold 3 的六个日期均通过免费 evidence gate；冻结 anchor 依次为 SELL、BUY、HOLD、BUY、BUY、
BUY。日期和方法均在 outcome 揭示前固定。Notebook 13 将整折运行，预算上限为 72 requests / $6。

Fold 3 已按上述冻结协议完成，实际使用 66 requests、估算费用 $2.20。真实标签覆盖 HOLD、SELL、
BUY 三类，但六个方向预测全部错误；三个非重叠窗口成本后累计收益 -1.14%，最大回撤 -1.14%。
更关键的是，Gemini 最终动作逐日与 frozen deterministic anchor 完全一致（6/6），因此这 11-agent
付费 workflow 在该折没有展示相对免费锚的方向增量价值。该结果是停止信号，不用于回调 v4 prompt、
锚或阈值。

后续先进行零调用的 incremental-value audit：报告 action agreement、LLM/anchor 各自准确率和仅在
双方分歧日期上的净改进。完成该审计并预注册真正独立的 ablation/holdout 前，不再运行付费 folds。

## Consequences

v3 的正确方向预测可作为真实 prospective 诊断结果报告，但不进入严格 attribution-complete
统计。v4 与 v3 的差异必须标为 protocol correction，而不是在同一版本中静默修改 prompt。
Fold 3 的失败必须与 fold 2 的正向结果共同报告；不得只展示 fold 2，也不得将 fold 3 重新命名为
开发集后立即调参。完整多智能体 workflow 若不能在新 holdout 上胜过 anchor-only，则默认选择更便宜、
更可复现的 anchor baseline。
