# ADR-0010：动作、目标暴露与决策支持审计

- Status: Accepted
- Date: 2026-09-18

## Context

首次受控付费 replay 在 2024-11-07 输出 `SELL`、confidence 0.75、
`position_size_fraction=0.0`。分类层将 SELL 视为负方向，但仓位字段表示零暴露，两者无法用于
同一个回测会计口径。该决策还把 EU DMA 调查描述为对 Services monetization 的 severe risk，
而引用的 compact regulatory facts 没有量化严重程度或财务影响。

该日实际 7-session return 为 +0.374%，标签为 HOLD；SELL 分类错误。11 次请求全部完成，
费用估算为 $0.341508，因此基础设施与成本 gate 通过，决策契约与结果质量未通过。

## Decision

从 workflow protocol v2 开始：

- `position_size_fraction` 表示新建绝对暴露；HOLD 必须为 0；BUY/SELL 必须严格大于 0；
- 评分将 BUY 映射为正 fraction、SELL 映射为负 fraction、HOLD 映射为 0，并按绝对换手扣成本；
- schema validation 在保存正式 decision 前拒绝动作/暴露不一致；
- regulatory-only claim 使用 `severe`、`acute`、`monetization`、`fine` 或 `financial impact`
  时，相关词必须出现在引用事实中，否则标记为 unsupported；
- decision audit 未通过的 workflow 可作为失败分析保存，但不得进入正式聚合；
- 旧 walk-forward artifact 中名为 `buy_and_hold` 的逐窗口 BUY baseline 在展示层迁移为
  `always_buy_7d`；连续 buy-and-hold 仍是独立的持仓期指标；
- protocol v2 写入 `grounded_workflow.v2.json` 和 `evaluation.v2.json`，不得覆盖 protocol v1
  artifact。
- 正常执行仍为 11 次模型调用；单日期 hard cap 为 12，额外一次只用于中断后恢复或 schema
  validation failure 后重试，不改变正常角色拓扑。

## Evaluation discipline

不根据已经观察到的 2024-11-07 标签重新生成该日预测。它保留为 protocol-v1 错误样本。
修复后的单日期验证使用下一个预注册 eligible test date `2024-11-14`。若其 schema、decision
audit、成本和恢复行为通过，才扩展到 2024-11-21、2024-11-29 和 2024-12-06。

## Current status

Protocol v2 schema、独立输出路径、signed exposure scoring、regulatory support audit 和 legacy
baseline rename 已实现。2024-11-14 的 protocol v2 验证已运行：decision audit 通过，
HOLD 与零暴露一致，11 次请求的估算成本为 $0.326222；但实际 7 日标签为 BUY，说明协议修复成功
并不等于预测有效。剩余三个 eligible 日期随后通过 notebook 08 在批次总请求和总费用上限下运行，
并只把 protocol v2 且 audit 通过的结果纳入正式汇总。该已完成 runner 现归档在
`notebooks/archive/08_complete_first_fold.ipynb`。
