# Architecture Decision Records

ADR 记录已经接受的研究与工程决定。它们解释“为什么这样做”，而
`PLAN.md` 负责阶段安排，代码和 artifact 负责证明“实际做到了什么”。

状态含义：

- `Accepted`：决定已接受；不代表所有实现都已完成。
- `Superseded`：已被后续 ADR 替代。
- `Deferred`：有价值，但不进入当前主线。

## Decision index

| ADR | 决定 | 状态 | 当前实现 |
|---|---|---|---|
| [0001](0001-reproduction-boundary.md) | 区分源码复现、方法再实现和原创增强 | Accepted | 部分完成 |
| [0002](0002-colab-package-artifact-architecture.md) | Colab + Python package + Drive artifact 架构 | Accepted | 已实现 |
| [0003](0003-point-in-time-evidence.md) | point-in-time evidence ledger 和 compact facts | Accepted | AAPL 单日期已实现 |
| [0004](0004-grounded-multi-agent-workflow.md) | 保留 TradingAgents 拓扑并增加 grounding | Accepted | baseline 已实现 |
| [0005](0005-prediction-and-evaluation-protocol.md) | 固定 7 日、次日开盘、walk-forward 评分 | Accepted | scaffold 已实现 |
| [0006](0006-training-curriculum-and-rewards.md) | 结构→引用→决策课程与可分解奖励 | Accepted | 尚未训练 |
| [0007](0007-adaptive-routing-and-deployment.md) | 自适应 agent 路由与单 A100 部署边界 | Accepted | 尚未实现 |
| [0008](0008-experiment-governance.md) | 预注册消融、成本门和停止条件 | Accepted | 部分实现 |
| [0009](0009-controlled-paid-walkforward.md) | 单日期付费 replay、恢复、费用与 legacy 规则 | Accepted | runner 已实现 |
| [0010](0010-action-exposure-and-decision-audit.md) | 动作/暴露一致性与 decision support audit | Accepted | protocol v2 已实现 |
| [0011](0011-protocol-v3-calibrated-decision.md) | 概率决策、趋势锚与证据新鲜度 | Accepted | 首个 prospective prediction 完成；归因不完整 |
| [0012](0012-protocol-v4-complete-attribution.md) | 六模态完整归因 contract | Accepted | fold 3 完成；付费扩展暂停 |
| [0013](0013-quarterly-evidence-and-forward-labels.md) | 季度证据更新与无泄漏五分类目标 | Accepted | CPU notebook 14；待 Colab replay 验证 |
| [0014](0014-immutable-training-readiness.md) | 不可变 evidence/label 数据集与训练 gate | Accepted | CPU notebook 15 |
| [0015](0015-issuer-evidence-pilot.md) | 六日期 issuer 试采集与独立诊断 | Accepted | 6/6 eligible；SPY 明确排除 |
| [0016](0016-bulk-evidence-materialization.md) | 三 issuer 批量证据采集与 SFT gate | Accepted | 1000/120/120 gate 已通过 |
| [0017](0017-decision-only-sft-baseline.md) | 不可变五分类 QLoRA baseline 与冻结测试评估 | Accepted | v1 run 已完成并保存 |
| [0018](0018-sft-scoring-and-collapse-audit.md) | 完整答案评分、mask/truncation 与类别塌缩诊断 | Accepted | audit 完成；确认 BUY collapse |
| [0019](0019-balanced-sequence-classifier.md) | 平衡五分类 head 与 validation promotion gate | Accepted | v2 已运行；promotion gate 未通过 |
| [0020](0020-learnability-optimization-audit.md) | 重训前核对 loss/pooling、拟合能力与可学习信号 | Accepted | notebook 21 已实现；待运行 |

## Innovation map

Controlled classifier optimization: [0024](0024-controlled-classifier-optimization.md).

Live classifier mechanics audit: [0023](0023-live-gradient-audit.md), notebook 23.

Upstream comparison and opt-in protocol 5: [0022](0022-upstream-gap-audit.md).
All novelty claims below are relative to the pinned v0.3.1, not current upstream.

Latest diagnostic decision: [0021 — Cached head controls](0021-cached-head-controls.md).
Notebook 21 completed its first diagnostic run; notebook 22 reuses its embeddings on CPU.

我们相对 TradingAgents v0.3.1 的主要研究增量是：

1. 带 `available_at` 的历史证据账本和未来数据拒绝机制；
2. raw evidence → 20–40 条 deterministic compact facts；
3. 每个 claim 的强制引用、反证、缺失信息和 abstention；
4. evidence、decision、execution、label 四个时间的严格隔离；
5. 波动率/成本感知标签、固定 horizon 和置信度校准；
6. purge/embargo walk-forward 与推理/投资/系统联合指标；
7. decision-conditioned rationale synthesis，而非保存隐藏 CoT；
8. Structure → Claims → Decision 的课程式 SFT/DPO/GRPO；
9. 可分解且可复算的结构、证据、决策、风险和成本奖励；
10. 根据冲突、缺失和不确定性动态选择 agent/辩论深度；
11. 以性能—成本 Pareto 为目标的模型路由和缓存；
12. 将 REAM/量化定义为部署实验，不把压缩收益冒充交易 alpha。

任何新增创新必须说明相对于哪个冻结基线、使用哪个 test fold、增加了多少
API/GPU 成本，并更新这里或新增 ADR。
