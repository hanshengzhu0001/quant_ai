# ADR-0008：实验治理、消融和停止条件

- Status: Accepted
- Date: 2026-09-16

## Context

LLM 交易研究容易出现 test-set 调参、幸存者偏差、只展示盈利区间、反复生成直到满意，或
同时改变数据、prompt、模型和执行规则后无法归因。首个高置信度 HOLD 失败样本尤其不能删除。

## Decision

主消融按单变量递增并冻结：

1. TradingAgents v0.3.1 baseline；
2. + point-in-time data；
3. + structured schema；
4. + evidence ledger/citation verifier；
5. + volatility-aware labels/calibrated sizing；
6. + curriculum SFT；
7. + DPO/ORPO；
8. + GRPO Structure/Claims；
9. + GRPO Decision；
10. + adaptive routing/debate；
11. + quantization/REAM，仅报告部署指标。

每项固定 universe、时间切分、执行模型和预算。API 无法固定 seed 时至少重复三次并报告分布。
所有失败、rejected source、schema error 和零结果都保留。修改主 horizon、标签阈值、prompt、
奖励权重或 test universe 必须新增 ADR 或把旧 ADR 标为 superseded，不能覆盖旧 artifact。

停止条件：

- evidence coverage 或 leakage audit 未通过：禁止付费批量预测；
- 预算 gate 将被突破：停止并保留 pending queue；
- 连续两轮预注册 walk-forward 无改善：停止扩训练，先审计数据/目标；
- 类别熵坍缩、伪造引用或 reward hacking：该训练 checkpoint 不得进入下一阶段；
- A100 OOM：依次降 context/batch/group，仍失败则退至 4B，不以不可复现 offload 掩盖；
- 历史数据许可/快照不足：缩小研究结论，不用当前页面冒充历史数据。

第一版只允许 research/paper trading。任何实盘连接需单独 ADR，至少覆盖账户隔离、订单限额、
人工批准、kill switch、监控和合规审查。

## Current status

Git revision、artifact 保留、缓存、pending queue、coverage gate 和单日期费用 ledger 已存在。
完整实验注册表、bootstrap confidence intervals 和跨 batch 自动停止器尚待实现。
