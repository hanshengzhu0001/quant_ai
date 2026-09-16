# ADR-0007：自适应 agent 路由、成本控制与单 A100 边界

- Status: Accepted
- Date: 2026-09-16

## Context

固定调用全部 agent 容易把 token 花在简单或证据不足的样本上。单次 baseline 当前约需
11 次 Gemini 结构化请求；批量 walk-forward 若无缓存、上限和路由会迅速失控。单 A100
能训练小模型，但不能可靠承担 70B 训练或 82B REAM 全精度处理。

## Decision

模型/agent 路由的目标是性能—成本 Pareto，而非单纯减少调用：

- 规则代码负责指标、标签、引用 ID、时间和数学；不让 LLM 重算确定性结果；
- quick model 负责压缩、字段提取和低风险摘要；deep model 负责冲突解决和最终决策；
- 相同 evidence hash 的分析师输出缓存复用；每个日期按 stage checkpoint；
- routing features 包括 evidence coverage、staleness、Bull/Bear conflict、citation uncertainty、
  calibrated confidence 和预期仓位影响；
- 简单/低风险样本使用较少 agent；冲突高且可能改变仓位的样本增加 debate/risk depth；
- 每个 batch 设日期数、请求数、token 和美元硬上限，超限停止而非降级成未记录模型；
- 对 adaptive system 报告与固定全拓扑相同质量下的成本节省，或相同成本下的质量提升。

本地学生主线为 4B，稳定后才比较 7B/8B。使用 4-bit base + LoRA、短上下文、梯度累积和
频繁 checkpoint。70B 单卡不进入可靠主线。REAM 仅作为最后的部署压缩实验，优先验证
可由单卡处理的小型 MoE；不得把显存/吞吐改善写成预测 alpha。

## Current status

确定性计算、artifact cache、per-stage checkpoint、token/cost ledger 和单日期预算 gate 已
实现。动态路由、4B student 和 REAM 尚未实现。
