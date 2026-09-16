# ADR-0006：可验证的课程训练与奖励

- Status: Accepted
- Date: 2026-09-16

## Context

直接用 noisy future return 做端到端强化学习，容易奖励碰巧赚钱的错误推理、恒定 bullish
policy、长度投机或伪造引用。单 A100 也不适合直接复制大规模三阶段 RFT。

## Decision

先生成 1k–5k verified examples，再按三个独立 adapter 阶段训练：

1. **Structure**：schema、必需字段、长度和解析稳定性；
2. **Claims**：`claim → evidence IDs → counter-evidence`、数值/时间/entailment；
3. **Decision**：ordinal action、horizon、风险、position size 和 invalidation。

teacher target 使用 **decision-conditioned rationale synthesis**：teacher 在目标生成侧可看到
训练标签，但只产出短、可核验论证；student input 绝不包含标签、未来收益或暗示未来的文本。
不请求、保存或训练不可验证的隐藏 chain-of-thought。错引、伪造数字、未来新闻、观点—证据
冲突和恒定动作构成显式负样本。

总奖励为：

`R = αR_structure + βR_claim + γR_decision - λR_risk - μR_cost`

每一项先归一化、独立落盘并可离线复算。证据—论证—决策一致性是 gate；未通过时降低
结果奖励，避免偶然收益洗白错误过程。Decision reward 使用 ordinal distance、截断的成本后
收益和风险调整项；risk 惩罚过度杠杆、回撤和低置信度高仓位；cost 惩罚 turnover。

训练顺序固定为 QLoRA SFT → DPO/ORPO → GRPO Structure/Claims → 最后小规模 Decision GRPO。
每一步都与前一步做冻结 test 对比；完整大规模 RFT 不属于单 A100 主线。

## Current status

这是 accepted research design，尚未生成训练集或启动 A100 训练。进入本 ADR 前必须通过
period-aware evidence、walk-forward 和 teacher leakage audit gates。
