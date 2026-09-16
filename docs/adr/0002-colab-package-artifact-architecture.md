# ADR-0002：Colab、package 与 artifact 的职责分离

- Status: Accepted
- Date: 2026-09-16

## Context

当前唯一稳定算力是可中断的 Colab A100；VS Code 可能连接远端 kernel，本地路径
和 `/content` 路径并不互通。把核心逻辑写进 notebook 会引入乱序执行、隐藏状态、
难以测试和难以审阅的问题。

## Decision

- `src/quant_ai` 是算法、schema、数据和评估逻辑的唯一真源；
- notebook 只挂载 Drive、加载 secret、安装/刷新 package 和调用入口；
- CPU 负责证据构建、特征、标签、审计和回测；A100 只用于确有收益的本地训练；
- Gemini API 推理不因 A100 加速，因此默认 CPU runtime；
- Drive 保存 raw cache、manifest、checkpoint 和 artifact；`/content` 只作临时 checkout；
- 所有长任务必须按样本/阶段 checkpoint，支持幂等恢复；
- token 仅从 Colab Secrets 或隐藏输入进入内存，不写 notebook、URL、artifact 或 Git。

artifact 至少记录代码 revision、模型 ID、配置、decision time、输入哈希、状态和错误。
已成功且输入哈希相同的付费结果优先复用。

## Alternatives rejected

- 全部逻辑放 notebook：无法可靠 diff、测试和复用；
- 保持 A100 常开：API workflow 不使用 GPU，徒增成本；
- 只存最终 action：无法审计证据、失败点和模型漂移；
- 依赖 Colab 临时盘作为唯一存储：runtime 断开后不可恢复。

## Current status

Notebooks 01–05、CLI、Drive artifacts、checkpoint 和测试结构已采用该决定。依赖
环境仍需生成经过验证的 Colab lock/constraints 文件。
