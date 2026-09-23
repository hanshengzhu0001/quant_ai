# TradingAgents v0.3.1 量化预测复现与研究增强计划

已接受的架构决定、创新归属、实现状态和停止条件记录在
[`docs/adr`](docs/adr/README.md)。本文件负责路线与阶段；冲突时，以未被 supersede 的
ADR 和预注册实验配置为准。

## Execution update — 2026-09-14

Colab with one A100 is now the sole target execution environment. Use Gemini
API for baseline agents and later teacher data generation. All user execution
is through `notebooks/01_colab_gemini.ipynb`; reusable implementation stays in
the Python package. Drive stores artifacts and configuration-specific graph
checkpoints. Local GPU services, multi-GPU training, and 82B model compression
are outside the active implementation scope. Start with a 4B local student
when the data and baseline gates pass. Neither GPU training nor a real Gemini
smoke run has been verified yet; the latter requires the user's Colab secret.

## Reliability update — 2026-09-15

The Gemini baseline runs successfully, but uploaded strict market-only artifacts
are not valid historical-evaluation inputs yet. Downstream agents introduced
uncited fundamentals/news claims, while the upstream manifest did not retain raw
tool evidence. The active stage is now evidence grounding:

- `quant-ai-ground` creates a stable evidence ledger from an existing manifest;
- report-derived values are explicitly marked `derived_from_report`, never raw;
- decisions use a five-action schema, a bounded trading-day horizon, confidence,
  claims, invalidation conditions, and mandatory evidence IDs;
- legacy free-text decisions remain ineligible until raw point-in-time evidence
  capture and cited structured generation are connected.

This stage is CPU-only. Do not start another paid multi-agent baseline merely to
test it; reprocess the artifacts already stored in Drive.

## Evidence update — 2026-09-16

The CPU-only evidence stage is implemented in `02_build_evidence.ipynb` and
`quant-ai-build-evidence`. Its first AAPL configuration collects the latest
pre-cutoff 10-K/10-Q from SEC EDGAR, prior-calendar-day ALFRED vintages for CPI,
unemployment, the federal funds rate and the 10-year Treasury yield, plus
timestamped Apple, DOJ and European Commission documents. Every raw response is
content-hashed and cached in Drive; normalized evidence enforces
`available_at <= decision_time`. Missing credentials and post-cutoff documents
are recorded as rejected inputs. This stage does not call Gemini or need a GPU.

The deterministic compact extractor reduces each bundle to roughly 20–40
citation-ready facts. For Apple it extracts annual product revenue, Services
revenue and gross margin, and Greater China revenue; macro histories become the
latest level plus short/long changes; official documents become bounded excerpts.
Every compact fact cites one or more raw evidence IDs. Pages with insufficient
downloaded text are warned or rejected instead of being treated as evidence.

## Grounded workflow update — 2026-09-16

Market augmentation now mirrors the v0.3.1 market analyst vocabulary: adjusted
OHLCV, 10 EMA, 50/200 SMA, MACD line/signal/histogram, RSI, Bollinger
middle/upper/lower, ATR and VWMA, calculated through stockstats with all rows
after the decision date removed. The paid grounded workflow preserves the paper
sequence—specialist analysts, Bull/Bear researchers, research manager, trader,
aggressive/conservative/neutral risk analysts, and portfolio manager. Social
sentiment explicitly abstains until a point-in-time source exists. Every stage
uses structured output and rejects unknown compact-fact citations. The baseline
decision remains BUY/HOLD/SELL; five-class prediction belongs to the later
Trading-R1-inspired label layer.

> 状态：执行基线（2026-08-25）
> 目标硬件：Google Colab，单张 NVIDIA A100（按 40GB 设计；若实际分配 80GB，则仅提高余量，不改变实验口径）
> 研究用途：本文档描述研究与回测系统，不构成投资建议，也不授权实盘交易。

## 1. 结论与对原方案的修订

总体方向成立：先固定复现 TradingAgents v0.3.1，再按难度递增加入数据、推理、训练和压缩创新。但原方案需要以下实质修订：

1. **TradingAgents 与 Trading-R1 是两个不同复现对象。** 前者是已公开的多智能体推理框架；后者公开仓库截至本计划日期仍只有发布预告，训练代码、Tauric-TR1-DB 与完整奖励实现未公开。因此：
   - 对 TradingAgents v0.3.1 做版本锁定后的源码复现；
   - 对 Trading-R1 只能依据论文做“方法再实现”，不能宣称源码级或结果级复现。
2. **单张 A100 不是所有工作的充分条件。** 它足够完成框架/API 推理、严格回测、4B/7B QLoRA SFT、偏好优化和小规模 GRPO；不适合完整训练 100k 样本三阶段 RFT，也不能直接完成 82B GLM-4.5-Air-REAM 的全精度合并与训练。
3. **“4-bit 70B 可放入 40GB”不等于可稳定运行或训练。** 仅权重理论下限约 35GB，量化元数据、CUDA 上下文、激活和 KV cache 会越界。70B 单卡只作为极短上下文、CPU offload 的推理实验，不进入可靠主线。
4. **API 模型不应写死为 Gemini 3.1、DeepSeek V4 Pro 或 GLM-5。** 通过统一 provider 接口按当时可用性、价格、上下文、可复现性选择；记录精确模型 ID、日期与参数。新闻稿不是可复现的模型规范。
5. **REAM 是模型部署压缩实验，不是交易预测本身的创新。** 它排在最后，并优先在能被单卡处理的小型 MoE 上验证。GLM-4.5-Air-REAM 为 82B 参数、模型卡给出约 164GB 的未量化权重，不能作为单 A100 主线。
6. **论文引用更正。** GLM-5 技术报告是 arXiv:2602.15763，不是原列表中的 2602.04281；Trading-R1 是 arXiv:2509.11420。

## 2. 项目成功定义

项目不以“某一次收益为正”作为成功标准，而采用四层验收：

### L0：工程复现

- 从固定 tag `v0.3.1` 的 peeled commit `01477f9afb7a47b849ed4c9259d3a9a4738d9fda` 安装。
- 在 Colab 和本地均能用一条命令运行单 ticker、单日期分析。
- 保存输入数据快照、配置、模型响应、最终动作、耗时与成本。
- 单元测试与最小端到端 smoke test 通过。

### L1：无泄漏历史回放

- 对任一决策时点 `t`，模型只能看到 `available_at <= t` 的数据。
- 新闻按发布时间而非报道事件日期过滤；财报按公开披露时间而非财季结束日过滤。
- 技术指标只用截至 `t` 的价格；标签仅在训练/评分侧使用，永不进入 prompt。
- 回测包含交易成本、滑点、无法成交、停牌、拆分和退市处理。

### L2：方法提升

- 每个创新只在固定基线之上单独加入，报告消融结果。
- 至少在多个 ticker、多个市场阶段、多个随机种子上评估。
- 同时报表外预测质量、交易质量、推理质量和成本，不能只挑累计收益。

### L3：训练与压缩

- 4B/7B LoRA 训练可从检查点恢复，训练数据有 manifest 与哈希。
- 奖励各分量可独立复算；无解析失败被错误记作预测失败。
- 压缩实验报告模型大小、峰值显存、吞吐、延迟和金融任务退化。

## 3. 目标系统架构

```text
时间点数据源 -> point-in-time 数据湖 -> 特征/证据组装 -> 多智能体图
     |                  |                    |             |
  原始快照          可用时间审计          引用 ID       分析/辩论/风控
     |                  |                    |             |
     +------------> 数据 manifest ----------+-------> 结构化决策
                                                        |
                                   标签生成 <------ 未来价格（隔离）
                                                        |
                                  事件驱动回测 -> 指标/消融/报告

离线训练：训练切分 -> SFT -> 偏好优化/GRPO -> 适配器注册 -> 推理路由
可选压缩：小型 MoE -> REAM 校准/合并 -> 金融评测 -> 部署对比
```

核心原则是把“证据时间”“决策时间”“执行时间”“标签观察时间”分开。LLM 只能消费带来源和可用时间的证据包，回测器只消费结构化动作，未来价格只进入标签器与评分器。

## 4. 仓库与可复现目录规划

```text
quant_ai/
├── PLAN.md
├── README.md
├── pyproject.toml
├── configs/
│   ├── baseline.yaml
│   ├── data_sources.yaml
│   ├── backtest.yaml
│   └── train_{sft,grpo}.yaml
├── notebooks/
│   ├── 00_colab_setup.ipynb
│   ├── 01_baseline_smoke.ipynb
│   ├── 02_build_dataset.ipynb
│   ├── 03_backtest.ipynb
│   └── 04_train.ipynb
├── src/quant_ai/
│   ├── data/           # point-in-time 获取、规范化、缓存、质量检查
│   ├── agents/         # 上游适配器与新增 agents
│   ├── schemas/        # Evidence/Claim/Decision 等结构化契约
│   ├── labels/         # 波动率驱动五分类标签
│   ├── backtest/       # 信号到持仓、成本、执行和组合核算
│   ├── training/       # SFT、偏好优化、GRPO 与奖励
│   ├── evaluation/     # 预测、投资、推理、成本指标
│   └── compression/    # REAM 可选实验
├── tests/
├── scripts/
├── data/               # gitignore；仅 manifest/小 fixture 入库
├── artifacts/          # gitignore；响应、模型、图表、报告
└── vendor/TradingAgents/ # 精确固定 v0.3.1，或用依赖锁替代
```

上游代码尽量保持不改；本项目通过 adapter 扩展。必须修改上游时，保存小而清晰的 patch，并记录上游 commit，便于未来 rebase。

## 5. 核心数据机制

### 5.1 Point-in-time 数据契约

每条记录至少具有：

- `entity_id`：ticker/宏观序列/事件实体；
- `event_time`：事件发生或观测对应时间；
- `published_at`：信息首次公开时间；
- `available_at`：系统在考虑供应商延迟后可使用的时间；
- `fetched_at`：本系统抓取时间；
- `source`、`source_url`、`vendor_record_id`；
- `payload_hash`、原始 payload 路径、解析器版本；
- `revision_id`：宏观数据或财务数据修订版本。

查询必须强制 `available_at <= decision_time`。无法确定发布时间的数据默认不可进入严格回测，而不是用猜测时间填充。

### 5.2 数据源与降级

- 行情：优先使用可追溯的日线供应商；`yfinance` 仅适合原型和交叉检查，不作为结果级唯一来源。
- 基本面：SEC/公司公告等原始披露优先；供应商数据必须保留发布日期。
- 宏观：FRED/ALFRED；历史研究优先使用 vintage，避免修订值泄漏。
- 新闻：保留标题、正文/摘要、来源、URL、精确发布时间和抓取快照。
- 情绪：只有可稳定获取且许可允许的数据才进入主实验；缺失时显式输出 `missing`，不伪造中性值。
- 分析师评级和内部人交易：以公开申报/发布日期为准，避免将生效前数据前置。

所有外部调用采用缓存、重试、速率限制、数据质量报告和 provider fallback。缓存键包含 provider、请求参数、决策时间和解析器版本。

### 5.3 特征和输入采样

- 市场：OHLCV、EMA、MACD、RSI、ATR、成交量异常、相对强弱；全部为向后窗口。
- 基本面：增长、盈利、利润率、现金流、杠杆、估值、同比而非未来年度聚合。
- 新闻/情绪/宏观：按模态建立候选池，再做有种子采样，控制上下文长度。
- 输入鲁棒性：训练时做 modality dropout、时间窗口扰动和缺失模式采样；评估时另设完整/缺失两套测试。
- 每个输入事实生成稳定 `evidence_id`，供 claim 引用和自动验证。

## 6. 波动率驱动标签再实现

论文描述作为起点，但所有未公开细节都必须标记为“实现假设”，并通过敏感性实验检验。

1. 对调整后收盘价计算只用历史值的 EMA：`ema_t`。
2. 计算 3、7、15 个交易日的 forward return：`r_h(t) = ema(t+h)/ema(t)-1`。
3. 用截至 `t` 的 20 期历史收益波动率归一化，禁止使用含未来收益的 rolling window。
4. 合成信号：`s(t)=0.3*z_3+0.5*z_7+0.2*z_15`。
5. 只用训练区间估计资产级或训练宇宙级阈值；验证/测试冻结阈值。
6. 按论文不对称分位点映射五类：
   - `s >= q85`：strong buy；
   - `q53 <= s < q85`：buy；
   - `q15 <= s < q53`：hold；
   - `q03 <= s < q15`：sell；
   - `s < q03`：strong sell。
7. 比较全局、按资产、滚动训练窗三种阈值；主结果只能使用部署时可得到的阈值。

重点测试 EMA span、收益定义、波动率年化/非年化、零波动处理、公司行动以及 horizon 重叠。最终 label artifact 保存参数、拟合区间、代码 commit 和数据哈希。

## 7. 多智能体与结构化推理机制

### 7.1 v0.3.1 基线图

保留市场、基本面、新闻、情绪分析师，牛/熊研究辩论，交易员，激进/保守/中性风险辩论和组合经理。固定：

- analyst 集合及顺序；
- 辩论轮数；
- deep/quick model 的准确 ID；
- temperature、seed（若 provider 支持）、token 上限；
- 工具版本、prompt 哈希和 retry budget。

### 7.2 结构化输出契约

不依赖脆弱的 XML 字符串解析，内部使用 JSON Schema/Pydantic：

- `Evidence`：ID、事实、数值、单位、时间、来源、置信度；
- `Claim`：观点、方向、期限、所引 evidence IDs、反证、置信度；
- `ThesisSection`：技术面/基本面/情绪/新闻/宏观/风险；
- `Decision`：五类动作、目标权重、持有期、止损/失效条件、置信度；
- `Audit`：数据截止时间、模型、prompt、解析错误、重试次数。

XML 仅可作为与论文格式兼容的序列化视图。解析失败走修复器或 abstain，禁止正则表达式静默猜动作。

### 7.3 证据落地与反幻觉

- 每个 claim 至少引用一个输入中的 `evidence_id`；重要数值做规范化后精确核对。
- 计算 citation precision/recall、entailment、时间有效性和来源覆盖。
- 提供 counter-evidence 字段，让牛熊观点必须处理最强反证。
- 无足够证据时允许 `ABSTAIN` 作为系统状态；在交易层映射为不新增仓位，而非强制 HOLD 标签。
- 不保存或训练不可验证的私有 chain-of-thought；训练目标是可审计的简洁投资论证、证据与决策。

### 7.4 模型路由与成本控制

- quick model：资料压缩、字段提取、schema 修复和低风险汇总；
- deep model：牛熊综合、冲突解决和最终决策；
- 规则/小模型：指标计算、引用验证、标签与风控，避免让 LLM 做确定性数学；
- 基于输入复杂度、证据冲突、缺失率和置信度做路由；
- 对相同数据快照缓存分析师结果，对重复公共上下文使用 provider 支持的 prompt caching；
- 报告每个决策的请求数、input/output tokens、延迟和估算费用。

“稀疏注意力”和“KV cache 优化”只属于自托管推理后端优化，不包装成交易 alpha。单 Colab 主线优先采用较小模型、短上下文、证据检索与量化，而不是修改大模型注意力内核。

## 8. 回测与统计机制

### 8.1 信号、仓位和执行

五类动作默认映射为目标风险暴露，例如 `[-1.0,-0.5,0,0.5,1.0]`，但必须另做校准。执行规则：在决策数据全部可用后的下一可交易 bar 成交，禁止同日收盘价既作输入又作成交价。

当前可运行的单次评估基线固定为 7 个交易日，并同时输出 3/15 日诊断窗口；
标签的中性带由决策日前 20 日波动率和往返成本共同确定。首个历史 artifact
曾允许模型自行选择 14 日，因此评估结果保留原始 horizon，但按预注册的 7 日
政策评分。下一阶段再把相同规则扩展到多日期、多 ticker walk-forward 样本。

组合层加入：

- 单资产和总杠杆上限；
- 波动率目标和单资产风险预算；
- 行业/相关性约束；
- turnover penalty、佣金、bid-ask spread 和滑点；
- short borrow cost、借券不可得与熔断/停牌；
- 最大回撤触发和 stale signal 到期。

### 8.2 时间切分

- 严格 chronological split；不用随机拆分日期。
- 使用 walk-forward：训练窗 -> 验证窗 -> 测试窗，阈值和超参仅在训练/验证确定。
- 由于 3/7/15 日标签重叠，在切分边界使用 purge + embargo，至少覆盖最大 horizon。
- 同一天跨 ticker 的相关样本不得被拆到训练和测试两侧造成横截面泄漏。

### 8.3 指标

- 分类：macro-F1、balanced accuracy、ordinal MAE、混淆矩阵、Brier/ECE。
- 排序：Spearman IC、rank IC、分位数组合 spread。
- 投资：年化收益、波动率、Sharpe、Sortino、Calmar、最大回撤、turnover、胜率、profit factor。
- 风险：VaR/CVaR、beta、行业集中度、long/short 分腿贡献。
- 推理：schema 成功率、引用精确率、事实一致性、abstain 覆盖与选择性准确率。
- 系统：延迟、tokens、API 成本、峰值显存和失败率。

使用 block bootstrap 或 stationary bootstrap 给主要指标置信区间；报告多重比较校正。与 buy-and-hold、等权、随机但同分布动作、简单动量、均线/RSI、纯数值模型和单 agent 基线比较。

## 9. Trading-R1 训练链路再实现

### 9.1 数据构造与蒸馏

- 初期 1k–5k 高质量样本，跑通后再扩容，避免一开始追求论文 100k。
- teacher 只输出可公开训练的结构化分析，不要求或存储隐藏 CoT。
- reverse reasoning 改写为“decision-conditioned rationale synthesis”：输入原始证据与已知训练标签，生成短而可核验的论证，再由验证器拒绝引用错误、时间错误、标签不一致样本。
- 防止标签泄漏：teacher 可在生成 target 时看到标签，但 student input 不包含标签；任何文字中泄漏未来价格/收益的样本必须过滤。
- 去重按 ticker、日期、新闻 URL、语义近邻和模板相似度多层执行。

### 9.2 三阶段课程

每阶段使用独立 adapter 并保留前一阶段评测，避免灾难性遗忘。

**Stage I — Structure**

- SFT 学习完整 schema、章节覆盖和解析稳定性。
- 奖励：合法 schema、必需字段、章节顺序、长度边界、无多余文本。

**Stage II — Claims**

- SFT 学习 `claim -> evidence IDs -> counter-evidence`。
- 奖励：引用存在、事实/数值匹配、时间有效、自然语言蕴含、反证覆盖。
- 负样本包含错引、伪造数字、未来新闻、来源不支持和观点-证据冲突。

**Stage III — Decision**

- SFT 学习五类动作、期限、风险和失效条件。
- 奖励结合 ordinal decision score、风险调整结果、turnover 和 drawdown；仅用训练 episode 的未来结果。
- 决策奖励不得压倒证据奖励，避免输出投机捷径或恒定 bullish policy。

### 9.3 奖励函数

总体形式：

`R = α R_structure + β R_claim + γ R_decision - λ R_risk - μ R_cost`

- `R_structure`：schema 合法性、完整性与简洁性；
- `R_claim`：引用有效、事实一致、时间合法和蕴含分；
- `R_decision`：五类 ordinal 距离分 + 截断后的净收益/波动调整分；
- `R_risk`：过度杠杆、超仓、回撤、低置信度高仓位惩罚；
- `R_cost`：turnover 和交易成本。

每个分量先归一化并单独记录。市场回报噪声大，因此加入过程验证 gate：证据-论证-决策三角一致性不达标时，结果奖励被降权，而非用偶然收益奖励错误推理。

### 9.4 训练方法顺序

1. QLoRA SFT（必做）；
2. 通过好/坏 thesis 对做 DPO/ORPO（推荐的单卡过渡）；
3. Stage I/II 小规模 GRPO（结构与证据奖励稳定、易验证）；
4. Stage III 小规模 GRPO（最后做，必须监控 reward hacking）；
5. 完整三阶段 RFT 仅作为多卡扩展目标。

GRPO 每个 prompt 需要多条 rollout，显存之外还受生成时间限制。单卡建议 Qwen3-4B、LoRA、4-bit base、短上下文、较小 group size、梯度累积和独立 vLLM rollout（资源允许时）。先在数百样本证明奖励方向，再扩至数千，不能直接用 100k。

## 10. 按难度递增的实施路线

### Phase 0 — 项目冻结与实验协议（0.5–1 天）

- [ ] 建立独立 git 仓库边界，避免当前父目录仓库污染本项目。
- [ ] 写环境锁、配置 schema、密钥模板和数据许可清单。
- [ ] 固定 v0.3.1 commit、Python/CUDA/依赖版本。
- [ ] 预注册主假设、指标、切分和基线，避免结果后调参。

**Gate:** 新 Colab runtime 可重复安装；无密钥或数据进入 git。

### Phase 1 — TradingAgents v0.3.1 原样复现（1–2 天）

- [ ] 克隆/固定上游 tag，运行官方 CLI 和 Python 示例。
- [ ] 用最便宜的受支持模型完成单 ticker smoke test。
- [ ] 保存完整 provenance、响应、动作、耗时和费用。
- [ ] 将非确定性、API 错误和数据缺失记录为已知偏差。

**Gate:** 同一快照可重复回放；结构化动作可解析；测试通过。

### Phase 2 — 数据快照与防泄漏回放（4–7 天）

- [ ] 实现 point-in-time schema、快照缓存和质量审计。
- [ ] 构建小型 universe（建议 SPY、QQQ、AAPL、MSFT、NVDA）。
- [ ] 建立确定性特征和历史 replay runner。
- [ ] 加入专门的未来数据诱饵测试，验证系统会拒绝泄漏。

**Gate:** 随机抽查的每条证据都满足可用时间；测试可自动阻止未来数据。

### Phase 3 — 可信回测基线（3–5 天）

- [x] 单次 BUY/HOLD/SELL 动作的下一 bar 执行、成本感知标签与多 horizon 诊断。
- [ ] 组合仓位映射、完整交易成本与 short 约束。
- [x] 实现固定 7 日标签的 walk-forward 日期调度、purge/embargo 与简单基线。
- [ ] 在 period-aware SEC 提取通过后运行付费的 walk-forward test folds。
- [x] 实现默认单日期的 Gemini request/cost gate、stage resume 与自动 7 日评分。
- [x] 运行并审计 2024-11-07；保留错误预测和 protocol-v1 语义缺陷。
- [x] 用 protocol v2 验证 2024-11-14：schema、引用 audit、7 日协议和成本记录均通过；预测 HOLD，实际标签 BUY。
- [x] 用 archived notebook 08 完成剩余三个日期并生成 protocol-v2 首折汇总：4/4 高置信度 HOLD、4/4 实际 BUY，确认系统性趋势漏判。
- [x] Protocol v3：离线验证三分类概率、趋势锚、新鲜度和模态贡献 schema，未在验证前进行付费推理。
- [x] 冻结 v3 趋势锚与 ±0.20 阈值；完成未见 fold 2 的无标签 evidence/anchor preflight，六个日期均 eligible。
- [x] 用 notebook 10 运行预注册的 2024-12-13：BUY 命中，净收益 +2.01%，但发现 macro/news/sentiment attribution 缺失。
- [x] 用缓存免费重审 v3，确认 `MISSING_MODALITY_CONTRIBUTION` 且零增量费用。
- [x] 用 notebook 11 运行 2024-12-20：六模态 audit 通过，但高置信度 BUY 实际 SELL，净收益 -0.66%。
- [x] 冻结 protocol v4 并完成 fold 2：5 个正式样本准确率 0.60；非重叠成本后收益 +1.26%，但标签全为 SELL。
- [x] Fold 3 免费 preflight 完成：6/6 eligible，冻结 anchor 覆盖 SELL/BUY/HOLD 多种状态。
- [x] 用 notebook 13 完成全部六个预注册 fold-3 日期：实际 66 requests / $2.20；三分类
  accuracy/balanced accuracy 均为 0，非重叠成本后收益 -1.14%。
- [x] 确认 fold 3 的 Gemini 最终动作与 frozen deterministic anchor 为 6/6 一致，未展示
  相对免费锚的方向增量价值；在完成离线增量价值/消融审计前停止新的付费 folds。
- [ ] 免费重跑 notebook 13 的最终 report cell，固化 anchor agreement、双方 accuracy 和
  disagreement 明细；随后跨 fold 2–3 汇总，但不据此回调 v4 参数。
- [ ] 在新的预注册 holdout 上比较 anchor-only、LLM-with-anchor 和独立 LLM ablation，并生成
  适合小样本的不确定性区间。
- [x] 修复 compact 丢弃 10-Q：inline XBRL 季度/分部提取、SEC 历史 shard discovery、
  earnings 8-K exhibits 和事件覆盖 gate；版本 compact-evidence-v3。
- [x] 实现独立五分类 forward label generator：3/7/15 日、历史波动率、每 ticker
  train-only quantiles、15-session maturity purge；这是 Trading-R1 前向改编版。
- [x] Notebook 14 串联 CPU 数据诊断和多 ticker 标签构建，零 Gemini 调用。
- [ ] 在 Colab 运行 notebook 14，确认 2025 年 2 月使用 FY2025 Q1，核查 blocked 日期。
- [ ] 补 earnings exhibit 数值/management guidance/consensus surprise 的历史源与提取，
  然后再决定新 holdout 消融；未具备数据时保持显式缺失或 blocked。
- [x] 实现 immutable training-readiness builder：exact-date join、future/maturity/boundary
  拒绝、split/modal coverage、JSONL/manifest hashes 和 balanced expansion queue。
- [x] Notebook 15 在 CPU 上生成 1,000/120/120 readiness 报告，不调用 Gemini 或启动 SFT。
- [ ] 运行 notebook 15 并按 manifest 的真实缺口设计可缓存、事件驱动的历史 evidence
  expansion；不得为通过 gate 而降低样本要求。
- [x] 首次 readiness audit：仅 5 个 AAPL test pairs；1,883 个 label dates 缺 current
  compact，60 个 validation boundary rows 正确 purge；当前 validation capacity 108 < 120。
- [x] Collection queue 增加 capability gate：现阶段仅 AAPL 可执行，MSFT/NVDA/SPY 不得
  误入 Apple-specific evidence pipeline。
- [ ] 扩展 label 日期范围并重新冻结 validation boundary，使 120 validation 与 120 test
  在成熟标签层面可达；实现 MSFT/NVDA issuer profiles 和 SPY ETF profile 后再扩 evidence。
- [x] Notebook 16：AAPL/MSFT/NVDA 六日期 CPU 试采集；通用 issuer 财务字段、共享 SEC
  discovery snapshot、按日期 checkpoint 和独立 readiness 诊断。
- [ ] 在 Colab 验证 MSFT/NVDA 实际 filings、字段覆盖与 cutoff；通过前不开放千日期队列。
- [ ] SPY holdings/NAV 历史数据源与 ETF profile、批量 market snapshot materializer。

**Gate:** 会计恒等式、现金/仓位和费用测试通过；零成本与有成本结果均报告。

### Phase 4 — 结构化 thesis 与引用验证（4–7 天）

- [ ] 实现 Evidence/Claim/Decision schema。
- [ ] 给所有证据稳定 ID，加入 citation verifier 和 abstain。
- [ ] 修复或隔离解析失败，不允许静默默认 BUY/HOLD。

**Gate:** schema 成功率 ≥99%；所有决策都可追到数据快照；伪造引用测试被拒绝。

### Phase 5 — 标签与监督数据（4–7 天）

- [ ] 再实现 3/7/15 日、20 期波动率、0.3/0.5/0.2 信号。
- [ ] 编写阈值拟合/冻结和边界 purge 测试。
- [ ] 生成 1k–5k verified SFT 样本和 model/data cards。

**Gate:** 标签可从 manifest 完全复算；student input 不含任何未来信息。

### Phase 6 — QLoRA SFT（2–5 个 A100 session）

- [ ] Qwen3-4B 主线；7B/8B 仅在 4B 稳定后做对比。
- [ ] 依次训练 Structure、Claims、Decision adapters。
- [ ] 对比 base、单阶段 SFT 和课程 SFT。

**Gate:** 格式/引用显著改善，验证集决策质量不退化；训练可恢复。

### Phase 7 — 偏好优化与小规模 GRPO（3–10 个 session）

- [ ] 先 DPO/ORPO，再 GRPO Structure/Claims，最后 Decision。
- [ ] 奖励单测、分量分布和异常输出监控。
- [ ] 做 reward weight 与 group size 消融。

**Gate:** 没有恒定类别坍缩、长度投机或虚假引用；测试集提升有置信区间。

### Phase 8 — 自适应多智能体创新（4–7 天）

- [ ] 依据冲突/缺失/不确定性动态选择 agent 与辩论轮数。
- [ ] 引入共享 evidence ledger，避免重复抓取和上下文膨胀。
- [ ] 用校准置信度控制仓位，而不是把语言置信度直接当概率。
- [ ] 测试性能-成本 Pareto 前沿。

**Gate:** 在同等或更低成本下改善主指标，或在相同性能下显著降成本。

### Phase 9 — REAM 与部署压缩（可选，难度最高）

- [ ] 先在单卡可处理的小型 MoE 上跑官方 REAM。
- [ ] 校准集比较通用/数学/代码/金融信息混合比例。
- [ ] 与原模型、纯 expert pruning、4-bit 量化比较。
- [ ] 仅在多 GPU/大 RAM 环境评估 GLM-4.5-Air-REAM；单 A100 使用托管 endpoint 或更小模型。

**Gate:** 金融评测下降在预设容忍度内，且显存/吞吐收益真实可测。

## 11. 单张 A100 的算力预算

| 工作项 | A100 40GB | 现实判断 |
|---|---:|---|
| TradingAgents + API LLM 推理 | 足够 | GPU 多数时候并非瓶颈，可先用 CPU runtime |
| 本地 4B/7B 4-bit 推理 | 足够 | 可留出合理 KV cache |
| 4B/7B QLoRA SFT | 足够 | 控制 2k–8k context、batch 和 checkpointing |
| 14B QLoRA SFT | 有条件 | 降 batch/context，速度慢，需实测 |
| 32B 4-bit 推理 | 有条件 | 短上下文可行，训练余量小 |
| 70B 4-bit 推理 | 不作主线 | 权重已接近 40GB，需 offload/极短上下文 |
| 4B 小规模 GRPO | 可行 | rollout 慢；小 group、小数据、分 session |
| 7B 完整三阶段 GRPO/100k | 不现实 | 需要多卡和长期稳定作业 |
| GLM-4.5-Air-REAM 82B F32 | 不可行 | 模型卡约 164GB，仅权重即远超显存 |
| 从 110B 原模型执行 REAM | 不可行 | 合并还需原权重与工作内存，通常需多卡/大 RAM |

Colab 风险包括 session 中断、磁盘不足、GPU 型号不保证和后台任务被终止。所有长任务必须：保存到持久存储、每 N steps checkpoint、记录已处理样本 ID、支持幂等恢复，并把原始数据和大模型权重放在对象存储/Hugging Face/Drive，而非临时盘唯一副本。

## 12. 消融矩阵

最小可发表矩阵按单变量递增：

1. TradingAgents v0.3.1 原始基线；
2. + point-in-time 数据；
3. + 结构化 schema；
4. + evidence ledger/citation verifier；
5. + 波动率五分类标签与校准仓位；
6. + curriculum SFT；
7. + DPO/ORPO；
8. + GRPO structure/claims；
9. + GRPO decision；
10. + adaptive routing/debate；
11. + 量化或 REAM（部署指标，不混入 alpha 结论）。

每个版本固定数据、ticker、时间切分、执行模型和预算。LLM 非确定性至少跑 3 个种子/重复；API 模型无法固定 seed 时，报告重复分布。

## 13. 主要风险与停止条件

- **源码不可得：** Trading-R1 未发布，明确称“论文再实现”；不编造缺失超参。
- **数据许可/历史快照不可得：** 缩小结论为可用数据源上的复现，禁止把当前新闻伪装成历史快照。
- **回测过拟合：** 测试期只运行一次主分析；测试结果不可反向调奖励或阈值。
- **收益奖励噪声：** 过程奖励 gate、clipping、多个市场阶段和 bootstrap。
- **类别坍缩：** 监控预测熵、类别分布、per-class recall 和恒定策略基线。
- **成本失控：** 先缓存和小样本 dry-run，给每轮实验设置 token/API 上限。
- **单卡 OOM：** 自动降低 context/batch/group size；仍失败则退到 4B，不通过不透明 CPU offload 假装可扩展。
- **无统计提升：** 若连续两轮预注册 walk-forward 测试均无改善，停止扩大训练，优先审计数据与目标，而非继续堆模型。
- **安全边界：** 第一版只 paper trading；实盘需另行完成密钥隔离、订单限额、人工批准、kill switch、监控和合规审查。

## 14. 最终交付物

- 固定 v0.3.1 的可重复环境与 Colab notebooks；
- point-in-time 数据 schema、manifest 和审计报告；
- 历史 replay 与事件驱动回测器；
- Trading-R1 风格标签器、结构化 thesis 和奖励实现；
- 4B/7B adapters、model card、训练/恢复脚本；
- 全部基线、消融、置信区间、成本和失败案例报告；
- 可选 REAM 小型 MoE 压缩报告；
- 一份明确区分“复现结果”“再实现假设”“原创改动”的最终研究报告。

## 15. 参考资料与版本事实

- TradingAgents v0.3.1：https://github.com/TauricResearch/TradingAgents/tree/v0.3.1
- TradingAgents 论文：https://arxiv.org/abs/2412.20138
- Trading-R1 论文：https://arxiv.org/abs/2509.11420
- Trading-R1 公共仓库（当前仅发布预告）：https://github.com/TauricResearch/Trading-R1
- REAM 论文：https://arxiv.org/abs/2604.04356
- REAM 官方实现：https://github.com/SamsungSAILMontreal/ream
- GLM-4.5-Air-REAM 模型卡：https://huggingface.co/bknyaz/GLM-4.5-Air-REAM
- GLM-5 技术报告（更正后）：https://arxiv.org/abs/2602.15763
- DeepSeek V4 Pro 新闻链接仅作产品背景，不作为方法或复现依据：https://www.c114.net.cn/entnews/78824.html

## 16. 下一步执行顺序

计划获确认后，不立即开始训练。下一次提交按以下顺序执行：

1. 初始化本项目的独立 git 边界与 `.gitignore`；
2. 固定 TradingAgents v0.3.1 并记录 commit；
3. 创建 Colab 安装 notebook 和配置/密钥模板；
4. 跑通单 ticker smoke test；
5. 保存第一个可复查的 baseline artifact；
6. 再进入 point-in-time 数据与回测实现。

## 17. 当前执行状态（2026-09-22）

2026-09-23 更新：notebook 21 的 25 样本控制实验仅拟合到 32%；last-token probe
macro-F1 约 0.269，但 log loss 1.800 仍差于先验。下一步运行 CPU notebook 22，
复用缓存检查分类头拟合、梯度/参数更新及 balanced/unweighted 固定 probe 网格。
分类改善和概率质量分开报告；之后才决定是否进入 live LoRA 梯度与保存加载核对。

- decision-only SFT v1 已完成，但完整答案评分与 greedy generation 均在 validation
  上预测 120/120 个 `BUY`，确认类别坍缩；该结果保留为失败基线。
- notebook 20 改用五分类 sequence-classification head，使每个样本只有一个对称的
  class target，并对训练集做固定 seed 的类别平衡。
- v2 只用 validation 选择 checkpoint。只有类别覆盖、balanced accuracy、macro-F1
  和 log loss 同时通过 gate，才会冻结方法并采集新的未来 holdout。
- 已使用的 v1 frozen test 不参与 v2 调参或 promotion。
- notebook 20 的 v2 虽输出多个类别，但 balanced accuracy 与 log loss gate 未通过；
  `20–38` 的日志 loss 在核对梯度累积归一化前不得直接解释为样本交叉熵。
- notebook 21 固定诊断顺序为 loss/pooling → 25 样本拟合 → train/validation 差距 →
  market-only 与 frozen-embedding probes → 后续实验分流。validation 继续作为开发集，
  不得作为独立性能证明；本轮不读取 frozen test，也不自动启动重训。
