# ADR0045 — 成熟/未成熟历史事件分离与相同市场暴露对照

2026-11-09 UTC（本地2026-11-08）；Accepted，已完成。继ADR0044，继续收集未用于预测评价的新历史事件，不等待两年，不重训或按新结果更改阈值。

## 1. 冻结新的历史cohort

收集前固定`configs/historical_frozen_2026q4_partial_v1.json`：同8家公司、source2026-10-01至2026-11-08，label截至最近完成session2026-11-06，同一个211条历史训练的固定模型/hash、原完整反应session与下一open执行。复用相同请求范围的9个原始价格快照并记录原manifest hash，不重复下载。

收集到7份候选公告，7个预测先封存。3个七日窗口成熟：JPM、META、TXN。另4个明确pending：GOOGL预计2026-11-09、AMZN/INTC2026-11-10、AMD2026-11-13；这些日期来自交易日历，不含未来收益。WMT在本次source截止前没有公告，不能伪造一个事件。

未成熟标签保留在`all_prediction_status.csv`和report中，不填零收益、不删预测、不重算方向。成熟窗口只用于当前有结果的matched子集回放；它不是完整季度业绩，也不是截至当天包含所有未平仓位置的真实组合NAV。

首次回放遇到“只有3个成熟issuer却配置8个账户”的保护拒绝。修复为未活跃issuer保留其等额现金，不重新分配资金；失败产物保留，重试v1b与初始seal的7个预测逐值一致，无重训。新增测试核对这一资本边界。

## 2. 补充现金来源

TI官方表核对2026-10-15声明、ex/record2026-10-30、pay2026-11-10、每股1.52，另存source v2，不改旧v1。当前截至Nov6，已成熟TXN事件虽已退出，但约$3.4189权益仍是应收，不能提前认作到账现金。来源仍明确标注浏览文本提取（直接HTTP403），不冒充原始HTML。

## 3. 相同交易窗口和仓位的SPY对照

会计模块增加两个可选对照：

- `spy_selected`：完全相同的模型BUY/CASH、机会窗口、独立账户资本、50%目标仓位和成本，只把标的换成SPY。
- `spy_all`：所有相同事件窗口买SPY；仍是8个资金账户，不是8倍杠杆或continuous buy-and-hold。

不从评价收益估计beta或调节仓位，不改变股票预测。输出按原issuer命名的账户槽，其底层标的是SPY；禁止把这些CSV误读为买卖该issuer股票。价格和原股票账户使用同一快照及无分红复权的现金核算基础。当前SPY持仓窗口未产生应领分红。

| 同一账户/成本规则，净值收益 | 原股票模型 | 原股票always-buy | SPY相同模型信号 | SPY全部窗口 |
|---|---:|---:|---:|---:|
| 2025H2开发 | -0.3943% | -0.7417% | +0.4826% | +0.2371% |
| 2026H1开发 | +2.6143% | +1.2543% | +0.4018% | +0.6615% |
| 2026Q3完整历史cohort | +0.7706% | +2.4739% | +0.4136% | +0.7840% |
| 2026Q4仅3个成熟窗口 | +0.2441% | +0.4105% | -0.1532% | -0.2540% |

新历史时期股票模型相对相同SPY信号有正差，但仍落后原股票always-buy；不能把它简单说成全部来自市场上涨，也不能因此证明稳定stock-picking alpha。Q4很不完整且账户净值含尚未支付的分红应收。

## 4. 统计与保存

旧32条开发数据、Q3新增8条、Q4成熟3条分开标记。合计43成熟事件不等于43条独立样本外事件。新历史11成熟事件跨一个完整季度和一个不完整季度，仍不足以提供可靠时间cluster显著性。

SPY相关差异以逐事件美元P&L及cohort汇总保存。完整季度联合issuer重采样的混合6-block描述区间仍跨零，不当作confirmatory结果。旧统计模板的一/五季度文案在独立interpretation记录中纠正，数值、原report和manifest原样保留。后续代码使用通用“少量cluster”说明。

验证SPY/partial增加前后，前三个现金cohort的全部原政策/情景指标逐项完全相同。旧源、旧预测、失败回放、新版本均保留。

- `notebooks/40_partial_history_and_market_benchmarks.ipynb`：已执行viewer。
- `artifacts/historical_frozen/2026q4_partial_result_v1b_20261109/`：规范预测/成熟状态。
- `artifacts/cash_reconciliation/market_benchmark_v2_20261109/`：四个cohort、SPY、现金账本及应收。
- `artifacts/cash_reconciliation/market_benchmark_v2_statistical_interpretation.json`：解释文案纠正，不改变结果。

本轮仍不晋级SFT或实盘。模型未重训、原预测未改变、未按压力情景挑新执行时钟。Pending只有在相应真实历史bar出现后才能结算；未来更新应读取本次seal，而非重新预测后冒充旧预测。
