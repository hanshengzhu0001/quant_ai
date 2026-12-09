# ADR0039 — 新公司事件扩展、预期核对及时间外复核

2026-11-08，Accepted；已完成采集、封存预测、两轮 CPU 数值评价。没有GLM、SFT或交易晋级。延续ADR0038；旧63事件语料未继续调参。

## 实际扩展

固定新增AMD、INTC、TXN、AMZN、META、GOOGL、WMT、JPM，不按收益选择公司。覆盖半导体、平台、零售与银行，但仍是大型存续公司便利样本，存在幸存者偏差，不能代表全市场。公司CIK通过SEC submissions核对名称。

- 2020–2025：195份Item2.02候选公告，180份季度收入表通过机械检查；15份不支持的公告留在市场对照人口，财务字段保持缺失。
- 新2026H1：16份公告，15份可解析。
- 共211份候选事件、195份可解析收入源；不是211个独立市场环境，也不保证所有公告都是首次完整季度业绩。
- 第一轮179个训练事件、16个2025H2评价事件；第二轮195个训练事件、16个2026H1评价事件。第二轮允许第一轮已成熟样本进入扩展训练，算法参数不变。
- 官方filing-index的Accepted按America/New_York解释，保留submissions JSON原时间作审计，不盲目把所有JSON尾缀Z都当作已验证UTC。09:00ET截止，下一可用开盘进入、第七session收盘评价；市场输入止于之前完成session。
- 两轮分别在打开其评价标签前写出预测、模型与输入哈希。第一轮标签已看后才提出第二轮主假设，明确计入自适应研究次数。不是两次完全独立、同时预注册的确认实验。

## 修复与核对

- AMD收入表可能为“本期、上季度、去年同期”；按列日期定位，不直接取前两列。
- Amazon/Alphabet存在升序年份；按日期找本期和同期。Amazon分部表不得冒充合并总销售额。
- Walmart使用总收入，不能混成仅net sales；JPM只用reported total net revenue，不与managed revenue混用。银行不强套gross-profit字段。
- 收入同比保存raw hash、table/row、numeric-cell indices、完整header/row quote；抽查每家公司首末可解析源共16个表。属于assistant源文档核对，不是独立人工gold。
- AMD/TXN/AMZN的明确季度收入outlook可匹配；第一轮16个评价事件有6个公司估计匹配，第二轮有4个。其他公司缺失保留，不把全年目标或同比增长当作consensus surprise。
- 另发现AMD2022-10-06初步收入更新：$5.6bn对原$6.7bn，修订-16.42%。另建`preliminary_estimate_updates.jsonl`，不把初步估计伪装成完整actual。它没有被暗中插入已冻结模型；当前数值臂仍是受支持的季度outlook匹配，不能声称完整覆盖所有期中修订或分析师预期。

## 冻结的对照

相同事件、相同市场特征、训练集issuer中位数先验。两个forest臂均200树、depth2、leaf5、absolute-error、seed42；不调参。N仅增加收入同比、同财期此前公司outlook差及缺失指示。全部scaler/imputer/拟合只读训练。原始七日收益MAE是主评分；方向单独报告。

| 时段 /16事件 | issuer先验 MAE pp | 市场 MAE pp | 市场+披露 MAE pp | 市场方向命中 |
|---|---:|---:|---:|---:|
| 2025H2新公司对照 | 3.744 | 3.277 | 3.746 | 12/16 |
| 2026H1时间外复核 | 6.110 | 6.070 | 6.028 | 5/16 |

第一轮预定主比较N对M的MAE差+0.469pp，失败；不能只展示市场臂优于先验便宣称文本成功。市场臂相对先验MAE约低12.48%，成为第二轮待确认假设。

第二轮主比较M对issuer先验，MAE差-0.040pp，仅约0.66%改善。预注册门槛为总MAE更低、两个季度均更低、至少5/8公司更低；实际仅总MAE通过，Q2更差且仅3/8公司更低，confirmation=false。方向率同步退化。不能靠MSE或次要N臂的小幅改善替换失败的主结论。各轮只有两个季度cluster，不制造可靠显著性区间。

## 工程与保存规则

`issuer_events.py`、`issuer_estimate_updates.py`负责源数据；`issuer_event_study.py`把forecast和evaluate分为独立阶段。测试实际拦截forecast期间任何held-out target调用。模型序列化后预测一致；配置/原始源/价格/特征/预测/模型哈希封存。旧source代码按hash保存于`artifacts/research_code_snapshots/`。

第二轮报告需按新配置读取M对先验而不是第一轮N对M的主比较；该report-only修复后重新封存，两个版本预测逐值一致，均在打开第二轮标签之前生成。未完成评价的版本保留。第一轮stdout日志flush的manifest元数据修正单独留痕，分数与预测未改。

Notebook34直接查看已执行结果，默认不下载、不重训。产物：

- `artifacts/issuer_expansion/expanded_v1_20261108_01/`：2020–2025原始源、价格、catalog及源核对
- `artifacts/issuer_expansion/forecast_v1_20261108_01/`：第一轮封存与评价
- `artifacts/issuer_expansion/confirmation_sources_v1_20261108_01/`：2026源及价格
- `artifacts/issuer_expansion/confirmation_dataset_v1_20261108_01/`：按hash合并的source-only历史
- `artifacts/issuer_expansion/confirmation_forecast_v1b_20261108_01/`：规范第二轮封存与评价

## 决定

实测的局部改善存在，但没有稳定通过时间外门槛。停止本轮，不打开第三个时间窗口追分；不启动SFT或扩大多agent。下次若继续预测研究，应先验证真正的预期修订/公告新信息覆盖和独立源gold，并以独立预注册的新研究检验增量；当前同比/有限outlook特征不足以晋级。七日预测误差不是组合利润；公司行动现金、执行延迟和成本仍需独立经济验证。
