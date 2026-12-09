# ADR0036 — 文献驱动的事件信息pilot与时钟修订

日期2026-11-08；状态：候选设计已接受、时钟审计已实现；新预测协议/模型尚未运行。延续0033–0035，保留旧产物和失败门槛。

## 为什么调整

M/F/E每日预测缺乏稳健增量，且重复季度事实的日样本远多于独立信息事件。新增原始文献表明有必要区分新信息/旧消息、意外变化/水平值、公告初始反应/后续漂移，并控制共同风险。不能据此承诺预测提升。

已执行纯时间审计：25个开发日期内earnings事件，daily16:00协议均比候选09:00盘前协议晚一个交易日入场。未读取收益，因此这是排程证据，不是可交易优势。旧协议仍正确记录其既定行为。

## 决定

- 增加独立`event-information-pilot-v1`设计：09:00ET信息截止、同日09:30开盘入场、七个交易日持有。迟到数据/处理失败ABSTAIN，禁止当日OHLC进入盘前特征。新协议必须单独版本化。
- 首先解决Ex99当时可用的数值、同财期此前指引和实际值之差、披露新颖性；不以之后10-Q代替事件时刻证据。
- 补SPY和价格/公司行动口径，使用历史风险背景；beta调整目标仅为归因，不冒称市场中性可执行收益。
- 财经词典/小型encoder作为廉价文本对照，GLM用于可定位事实抽取。语调、增长和指引差异不得混称consensus surprise。
- 有足够历史和拆股一致尺度前不使用传统SUE；没有历史consensus就不报告分析师beat/miss。
- 先完成事件工程pilot和盲于收益的抽取验收，再冻结少量模型；不继续旧日期的提示词、anchor、horizon选优或decision SFT。

## 来源与限制

[文献表、具体字段与实现顺序](../research/2026-11-08-literature-redesign.md)包含PEAD.txt、Heston/Sinha、Tetlock、Loughran/McDonald、FinBERT及风险暴露研究的原始来源。

`Financial Statement Analysis with Large Language Models`已被作者撤回；其结论不作为当前设计依据。词典版本、预训练模型记忆、事件可用时间、缺少consensus/日历以及股票池选择偏差仍需记录。

代码时钟审计：`scripts/audit_event_entry_timing.py`；结果：`artifacts/research_design/event_timing_20261108_final/report.json`。三项测试通过。新收益模型、独立验证、经济收益和SFT晋级尚未完成。
