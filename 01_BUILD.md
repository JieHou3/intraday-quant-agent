# 01 | 从空目录到可核对的交易系统

实施分期：先只做 T0 至 T3。T4 才接模型，T5 做独立评估，T6/T7 才做订单与生产。单人可按步骤验收，无需多个岗位。首轮优先读 [05](05_FINDINGS.md)；下文生产要求保留为后续验收依据。

## T0 工程隔离与复现

1. 新工程只导入审过的源码。建议 Python 3.11，按研究、GPU、交易拆环境。使用 pyproject.toml 和带哈希的锁文件。研究可选 numpy、pandas 或 Polars、pyarrow、DuckDB、交易所日历库、scikit-learn、CatBoost。GPU 单独固定 torch、CUDA、Kronos commit 和权重 SHA。执行仅保留推理依赖、数据库和一个券商 SDK。记录 OS、时区库、GPU 型号、随机种子和版本。先在干净机器 CI 重装。
2. 首轮仅需 research/data.py、features.py、engine.py、strategies/、evaluation.py 五项职责，尽量复用已验证函数和离线测试。仅研究环境；GPU 锁、生产数据库、Web 前端、Docker、OMS、发件箱和审批工作流延后。研究端无真实交易权限，未来标签隔离于决策路径。
3. 先定义 MarketEvent → Snapshot → Candidate → Forecast → TargetPosition → RiskDecision → Intent → BrokerEvent → Ledger。策略是 (snapshot, prior_state, frozen_model) 到意图的确定函数。成交只由仿真或券商回报产生，状态只能由持久事件重建。数据、特征、风险、持仓逻辑共用，时钟与成交适配器可替换。
4. 先用 artifacts/<run_id>/ 下的 JSON 配置和哈希、CSV 或 Parquet 事件、交易、逐日盯市、指标及失败记录。不可覆盖旧数据，临时文件校验后发布。单写者事务库与重启恢复留到 T6。

验收：空环境离线合成回放两次，除运行 ID、生成时刻等元数据外事件和账本哈希一致。改变输入必须改变指纹。T6 再验收强杀重启从最后提交事件恢复，不重发意图。

## T1 历史 SIP、实时 IEX 与市场时钟

[Alpaca FAQ](https://docs.alpaca.markets/docs/market-data-faq) 说明，未订阅实时 SIP 时，历史 SIP 请求的 end 须至少早于当前 15 分钟。建议收盘后留 20 分钟以上余量，按实际权限验证。仅获取已授权开发日期。[Basic 实时美股](https://docs.alpaca.markets/docs/about-market-data-api) 仅覆盖 IEX。不得把历史 SIP 当免费实时信号；不付费、不自动切源、不用 SIP 回填 IEX 的缺口。

1. 先由评估员写日期白名单。先对 data/sip_3y 做只读清点与日历核验，记录本地来源、复权和到达时刻的不确定性。另行获准补数时，下载器用 [alpaca-py](https://github.com/alpacahq/alpaca-py) 的 StockHistoricalDataClient、StockBarsRequest、显式 DataFeed.SIP 或配对样本 DataFeed.IEX 和 1Min。按 symbol、交易日切分，UTC 起止、左闭右开本地再裁剪，验证分页、重复页与失败重试。记录条数和空日，限流后退避并断点续跑。历史用 raw 撮合，拆股日按已知公司行动换算历史价位或暂停并重置；禁止用未来复权价格决定股数。不要读根目录明文密钥。
2. 先采 TSLA、QQQ、SPY 已开放开发区间，后两者只作同步市场上下文。分区 parquet/feed=<sip或iex>/symbol=TSLA/session=YYYY-MM-DD/version=...。交易日历按 America/New_York，UTC 存储、夏令时、假期、提前收盘逐项测试。正常日预期 390 个 1m 槽和 130 个 3m 槽，不能假定每槽都有成交。
3. 获得授权后再接 [v2/iex 实时流](https://docs.alpaca.markets/docs/real-time-stock-pricing-data) 的 quotes、bars、updatedBars，保存原始到达顺序。历史分钟线没有当时的到达时间时，标记 availability=assumed，按 bar_end + 预注册延迟模拟。迟到更正只能影响其到达后的判断，同时保存首次版与修订版。重连期间先补历史、去重、校时、对账，缺口未消除不恢复信号。
4. 交易日开盘锚定聚合，[09:30,09:33) 含 30、31、32 三根，标记 end=09:33。所有子根已知才可触发。缺一标无效，禁止向前填造成交。15/60 分钟亦如此，尾部短根单列。跨标的只用 available_at 不晚于决策时刻的最近有效值，过期置缺失；缺失关键特征禁入。首版要求当前 3m 完整，指标窗口内缺口使相关指标无效，重新预热。记录因此放弃的机会和时长。
5. 交易日完整性必须独立审计。按星期、时段、标的统计分钟覆盖、最大断档、报价年龄、晚到、重复、异常价、价差。预先锁定数据质量门槛，缺失日保留日历行。无法估计盯市或持仓缺行情时标记 invalid 并阻断评分，不能记零收益。IEX 不可用则保持停开，审查覆盖问题，不扩大订阅。

验收：准备正常、提前收盘、夏令时前后、停牌、迟到、更正、跨标的不同延迟样本。更改未来一天数据后，之前所有快照和决策逐字节不变。昨日高低只来自前一交易日，开盘区间只在结束后生效，盘前不足记缺失，所有连接键 session 统一纽约日期。报告每列非空率并抽查。

## 核心数据字典

这是目标字段字典，无需首轮建十张表。用同一事件文件带 event_type 即可；先验收市场、特征、候选、模拟成交、资金和日历，预测标签留到 T4，券商委托与保护对账留到 T6。

金额持久化用定点十进制，时刻用 UTC 高精度，session 是美东日期。每表含 schema_version、run_id、symbol、唯一主键。原始记录只追加。

| 表 / 键 | 必须字段 | 对账要求 |
|---|---|---|
| market / event_id | feed, venue, event_time, received_at, available_at, seq, revision, OHLCV 或 bid/ask/size, flags | OHLC 包络、非负成交量、同键更正可追溯 |
| snapshot / snapshot_id | session, end, decision_at, max_available_at, feature_hash, freshness, regime, null_mask | max_available_at ≤ decision_at |
| candidate / candidate_id | snapshot_id, setup_version, side, invalidation, reason, shadow_prior_side, eligible | 包含拒绝、预测失败、无仓和跳过 |
| forecast / prediction_id | candidate_id, model_hash, fit_end, seed, q10/50/90, p_stop, p_first, expected_net, latency, decision, reject_code | 预测在结果前落盘，禁止事后覆盖 |
| label / candidate_id + horizon | entry_ref, t0, t1, label_available_at, mfe, mae, first_hit, net_cf, censored, policy_hash | 反事实用模拟标志，永不冒充实盘 |
| intent / intent_id | decision_id, account_alias, target_qty, current_qty, risk_budget, expires_at, client_id, status | 唯一幂等键和事务发件箱 |
| fill / execution_id | intent_id, broker_order_id, received_at, exchange_time, delta_qty, price, fees, cumulative_qty, correction_id | 重报不重算，撤销更正反向分录 |
| position / account + symbol + seq | qty, avg_price, cash, reserved_qty, open_orders, protected_qty, broker_asof, reconcile_state | 与券商、现金及成交三方核对 |
| trade / trade_id | entries, exits, side, qty, costs, reason, gross, net, mae, mfe, duration, realized_R | 零仓到下一次零仓一笔，反手拆两腿 |
| daily / session | open_equity, close_equity, external_flows, net, trades, green, intraday_dd, exposure, invalid | 全日历，账本净额与权益变化一致 |

## T2 唯一成交与风险引擎

- 事件顺序按可用时间、来源序号、固定优先级。先处理已生效订单及成交、更正和仓位，再完成 K 线和风险更新，最后生成新意图。禁止把未来的退出收益提前写入账户。任一时点只能使用当时已知的仓位和挂单。
- 基础仿真取意图到达后第一个可执行 1m 开盘，只有历史分钟时，开盘时间须严格晚于决策加处理延迟。例如 09:33:01 产生决定，最早 09:34 开盘。缺失或超时取消入场，不能以稍后有利价追补。实际下单另记精确时点。压力组在此基础上再延迟一根 3m 决策周期重跑。保护单和紧急退出不可故意延迟。
- 原仓保护价只可用此前已生效的值。多头触发价格取 min(open, stop)，空头取 max(open, stop)。已穿过保护位的新入场直接拒绝。新追踪线下一可执行时点才生效，已穿越时发退出意图，不能回填旧价。同一 1m 同触两边时做不利排序和乐观界对照。无法确定的同根入场保护，保守按先入后受损，另报敏感性。模拟基础价须在当根价格内，压力损耗单独列账。真实券商成交可能超出 IEX 包络，需核实来源，不得裁剪真实成交。
- 正常尾盘建议收盘前 15 分钟禁开新仓，前 10 分钟撤入场并主动平仓，前 5 分钟升级人工。相对日历动态计算。每分钟核对，直到零仓零挂单。缺最后行情、停牌、平仓失败不得编造卖价或隔日自动恢复。保留真实敞口、报警、暂停新增风险。
- 用预计最差成交价 P、初始失效价 S、整数 q、往返综合成本 C、额外跳空缓冲 G。先从 floor(min(3000, 可用名义额)/P) 向下搜索，要求方向正确且 q×abs(P−S)+C+G ≤ min(0.02×q×P, 单笔美元预算, 剩余组合预算)。研究预算暂用 60 美元上限，G 需单列情景，实盘预算未签则拒绝。比例超限时减仓可能无效，允许跳过。不得随意缩窄结构止损以通过。
- 历史 $0.35 每边对照算例：P=400，q=7，S=394，C=0.70，G=1.40，计划损失 44.10，小于 56 美元。S=391 则损失 65.10，拒绝。每次部分成交后按实际均价、数量复核，超预算撤余并按风险预案减险。保护只收紧不放宽。[止损触发不保证成交价](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins-15)，2% 是计划约束。另报实际超限次数和损失。
- 组合层净值以现金和持仓盯市，硬性核对总风险、可用购买力、同向科技敞口、信用与做空资格，挂单预占风险。仅单标的验收后再并发；相关仓位按统一压力冲击计算，不假设独立。

验收反例：旧多单买 408.43、7 股，当根最高 408.51，模拟卖 409.0022 必须失败。已生效多止损 100 跳空 98 成交用 98，空头镜像。加测入场即穿止损、逆向信号同根止损、反手双腿费用、最后一根持仓、零笔日、跨日、资金不足和组合未来泄漏。逐笔核对期初现金 + 卖出 − 买入 − 费用 = 期末现金。

## T3 到 T5 研究接口

T3 完成 [八组对照和跨源实验](05_FINDINGS.md)。先交逐笔、逐日和汇总表，图表延后。T4 接入 [模型与学习闭环](03_AGENT.md)，保留每个候选的无模型对照。T5 只读冻结包，禁止开发 Agent 读取保留行情、标签或单笔报告。

## T6 券商适配与 T7 运行

一个账户一个写者。首选 [Alpaca 官方 SDK](https://github.com/alpacahq/alpaca-py)，模拟环境显式 paper=True 并核验账户别名和域名。交易流订阅 [trade_updates](https://docs.alpaca.markets/docs/websocket-streaming)，REST 查单、未结委托、持仓、资金、日历及资产资格。做空按保守规则要求账户允许、标的可交易、shortable 且 easy_to_borrow，缺任一拒绝，记录限制和成本。[做空说明](https://docs.alpaca.markets/docs/margin-and-short-selling)。嘉信作为另一个 [官方 API](https://developer.schwab.com/) 实现，逐项核验授权、订单类型和事件能力，无法等价的能力禁用。独立验收后人工切换。

建议接口：get_clock、account、asset、quote、list_open、positions、get_by_client_id、submit、cancel、replace、events、reconcile。缺客户端键查询时必须提供等价的持久关联与未知状态阻断。密钥使用系统密钥库，交易和只读权限隔离，脱敏日志。禁止自动跨券商故障转单。

1. 风险通过后生成唯一 client_id，绑定账户、策略版本、标的、决策、方向、腿和尝试号。事务提交意图与风险预占，再发单。超时为 UNKNOWN，查明前禁止重发。确认未受理才能按新尝试号再试。
2. 状态 NEW → SUBMITTING → ACK → PARTIAL → FILLED，另有 CANCEL_PENDING、CANCELED、REJECTED、EXPIRED、UNKNOWN。撤单请求不等于成功。成交按执行 ID 去重，乱序或回报丢失重新拉取历史，持仓、资金和委托一致后才解锁。
3. 同向补单量 = 目标量 − 已核对持仓 − 仍有效同向入场余量。目标 7 已成 3 尚挂 4 则补 0。撤单确认前又成交 2，确认后持仓 5，最多补 2。保护退出单独跟踪，不算普通反向开仓。反手先平、确认零仓、确认原保护已撤、重新风控再开反向。
4. 每次部分成交立即核对券商端有效保护数量，验证所用订单类型的子单生效时间和撤改单竞争。无可靠保护时取消剩余、进入减险流程和人工处置。不得让两个独立卖单同时可将多头卖成空头。未知仓位先人工查证，禁止盲目平仓。
5. 断线、令牌失效、行情陈旧、时钟偏差、重复进程、保护缺失、超风险均锁定新增风险。停止按钮独立于 Agent，保持已确认保护和核对服务可用。重启先从券商拉取事实，完成逐笔核对和人工恢复。
6. [Alpaca 模拟说明](https://docs.alpaca.markets/docs/paper-trading)明确模拟撮合可参考 NBBO，不能证明队列、延迟、实际滑点和监管费用。模拟成绩单与 IEX 回放分列，解释每个差异。模拟前先做只观察不送单的影子运行，故障测试通过才进入模拟。

验收：重复回报、断线补报、送单成功但响应丢失、撤单晚成交、部分成交后进程崩溃、保护拒单、手工改单、停牌、凭据过期、提前收盘及同时双实例逐项留证。目标零重复单、零未解释仓差、零未处置隔夜、保护覆盖可核对。执行检查详见 [值班手册](04_OPERATIONS.md)。
