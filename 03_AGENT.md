# 03 | 自学习与自动规划

## 1. 三层学习，分开验证

| 层 | 学习材料与输出 | 何时生效 |
|---|---|---|
| 经验记忆 | 每次运行的假设、条件、数据质量、负结果、反例、异常、被否决原因。检索相同标的与状态，避免换名称重复试验 | 下一轮任务生成可见。保留集材料隔离 |
| 统计学习 | 已成熟的候选路径、真实及参考成本、预测与误差。再校准、更新成本模型、训练挑战者 | 只产生离线新版本或影子预测 |
| 交易决策 | 比较冻结版本、挑战者与无模型基线的增量、风险和操作一致性 | 独立评估、模拟、人工审批后才能部署。运行中不修改生产权重 |

当前已实现的是 [review.py](review.py) 规则诊断和可选 SQLite 复盘历史。它在给定事实后生成下一项任务。以下数据计算、循环调度、训练、监测、独立评估和生产控制由接手人按顺序实现。严禁把文本模型输出当作下单、部署或自动解锁命令。 首轮在离线文件上执行 T0 至 T3，以下服务是后续逻辑职责，不需要先部署。

## 2. Agent 服务拆分与最小权限

1. Recorder 只追加市场快照、模型版本、候选、意图和回报。交易前的理由不可修改。保存所有被拒机会，区分风险拒绝、数据缺失、模型拒绝、真实未成交。
2. Labeler 只在未来观察完成后生成 versioned 标签。临近收盘截尾分开处理。行情修订时产生新版本，保留最初可见快照。未平仓不能当亏损或零收益加入训练。
3. Auditor 独立从账本重算日净额、风险、压力与完整性，核对预测总数和候选数。生成输入摘要和证据清单并签名。无来源、漏行、跨账户、样本重叠、指标无法定义均阻断。生产中风险报警独立实时运行，无须等待本工具。
4. Diagnoser 运行复盘器，生成一个优先诊断。扩展版保存各项同时失败的次要证据。Planner 查阅记忆，从已批准的实验模板选择**一个**可证伪的变化，给出支持和反对证据、停止条件、计算预算。
5. Research Worker 只能读取开发分区，仅可运行白名单实验。无执行密钥，禁止改评估规则、日历分母和交易成本。代码变化经测试与评审。模型权重隔离存储，来源未校验禁止加载。
6. Challenger 与 Champion 读取同一实时快照，分别预测和维护模拟仓位。只有人工指定的生产进程有发单能力。Evaluator 使用独立账户权限和只读冻结包。风险负责人拥有独立停机与恢复权。

## 3. 自动闭环实现顺序

先实现一轮手动流水线，再加调度。任务键为 symbol + stage + input_hash + config_hash + revision。事务领取、租约超时、心跳和唯一键防重复运行。调度器只能看到授权数据范围。下面为拟实现伪代码。

```text
on completed_backtest or end_of_session or incident:
    persist immutable events and reconcile
    if safety alert or unknown state:
        lock new risk via independent controls
        create incident and notify owner
        return
    if sealed: route only to independent evaluator and return
    mature labels whose available_at <= cutoff
    reconstruct daily PnL, control PnL, cost and error attribution
    if invalid: quarantine and enqueue smallest regression case
    else:
        task = review(summary, ledger)
        store task + failing slices + counterevidence
        if task is maintenance, collect, review or park: route and stop
        proposal = select_one_preapproved_template(task, memory)
        validate signature, permissions, unused budget, date allowlist, prior trials
        if any check fails: stop with reason
        run baseline and one challenger on identical development folds
        compare paired results, update experiment history and queue next review
        stop when attempt, time, data or compute budget is exhausted
```

首轮特例：按 05 一次登记八组，每组一个固定定义，现金对照不计试验。成本和数据源是同版本必跑情景，不择优挑选。可分多天执行，八组完成前不根据中间收益修改规则。后续建议初始预算：每标的每轮一个机制、一个挑战者和一个固定对照。每天最多 3 个开发任务、2 GPU 小时、同一失败机制两版即暂停。仅为研究资源限额，交易次数不设配额。资源不足记录部分进度，不能把部分预测当完整结果。失败重试只允许幂等基础设施任务一次，性能不佳不能换随机种子重试。固定实验随机种子，再用预登记独立种子做稳定性核对。

## 4. 如何判断哪一层错了

对每个决策 ID 连接如下四条轨迹，使用相同起点、日历、风险预算，分别重放账户状态。对不同仓位路径的差异用日净额比较，不能直接累计所有重叠候选的假设收益。

- A：对应策略无模型模拟。B：同一组候选加过滤，按参考时点模拟。B−A 估计筛选增量。另对现金及 B0 比较全日收益。
- C：保持 B 的意图，按实际可见时间、排队、拒单与部分成交重放。C−B 估计执行可行性损失。没有真实订单的机会标为模拟。
- D：实际券商成交与费用账本。D−C 为剩余成交偏差，拆方向、成交量、费用和价格。A 到 D 的差额必须能逐日对上。模拟账户的 D 明确标 paper。
- 另算有符号执行损耗，买入为 (成交价−决策参考中价)×数量，卖出反号。再拆决策至提交、提交至到达、到达至成交、实际费用。没有有效价差快照则记 unknown。IEX 中价只作同源参考。

| 证据模式 | 先排除 | 下一轮只做一项 | 证伪方式 |
|---|---|---|---|
| A 已经亏，B 同样亏 | 时间对齐、跳空、费用、数据源 | 按时段和结构检查机制，只有重入归因明确才做 H01 | 跨折日净增量不正则归档 |
| B 预测有利，实测反向 | 标签偏移、缺失和幸存者偏差 | 以同期 M0/M1 为对照重校准 | Brier 改善但净额无增益，不晋级 |
| 方向正确但多次先碰止损 | 用未来极值初始化保护 | 固定入场比较一种结构跟随退出 | 回撤超预算或漏掉大波段，拒绝 |
| 赢家 MFE 高，实际留存低 | 真实成交滞后、尾盘强平 | 比较一种更及时的追踪触发 | 必须看全部交易及压力，不能只看赢家 |
| 跳过的好单多 | 跳过时真实是否有资金、可借与报价 | 回放去掉模型门控的一条影子策略 | 不可执行机会不计收益 |
| B 正而 C/D 负 | 日志错时、漏单、重复费用 | 固定策略校准时段成本或修复执行 | 成交误差未收敛禁止重训信号掩盖 |
| 利润主要靠单日 | 事件、跳空、单一方向 | 按周留一、去最佳日和状态拆解 | 缺乏复现先观察，不删除极端行情 |
| 新期特征分布变、表现下降 | 行情缺失、公司行动、权限与延迟 | 冻结特征比较滚动窗挑战者 | 漂移告警本身不能证明换模型更好 |

反事实样本只用于衡量机会质量，不作为真实收益。不要只对成交单学习。分开统计全部有效候选、模型允许、风险允许、已成交四种分布。未知可借性、无可靠报价或标签未成熟的样本单独报告。

## 5. 标记计算和再训练草案

在看结果前登记阈值，按标的和时段计算。下面是调试起点，低频样本先聚合，禁止直接当成生产风控值。

- 每日：核对完整率、延迟与持仓。风险、保护和对账事故即时处理。每次全量扫描最近 20 个完成交易日，参考过去独立 60 日。有效候选不足 100 个、执行完整交易不足 30 个时，相应侦测标为未知，另开收样任务，不能默认为通过。
- 执行：比较每边实际综合成本与同源冻结假设。按交易日区块估计平均超支下界，持续两次周评估下界大于零时 cost_gap=true。重大异常直接走事故。对纯回测 cost_gap 只表示模拟器明显偏离已有执行样本，暂无实盘证据时明确标注不适用，压力情景用 stress_net。
- 校准：每次保存预测概率 p、二元标签 y 和预测分位数。Brier=mean((p−y)²)。在训练分位点固定的概率桶内比较实际频率，输出每桶样本数和误差。若最近两周评估中相对冻结对照的 Brier 差值按日区块下界均>0，则 calibration_bad=true。无概率模型注明不适用。分位数覆盖另查 10%、50%、90%。
- 漂移：参考期对 ER、ATR/价格、相对量、点差和市场方向固定十分位边界，单列缺失。PSI=Σ(当前占比−参考占比)×ln(当前占比/参考占比)，小桶平滑后再归一。至少两列 PSI>0.20 且同期净增量恶化，连续两周才设 drift=true。先排除市场数据改变，再启动影子挑战者。阈值需开发期评估误报率。
- 每周：校准挑战者仅用历史折外预测与成熟标签。先逻辑校准，样本足够再测非参数校准。训练、校准、评价段按时序隔开。每月检查重新拟合需求，固定其他变量只比较同模型的滚动训练窗与旧权重。证据不足保持原版本。绝不因一笔亏损直接改参数。
- 每季度：评估员审核累积试验次数、拥挤状态、极端日、市场改变与新可用窗口。只有确定存在增量和充足独立样本，才重新登记挑战。生产版本异常先进入安全模式，不自动切到最近赢家。

## 6. 已交付的复盘器接口

使用 [虚构输入](synthetic.json) 复制结构。UTF-8 JSON，单次一个标的和一个版本。外部适配器负责口径、事件证明和真实性；当前工具只做基本字段与优先级检查。不要提交账户、明细交易或保留集指标。

| 字段 | 含义 |
|---|---|
| run_id / revision / source | 唯一证据编号、不可变版本、脱敏来源标识。不得将密钥、原始日志或可识别账户信息塞入 |
| mode / symbol | development、shadow、paper、live 或 sealed。标的在 policy 白名单内 |
| feed / start / end | development 用 sip 或已确认的 iex，shadow/paper/live 只接收 iex 信号摘要。纽约日期含首尾。旧摘要显式 archived=true 才返回 SIP_REPLAY。sealed 只接收上面五个元数据字段，不得含结果 |
| 开发必填 | primary_bps=3、stress_bps=6；metrics.net 是主情景，stress_net 是 6 bps，delayed_net 是 3 bps 加延迟，joint_net 是 6 bps 加延迟。以完整重放为准。checks.paired_feed_ok 仅允许在独立核对双源报告后设为 true，未核实则省略或 false |
| checks | integrity_ok、risk_ok、reconciled、cost_gap、drift、calibration_bad 均为布尔。上游无法核实则阻断并收样。无概率模型等不适用项由上游明记理由后才填 false |
| metrics | days 全部有效交易日，trades 完整交易，green_days 正净额日。达最低样本后还需 net、pf、payoff、正数 max_dd_fraction、ex_best_day、stress_net、delayed_net、paired_lower。金额 USD，比例为小数。paired_lower 为相对对照的日均净差单侧下界 |
| 输出 | diagnosis 为最高优先问题，action 为实际建议，goal、next_check 给出下一项。evidence_hash 覆盖输入与策略配置，仅是指纹。两个授权字段恒为 false |

优先级：封存元数据隔离 → 风险/对账 → 完整性 → 历史归档复现 → 执行偏差 → 样本不足 → 回撤 → 成本或延迟 → 漂移 → 校准 → 收益集中 → 交易质量 → 日稳定 → 增量不确定 → SIP 缺少配对证据时 FEED_CHECK → 人工复核。IEX 单份摘要的 REVIEW 也不能替代完整跨源评估。封存环境的事故另走独立告警。格式错误退出码 2，调用端须停止并报警；退出 0 只代表生成任务，不能解释成交易通过。

带 --ledger 才启用记忆。相同 run_id 和相同证据幂等，同 ID 内容冲突报错。按策略族、信号源、政策版本和环境用单独 SQLite 文件（例如 TSLA-PA02-sip-v2-dev.sqlite），避免八组互相触发 PARK。同标的同诊断达到两种开发 revision 时 PARK，后续保持暂停。生产版需扩展成 experiment_family + hypothesis_hash，防止改名重试。任何新系列需独立审批，不能清库绕过。当前库只保存摘要指纹、标的、版本和结果，原始证据由上游独立归档。

演示：虚构输入 62 天 120 笔，+72 美元，压力 −12，返回 COST。保留基线，下一版只改变预估毛优势是否覆盖压力成本的门控。若另一版本仍是 COST，账本返回 PARK。若出现仓差，必须优先 INCIDENT，即使 PF 很高。代码本身不会停止券商，停机必须由交易服务强制执行。

## 7. 长期记忆与发布

建议独立表 experiments、observations、hypotheses、counterexamples、model_registry、window_access、approvals、incidents。记录父子关系、失败标签、市场状态、特征和模型指纹、数据版本、曾尝试总数、效应与区间、证伪条件、下一项、责任人。把每次重大错误缩成单测和固定事件样本。记忆检索先按标的、时段、策略族、费用版本、失败类别筛选，再做相似度排序。

每个任务状态：PROPOSED → REGISTERED → RUNNING → AUDITED → REJECTED / PARKED / REQUEST_REVIEW。人工批准后才有 FROZEN → INDEPENDENT_TEST → SHADOW → PAPER → LIMITED_LIVE。任意节点可进入 QUARANTINED。旧模型、特征、配置与账本快照保留可追溯。回滚先停开仓、查仓和保护，确认旧版本兼容当前持仓后由人签字。无兼容版本时保持停开。
