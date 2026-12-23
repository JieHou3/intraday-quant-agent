# 日内交易研究与自动化系统 | 接手指南

交接版 2.1 · 2026-12-22 · 离线研究 · 未授权实盘或付费行情

**Gemini 每次从这里开始**：[协作收件箱](discussion/README.md) → [06 Gemini R2 报告](06_GEMINI_R2_REPORT.md) → [07 预测研究执行协议](07_PREDICTION_STUDY.md) → **[08 Gemini R3-P0 报告](08_GEMINI_R3_P0_REPORT.md)**。最新进度：R3-P0 已完成并写入 [001 回复](discussion/001_REPLY_GEMINI.md) 与 [TSLA-R3-P0-20261222 成绩单](artifacts/TSLA-R3-P0-20261222/scorecards/)（`B1`/`PA02` = `INSUFFICIENT / IMBALANCED`，`PA06` = `NO_SUPPORT`，建议暂缓 R3-H1，仅提议单一项 R3-H2 或停下）。不要重复 R2、启动 GPU 或打开保留集。

**阅读优先级**：当前任务以 07 和收件箱已确认事项为准，06 是 Gemini 的实测报告，05 与下文首轮路线是历史背景。01 至 04 的因果、风险与封存约束继续有效。下一轮建议与已批准操作分开记录。

**核心问题**　在流动性充足的美股中，能否用市场结构、趋势状态和未来路径分布，识别下行风险有边界、上行空间显著覆盖成本的日内机会，且在可执行的交易条件下持续获得正期望？

把“稳定”拆成三项独立交付物：每个交易日扣成本后的收益分布、压力情景下的损失与恢复时间、信号到券商仓位的一致性。总收益好看不能覆盖其中任一失败。允许无交易日、连续亏损和证据不足。没有每日盈利保证。

## 项目目录与阅读顺序

根目录是当前版本。Intraday-Handoff-v1.zip 仅为历史快照，禁止覆盖根目录。旧审查见 [audit/REVIEW.md](audit/REVIEW.md)。执行提示词在 [04 最后一节](04_OPERATIONS.md#可直接交给下一位-agent-的任务)。

| 位置 | 用途与注意事项 |
|---|---|
| [原始规划](%23%20美股量化交易架构规划.md) | 最初的目标和讨论，技术路线以本页为准 |
| [audit/REVIEW.md](audit/REVIEW.md)、[audit/replay.py](audit/replay.py) | 先看旧回测为什么失效，再看修正回放 |
| [audit/sensitivity.csv](audit/sensitivity.csv)、[audit/daily.csv](audit/daily.csv) | 历史敏感性与逐日结果，已使用的开发样本 |
| data/sip_3y/、data/raw/、[旧下载器](download_alpaca_bars.py) | 前者是历史研究主样本，后者来源未证实。不要按旧默认路径覆盖原始文件 |
| [quant_research/data.py](quant_research/data.py)、[features.py](quant_research/features.py)、[backtest.py](quant_research/backtest.py) | 旧数据、特征和回测逻辑，须先过因果测试 |
| [run_seed_model_research.py](run_seed_model_research.py)、[run_kronos_filter_research.py](run_kronos_filter_research.py) | KAMA 指标及路径模型参考，旧结果不能作为上线依据 |
| external/Kronos/、tests/、audit/ | 外部依赖、旧研究测试、独立审查测试 |
| [run_visual_report.py](run_visual_report.py)、quant_research/results/ | 旧图表与实验输出，避免当成独立验证 |
| IB_transc/ | 历史交易脚本，仅供审查，禁止直接启动 |
| Alpaca_API_Keys.txt | 原位保留。不要显示内容、写入报告、提交版本库或打包外发 |

## V2 实验文件索引

实验方法、结论和下一轮任务见 [05_FINDINGS.md](05_FINDINGS.md)。以下是已查看的开发样本，不能作为新策略的独立验证。复现脚本在 audit/ 下，四份 CSV 在同名子目录 audit/research_v2/ 下。

| 文件 | 内容与用途 |
|---|---|
| [research_v2.py](audit/research_v2.py) | 离线复现三组实验，默认核对输入和结果，不覆盖基准 |
| [warmup.csv](audit/research_v2/warmup.csv) | TSLA 191 个交易日，三种预热方式 × 三段时间，共 9 行汇总 |
| [costs.csv](audit/research_v2/costs.csv) | 末段 173 笔既有成交按八档成本重计，未重新模拟成交路径 |
| [feeds.csv](audit/research_v2/feeds.csv) | 四个标的五个交易日的 raw 与 SIP 对照，raw 来源尚未确认为 IEX |
| [inputs.csv](audit/research_v2/inputs.csv) | 12 份输入文件的 SHA-256 指纹，复现不一致时先查此表 |

## 根目录快速验证

在本 README 所在的项目根目录执行，只需 Python 3.10+ 标准库。Windows 控制台若中文乱码，使用 UTF-8 终端。交付测试使用 Windows 与 Python 3.13.12。

```powershell
python -B -m unittest test_review -v
python -B -X utf8 review.py legacy.json
python -B -X utf8 review.py synthetic.json --ledger demo-v2.sqlite
```

依次预期测试通过、SIP_REPLAY、COST。演示库与旧版本、正式研究分开。以上命令无需网络、凭据或行情。另在本地执行 `python -B -m audit.research_v2` 复核三组实验，需要旧数据、NumPy 和 pandas。遇到指纹不符先排查，禁止覆盖基准。

| 交付内容 | 目前状态 |
|---|---|
| [技术实施与验收](01_BUILD.md) | 交付给数据、回测、交易工程师，T0 至 T7 依赖、接口、故障测试 |
| [策略实验协议](02_RESEARCH.md) / [本轮结果与工作说明](05_FINDINGS.md) | B0、B1、PA01 至 PA06、跨源对照、分段验证和模型研究 |
| [反馈与学习手册](03_AGENT.md) | 交付给 Agent 开发者、值班人，复盘、反馈队列、模型记忆、停机恢复 |
| [首轮任务和表单](04_OPERATIONS.md) | 首个迭代、日常记录、人工签署、异常管理、交班提示词 |
| [参数草案](policy.json) / [实验登记草案](experiment.json) | 研究筛查和预注册模板。空值是阻断项，不是默认授权 |
| [离线复盘器](review.py) / [测试](test_review.py) | 已实现、可独立运行。输入汇总，输出一张下一步任务和证据指纹。可选本地记忆 |
| [历史摘要](legacy.json) / [虚构样例](synthetic.json) | 一个来自旧审查，一个仅供测试。不能混入 新研究账本 |

**进度**：Gemini 已提交 T0–T3 研究实现和 [726 日开发回放汇总](artifacts/TSLA-RTH-R2-20261222/wf_stitched_summary.csv)。每边 3 bps 情景八组均净亏，不能据此断言信号本身无效或止损就是原因。正式 IEX 配对、预测研究、封存评分、自动训练与券商直连仍待完成。复盘器仅建议任务。下方审查旧表与 06 引擎不同，禁止拼接。

## 已决定与未决定

- 历史主研究与成交参考用 SIP，实时免费信号候选用 IEX，双源验证后才定部署方案。延迟 SIP 不可用于同时刻的实时决策。禁止自动换源、购买行情或双券商同时发单。未来直连 Alpaca 或嘉信，无 LEAN。
- 首标的 TSLA，常规时段 3 分钟决策，1 分钟模拟执行，15/60 分钟环境。首版收盘前平仓。盘前、盘后、隔夜暂作独立研究，不能把缺失当作安静市场。之后依次 NVDA、QQQ、SPY，独立训练、校准、验证、监控。
- 可多可空，允许空仓。波段通常 15 分钟至 3 小时，只作分布观察。无每日笔数配额、无固定获利倍数或持仓根数强平。目标名义额上限 3,000 美元，按可用资金与风险向下取整，模拟账户 25,000 美元仅作情景，主评估每边 3 bps、严苛 6 bps，旧 $0.35 仅对照，单笔计划风险含成本不超过实际名义额 2%。
- 尚需负责人书面决定账户净值口径、策略分配额、组合最大风险、日内损失与总回撤金额、允许做空、值班人员和极小仓资金。未签署时可研究，禁止真实下单。禁止以 3,000 美元名义额代替账户本金。
- Agent 可自动做有预算的开发实验和影子学习。封存评分由独立评估器负责。人工独占风险上限、解封、生产发布、恢复和资金决策。

## 历史结论与起点

本地来源为原工程 audit/REVIEW.md、audit/sensitivity.csv 的 calendar 行。旧数据目录标记 SIP，来源未独立认证。全部为已查看开发证据，末段也已参与过选型。旧扩展 Chandelier 3,820 笔中 945 笔、常规 1,201 笔中 219 笔模拟止损越出当根价格范围。撤销对应 +112.50%、+34.71% 的盈利推断。旧 IB 脚本有部分成交后超量补单风险，禁止直接复用。

| TSLA 常规 KAMA 日内修正回放 | 交易日 | 完整交易 | 日均笔数 | 净额 USD | PF | 盈利日 |
|---|---:|---:|---:|---:|---:|---:|
| 开发前段 | 66 | 159 | 2.41 | +776.82 | 1.548 | 38 |
| 开发中段 | 61 | 167 | 2.74 | +294.80 | 1.260 | 35 |
| 至 2026-05-22 末段 | 64 | 173 | 2.70 | +132.69 | 1.096 | 30 |

末段去掉最好一天为 −8.37 美元，日盈利率 46.88%。所以先验证收益集中、重入质量和成交成本。先前 Kronos 保存记录不足，尚无可靠增益结论。不要要求新引擎复现旧收益数字。需要复现的是已知故障、信号定义、资金守恒和因果时点。

## 交接路线与责任

1. 一人可兼任开发角色。先跑 05 的离线复现与 T0/T1 数据检查，登记暴露范围，冻结实验设计。
2. 完成 D01 至 S07 适用项并验收 T2，按 05 在 T3 比较八组。保留零交易和失败结果，H01 降为备选。
3. 研究员和 Agent 工程师完成 T4。先证明简单方案的成本后表现，再给 GPU 路径模型同场机会。任何组件无增益就回退。
4. 完成真实双源对照，T5 独立评分前锁定策略、数据范围、代码、风险和成本。之后才推进 T6 订单适配与故障演练。
5. 通过评审才进入影子、模拟与 T7。账户所有者单独批准实盘。每项生成可归档的完成证据、未解决问题和下一项任务，验收失败留在原阶段。

旧仓库可选参考路径：download_alpaca_bars.py 默认 sip，不能按默认值运行。quant_research/data.py、features.py 需重新过时间边界和连接测试。run_seed_model_research.py 只参考指标，audit/replay.py 只参考独立重放和测试。run_kronos_filter_research.py 注意批次末行丢失问题。报告只读事件账本，禁止调用旧回测生成交易。旧 IB_transc、行情、缓存、日志、账户截图和密钥均排除在交接包外。源码需要另行白名单审查，禁止直接共享整个 OneDrive 目录。
