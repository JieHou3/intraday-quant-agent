# R5 → R6 → R7 审计结论与执行处方

> 立场：我是独立研究总监。下面的处方会尽量把可证伪的数字写死。你明确要求不调用工具、不改文件，所以这里只给 Markdown 结论，没有生成计划 artifact。

## 0. 结论

- **R5 primary 选 `R5-A-SESSION`**：12 个标的，每个 symbol-day 只做一次决策。09:45 决策，09:45 bar open 入场，15:50 bar open 出场。
- **R5-B 永久搁置。** 波动/幅度门控无法凭空产生方向性 edge。B1 gross 只有 `+4.33 bps`，要过 6 bps RT，在交易笔数不降的前提下需要 **+39%** 的 uplift。`M2` 已经证明我们做不到。
- **R5-C 降级为 R6 的 NO_GO 分支。** 12 个名字做横截面，breadth 太小：Top/Bottom-3 几乎就是噪声。至少要 ≥50 个 point-in-time (PIT) 名字才有意义。
- **为什么选 A：本质是成本/波动比。**
  - 粗略 edge ≈ `0.8·IC·σ`。
  - 日内 60m 持仓：σ≈70 bps，break-even IC ≈ `6/(0.8·70) ≈ 0.107`。
  - Session 持仓：面板平均 σ≈150 bps，break-even IC ≈ **0.05**。
  - 低换手是唯一能把门槛砍半的结构性杠杆。
- 诚实先验：**P(GO) ≈ 15–20%**。R5 的价值一半在于产出可信的 minimum detectable IC。

## 1. 治理盲点审计（R5-0 必须先修完）

| # | 盲点 | 处方 |
|---|---|---|
| G-1 | **3 bps/side 从未校准。** 这是最大的隐藏杠杆。TSLA 1 美分点差在 ~$300 价位只有 ≈0.3 bps，但 bar open 是成交价（随机落在 bid 或 ask），里面藏着 half-spread 噪声 | R5-0 拉 Alpaca 历史 quotes（12 标的 × 20 个随机日，取入场时间戳），得到 `cost_calibrated`，**在看到任何 R5 结果之前冻结**。GO 一律按 `max(3, calibrated)` bps/side 判定。**禁止用新成本回溯救活 B1**；如果重跑 B1，必须新开 trial ID 并计入 ledger |
| G-2 | 50 个 null world 时 p 值分辨率只有 0.02，naive gate 47/50 已触发，说明门控没有标定 | Null world 增加到 ≥200（ridge 路径用 GPU 批量跑到 1000）。最终门控必须满足：null 上 **FPR ≤ 5%**（binomial 95% 上界 ≤ 8%）。只认 `emp_p`，不认 naive 阈值 |
| G-3 | 多标的 null 结构 | 每分钟一个 Rademacher 符号，**12 个标的共用**，保留横截面相关和聚类结构。隔夜 gap 视为一个"分钟"一起翻。各标的独立翻转会低估 null 方差，结果偏宽松 |
| G-4 | 多重检验累计 | 新建 `research/trial_ledger.csv`，把 R2–R4 的全部 arm 补登记。每轮内用 Holm，汇报时附 Deflated Sharpe |
| G-5 | 幸存者/后见之明：12 个名字都是 2023–26 的赢家（NVDA/AVGO/META） | 必须跑赢 `ALWAYS_LONG` 同窗口基准；short leg gross ≥ 0；long/short 两条腿分开报告 |
| G-6 | 数据卫生 | ① `adjustment=split` 的历史会在新拆股后改写，manifest 要记录 `adjustment_asof` 并重新 hash。② 不要混用 `1Day` endpoint，所有日级特征都从 RTH 1m 聚合。③ 半日市（13:00 收盘）预注册为**剔除**。④ 09:30–09:44 有缺失 bar 的 symbol-day 直接跳过，并记录比率。⑤ cache 中 TSLA 2023+ 与 `data/sip_3y/` 的重叠部分必须 0.0 diff |
| G-7 | 可部署性：免费实时数据是 IEX（约占成交量 2–3%），`or_rvol` 一类量能特征在实盘可能失真 | 做 IEX cross-feed 检查（见 §3）。不通过则标记 `SIP_ONLY_DEPLOYABLE` |
| G-8 | 账户：$25k 恰好等于 PDT 门槛，任何回撤都会让 day trade 被封；做空需要 margin 账户 | 模拟不受影响。部署前需要 ≥$30k margin 账户，或核实规则是否已变 |

### 1.1 关键设计纠偏：GO 不能要求 net PnL 的 CI > 0

- 设 `N_eff ≈ 750 OOS 天 × 有效 breadth ≈ 2`（12 只 megacap 两两相关 ρ≈0.45 → `12/(1+11ρ)≈2`）≈ 1,500，√N_eff ≈ 38.7。
- **Net 显著**需要 `(0.8·IC − c/σ)·38.7 ≥ 1.645`，其中 c/σ = 6/150 = 0.04，解得 **IC ≥ 0.10**。这几乎不可达；把它当 GO 条件，等于在任何真实情况下都判 NO_GO（power ≈ 0）。
- **IC 显著**要达到 80% power，需要 `IC·38.7 ≥ 2.49`，即 **IC ≥ 0.065**。
- 所以门控拆成两层：预测显著性（严格）+ 经济性点估计与稳健性（见 §2.3）。

### 1.2 True-positive planted-alpha power control（预注册）

- **噪声模型**：直接用真实数据的 synchronous sign-flip null world（保留肥尾、波动聚集、横截面相关）。iid Gaussian 只作 sanity check。
- **隐藏信号**有两种：
  - 线性：`s = z(w·x)`，w 是 8 个特征上的随机单位向量，seed `20261223`。
  - 交互（专门检验 CatBoost 的增量价值）：`s2 = z(x1·1{x4 > median})`。
- **注入方式**：在 09:45–15:50 每分钟加均匀漂移 `δ = a·σ̂_{i,d}·s_{i,d}/N_min`，σ̂ 是因果的 20 日 session vol。这样 1m 引擎能看到信号，成本照常扣除。
- **网格**：`IC_true ∈ {0, 0.03, 0.05, 0.065, 0.08}`。ridge 每格 200 个 world，CatBoost 每格 50 个。
- **要求的通过率**：

  | IC_true | 要求 | 说明 |
  |---|---|---|
  | 0 | ≤ 5% | — |
  | 0.03 | ≈ 25–40% | 只报告 |
  | 0.05 | ≈ 55–65% | 只报告 |
  | **0.065** | **≥ 80%** | **硬要求** |
  | 0.08 | ≥ 95% | — |

- 如果 power@0.065 < 80%，R5 的判决上限是 `UNDERPOWERED`，不能判 `NO_GO`。
- 判定门控**必须先在 null/planted world 上盲测通过，才能打开真实 OOS 结果。**

### 1.3 Block-length 敏感性规则

- Moving block bootstrap 以交易日为单位（同一天所有标的一起抽），`b ∈ {1,5,10,20}`，`B=2000`，固定 seed。
- **判决用最差情况**：取所有 b 中最小的 lower bound。
- **`DEPENDENCE_FRAGILE`**：`LB(b=1) > 0` 但 `LB(b=20) ≤ 0`。出现时判决封顶为 `PROVISIONAL`。
- 同时报告 `W20/W1`（CI 宽度比）。若 > 1.5，追加 Newey–West HAC（lag 20）t 值交叉核对。

## 2. R5 预注册设计：`TSLA-R5-SESSION-20261224`

### 2.1 数据、目标、特征、模型

| 字段 | 规格 |
|---|---|
| Universe | `TSLA, NVDA, AAPL, MSFT, AMZN, META, GOOGL, AMD, AVGO, NFLX, QQQ, SPY`（固定） |
| 数据 | SIP `1Min`，`adjustment=split`，`2021-01-04..2026-05-22`，经 `alpaca_cache` |
| 切分 | 2021-01..2023-05 **只作 training burn-in，永不评分**。OOS 为 expanding walk-forward `2023-06-01..2026-05-22`（≈750 天 × 12 ≈ 9,000 symbol-days），每月 refit，embargo 1 天 |
| 为什么 2021–22 用作训练 | 预期外验证的角色已经由 sealed 窗口 `2026-06..11` 承担；拿 2021–22 做"倒推 OOT"只是 regime backcast，价值低。放进训练既能把 OOS 拉长约 55%（直接换来 power），也让训练覆盖 2022 熊市 |
| 时序 | 特征只用 09:30–09:44 的 15 根 1m bar；09:45 bar open 入场；15:50 bar open 出场（= close − 10m） |
| 目标 | `y = ln(O_15:50 / O_09:45)` |
| 特征（8 个，因果，按标的用滚动 60 日 z-score） | `or_ret = ln(C_09:44/O_09:30)`；`gap = ln(O_09:30/C_prev_15:59)`；`mkt_or`（SPY 的 `or_ret`）；`or_range_atr = (H−L)_OR/ATR20`；`or_rvol = OR 成交量/20 日均值`（仅 SIP）；`ret_1d`；`ret_5d`；`rv20` |
| Arm（只开 3 个，Holm α=0.05） | `A0_ORMOM`：`sign(or_ret)`，零参数基准。`A1_RIDGE`：pooled ridge，α ∈ {1,10,100}，由训练段内部时间切分 CV 选定。`A2_CATBOOST`：depth 4，lr 0.03，≤500 iter，`l2_leaf_reg=10`，RMSE 目标，y 按 ±5σ winsorize，用训练段最后 20%（按时间）做 early stop |
| 仓位 | 始终持仓 `sign(ŷ)`（不设阈值，power 最大）。`notional_i = min($2,000, $60/σ̂_session,i)`，即"一个 σ 的亏损 ≤ $60"，这就是 risk gate 的落地形式。整数股，gross ≤ $24k，不设止损 |
| 成本 | 主判定用 `max(3, cost_calibrated)` bps/side；成本网格 `{0,1,2,3,5}` |
| 诊断项（不影响 GO） | 阈值版 `|z(ŷ)| ≥ 0.5`；市场中性分解 `sign(ŷ_i − mean ŷ)`（R5-C 预演）；分标的、分腿、分季度结果 |

### 2.2 早停 kill

真实 walk-forward 跑完后，如果 A1 和 A2 的 pooled OOS IC 都 < 0.015：

- 跳过 CatBoost 的真实 null world 计算；
- 直接判 `NO_GO`，前提是 power 门控已通过；
- 省下来的算力转给 R6。

### 2.3 判决条件（全部满足才是 GO）

- **P1 预测显著性**：
  - pooled OOS IC 相对 ≥200 个 synchronous null world 的 `emp_p ≤ 0.05`；
  - 在最差的 b 上，day-cluster bootstrap 单侧 95% LB > 0；
  - 通过 Holm 校正。
- **P2 经济性**：
  - 整数股引擎回放，`net@max(3, cal)` > 0（点估计）；
  - 在最差的 b 上 `P(net > 0) ≥ 0.80`；
  - `net@5 bps ≥ −$250`。
- **P3 稳健性**：
  - LOSO（逐一剔除标的）后 net@3 > 0 至少 10/12；
  - 单一标的贡献不超过 gross 的 40%；
  - ≥60% 的 OOS 季度 gross > 0；
  - 跑赢 `ALWAYS_LONG`；
  - short leg gross ≥ 0。
- **P4 治理**：门控 FPR ≤ 5%，power@0.065 ≥ 80%，且没有 `DEPENDENCE_FRAGILE`。

**判决类型**：

- `GO`：全部通过。
- `PROVISIONAL`：P1 过、P2 或 P3 不过（有预测力但不赚钱），转入 R6 做 breadth/阈值研究。
- `UNDERPOWERED`：P4 的 power 不达标。
- `NO_GO`：其余情况。

## 3. R5 → R6 → R7 执行顺序（约 120h，截止 `2026-12-28T19:23Z`）

```text
R5-0 [T+0–12h]  数据与治理
  - 拉 SIP 1Min 2021-01..2026-05-22，12 个标的（≈6.5M 行，≈700 次请求）
  - TSLA 与 sip_3y 重叠部分做 0.0 diff；quotes 抽样 → cost_calibrated（冻结）
  - 半日市日历；trial_ledger；pre-reg 文档 SHA-256 → commit，然后才允许跑 OOS
R5-1 [T+12–24h] 门控盲标定（不碰真实标签）
  - torch 批量生成 null + planted world → FPR 与 power 曲线
  - 不达标：最多重标定 1 次；再不达标就 HALT 并修门控
R5-2 [T+24–48h] 真实 OOS + 引擎回放 + 200 个 null + bootstrap → 判决 → commit/push
  - 判决 ∈ {GO, PROVISIONAL}：用 IEX 2025-01..2026-05-22 只重算特征（价格/目标仍用 SIP）
    要求 ŷ 符号一致率 ≥ 90%，且 IEX 特征下 net ≥ SIP 的 50%，否则标记 SIP_ONLY_DEPLOYABLE
R6  [T+48–96h]  按 R5 判决分支（见下）
R7  [T+96–120h] 按 R6 判决分支（见下）
```

### 3.1 算力分配

- **RTX 4070 用在**：torch 向量化的 world 生成（1m 符号翻转 → cumsum → OR/session 聚合），以及批量闭式 ridge（1000 个 world，分块运行，显存 < 6GB）。
- **CatBoost 用 CPU 多进程。** 约 2 万行 × 8 特征的数据量下，GPU kernel 开销大于收益。只有 R6 扩到 50 个名字（>10 万行）时才切 GPU。
- **没有任何线性信号通过 P1 之前，禁止上深度序列模型。** GPU 不是 alpha 的来源。

### 3.2 R6 分支

- **R5 判 GO 或 PROVISIONAL → `R6-BREADTH`**
  - PIT universe：从预注册的 150 个候选名单里，按上一年 RTH 成交额每年 1 月 1 日重选前 50。
  - 冻结 R5 模型（不重调超参），应用到新增约 38 个名字上，构成真正的 out-of-universe 检验。
  - 阈值版、市场中性版作为新的 ledger trial。
- **R5 判 UNDERPOWERED 或 NO_GO → `R6-XS`**（R5-C 正式版）
  - 同一个 50 名 PIT universe。
  - 09:45 按以下信号排序：残差 `gap`、残差 `ret_1d`（反转）、残差 `or_ret`（相对 SPY β60 的残差）。
  - Dollar-neutral，做多/做空 Top/Bottom decile，持有到 15:50。
  - 与现有 EOD-flatten 引擎兼容，不需要隔夜仓位。
  - 治理规则与 R5 完全相同。

### 3.3 R7 分支

- **R6 判 GO → `R7-FREEZE`**
  - 冻结代码与模型 hash。
  - **请求人工批准**一次性评估 sealed 窗口 `2026-06-01..11-30`。`alpaca_data` 的 hard-block 只能由人类提交的 commit 解除，自主循环无权动它。
  - 同时启动 Alpaca paper shadow，记录 IEX/SIP 信号漂移。
- **R6 判 NO_GO → `R7-TERMINATE`**
  - 不再新开 arm。
  - 输出合并的负结果报告：完整 ledger、各轮 power 曲线、minimum detectable IC。"我们能排除 IC ≥ 0.065"本身就是科学结论。
  - 附给人的决策备忘：① 购买 quotes/L2 数据；② 开发支持隔夜持仓的引擎，做 3d/5d 横截面；③ 停止本方向。

### 3.4 全局停止 / 转向规则

1. 看过真实 OOS 之后的任何改动，都必须新开 trial ID，Holm 计数 +1。
2. 每轮最多重标定门控 1 次；治理失败就 HALT，不准偷看真实数据。
3. 自主循环永不触碰 sealed 窗口。
4. 继续执行配额检查，5% floor 不变。
5. 每个通过验证的小成果都显式 `git add` 后 commit/push。
