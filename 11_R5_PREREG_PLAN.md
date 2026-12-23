# 11 | R5 预注册研究方案：`R5-A-SESSION`（12 标的低换手日内波段）

2026-12-23 · 预注册锁定稿（**在打开任何真实 R5 OOS 结果前完成**）· 处方来源：[artifacts/R5-AUTONOMOUS-20261223/claude_opus_r5_kickoff_review.md](artifacts/R5-AUTONOMOUS-20261223/claude_opus_r5_kickoff_review.md)

## 1. 核心假设与结构性杠杆

前序 R2–R4 证实 60m 高频日内方向信号在单边 `3 bps`（往返 `6 bps`）成本下无正期望（盈亏平衡 IC ≈ `0.107`）。`R5-A-SESSION` 将决策频率降至**每标的每完整交易日 1 次**（`09:45` 入场、`15:50` 出场），在面板平均日内波动 `σ ≈ 150 bps` 下将盈亏平衡 IC 压低约一半至 `~0.05`，并天然消除日内重叠样本偏差与 `1/N_d` 触发日加权偏差。

## 2. 冻结规格（`R5-SESSION-20261224`）

- **固定标的池（12 只）**：`TSLA, NVDA, AAPL, MSFT, AMZN, META, GOOGL, AMD, AVGO, NFLX, QQQ, SPY`（含 `META` 2022-06-08 前 `FB` 核验说明，见 `data_hygiene_audit.json`）。
- **数据边界**：Alpaca `SIP 1Min`（`adjustment="split"`，`adjustment_asof="2026-12-23"`），`2021-01-04..2026-05-22` ET，缓存于 `data/alpaca_cache/r5_rth_1m/`。**封存窗 `2026-06-01..2026-11-30` 硬拦截，严禁触碰**。
- **剔除规则**：剔除全部 `13:00` ET 早收盘半日市；若某标的当日 `09:30–09:44`（15 根 1m bar）任一缺失，或缺失 `09:45`/`15:50` 开盘价，则跳过该 `(symbol, day)` 并记入覆盖漏斗。
- **切分方案**：
  - `2021-01-04..2023-05-31`：**仅作训练 Burn-in，永不评分**；
  - `2023-06-01..2026-05-22`：Expanding walk-forward OOS（约 `750` 日 × `12` ≈ `9,000` symbol-days），**按月重训**，边界严格隔离 `1` 个完整交易日（embargo）。
- **时序与目标**：特征严格只使用 `[09:30, 09:44]` 及 `d-1` 日之前数据；`09:45` bar open 入场、`15:50` bar open 出场；唯一主目标 `y = ln(O_15:50 / O_09:45)`。
- **8 个因果特征（按标的 `[d-60..d-1]` 滚动 z-score 并裁剪至 `[-5, 5]`）**：
  1. `or_ret = ln(C_09:44 / O_09:30)`
  2. `gap = ln(O_09:30 / C_prev_15:59)`
  3. `mkt_or`（当日 `SPY` 的 `or_ret`）
  4. `or_range_atr = (H_OR - L_OR) / ATR20`
  5. `or_rvol = sum(vol_OR) / mean_20d(vol_OR)`（仅 SIP）
  6. `ret_1d = ln(C_{d-1} / C_{d-2})`
  7. `ret_5d = ln(C_{d-1} / C_{d-6})`
  8. `rv20 = std_20d(ret_1d)`
- **3 个预注册模型（Holm `α = 0.05`）**：
  - `A0_ORMOM`：零参数基准 `sign(or_ret)`；
  - `A1_RIDGE`：Pooled Ridge，内部时间切分 CV 选择 `α ∈ {1, 10, 100}`；
  - `A2_CATBOOST`：浅层 CatBoost（`depth=4, lr=0.03, <=500 iter, l2_leaf_reg=10`, RMSE, 训练 `y` ±5σ winsorize，按时间最后 `20%` early stop）。
- **仓位与成本**：
  - 始终持仓 `sign(ŷ)`，单标的 `notional_i = min($2,000, $60 / σ̂_session,i)`（`σ̂` 为 `[d-20..d-1]` `y` 样本标准差），整数股，组合总敞口 `<= $24,000`，无盘中止损（`15:50` 准时平仓）；
  - 主判定成本：`effective_cost_bps_per_side = max(3.0, cost_calibrated_bps)`（见 `artifacts/R5-SESSION-20261224/cost_calibration.json`），同时汇报 `{0, 1, 2, 3, 5}` bps/side 敏感性网格。

## 3. 盲测校准（`R5-1`，RTX 4070 8GB GPU）与判决门控（`P1–P4`）

- **盲标定**：在打开任何真实 OOS 前，利用 RTX 4070 CUDA 向量化生成 **12 标的同步 Rademacher 符号翻转零假设世界**（`≥200` 个，Ridge `1,000` 个）并植入已知强度 Alpha（`IC_true ∈ {0, 0.03, 0.05, 0.065, 0.08}`，含线性 `s1` 与交互 `s2`）。硬要求：**`FPR(IC=0) <= 5%`** 且 **`Power(IC=0.065) >= 80%`**。
- **区块长度敏感性**：`b ∈ {1, 5, 10, 20}` 交易日（`B=2000`），取**最差 `b`** 的下界判定；若 `LB(b=1) > 0 >= LB(b=20)` 则标 `DEPENDENCE_FRAGILE`。
- **四层判决门控**：
  - **P1（预测）**：pooled OOS IC 相对零假设 `emp_p <= 0.05`，最差 `b` 下界 `> 0`，且通过 Holm 校正；
  - **P2（经济）**：`net@effective_cost > 0`，最差 `b` 下 `P(net > 0) >= 0.80`，且 `net@5bps >= -$250`；
  - **P3（稳健）**：LOSO `>= 10/12`、`max_sym_gross <= 40%`、`>= 60%` 季度毛正、跑赢 `ALWAYS_LONG`、空头腿毛 `>= 0`；
  - **P4（治理）**：`FPR <= 5%`、`power@0.065 >= 80%`、非 `DEPENDENCE_FRAGILE`。
- **早停 kill**：若真实 `A1` 与 `A2` 的 pooled OOS IC 均 `< 0.015`，跳过 CatBoost 真实 null 世界，直接进入 **`R6-XS`**（50 标的 PIT 横截面多空对冲）。
