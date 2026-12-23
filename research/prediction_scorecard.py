"""R3-P0 Prediction Capability Scorecards, Probability Metrics (Part B interface), and E4 Classifier.

Implements E3 & E4 of 07_PREDICTION_STUDY.md matching discussion/SCORECARD_TEMPLATE.md verbatim.
- Part A: rule-signal event-study evaluation (probability model metrics strictly rendered as NA).
- Part B: reusable probability-model scoring interface (Brier, skill, clipped Log loss, AUC,
  10-bin reliability table, ECE, and failed-prediction fallback) tested under P06.
- Sequential E4 status classifier: INVALID -> INSUFFICIENT / IMBALANCED -> NO_SUPPORT ->
  UNCERTAIN -> INFORMATION_ONLY -> REPLAY_CANDIDATE.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    """Exact rank-based Mann-Whitney ROC-AUC (returns None when single class)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    ok = np.isfinite(p) & np.isin(y, (0, 1))
    y = y[ok]
    p = p[ok]
    pos = y == 1
    neg = y == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return None
    # Average ranks for ties
    ranks = pd.Series(p).rank(method="average").to_numpy(dtype=float)
    sum_pos = float(np.sum(ranks[pos]))
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_probability_metrics(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    *,
    sessions: np.ndarray,
    base_rate: float,
    clip_eps: float = 1e-6,
    min_bin_n: int = 30,
    min_bin_days: int = 10,
) -> dict[str, Any]:
    """Compute E3 Part B probability metrics with dual common-valid and fallback-to-base-rate views."""
    y = np.asarray(y_true, dtype=float)
    p_raw = np.asarray(p_pred, dtype=float)
    sess = np.asarray(sessions, dtype=str)
    n_total = len(y)
    if n_total == 0:
        return {
            "n_total": 0, "n_valid": 0, "n_failed": 0,
            "brier_base": None, "brier_model": None, "brier_skill": None,
            "log_loss": None, "n_clipped": 0, "auc": None, "ece": None,
            "fallback_brier": None, "fallback_brier_skill": None,
            "reliability_bins": pd.DataFrame(),
        }

    valid = np.isfinite(p_raw) & np.isfinite(y)
    n_valid = int(np.sum(valid))
    n_failed = int(n_total - n_valid)

    def _score_pair(yv: np.ndarray, pv: np.ndarray, sv: np.ndarray) -> dict[str, Any]:
        if len(yv) == 0:
            return {
                "brier_base": None, "brier_model": None, "brier_skill": None,
                "log_loss": None, "n_clipped": 0, "auc": None, "ece": None,
                "bins": pd.DataFrame(),
            }
        brier_base = float(np.mean((base_rate - yv) ** 2))
        brier_model = float(np.mean((pv - yv) ** 2))
        skill = float(1.0 - brier_model / brier_base) if brier_base > 0 else None

        n_clipped = int(np.sum((pv < clip_eps) | (pv > 1.0 - clip_eps)))
        p_clip = np.clip(pv, clip_eps, 1.0 - clip_eps)
        ll = float(-np.mean(yv * np.log(p_clip) + (1.0 - yv) * np.log(1.0 - p_clip)))
        auc = compute_roc_auc(yv.astype(int), pv)

        # 10 equal-width bins [0.0, 0.1), ..., [0.9, 1.0]
        bin_rows = []
        ece_sum = 0.0
        n_tot_b = len(yv)
        for bi in range(10):
            lo = bi * 0.1
            hi = (bi + 1) * 0.1
            if bi < 9:
                m = (pv >= lo) & (pv < hi)
            else:
                m = (pv >= lo) & (pv <= hi + 1e-12)
            cnt = int(np.sum(m))
            if cnt == 0:
                bin_rows.append({
                    "bin": f"[{lo:.1f},{hi:.1f}{']' if bi == 9 else ')'}",
                    "n": 0, "n_days": 0, "mean_pred": np.nan, "obs_freq": np.nan,
                    "abs_gap": np.nan, "sparse": True,
                })
                continue
            nd = int(len(np.unique(sv[m])))
            mp = float(np.mean(pv[m]))
            of = float(np.mean(yv[m]))
            gap = abs(mp - of)
            ece_sum += (cnt / n_tot_b) * gap
            bin_rows.append({
                "bin": f"[{lo:.1f},{hi:.1f}{']' if bi == 9 else ')'}",
                "n": cnt, "n_days": nd, "mean_pred": mp, "obs_freq": of,
                "abs_gap": gap, "sparse": (cnt < min_bin_n) or (nd < min_bin_days),
            })
        return {
            "brier_base": brier_base,
            "brier_model": brier_model,
            "brier_skill": skill,
            "log_loss": ll,
            "n_clipped": n_clipped,
            "auc": auc,
            "ece": float(ece_sum),
            "bins": pd.DataFrame(bin_rows),
        }

    common_res = _score_pair(y[valid], p_raw[valid], sess[valid])
    p_fb = np.where(np.isfinite(p_raw), p_raw, base_rate)
    fb_res = _score_pair(y[np.isfinite(y)], p_fb[np.isfinite(y)], sess[np.isfinite(y)])

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_failed": n_failed,
        "brier_base": common_res["brier_base"],
        "brier_model": common_res["brier_model"],
        "brier_skill": common_res["brier_skill"],
        "log_loss": common_res["log_loss"],
        "n_clipped": common_res["n_clipped"],
        "auc": common_res["auc"],
        "ece": common_res["ece"],
        "fallback_brier": fb_res["brier_model"],
        "fallback_brier_skill": fb_res["brier_skill"],
        "reliability_bins": common_res["bins"],
    }


def classify_e4_status(
    *,
    invalid_flag: bool,
    invalid_reason: str = "",
    quality_ok: bool,
    quality_failures: str = "",
    bootstrap_reliable: bool,
    bootstrap_fail_reason: str = "",
    primary_delta: float,
    lower_bonferroni: float,
    pos_full_quarters_ge5: int,
    ex_best_quarter_delta: float,
    block_len_flipped: bool,
    seed_flipped: bool,
    abs_net3_mean: float,
) -> tuple[str, str]:
    """Sequential E4 status decision matching 07_PREDICTION_STUDY.md section E4 verbatim."""
    if invalid_flag:
        return "INVALID", invalid_reason or "INTEGRITY_OR_TEST_FAILURE"
    if not quality_ok:
        return "INSUFFICIENT / IMBALANCED", quality_failures or "QUALITY_GATE_FAILED"
    if not bootstrap_reliable:
        return "INSUFFICIENT / IMBALANCED", bootstrap_fail_reason or "BOOTSTRAP_UNRELIABLE"
    if not np.isfinite(primary_delta) or primary_delta <= 0.0:
        return "NO_SUPPORT", f"primary_delta={primary_delta:.2f}bps<=0"

    unc_reasons: list[str] = []
    if not np.isfinite(lower_bonferroni) or lower_bonferroni <= 0.0:
        unc_reasons.append(f"bonf_lower={lower_bonferroni:.2f}<=0")
    if pos_full_quarters_ge5 < 7:
        unc_reasons.append(f"pos_full_q={pos_full_quarters_ge5}/11<7")
    if not np.isfinite(ex_best_quarter_delta) or ex_best_quarter_delta <= 0.0:
        unc_reasons.append(f"ex_best_q={ex_best_quarter_delta:.2f}<=0")
    if block_len_flipped:
        unc_reasons.append("block_len_3_or_10_flipped")
    if seed_flipped:
        unc_reasons.append("match_seed_1730_or_1731_flipped")
    if unc_reasons:
        return "UNCERTAIN", ";".join(unc_reasons)

    if not np.isfinite(abs_net3_mean) or abs_net3_mean <= 0.0:
        return "INFORMATION_ONLY", f"abs_net3={abs_net3_mean:.2f}bps<=0"
    return "REPLAY_CANDIDATE", f"all_E4_gates_passed_abs_net3={abs_net3_mean:+.2f}bps"


def _fmt(v: float | int | None, nd: int = 2, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "NA"
    if isinstance(v, (int, np.integer)):
        return f"{int(v)}"
    fmt_s = f"{{:{'+' if signed else ''}.{nd}f}}"
    return fmt_s.format(float(v))


def render_scorecard_markdown(
    *,
    run_id: str,
    prereg_hash: str,
    data_hash_summary: str,
    matches_hash: str,
    arm: str,
    symbol: str,
    status: str,
    status_reason: str,
    plain_summary: str,
    funnel_stats: dict[str, Any],
    primary_c2_summary: dict[str, Any],
    primary_boot: dict[str, Any],
    horizon_rows: list[dict[str, Any]],
    fold_df: pd.DataFrame,
    balance_df: pd.DataFrame,
    dir_stats: dict[str, Any],
    tod_stats: dict[str, Any],
    path_diag: dict[str, Any],
    unmatched_desc: dict[str, Any],
    sens_rows: list[dict[str, Any]],
    placebo: dict[str, Any],
    exec_link_summary: dict[str, Any],
    early_exit_summary: str,
    strongest_counter: str,
    next_step: str,
    supporting_evidence: str,
    cannot_claim: str,
    cutoff_date: str = "2026-05-22",
) -> str:
    """Populate discussion/SCORECARD_TEMPLATE.md structure for one symbol x arm."""
    lines: list[str] = []
    lines.append(f"# 预测能力成绩单 | {symbol} × {arm} × R3-P0-v1")
    lines.append("")
    lines.append(f"> **一句话总结**：{plain_summary}")
    lines.append("")
    lines.append(f"- **运行 ID / 预登记与数据指纹 / 标的 / 信号 / 方向 / 折与暴露性质 / 版本**：`{run_id}` / `prereg={prereg_hash[:12]}` · `{data_hash_summary}` · `matches={matches_hash[:12]}` / `{symbol}` / `{arm}` / 多+空对称 / 11 个完整开发季 (`2023Q3–2026Q1`，`2026Q2p` 残季另报)，已暴露开发样本 / `R3-P0-v1`")
    lines.append(f"- **数据源、决策周期、可用时点、价格基准、截止日、控制组、种子、成本口径**：本地 SIP RTH 1m→3m（辅助 QQQ 3m）/ 3m 决策 / `bar_end + 1s`（`t0` = 严格下一根 1m 开盘）/ `t0` 开盘名义额 bps / `{cutoff_date}` ET / `C0/C1/C2`（主 `C2`；附诊断 `C2_U`）/ `seed=1729`（SHA-256 子种子）/ 主评估 3 bps 每边，严苛 6 bps 每边，旧 `$0.35`/边对照")
    lines.append(f"- **结论状态 / 判定规则 / 支持证据 / 反证 / 不能据此声称什么**：**`{status}`**（`{status_reason}`）/ `07_PREDICTION_STUDY.md` E4 顺序判定（Bonferroni 单侧 `0.05/3` = 第 `1.667` 百分位）/ {supporting_evidence} / {strongest_counter} / {cannot_claim}")
    lines.append("")
    lines.append("## 1. 样本与可比性（11 个完整开发季主样本，h=60m，C2 主对照）")
    lines.append("")
    lines.append("| 指标 | 全部 | 多 | 空 | 备注 |")
    lines.append("|---|---:|---:|---:|---|")
    lines.append(f"| 日历天数 / 事件日 / 可评分日 | {funnel_stats['cal_days']} / {funnel_stats['event_days_all']} / {funnel_stats['scoreable_days_all']} | {funnel_stats['event_days_L']} / {funnel_stats['scoreable_days_L']} | {funnel_stats['event_days_S']} / {funnel_stats['scoreable_days_S']} | 11 个完整季度（`2026Q2p` 残季另列） |")
    lines.append(f"| 原始信号 / 去重起点 / 时钟合格 / 标签完整 | {funnel_stats['raw_onsets']} / {funnel_stats['dedup60_all']} / {funnel_stats['clock_elig_60']} / {funnel_stats['label_complete_60']} | {funnel_stats['raw_L']} / {funnel_stats['dedup60_L']} / {funnel_stats['label_complete_60_L']} | {funnel_stats['raw_S']} / {funnel_stats['dedup60_S']} / {funnel_stats['label_complete_60_S']} | 60m 纯时钟去重；`B1` 连续态已折算为起点 |")
    lines.append(f"| 有效匹配 / 未匹配 / 覆盖率 / 最大单日权重 | {primary_c2_summary['n_scoreable_pairs']} / {funnel_stats['unmatched_c2']} / {_fmt(primary_c2_summary['coverage']*100,1)}% / {_fmt(primary_c2_summary['max_single_ctrl_day_weight']*100,2)}% | {dir_stats['L_pairs']} / {dir_stats['L_unmatched']} / NA | {dir_stats['S_pairs']} / {dir_stats['S_unmatched']} / NA | 质量门：覆盖≥70%，单日权重≤10% |")
    lines.append(f"| 唯一对照数 / 复用峰值 / 加权有效样本量 (ESS) | {primary_c2_summary['n_unique_ctrl']} / {primary_c2_summary['max_reuse_count']} / {_fmt(primary_c2_summary['ess_ctrl'],1)} | NA | NA | 质量门：ESS≥60；前五对照日权重 {_fmt(primary_c2_summary['top5_ctrl_days_weight']*100,1)}% |")
    lines.append(f"| 最大绝对 SMD 匹配前 → 后 / 最差特征 | {_fmt(primary_c2_summary['max_abs_smd_pre'],3)} → {_fmt(primary_c2_summary['max_abs_smd_post'],3)} / `{primary_c2_summary['worst_covariate']}` | {_fmt(dir_stats['L_max_smd_post'],3)} | {_fmt(dir_stats['S_max_smd_post'],3)} | 质量门：主样本每列 ≤0.10 |")
    lines.append(f"| 截尾 / 缺分钟 / 冲突 / 风控拒绝 / 726日模拟成交 | {funnel_stats['censored_60']} / {funnel_stats['missing_entry_60']} / {funnel_stats['conflicts']} / {exec_link_summary['risk_rejected']} / {exec_link_summary['filled']} | NA | NA | 726日 R2 同规则模拟成交对齐（含残季）；重复触发={funnel_stats['duplicates']} |")
    lines.append("")
    lines.append("## 2. 预测信息（方向调整后，每笔参考名义额 bps，11 完整季度）")
    lines.append("")
    lines.append("| 分钟 | 事件数 | 胜向率 事件/匹配 | 事件均值 | 随机 C0 | 同槽 C1 | 匹配 C2 | 配对差 (C2) 及区间 | 3/6 bps 每边后事件均值 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---|---|")
    for hr in horizon_rows:
        h_lbl = f"**{hr['h']} 主**" if hr["h"] == 60 else str(hr["h"])
        ci_txt = hr.get("ci_str", "仅主60m重采样")
        lines.append(
            f"| {h_lbl} | {hr['n_pairs']} | {_fmt(hr['ev_win']*100,1)}% / {_fmt(hr['ct_win']*100,1)}% | "
            f"{_fmt(hr['ev_y'],2,True)} | {_fmt(hr['c0_y'],2,True)} | {_fmt(hr['c1_y'],2,True)} | {_fmt(hr['c2_y'],2,True)} | "
            f"{_fmt(hr['d_c2'],2,True)} ({ci_txt}) | {_fmt(hr['ev_net3'],2,True)} / {_fmt(hr['ev_net6'],2,True)} |"
        )
    lines.append("")
    lines.append(f"- **分布与路径（主 60m 事件自身）**：配对差中位数 `{_fmt(primary_c2_summary['median_delta'],2,True)} bps`；事件自身均值（全标签完整集）`{_fmt(path_diag['full_ev_y_mean'],2,True)} bps`，旧 `$0.35`/边参考净额 `{_fmt(primary_c2_summary['day_eq_ev_net_legacy035'],2,True)} bps`；MFE q25/q50/q75/q90 = `{_fmt(path_diag['mfe_q25'],1)} / {_fmt(path_diag['mfe_q50'],1)} / {_fmt(path_diag['mfe_q75'],1)} / {_fmt(path_diag['mfe_q90'],1)} bps`；MAE q25/q50/q75/q90 = `{_fmt(path_diag['mae_q25'],1)} / {_fmt(path_diag['mae_q50'],1)} / {_fmt(path_diag['mae_q75'],1)} / {_fmt(path_diag['mae_q90'],1)} bps`。")
    lines.append(f"- **±1 prev_cont_atr30 先触及（分母={path_diag['atr_n']}）**：先触有利 `{_fmt(path_diag['fav_pct'],1)}%` · 先触不利 `{_fmt(path_diag['adv_pct'],1)}%` · 同分钟双触不明 `{_fmt(path_diag['amb_pct'],1)}%` · 均未触及 `{_fmt(path_diag['neither_pct'],1)}%`。")
    lines.append(f"- **一致性与稳健性（主 60m C2）**：正差完整季数 `{primary_c2_summary['pos_full_quarters_ge5']}/{primary_c2_summary['n_full_quarters_ge5']}`（需≥5对才计入，总完整季 11）；去最佳季（`{primary_c2_summary['best_quarter']}`）后日均配对差 `{_fmt(primary_c2_summary['ex_best_quarter_delta'],2,True)} bps`；逐事件等权差 `{_fmt(primary_c2_summary['event_eq_delta'],2,True)} bps`；Bonferroni 单侧下界（1.667%）=`{_fmt(primary_boot.get('lower_bonferroni'),2,True)} bps`；重采样有效率 `{_fmt(primary_boot.get('valid_rate',0)*100,1)}%`、覆盖率中位漂移 `{_fmt(primary_boot.get('coverage_drop',0)*100,2)} pp`。")
    lines.append(f"- **方向与时段切片（仅诊断，不替换主判定）**：LONG `Δ={_fmt(dir_stats['L_delta'],2,True)}` (n={dir_stats['L_pairs']}) · SHORT `Δ={_fmt(dir_stats['S_delta'],2,True)}` (n={dir_stats['S_pairs']}) · `<11:00 ET` `Δ={_fmt(tod_stats['pre11_delta'],2,True)}` (n={tod_stats['pre11_pairs']}, ev={_fmt(tod_stats['pre11_ev_y'],2,True)}) · `≥11:00 ET` `Δ={_fmt(tod_stats['post11_delta'],2,True)}` (n={tod_stats['post11_pairs']}, ev={_fmt(tod_stats['post11_ev_y'],2,True)})。")
    lines.append(f"- **未匹配样本描述**：未匹配 `{unmatched_desc['n']}` 笔，其中标签完整 `{unmatched_desc['n_label_ok']}` 笔，事件自身 60m 均值 `{_fmt(unmatched_desc['ev_y_mean'],2,True)} bps`（主要原因：`{unmatched_desc['top_reason']}`）。不能把匹配子集结果外推至全部机会。")
    lines.append(f"- **安慰剂（{placebo.get('n_perm',0)} 次折/槽/方向内标签交换）**：均值 `{_fmt(placebo.get('p_mean'),2,True)}` · SD `{_fmt(placebo.get('p_sd'),2)}` · 95% 范围 `[{_fmt(placebo.get('p_025'),2,True)}, {_fmt(placebo.get('p_975'),2,True)}]` · 观测差 `{_fmt(placebo.get('obs_delta'),2,True)}`。")
    lines.append("")
    lines.append("### 敏感性检查（块长与匹配种子，仅查稳健性不择优）")
    lines.append("")
    lines.append("| 检查项 | 观测配对差 (bps) | 95% 区间 / 范围 | Bonferroni 下界 | 有效率 | 备注 |")
    lines.append("|---|---:|---|---:|---:|---|")
    for sr in sens_rows:
        lines.append(f"| {sr['label']} | {_fmt(sr['delta'],2,True)} | {sr['ci_str']} | {_fmt(sr['lower_bonf'],2,True)} | {sr['valid_str']} | {sr['note']} |")
    lines.append("")
    lines.append("### 逐折表（主 60m C2，含 2026Q2p 残季补充）")
    lines.append("")
    lines.append("| 折 | 性质 | 配对数 | 事件日 | 事件均值 | C2 对照 | 配对差 | 3bps后事件 | 6bps后事件 | 胜向率(事/对) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for fr in fold_df.itertuples(index=False):
        q_kind = "残季(补充)" if fr.is_partial_fold else "完整季"
        lines.append(
            f"| {fr.fold} | {q_kind} | {fr.n_pairs} | {fr.n_event_days} | "
            f"{_fmt(fr.day_eq_ev_y,2,True)} | {_fmt(fr.day_eq_ct_y,2,True)} | {_fmt(fr.day_eq_delta,2,True)} | "
            f"{_fmt(fr.day_eq_ev_net3,2,True)} | {_fmt(fr.day_eq_ev_net6,2,True)} | "
            f"{_fmt(fr.day_eq_ev_win*100,1)}%/{_fmt(fr.day_eq_ct_win*100,1)}% |"
        )
    lines.append("")
    lines.append("## 3. 模型能力（没有概率预测时写 NA）")
    lines.append("")
    lines.append("| 版本 | 预测数/失败数 | 同集基准 Brier | 模型 Brier / skill | Log loss | AUC | ECE | q10–90 覆盖 | 折外增量区间 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    lines.append("| 历史频率 | NA | NA | NA | NA | NA | NA | NA | NA (R3-P0 不启动概率模型训练) |")
    lines.append("| 挑战者 | NA | NA | NA | NA | NA | NA | NA | NA (R3-P0 仅评估规则方向事件) |")
    lines.append("")
    lines.append("附可靠性表：NA（本轮无概率预测输出，按 `07_PREDICTION_STUDY.md` E3-A 不伪造概率值）。")
    lines.append("")
    lines.append("## 4. 兑现能力及下一步")
    lines.append("")
    lines.append(f"- **参考路径成本余量 / 实际策略逐日完整回放**：参考路径 60m 事件均值扣 3 bps/边 = `{_fmt(primary_c2_summary['day_eq_ev_net3'],2,True)} bps`（扣 6 bps/边 = `{_fmt(primary_c2_summary['day_eq_ev_net6'],2,True)} bps`）。完整 726 日 R2 同规则回放净额（严禁用事件累加替代）：`{exec_link_summary['stitched_net_str']}`（毛额 `{exec_link_summary['stitched_gross_str']}`，费用 `{exec_link_summary['stitched_fees_str']}`，{exec_link_summary['filled']} 笔）。")
    lines.append(f"- **早退/止损后路径归因（全部 726 日成交）**：{early_exit_summary}")
    lines.append(f"- **结论对匹配与样本选择是否敏感 / 最强反例**：{strongest_counter}")
    lines.append(f"- **只做一个后续实验 / 不变项 / 证伪条件 / 预算 / 需审批事项**：{next_step}")
    lines.append("")
    return "\n".join(lines)
