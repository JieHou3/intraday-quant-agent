"""Runner for R4 Phase 1 Completion: DISC-3 diagnostics, Dual Martingale Bias study, and Q5 Replay.

Writes compact, sanitized outputs to artifacts/TSLA-R4-20261223/ and updates decision.json.
Does NOT touch sealed data (> 2026-05-22), R2, or R3-P0 artifacts.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.data import MAX_ALLOWED_DATE, build_data_bundle, load_1m_csv
from research.engine import CostSpec, EngineConfig, run_simulation
from research.evaluation import compute_metrics, moving_block_bootstrap_lower
from research.event_study import build_base_bar_context
from research.features import build_features
from research.r4_disc3_q5 import (
    build_m2_q5_decisions,
    compute_error_and_reliability,
    compute_group_permutation_importance,
    compute_m2_tail_matched_controls,
    compute_unbiased_tail_diagnostics,
    simulate_martingale_bias_study,
)
from research.r4_features import R4_FEATURE_NAMES, build_r4_universe_and_labels
from research.r4_models import (
    SEED,
    compute_equal_day_weights,
    fit_fold_preprocessor,
    fit_predict_m0,
    fit_predict_m1,
    make_catboost_model,
    transform_features,
)
from research.strategies import generate_decisions

RUN_ID = "TSLA-R4-20261223"
OUT_DIR = ROOT / "artifacts" / RUN_ID

SCENARIOS = [
    ("bps_0", CostSpec(mode="bps", one_way_bps=0.0), 1.0),
    ("legacy_usd_0.35", CostSpec(mode="legacy_usd", one_way_usd=0.35), 1.0),
    ("bps_1.5", CostSpec(mode="bps", one_way_bps=1.5), 1.0),
    ("bps_3", CostSpec(mode="bps", one_way_bps=3.0), 1.0),
    ("bps_6", CostSpec(mode="bps", one_way_bps=6.0), 1.0),
    ("bps_3_delay3m", CostSpec(mode="bps", one_way_bps=3.0), 181.0),
    ("bps_6_delay3m", CostSpec(mode="bps", one_way_bps=6.0), 181.0),
]


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _daily_dd(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    cum = np.cumsum(np.concatenate(([0.0], arr)))
    pk = np.maximum.accumulate(cum)[1:]
    return float(np.max(pk - cum[1:]))


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== R4 DISC-3 + Dual Martingale Bias + Q5 Replay: {RUN_ID} ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "scorecards").mkdir(parents=True, exist_ok=True)

    # 1. Load exposed SIP data (<= 2026-05-22)
    tsla_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "TSLA.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    qqq_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "QQQ.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    spy_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "SPY.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)

    universe_df, labels_df, fold_specs = build_r4_universe_and_labels(tsla_raw, qqq_raw, spy_raw, symbol="TSLA")
    merged = universe_df.merge(
        labels_df[["session", "bar_end_utc", "P", "C60_over_P", "label_status_60", "censored", "y60", "y30", "y120"]],
        on=["session", "bar_end_utc"],
        how="left",
    )

    # 2. Rebuild exact deterministic fold models and verify bitwise match vs predictions.csv
    ref_preds = pd.read_csv(OUT_DIR / "predictions.csv")
    val_thresholds: dict[str, dict[str, tuple[float, float]]] = {"M1": {}, "M2": {}}
    val_m1_prob: dict[str, np.ndarray] = {}
    fold_bundles: list[dict[str, Any]] = []
    feat_imp_rows: list[dict[str, float]] = []
    pred_parts = []

    for fs in fold_specs:
        tr_raw = merged.loc[
            merged["session"].isin(set(fs.train_sessions))
            & merged["feature_ready"]
            & merged["clock_eligible_60"]
            & (merged["label_status_60"] == "complete")
        ].copy()
        va_raw = merged.loc[
            merged["session"].isin(set(fs.val_sessions))
            & merged["feature_ready"]
            & merged["clock_eligible_60"]
            & (merged["label_status_60"] == "complete")
        ].copy()
        sc_raw = merged.loc[
            merged["session"].isin(set(fs.score_sessions))
            & merged["feature_ready"]
            & merged["clock_eligible_60"]
        ].copy().reset_index(drop=True)

        val_min_t = va_raw["decision_at"].min()
        sc_min_t = sc_raw["decision_at"].min()
        tr_raw = tr_raw.loc[tr_raw["label_available_at"] < val_min_t].reset_index(drop=True)
        va_raw = va_raw.loc[va_raw["label_available_at"] < sc_min_t].reset_index(drop=True)

        prep = fit_fold_preprocessor(tr_raw, R4_FEATURE_NAMES)
        Xt = transform_features(tr_raw, prep)
        Xv = transform_features(va_raw, prep)
        Xs_all = transform_features(sc_raw, prep)
        yt = tr_raw["y60"].to_numpy(dtype=float)
        wt = compute_equal_day_weights(tr_raw["session"].to_numpy())

        p0_v, p0_s, _, _ = fit_predict_m0(tr_raw, yt, va_raw, sc_raw)
        p1_v, p1_s, p1_prob_s, _ = fit_predict_m1(Xt, yt, wt, Xv, Xs_all)
        # Also get M1 validation probs for reliability bins
        from sklearn.linear_model import LogisticRegression
        y_bin = (yt > 0.0).astype(int)
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        clf.fit(Xt, y_bin, sample_weight=wt)
        val_m1_prob[fs.fold] = clf.predict_proba(Xv)[:, 1].astype(float)

        m2 = make_catboost_model("CPU", seed=SEED)
        m2.fit(Xt, yt, sample_weight=wt)
        p2_v = m2.predict(Xv).astype(float)
        p2_s = m2.predict(Xs_all).astype(float)

        val_thresholds["M1"][fs.fold] = (float(np.quantile(p1_v, 0.10)), float(np.quantile(p1_v, 0.90)))
        val_thresholds["M2"][fs.fold] = (float(np.quantile(p2_v, 0.10)), float(np.quantile(p2_v, 0.90)))

        fi = m2.get_feature_importance()
        imp_d = {col: float(val) for col, val in zip(prep.active_cols, fi)}
        feat_imp_rows.append(imp_d)

        comp_mask = (sc_raw["label_status_60"] == "complete").to_numpy()
        fold_bundles.append({
            "fold": fs.fold,
            "is_partial": fs.is_partial,
            "prep": prep,
            "model": m2,
            "Xs": Xs_all[comp_mask],
            "sc_complete": sc_raw.loc[comp_mask].reset_index(drop=True),
            "base_pred": p2_s[comp_mask],
            "q10": val_thresholds["M2"][fs.fold][0],
            "q90": val_thresholds["M2"][fs.fold][1],
        })

        out_f = sc_raw[["symbol", "session", "bar_end_utc", "slot_idx", "fold", "is_partial_fold", "is_nonoverlap_60m", "P", "C60_over_P", "label_status_60", "y60"]].copy()
        out_f["pred_m0"] = p0_s
        out_f["pred_m1"] = p1_s
        out_f["pred_m1_prob"] = p1_prob_s
        out_f["pred_m2"] = p2_s
        pred_parts.append(out_f)

    recomp = pd.concat(pred_parts, ignore_index=True)
    assert len(recomp) == len(ref_preds), f"Row count mismatch: {len(recomp)} vs {len(ref_preds)}"
    max_diffs = {}
    for col in ("pred_m0", "pred_m1", "pred_m1_prob", "pred_m2"):
        md = float(np.max(np.abs(recomp[col].to_numpy(float) - ref_preds[col].to_numpy(float))))
        max_diffs[col] = md
        assert md < 1e-6, f"Bitwise mismatch on {col}: max_abs_diff={md}"
    print(f"Bitwise check PASSED vs predictions.csv: max_diffs={max_diffs}", flush=True)

    # Save 12-fold CatBoost feature importances
    all_imp_cols = sorted({k for d in feat_imp_rows for k in d})
    fi_summary = []
    for col in all_imp_cols:
        vals = [d.get(col, 0.0) for d in feat_imp_rows]
        fi_summary.append({
            "feature": col,
            "mean_pct": round(float(np.mean(vals)), 4),
            "sd_pct": round(float(np.std(vals, ddof=1)), 4),
        })
    fi_df = pd.DataFrame(fi_summary).sort_values("mean_pct", ascending=False).reset_index(drop=True)
    fi_df.to_csv(OUT_DIR / "feature_importance_catboost.csv", index=False)
    cb_imp_map = dict(zip(fi_df["feature"], fi_df["mean_pct"]))

    # 3. DISC-3.1 Error & Probability Reliability
    score_fq = recomp.loc[(recomp["label_status_60"] == "complete") & (~recomp["is_partial_fold"])].copy().reset_index(drop=True)
    err_df, rel_df = compute_error_and_reliability(score_fq, val_m1_prob)
    err_df.to_csv(OUT_DIR / "diagnostics_error_prob.csv", index=False)
    rel_df.to_csv(OUT_DIR / "m1_reliability.csv", index=False)
    print("Saved diagnostics_error_prob.csv & m1_reliability.csv", flush=True)

    # 4. Dual Intraday Martingale Bias Study (match TSLA median 3m return std in bps)
    r3_std_by_day = universe_df.loc[universe_df["feature_ready"] & (~universe_df["is_partial_fold"]) & (universe_df["fold"] != "")].groupby("session")["tr_logret_1"].std().dropna() * 10000.0
    tsla_step_sigma_bps = float(r3_std_by_day.median())
    mart_study = simulate_martingale_bias_study(
        n_worlds=100, n_days=689, val_days=120, bars_per_day=130, t_elig=106, horizon=20,
        step_sigma_bps=tsla_step_sigma_bps, seed=SEED,
    )
    mart_study["real_tsla_11q_m2"] = {
        "within_day_spearman_ic": float(err_df.loc[(err_df["subset"] == "ALL_ELIGIBLE") & (err_df["model"] == "M2"), "within_day_spearman_ic"].iloc[0]),
        "pooled_spearman_ic": float(err_df.loc[(err_df["subset"] == "ALL_ELIGIBLE") & (err_df["model"] == "M2"), "pooled_spearman_ic"].iloc[0]),
        "pooled_pearson_r": float(err_df.loc[(err_df["subset"] == "ALL_ELIGIBLE") & (err_df["model"] == "M2"), "pooled_pearson_r"].iloc[0]),
    }
    _write_json(OUT_DIR / "martingale_bias_study.json", mart_study)

    unbiased_df = compute_unbiased_tail_diagnostics(score_fq, val_thresholds, cal_days=689)
    unbiased_df.to_csv(OUT_DIR / "costs_unbiased_diagnostics.csv", index=False)
    print(f"Saved martingale_bias_study.json (sigma={tsla_step_sigma_bps:.2f} bps) & costs_unbiased_diagnostics.csv", flush=True)

    # 5. Build bundle & features for C1/C2 controls + Q5 causal 1m replay
    tsla_bundle = build_data_bundle(tsla_raw, symbol="TSLA", feed_label="sip")
    rth_1m = tsla_bundle["rth_1m"]
    features = build_features(rth_1m, bars_3m=tsla_bundle["bars_3m"], bars_15m=tsla_bundle["bars_15m"], bars_60m=tsla_bundle["bars_60m"])
    qqq_bundle = build_data_bundle(qqq_raw, symbol="QQQ", feed_label="sip")
    _, bar_ctx = build_base_bar_context(rth_1m, qqq_bundle["rth_1m"], tsla_features=features)

    # DISC-3.3 C1/C2 matched controls for M2 dual-tail
    ctrl_df = compute_m2_tail_matched_controls(score_fq, bar_ctx, val_thresholds["M2"])
    ctrl_df.to_csv(OUT_DIR / "m2_tail_matched_controls.csv", index=False)
    print("Saved m2_tail_matched_controls.csv", flush=True)

    # DISC-3.6 Out-of-fold whole-day exact-slot group permutation importance
    grp_df = compute_group_permutation_importance(fold_bundles, cb_imp_map, n_perm=20, seed=SEED)
    grp_df.to_csv(OUT_DIR / "group_importance.csv", index=False)
    print("Saved group_importance.csv", flush=True)

    # 6. Q5 (DISC-4 line 77) Frozen Causal 1m Account Replay vs B1 and Cash
    dec_m2 = build_m2_q5_decisions(features, recomp, val_thresholds["M2"])
    dec_b1 = generate_decisions("B1", features)

    sum_rows = []
    fold_rows = []
    rej_rows = []
    exit_rows = []

    for scen_name, cost_spec, delay_sec in SCENARIOS:
        cfg = EngineConfig(cost=cost_spec, processing_delay_sec=delay_sec)
        for win_name, target_folds in (("11Q_PRIMARY", [f for f in fold_specs if not f.is_partial]), ("726D_ALL", fold_specs)):
            m2_dl, b1_dl = [], []
            m2_tl, b1_tl = [], []
            m2_cl = []
            m2_mdd = b1_mdd = 0.0

            for fs in target_folds:
                f_sess = set(fs.score_sessions)
                rm = run_simulation(rth_1m, dec_m2, cfg, sessions_filter=f_sess, symbol="TSLA", arm="M2_Q5")
                rb = run_simulation(rth_1m, dec_b1, cfg, sessions_filter=f_sess, symbol="TSLA", arm="B1")
                assert rm.cash_conserved and len(rm.invalid_sessions) == 0, f"M2 cash/invalid fail on {fs.fold}"
                assert rb.cash_conserved and len(rb.invalid_sessions) == 0, f"B1 cash/invalid fail on {fs.fold}"
                mm = compute_metrics(rm, initial_cash=25000.0, alloc_usd=3000.0, seed=SEED)
                mb = compute_metrics(rb, initial_cash=25000.0, alloc_usd=3000.0, seed=SEED)
                m2_mdd = max(m2_mdd, mm["max_dd_usd"])
                b1_mdd = max(b1_mdd, mb["max_dd_usd"])
                m2_dl.append(rm.daily)
                b1_dl.append(rb.daily)
                if not rm.trades.empty:
                    m2_tl.append(rm.trades)
                if not rb.trades.empty:
                    b1_tl.append(rb.trades)
                if not rm.candidates.empty:
                    m2_cl.append(rm.candidates)

                if scen_name in ("bps_0", "bps_3") and win_name == "726D_ALL":
                    fold_rows.append({
                        "scenario": scen_name, "fold": fs.fold, "is_partial": fs.is_partial, "sessions": len(fs.score_sessions),
                        "m2_trades": mm["trades"], "m2_gross": round(mm["gross"], 2), "m2_fees": round(mm["fees"], 2), "m2_net": round(mm["net"], 2),
                        "b1_trades": mb["trades"], "b1_gross": round(mb["gross"], 2), "b1_fees": round(mb["fees"], 2), "b1_net": round(mb["net"], 2),
                        "net_vs_b1": round(mm["net"] - mb["net"], 2),
                    })

            md = pd.concat(m2_dl, ignore_index=True).sort_values("session")
            bd = pd.concat(b1_dl, ignore_index=True).sort_values("session")
            mt = pd.concat(m2_tl, ignore_index=True) if m2_tl else pd.DataFrame()
            bt = pd.concat(b1_tl, ignore_index=True) if b1_tl else pd.DataFrame()
            mn = md.loc[~md["invalid"], "net"].to_numpy(dtype=float)
            bn = bd.loc[~bd["invalid"], "net"].to_numpy(dtype=float)
            diff_b1 = mn - bn

            def _pf(tdf: pd.DataFrame) -> float:
                if tdf.empty:
                    return 0.0
                g_pos = float(tdf.loc[tdf["net_pnl"] > 0, "net_pnl"].sum())
                g_neg = float(-tdf.loc[tdf["net_pnl"] < 0, "net_pnl"].sum())
                return round(g_pos / g_neg, 4) if g_neg > 0 else (99.9 if g_pos > 0 else 0.0)

            m_gr = float(mt["gross_pnl"].sum()) if not mt.empty else 0.0
            m_fe = float(mt["fees"].sum()) if not mt.empty else 0.0
            m_nt = float(mn.sum())
            b_gr = float(bt["gross_pnl"].sum()) if not bt.empty else 0.0
            b_fe = float(bt["fees"].sum()) if not bt.empty else 0.0
            b_nt = float(bn.sum())

            sum_rows.append({
                "window": win_name, "scenario": scen_name, "sessions": int(len(mn)),
                "m2_trades": int(len(mt)), "b1_trades": int(len(bt)),
                "m2_tpd": round(len(mt) / len(mn), 3), "b1_tpd": round(len(bt) / len(bn), 3),
                "m2_empty_days": int((md["trades"] == 0).sum()),
                "m2_gross": round(m_gr, 2), "m2_fees": round(m_fe, 2), "m2_net": round(m_nt, 2),
                "b1_gross": round(b_gr, 2), "b1_fees": round(b_fe, 2), "b1_net": round(b_nt, 2),
                "net_vs_cash": round(m_nt, 2), "net_vs_b1": round(m_nt - b_nt, 2),
                "m2_per_trade_net": round(m_nt / len(mt), 2) if len(mt) else 0.0,
                "m2_pf": _pf(mt), "b1_pf": _pf(bt),
                "m2_win_days_pct": round(float((mn > 0).mean() * 100.0), 2),
                "b1_win_days_pct": round(float((bn > 0).mean() * 100.0), 2),
                "m2_worst_day": round(float(np.min(mn)), 2), "b1_worst_day": round(float(np.min(bn)), 2),
                "m2_ex_best_day": round(m_nt - float(np.max(mn)), 2),
                "m2_daily_dd": round(_daily_dd(mn), 2), "b1_daily_dd": round(_daily_dd(bn), 2),
                "m2_max_fold_1m_dd": round(m2_mdd, 2), "b1_max_fold_1m_dd": round(b1_mdd, 2),
                "m2_breach_2pct": int(mt["breach_2pct"].sum()) if not mt.empty else 0,
                "m2_vs_cash_lb_b5": round(moving_block_bootstrap_lower(mn, block_len=5, seed=SEED), 3),
                "m2_vs_cash_lb_b3": round(moving_block_bootstrap_lower(mn, block_len=3, seed=SEED), 3),
                "m2_vs_cash_lb_b10": round(moving_block_bootstrap_lower(mn, block_len=10, seed=SEED), 3),
                "m2_vs_b1_lb_b5": round(moving_block_bootstrap_lower(diff_b1, block_len=5, seed=SEED), 3),
                "m2_vs_b1_lb_b3": round(moving_block_bootstrap_lower(diff_b1, block_len=3, seed=SEED), 3),
                "m2_vs_b1_lb_b10": round(moving_block_bootstrap_lower(diff_b1, block_len=10, seed=SEED), 3),
            })

            if scen_name == "bps_3" and win_name == "11Q_PRIMARY":
                mc_all = pd.concat(m2_cl, ignore_index=True) if m2_cl else pd.DataFrame()
                if not mc_all.empty:
                    vc = mc_all.groupby(["status", "reject_code"], dropna=False).size().reset_index(name="count")
                    for rr in vc.itertuples(index=False):
                        rej_rows.append({"kind": "CANDIDATE", "key": f"{rr.status}:{rr.reject_code or 'NONE'}", "count": int(rr.count)})
                if not mt.empty:
                    ec = mt["exit_reason"].value_counts()
                    for k, v in ec.items():
                        exit_rows.append({"kind": "EXIT_REASON", "key": str(k), "count": int(v)})

    q5_sum_df = pd.DataFrame(sum_rows)
    q5_fold_df = pd.DataFrame(fold_rows)
    q5_rej_df = pd.DataFrame(rej_rows + exit_rows)
    q5_sum_df.to_csv(OUT_DIR / "q5_replay_summary.csv", index=False)
    q5_fold_df.to_csv(OUT_DIR / "q5_replay_folds.csv", index=False)
    q5_rej_df.to_csv(OUT_DIR / "q5_reject_reasons.csv", index=False)

    # Render Q5 scorecard
    s11 = q5_sum_df.loc[q5_sum_df["window"] == "11Q_PRIMARY"].copy()
    r3 = s11.loc[s11["scenario"] == "bps_3"].iloc[0]
    r0 = s11.loc[s11["scenario"] == "bps_0"].iloc[0]
    sc_lines = [
        "# Q5 冻结因果 1m 账户回放成绩单 | TSLA × M2_Q5 × R4-v1",
        "",
        f"> **一句话总结**：按 `DISC-4` 预登记规则对冻结 `M2` 双尾信号执行完整 1m 因果回放（`B1` 同向连续 KAMA 追踪保护、无 60m 强平、单仓不加仓、`2%/$60` 风险门）。在 11 个完整开发季 (`689` 日) 中，`3 bps/边` 主情景下 `M2_Q5` 成交 `{int(r3.m2_trades)}` 笔（日均 `{r3.m2_tpd:.2f}`，空仓 `{int(r3.m2_empty_days)}` 日），毛盈亏 `${r3.m2_gross:+.2f}`、费用 `${r3.m2_fees:.2f}`、**净盈亏 `${r3.m2_net:+.2f}`**（vs 现金 `b5` 下界 `{r3.m2_vs_cash_lb_b5:+.3f}`，vs `B1` `${r3.net_vs_b1:+.2f}` / `b5` 下界 `{r3.m2_vs_b1_lb_b5:+.3f}`）；`0 bps` 毛情景下 `M2_Q5` 为 `${r0.m2_net:+.2f}`（vs `B1` `${r0.b1_net:+.2f}`）。",
        "",
        "## 1. 7 档成本与延迟情景对照（`11Q_PRIMARY` / `689` 交易日）",
        "",
        "| 情景 | M2 笔数 | M2 毛 ($) | M2 费 ($) | M2 净 ($) | B1 净 ($) | M2−B1 ($) | PF | 盈利日% | 最差日 ($) | 日回撤 ($) | vs 现金 b5 下界 | vs B1 b5 下界 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s11.itertuples(index=False):
        sc_lines.append(
            f"| `{r.scenario}` | {int(r.m2_trades)} | {r.m2_gross:+.2f} | {r.m2_fees:.2f} | {r.m2_net:+.2f} | {r.b1_net:+.2f} | {r.net_vs_b1:+.2f} | {r.m2_pf:.2f} | {r.m2_win_days_pct:.1f}% | {r.m2_worst_day:+.2f} | {r.m2_daily_dd:.2f} | {r.m2_vs_cash_lb_b5:+.3f} | {r.m2_vs_b1_lb_b5:+.3f} |"
        )
    sc_lines.extend([
        "",
        "## 2. 双重日内鞅偏差（Dual Intraday Martingale Bias）核对",
        "",
        f"- **纯零 Alpha 高斯随机游走**（100 宇宙，`sigma={tsla_step_sigma_bps:.2f} bps/3m`，因果 `-X_t`）：",
        f"  - 日内 Spearman IC 均值 **`{mart_study['within_day_spearman_ic']['mean']:+.4f}`**（95% `[{mart_study['within_day_spearman_ic']['p025']:+.4f}, {mart_study['within_day_spearman_ic']['p975']:+.4f}]`）",
        f"  - `triggered_day_eq` 双尾毛均 **`{mart_study['triggered_day_eq_dual_tail_gross_bps']['mean']:+.2f} bps`** vs `ev_eq` **`{mart_study['ev_eq_dual_tail_gross_bps']['mean']:+.2f} bps`** vs `FIRST_DAILY_TAIL` **`{mart_study['first_trigger_per_day_gross_bps']['mean']:+.2f} bps`** vs `pooled_IC` **`{mart_study['pooled_spearman_ic']['mean']:+.4f}`**",
        f"- **真实 TSLA `M2` 无偏口径（`11Q_PRIMARY`）**：",
        f"  - `pooled_spearman_ic = {mart_study['real_tsla_11q_m2']['pooled_spearman_ic']:+.4f}` · `pooled_pearson_r = {mart_study['real_tsla_11q_m2']['pooled_pearson_r']:+.4f}`",
        "",
        "## 3. 候选拒绝与退出原因（`bps_3`, `11Q_PRIMARY`）",
        "",
        "| 类别 | 代码 | 计数 |",
        "|---|---|---:|",
    ])
    for r in q5_rej_df.itertuples(index=False):
        sc_lines.append(f"| {r.kind} | `{r.key}` | {int(r.count)} |")
    (OUT_DIR / "scorecards" / "Q5_M2_REPLAY_SCORECARD.md").write_text("\n".join(sc_lines) + "\n", encoding="utf-8")

    # Update decision.json preserving original DISC-4 fields
    dec_path = OUT_DIR / "decision.json"
    dec_obj = json.loads(dec_path.read_text(encoding="utf-8"))
    dec_obj["q5_replay_status"] = "COMPLETED"
    dec_obj["q5_summary_bps3_11q"] = {
        "m2_trades": int(r3.m2_trades),
        "m2_gross": float(r3.m2_gross),
        "m2_fees": float(r3.m2_fees),
        "m2_net": float(r3.m2_net),
        "b1_net": float(r3.b1_net),
        "net_vs_b1": float(r3.net_vs_b1),
        "m2_pf": float(r3.m2_pf),
        "m2_daily_dd": float(r3.m2_daily_dd),
        "m2_vs_cash_lb_b5": float(r3.m2_vs_cash_lb_b5),
        "m2_vs_b1_lb_b5": float(r3.m2_vs_b1_lb_b5),
        "bps0_m2_net": float(r0.m2_net),
        "bps0_b1_net": float(r0.b1_net),
    }
    dec_obj["unbiased_diagnostics"] = {
        "m2_pooled_spearman_ic_11q": mart_study["real_tsla_11q_m2"]["pooled_spearman_ic"],
        "m2_pooled_pearson_r_11q": mart_study["real_tsla_11q_m2"]["pooled_pearson_r"],
        "martingale_rw_within_day_ic_mean": mart_study["within_day_spearman_ic"]["mean"],
        "martingale_rw_day_eq_gross_mean": mart_study["triggered_day_eq_dual_tail_gross_bps"]["mean"],
        "martingale_rw_ev_eq_gross_mean": mart_study["ev_eq_dual_tail_gross_bps"]["mean"],
        "martingale_rw_first_daily_gross_mean": mart_study["first_trigger_per_day_gross_bps"]["mean"],
    }
    _write_json(dec_path, dec_obj)

    print("\n--- Q5 Replay Summary (11Q_PRIMARY) ---")
    print(s11[["scenario", "m2_trades", "m2_gross", "m2_fees", "m2_net", "b1_net", "net_vs_b1", "m2_pf", "m2_daily_dd", "m2_vs_cash_lb_b5"]].to_string(index=False))
    print(f"\nDONE DISC-3 + Q5 in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
