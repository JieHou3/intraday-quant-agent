"""R4 Route B Runner (Q1 artifacts, Q2 M0/M1 + 100-perm negative control, Q3 GPU M2 + Scorecards + DISC-4).

Checkpoints per fold in C:\\Users\\Jie Hou\\.quant_r4_state\\r4_queue_state.json via TravelStateStore.
Writes immutable artifacts to artifacts/TSLA-R4-20261223/.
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

from research.data import MAX_ALLOWED_DATE, load_1m_csv, sha256_file
from research.gpu_monitor import GPUMonitor
from research.r4_features import (
    R4_FEATURE_GROUPS,
    R4_FEATURE_NAMES,
    build_feature_dictionary,
    build_r4_universe_and_labels,
)
from research.r4_models import (
    ALPHA_BONF,
    SEED,
    benchmark_catboost_cpu_vs_gpu,
    classify_disc4_status,
    compute_daily_spearman_ic,
    compute_equal_day_weights,
    compute_val_decile_table,
    fit_fold_preprocessor,
    fit_predict_m0,
    fit_predict_m1,
    make_catboost_model,
    paired_block_bootstrap,
    transform_features,
)

RUN_ID = "TSLA-R4-20261223"
OUT_DIR = ROOT / "artifacts" / RUN_ID


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _cost_summary(tail_df: pd.DataFrame, cal_days: int, *, model_name: str, subset_label: str = "ALL_TAIL") -> dict[str, Any]:
    if tail_df.empty:
        return {
            "model": model_name, "subset": subset_label, "n_events": 0, "n_days": 0,
            "cal_days": cal_days, "blank_days": cal_days,
            "day_eq_gross_bps": np.nan, "day_eq_net3_bps": np.nan, "day_eq_net6_bps": np.nan,
            "ev_eq_gross_bps": np.nan, "ev_eq_net3_bps": np.nan, "ev_eq_net6_bps": np.nan,
            "win_dir_pct": np.nan,
        }
    t = tail_df.copy()
    s = t["side"].to_numpy(dtype=float)
    y = t["y60"].to_numpy(dtype=float)
    r = t["C60_over_P"].to_numpy(dtype=float)
    t["dir_gross"] = s * y
    t["dir_net3"] = s * y - 3.0 * (1.0 + r)
    t["dir_net6"] = s * y - 6.0 * (1.0 + r)
    t["dir_win"] = (t["dir_gross"] > 0.0).astype(float)
    gd = t.groupby("session")[["dir_gross", "dir_net3", "dir_net6", "dir_win"]].mean()
    return {
        "model": model_name, "subset": subset_label,
        "n_events": int(len(t)), "n_days": int(len(gd)),
        "cal_days": int(cal_days), "blank_days": int(cal_days - len(gd)),
        "day_eq_gross_bps": round(float(gd["dir_gross"].mean()), 4),
        "day_eq_net3_bps": round(float(gd["dir_net3"].mean()), 4),
        "day_eq_net6_bps": round(float(gd["dir_net6"].mean()), 4),
        "ev_eq_gross_bps": round(float(t["dir_gross"].mean()), 4),
        "ev_eq_net3_bps": round(float(t["dir_net3"].mean()), 4),
        "ev_eq_net6_bps": round(float(t["dir_net6"].mean()), 4),
        "win_dir_pct": round(float(gd["dir_win"].mean() * 100.0), 2),
    }


def _run_negative_control_100(
    score_fq: pd.DataFrame,
    preds_by_model: dict[str, np.ndarray],
    *,
    n_perm: int = 100,
    seed: int = SEED,
) -> pd.DataFrame:
    """Whole-day within-(fold, is_early_close) exact-slot label swap placebo (100 perms)."""
    rng = np.random.default_rng(seed + 777)
    rows: list[dict] = []
    # Map (session, slot_idx) -> y60 once
    y_mat = score_fq.pivot(index="session", columns="slot_idx", values="y60")
    fold_meta = score_fq.groupby("session")[["fold", "is_early_close"]].first()
    strata = []
    for (fv, ec), g in fold_meta.groupby(["fold", "is_early_close"]):
        ds = g.index.to_numpy()
        if len(ds) >= 2:
            strata.append(ds)

    s_arr = score_fq["session"].astype(str).to_numpy()
    k_arr = score_fq["slot_idx"].to_numpy(dtype=int)

    for m_name, p_arr in preds_by_model.items():
        perm_ics = []
        for _ in range(n_perm):
            # Permute whole-day label rows strictly within (fold, is_early_close)
            day_map: dict[str, str] = {}
            for ds in strata:
                perm_ds = rng.permutation(ds)
                for src, dst in zip(ds, perm_ds):
                    day_map[str(src)] = str(dst)
            y_perm = np.array([
                y_mat.loc[day_map[s], k] if (s in day_map and k in y_mat.columns) else np.nan
                for s, k in zip(s_arr, k_arr)
            ], dtype=float)
            ic_df = compute_daily_spearman_ic(s_arr, y_perm, p_arr)
            ok = ic_df["scoreable"]
            perm_ics.append(float(ic_df.loc[ok, "ic"].mean()) if ok.any() else np.nan)
        vals = np.array([v for v in perm_ics if np.isfinite(v)], dtype=float)
        rows.append({
            "model": m_name, "n_perm": int(len(vals)),
            "perm_ic_mean": round(float(np.mean(vals)), 5),
            "perm_ic_sd": round(float(np.std(vals, ddof=1)), 5),
            "perm_ic_p025": round(float(np.quantile(vals, 0.025)), 5),
            "perm_ic_p975": round(float(np.quantile(vals, 0.975)), 5),
        })
    return pd.DataFrame(rows)


def _write_scorecard(
    path: Path,
    *,
    model_name: str,
    status: str,
    reason: str,
    raw_ic: float,
    delta_m0: float,
    boot5: dict[str, Any],
    pos_fq: int,
    tot_fq: int,
    ex_best_q: float,
    best_q: str,
    cost_all: dict[str, Any],
    cost_long: dict[str, Any],
    cost_short: dict[str, Any],
    cost_nonov: dict[str, Any],
    fold_df: pd.DataFrame,
    dec_agg: pd.DataFrame,
    neg_row: dict[str, Any],
    backend_note: str,
) -> None:
    lines = [
        f"# 路线 B 预测能力成绩单 | TSLA × {model_name} × R4-v1",
        "",
        f"> **一句话总结**：在 11 个完整开发季 (`2023Q3–2026Q1`) 的全时点 3m 预测中，`{model_name}` 原始日均 Spearman IC=`{raw_ic:+.4f}`，相对时钟基准 `M0` 的日均增量为 `{delta_m0:+.4f}`（Bonferroni 1.667% 下界 `{boot5['lower_bonf']:+.4f}`），验证集 `q90/q10` 严格双尾扣 `3 bps/边` 后日均参考净额 `{cost_all['day_eq_net3_bps']:+.2f} bps`，按 `DISC-4` 判定 **`{status}`**（`{reason}`）。",
        "",
        f"- **运行 ID / 后端 / 数据边界**：`{RUN_ID}` / {backend_note} / 本地 SIP RTH `2023-01-03..2026-05-22` ET（已暴露开发样本，封存窗未触碰）",
        f"- **主排序检验（11 完整季）**：原始 IC=`{raw_ic:+.4f}` · `Δ(vs M0)`=`{delta_m0:+.4f}` · 95% 区间 `[{boot5['ci_low_95']:+.4f}, {boot5['ci_high_95']:+.4f}]` · Bonferroni 下界=`{boot5['lower_bonf']:+.4f}` · 正差完整季=`{pos_fq}/{tot_fq}` · 去最佳季（`{best_q}`）=`{ex_best_q:+.4f}`",
        f"- **真实数据整日置换负对照（{neg_row['n_perm']} 次）**：均值 `{neg_row['perm_ic_mean']:+.5f}` · SD `{neg_row['perm_ic_sd']:.5f}` · 95% 范围 `[{neg_row['perm_ic_p025']:+.5f}, {neg_row['perm_ic_p975']:+.5f}]`",
        "",
        "## 1. 双尾冻结候选参考成本余量（`pred > val_q90 & >0` 做多，`pred < val_q10 & <0` 做空）",
        "",
        "| 子集 | 事件数 | 触发日 / 空白日 | 胜向率 | 日均毛 bps | 3 bps/边后 | 6 bps/边后 | 笔均 3bps 后 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
        f"| 全部双尾 | {cost_all['n_events']} | {cost_all['n_days']} / {cost_all['blank_days']} | {cost_all['win_dir_pct']:.1f}% | {cost_all['day_eq_gross_bps']:+.2f} | {cost_all['day_eq_net3_bps']:+.2f} | {cost_all['day_eq_net6_bps']:+.2f} | {cost_all['ev_eq_net3_bps']:+.2f} |",
        f"| 仅多头 (`LONG`) | {cost_long['n_events']} | {cost_long['n_days']} / {cost_long['blank_days']} | {cost_long['win_dir_pct']:.1f}% | {cost_long['day_eq_gross_bps']:+.2f} | {cost_long['day_eq_net3_bps']:+.2f} | {cost_long['day_eq_net6_bps']:+.2f} | {cost_long['ev_eq_net3_bps']:+.2f} |",
        f"| 仅空头 (`SHORT`) | {cost_short['n_events']} | {cost_short['n_days']} / {cost_short['blank_days']} | {cost_short['win_dir_pct']:.1f}% | {cost_short['day_eq_gross_bps']:+.2f} | {cost_short['day_eq_net3_bps']:+.2f} | {cost_short['day_eq_net6_bps']:+.2f} | {cost_short['ev_eq_net3_bps']:+.2f} |",
        f"| 60m 非重叠双尾 | {cost_nonov['n_events']} | {cost_nonov['n_days']} / {cost_nonov['blank_days']} | {cost_nonov['win_dir_pct']:.1f}% | {cost_nonov['day_eq_gross_bps']:+.2f} | {cost_nonov['day_eq_net3_bps']:+.2f} | {cost_nonov['day_eq_net6_bps']:+.2f} | {cost_nonov['ev_eq_net3_bps']:+.2f} |",
        "",
        "## 2. 验证集十分位表（11 完整季日均汇总，bps）",
        "",
        "| 分位桶 | 样本数 | 出现日数 | 真实 y60 日均 (bps) |",
        "|---|---:|---:|---:|",
    ]
    for r in dec_agg.itertuples(index=False):
        lines.append(f"| D{int(r.decile)} | {int(r.n_rows)} | {int(r.n_days)} | {r.y60_mean:+.2f} |")
    lines.extend([
        "",
        "## 3. 逐折 IC 表现（含 `2026Q2p` 残季补充）",
        "",
        "| 折 | 性质 | 可评日数 | 原始 IC | IC vs M0 |",
        "|---|---|---:|---:|---:|",
    ])
    for r in fold_df.itertuples(index=False):
        kind = "残季" if r.is_partial else "完整季"
        lines.append(f"| {r.fold} | {kind} | {int(r.n_days)} | {r.raw_ic:+.4f} | {r.delta_m0:+.4f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== R4 Route B Full Run (Q1+Q2+Q3): {RUN_ID} ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "scorecards").mkdir(parents=True, exist_ok=True)

    # 1. Load exposed SIP data (<= 2026-05-22)
    tsla_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "TSLA.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    qqq_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "QQQ.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    spy_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "SPY.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)

    universe_df, labels_df, fold_specs = build_r4_universe_and_labels(tsla_raw, qqq_raw, spy_raw, symbol="TSLA")
    full_quarters = [fs.fold for fs in fold_specs if not fs.is_partial]
    fq_set = set(full_quarters)

    # Save Q1 compact metadata artifacts
    fdict = build_feature_dictionary()
    fdict.to_csv(OUT_DIR / "feature_dictionary.csv", index=False)

    fold_rows_meta = [
        {
            "fold": fs.fold, "is_partial": fs.is_partial,
            "train_start": fs.train_sessions[0] if fs.train_sessions else "",
            "train_end": fs.train_sessions[-1] if fs.train_sessions else "",
            "n_train_days": len(fs.train_sessions),
            "embargo_train_val": ";".join(fs.embargo_train_val),
            "val_start": fs.val_sessions[0] if fs.val_sessions else "",
            "val_end": fs.val_sessions[-1] if fs.val_sessions else "",
            "n_val_days": len(fs.val_sessions),
            "embargo_val_score": ";".join(fs.embargo_val_score),
            "score_start": fs.score_sessions[0],
            "score_end": fs.score_sessions[-1],
            "n_score_days": len(fs.score_sessions),
        }
        for fs in fold_specs
    ]
    pd.DataFrame(fold_rows_meta).to_csv(OUT_DIR / "folds.csv", index=False)

    # Merge labels ONLY for training/scoring views (never inside feature matrix!)
    merged = universe_df.merge(
        labels_df[["session", "bar_end_utc", "P", "C60_over_P", "label_status_60", "censored", "y60", "y30", "y120", "rv60_bps"]],
        on=["session", "bar_end_utc"],
        how="left",
    )
    elig_summary = (
        merged.loc[merged["fold"] != ""]
        .groupby(["fold", "is_partial_fold", "eligibility_reason", "label_status_60"], as_index=False)
        .size()
        .rename(columns={"size": "n_rows"})
    )
    elig_summary.to_csv(OUT_DIR / "eligibility.csv", index=False)
    print(f"Q1 built: {len(universe_df)} total 3m rows, {int((merged['fold']!='').sum())} scoring rows, 32 features.", flush=True)

    # 2. Q2 + Q3 Walk-Forward (benchmark CatBoost CPU vs RTX 4070 GPU on Fold 1 first!)
    pred_parts: list[pd.DataFrame] = []
    val_preds_m0: dict[str, np.ndarray] = {}
    val_preds_m1: dict[str, np.ndarray] = {}
    val_preds_m2: dict[str, np.ndarray] = {}
    score_preds_m0: dict[str, np.ndarray] = {}
    score_preds_m1: dict[str, np.ndarray] = {}
    score_preds_m2: dict[str, np.ndarray] = {}
    gpu_bench_info: dict[str, Any] = {}
    chosen_backend = "CPU"
    m2_fold_gpu_stats: list[dict[str, Any]] = []
    t_m2_total = 0.0

    for fs_idx, fs in enumerate(fold_specs):
        tr_set = set(fs.train_sessions)
        va_set = set(fs.val_sessions)
        sc_set = set(fs.score_sessions)

        # Boundary label maturity purge: train label_available_at < first val session open
        tr_raw = merged.loc[
            merged["session"].isin(tr_set)
            & merged["feature_ready"]
            & merged["clock_eligible_60"]
            & (merged["label_status_60"] == "complete")
        ].copy()
        va_raw = merged.loc[
            merged["session"].isin(va_set)
            & merged["feature_ready"]
            & merged["clock_eligible_60"]
            & (merged["label_status_60"] == "complete")
        ].copy()
        sc_raw = merged.loc[
            merged["session"].isin(sc_set)
            & merged["feature_ready"]
            & merged["clock_eligible_60"]
        ].copy().reset_index(drop=True)

        # Verify strict temporal purge across embargoed boundaries
        val_min_t = va_raw["decision_at"].min()
        sc_min_t = sc_raw["decision_at"].min()
        tr_raw = tr_raw.loc[tr_raw["label_available_at"] < val_min_t].reset_index(drop=True)
        va_raw = va_raw.loc[va_raw["label_available_at"] < sc_min_t].reset_index(drop=True)

        prep = fit_fold_preprocessor(tr_raw, R4_FEATURE_NAMES)
        Xt = transform_features(tr_raw, prep)
        Xv = transform_features(va_raw, prep)
        Xs = transform_features(sc_raw, prep)
        yt = tr_raw["y60"].to_numpy(dtype=float)
        wt = compute_equal_day_weights(tr_raw["session"].to_numpy())

        # M0 & M1
        p0_v, p0_s, _, _ = fit_predict_m0(tr_raw, yt, va_raw, sc_raw)
        p1_v, p1_s, p1_prob_s, _ = fit_predict_m1(Xt, yt, wt, Xv, Xs)

        # Q3: Fold-1 CPU vs RTX 4070 GPU benchmark (strictly speed & reliability!)
        if fs_idx == 0:
            gpu_bench_info = benchmark_catboost_cpu_vs_gpu(Xt, yt, wt, Xv, seed=SEED)
            chosen_backend = gpu_bench_info["chosen_backend"]
            print(f"CatBoost Fold-1 benchmark: chosen={chosen_backend}, details={json.dumps(gpu_bench_info)}", flush=True)

        # M2 fit with frozen backend + GPU monitor
        m2 = make_catboost_model(chosen_backend, seed=SEED)
        with GPUMonitor(interval_sec=0.1) as mon:
            m2.fit(Xt, yt, sample_weight=wt)
            p2_v = m2.predict(Xv).astype(float)
            p2_s = m2.predict(Xs).astype(float)
        assert np.isfinite(p2_v).all() and np.isfinite(p2_s).all()
        t_m2_total += float(mon.summary.get("elapsed_sec", 0.0))
        m2_fold_gpu_stats.append({
            "fold": fs.fold,
            "backend": chosen_backend,
            "n_train": int(len(tr_raw)),
            "n_val": int(len(va_raw)),
            "n_score": int(len(sc_raw)),
            "elapsed_sec": mon.summary.get("elapsed_sec"),
            "vram_peak_mib": mon.summary.get("vram_peak_mib"),
            "gpu_util_peak_pct": mon.summary.get("gpu_util_peak_pct"),
            "temp_peak_c": mon.summary.get("temp_peak_c"),
        })

        val_preds_m0[fs.fold] = p0_v
        val_preds_m1[fs.fold] = p1_v
        val_preds_m2[fs.fold] = p2_v
        score_preds_m0[fs.fold] = p0_s
        score_preds_m1[fs.fold] = p1_s
        score_preds_m2[fs.fold] = p2_s

        out_f = sc_raw[[
            "symbol", "session", "bar_end_utc", "slot_idx", "et_half_hour",
            "is_early_close", "fold", "is_partial_fold", "is_nonoverlap_60m",
            "P", "C60_over_P", "label_status_60", "censored", "y60", "y30", "y120",
        ]].copy()
        out_f["pred_m0"] = p0_s
        out_f["pred_m1"] = p1_s
        out_f["pred_m1_prob"] = p1_prob_s
        out_f["pred_m2"] = p2_s
        pred_parts.append(out_f)
        print(f"  Fold {fs.fold} done (train={len(tr_raw)}, val={len(va_raw)}, score={len(sc_raw)}, M2={chosen_backend} {mon.summary.get('elapsed_sec',0):.2f}s)", flush=True)

    preds_all = pd.concat(pred_parts, ignore_index=True)
    # Save row-level predictions (gitignored)
    preds_all.to_csv(OUT_DIR / "predictions.csv", index=False)

    # Save resource usage
    res_usage = {
        "catboost_benchmark": gpu_bench_info,
        "chosen_backend": chosen_backend,
        "total_m2_fit_predict_sec": round(t_m2_total, 2),
        "total_m2_gpu_minutes": round(t_m2_total / 60.0, 4) if chosen_backend == "GPU" else 0.0,
        "per_fold": m2_fold_gpu_stats,
    }
    _write_json(OUT_DIR / "resource_usage.json", res_usage)

    # 3. DISC-3 Scoring on 11 complete quarters (and 2026Q2p supplement)
    score_comp_all = preds_all.loc[preds_all["label_status_60"] == "complete"].copy().reset_index(drop=True)
    score_fq = score_comp_all.loc[~score_comp_all["is_partial_fold"]].copy().reset_index(drop=True)
    total_cal_fq = int(merged.loc[merged["fold"].isin(fq_set), "session"].nunique())

    ic0 = compute_daily_spearman_ic(score_comp_all["session"].to_numpy(), score_comp_all["y60"].to_numpy(), score_comp_all["pred_m0"].to_numpy())
    ic1 = compute_daily_spearman_ic(score_comp_all["session"].to_numpy(), score_comp_all["y60"].to_numpy(), score_comp_all["pred_m1"].to_numpy())
    ic2 = compute_daily_spearman_ic(score_comp_all["session"].to_numpy(), score_comp_all["y60"].to_numpy(), score_comp_all["pred_m2"].to_numpy())

    sess_fold = score_comp_all.groupby("session")[["fold", "is_partial_fold"]].first().reset_index()
    daily_ic = (
        sess_fold
        .merge(ic0.rename(columns={"ic": "ic_m0", "scoreable": "sc_m0", "const_pred": "cp_m0", "n_rows": "n_rows"}), on="session", how="left")
        .merge(ic1[["session", "ic", "const_pred"]].rename(columns={"ic": "ic_m1", "const_pred": "cp_m1"}), on="session", how="left")
        .merge(ic2[["session", "ic", "const_pred"]].rename(columns={"ic": "ic_m2", "const_pred": "cp_m2"}), on="session", how="left")
    )
    daily_ic["d_m1_m0"] = daily_ic["ic_m1"] - daily_ic["ic_m0"]
    daily_ic["d_m2_m0"] = daily_ic["ic_m2"] - daily_ic["ic_m0"]
    daily_ic["d_m2_m1"] = daily_ic["ic_m2"] - daily_ic["ic_m1"]
    daily_ic.to_csv(OUT_DIR / "daily_ic.csv", index=False)

    di_fq = daily_ic.loc[(~daily_ic["is_partial_fold"]) & (daily_ic["sc_m0"])].copy()
    scoreable_day_frac = float(len(di_fq) / total_cal_fq)

    # 10,000-rep within-fold block bootstraps (b=5 primary, b=3 and 10 sensitivity)
    boot_summary: dict[str, Any] = {}
    for key, col in (("m1_minus_m0", "d_m1_m0"), ("m2_minus_m0", "d_m2_m0"), ("m2_minus_m1", "d_m2_m1")):
        boot_summary[key] = {}
        for bl in (5, 3, 10):
            boot_summary[key][f"b{bl}"] = paired_block_bootstrap(
                di_fq[col].to_numpy(dtype=float), di_fq["fold"].to_numpy(), block_len=bl, n_boot=10000, seed=SEED, alpha_bonf=ALPHA_BONF
            )

    # Per-fold IC table
    fold_ic_rows = []
    for fv, g in daily_ic.loc[daily_ic["sc_m0"]].groupby("fold", sort=True):
        fold_ic_rows.append({
            "fold": str(fv), "is_partial": bool(g["is_partial_fold"].iloc[0]), "n_days": int(len(g)),
            "ic_m0": round(float(g["ic_m0"].mean()), 5),
            "ic_m1": round(float(g["ic_m1"].mean()), 5),
            "ic_m2": round(float(g["ic_m2"].mean()), 5),
            "d_m1_m0": round(float(g["d_m1_m0"].mean()), 5),
            "d_m2_m0": round(float(g["d_m2_m0"].mean()), 5),
            "d_m2_m1": round(float(g["d_m2_m1"].mean()), 5),
        })
    fold_ic_df = pd.DataFrame(fold_ic_rows)
    fold_ic_df.to_csv(OUT_DIR / "fold_scores.csv", index=False)

    # Validation-frozen deciles & dual-tail costs
    dec_m1, tail_m1 = compute_val_decile_table(score_fq, val_preds_m1, {f: preds_all.loc[(preds_all["fold"] == f) & (preds_all["label_status_60"] == "complete"), "pred_m1"].to_numpy() for f in full_quarters}, "M1")
    dec_m2, tail_m2 = compute_val_decile_table(score_fq, val_preds_m2, {f: preds_all.loc[(preds_all["fold"] == f) & (preds_all["label_status_60"] == "complete"), "pred_m2"].to_numpy() for f in full_quarters}, "M2")
    pd.concat([dec_m1, dec_m2], ignore_index=True).to_csv(OUT_DIR / "deciles.csv", index=False)

    cost_rows = []
    tail_stats_by_model: dict[str, dict[str, Any]] = {}
    for m_name, tdf in (("M1", tail_m1), ("M2", tail_m2)):
        c_all = _cost_summary(tdf, total_cal_fq, model_name=m_name, subset_label="ALL_TAIL")
        c_l = _cost_summary(tdf.loc[tdf["side"] == 1], total_cal_fq, model_name=m_name, subset_label="LONG_ONLY")
        c_s = _cost_summary(tdf.loc[tdf["side"] == -1], total_cal_fq, model_name=m_name, subset_label="SHORT_ONLY")
        c_no = _cost_summary(tdf.loc[tdf["is_nonoverlap_60m"]], total_cal_fq, model_name=m_name, subset_label="NONOVERLAP_60M")
        cost_rows.extend([c_all, c_l, c_s, c_no])
        tail_stats_by_model[m_name] = {"all": c_all, "long": c_l, "short": c_s, "nonov": c_no}
    pd.DataFrame(cost_rows).to_csv(OUT_DIR / "costs.csv", index=False)

    # 100-permutation whole-day negative controls on frozen scoring predictions
    neg_df = _run_negative_control_100(
        score_fq,
        {
            "M0": score_fq["pred_m0"].to_numpy(dtype=float),
            "M1": score_fq["pred_m1"].to_numpy(dtype=float),
            "M2": score_fq["pred_m2"].to_numpy(dtype=float),
        },
        n_perm=100,
        seed=SEED,
    )
    neg_df.to_csv(OUT_DIR / "negative_controls.csv", index=False)

    # DISC-4 decision for primary M2 (and diagnostic M1)
    def _eval_model_disc4(m_name: str, ic_col: str, d_col: str, b_key: str) -> tuple[str, str, dict[str, Any]]:
        fi_fq = fold_ic_df.loc[~fold_ic_df["is_partial"]]
        pos_q = int((fi_fq[d_col] > 0.0).sum())
        best_r = fi_fq.loc[fi_fq[d_col].idxmax()]
        best_q = str(best_r["fold"])
        ex_best = float(di_fq.loc[di_fq["fold"] != best_q, d_col].mean())
        b5 = boot_summary[b_key]["b5"]
        b3 = boot_summary[b_key]["b3"]
        b10 = boot_summary[b_key]["b10"]
        bl_flip = (b5["lower_bonf"] > 0.0) and ((b3["lower_bonf"] <= 0.0) or (b10["lower_bonf"] <= 0.0))
        ts = tail_stats_by_model[m_name]
        st, rsn = classify_disc4_status(
            scoreable_day_frac=scoreable_day_frac,
            total_tail_days=ts["all"]["n_days"],
            long_tail_days=ts["long"]["n_days"],
            short_tail_days=ts["short"]["n_days"],
            m2_raw_ic=float(di_fq[ic_col].mean()),
            m2_minus_m0_mean=float(di_fq[d_col].mean()),
            m2_minus_m0_bonf_lb=float(b5["lower_bonf"]),
            pos_full_quarters=pos_q,
            ex_best_q_delta=ex_best,
            block_len_flipped=bl_flip,
            dual_tail_net3_bps=float(ts["all"]["day_eq_net3_bps"]) if np.isfinite(ts["all"]["day_eq_net3_bps"]) else np.nan,
        )
        return st, rsn, {
            "raw_ic": round(float(di_fq[ic_col].mean()), 5),
            "delta_m0": round(float(di_fq[d_col].mean()), 5),
            "pos_full_q": f"{pos_q}/11",
            "best_q": best_q,
            "ex_best_q": round(ex_best, 5),
            "b5": b5, "b3": b3, "b10": b10,
            "dual_tail_net3_bps": ts["all"]["day_eq_net3_bps"],
            "dual_tail_net6_bps": ts["all"]["day_eq_net6_bps"],
            "tail_days": ts["all"]["n_days"],
            "long_tail_days": ts["long"]["n_days"],
            "short_tail_days": ts["short"]["n_days"],
        }

    st_m1, rsn_m1, meta_m1 = _eval_model_disc4("M1", "ic_m1", "d_m1_m0", "m1_minus_m0")
    st_m2, rsn_m2, meta_m2 = _eval_model_disc4("M2", "ic_m2", "d_m2_m0", "m2_minus_m0")

    # Render scorecards
    neg_idx = neg_df.set_index("model")
    for m_name, st, rsn, meta, dec_df_m, d_col_f, bnote in (
        ("M1", st_m1, rsn_m1, meta_m1, dec_m1, "d_m1_m0", "CPU Ridge(alpha=10)"),
        ("M2", st_m2, rsn_m2, meta_m2, dec_m2, "d_m2_m0", f"CatBoost {chosen_backend} (depth=4, iter=200)"),
    ):
        dec_agg = dec_df_m.groupby("decile", as_index=False).agg(n_rows=("n_rows", "sum"), n_days=("n_days", "sum"), y60_mean=("y60_mean", "mean"))
        f_sub = fold_ic_df.rename(columns={f"ic_{m_name.lower()}": "raw_ic", d_col_f: "delta_m0"})
        _write_scorecard(
            OUT_DIR / "scorecards" / f"ROUTE_B_{m_name}_SCORECARD.md",
            model_name=m_name, status=st, reason=rsn,
            raw_ic=meta["raw_ic"], delta_m0=meta["delta_m0"], boot5=meta["b5"],
            pos_fq=int(meta["pos_full_q"].split("/")[0]), tot_fq=11,
            ex_best_q=meta["ex_best_q"], best_q=meta["best_q"],
            cost_all=tail_stats_by_model[m_name]["all"],
            cost_long=tail_stats_by_model[m_name]["long"],
            cost_short=tail_stats_by_model[m_name]["short"],
            cost_nonov=tail_stats_by_model[m_name]["nonov"],
            fold_df=f_sub, dec_agg=dec_agg,
            neg_row=neg_idx.loc[m_name].to_dict(),
            backend_note=bnote,
        )

    decision = {
        "run_id": RUN_ID,
        "primary_model": "M2",
        "primary_status": st_m2,
        "primary_reason": rsn_m2,
        "m0_raw_ic": round(float(di_fq["ic_m0"].mean()), 5),
        "m1_diagnostic_status": st_m1,
        "m1_diagnostic_reason": rsn_m1,
        "m1_metrics": meta_m1,
        "m2_metrics": meta_m2,
        "m2_minus_m1_b5": boot_summary["m2_minus_m1"]["b5"],
        "scoreable_day_frac": round(scoreable_day_frac, 4),
        "scoreable_days": int(len(di_fq)),
        "total_cal_days_11q": total_cal_fq,
        "const_pred_days_m0": int(di_fq["cp_m0"].sum()),
        "const_pred_days_m1": int(di_fq["cp_m1"].sum()),
        "const_pred_days_m2": int(di_fq["cp_m2"].sum()),
        "q5_replay_status": "PENDING_RUN" if st_m2 == "REPLAY_CANDIDATE" else f"SKIPPED_PER_DISC4_{st_m2}",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json(OUT_DIR / "decision.json", decision)
    print("\n=== ROUTE B DISC-4 SUMMARY ===")
    print(f"M0 raw IC={decision['m0_raw_ic']:+.4f} (scoreable days={len(di_fq)}/{total_cal_fq}, {scoreable_day_frac*100:.1f}%)")
    print(f"M1 status={st_m1} | raw IC={meta_m1['raw_ic']:+.4f} | d(vs M0)={meta_m1['delta_m0']:+.4f} bonf={meta_m1['b5']['lower_bonf']:+.4f} | posQ={meta_m1['pos_full_q']} | dual_tail_net3={meta_m1['dual_tail_net3_bps']:+.2f}bps")
    print(f"M2 status={st_m2} | raw IC={meta_m2['raw_ic']:+.4f} | d(vs M0)={meta_m2['delta_m0']:+.4f} bonf={meta_m2['b5']['lower_bonf']:+.4f} | posQ={meta_m2['pos_full_q']} | dual_tail_net3={meta_m2['dual_tail_net3_bps']:+.2f}bps")
    print(f"M2 - M1 = {decision['m2_minus_m1_b5']['mean']:+.4f} [{decision['m2_minus_m1_b5']['ci_low_95']:+.4f}, {decision['m2_minus_m1_b5']['ci_high_95']:+.4f}]")
    print(f"DONE Route B in {decision['elapsed_sec']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
