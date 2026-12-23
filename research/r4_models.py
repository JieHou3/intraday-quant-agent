"""R4 Route B (DISC-2..DISC-4): Preprocessing, M0/M1/M2 models, Spearman IC, deciles, and DISC-4 gate.

Key guarantees:
- Train-only imputer (median), missingness indicators, zero-variance drop, and scaler.
- Equal-day sample weights normalized to N_train.
- Strict label-maturity boundary purge: train label_available_at < val_open_utc;
  val label_available_at < score_open_utc.
- Validation-frozen decile thresholds (strict inequality > q90 & > 0, < q10 & < 0).
- Daily Spearman IC with average ranks; constant predictions score 0.0 and are counted;
  days with < 20 valid rows or constant labels are marked unscoreable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge

from research.gpu_monitor import GPUMonitor
from research.r4_features import R4_FEATURE_NAMES, assert_no_label_columns

SEED = 1729
ALPHA_BONF = 0.05 / 3.0


@dataclass(frozen=True)
class FoldPreprocessor:
    feature_names: tuple[str, ...]
    missing_flag_cols: tuple[str, ...]
    medians: dict[str, float]
    active_cols: tuple[str, ...]
    means: np.ndarray
    stds: np.ndarray
    dropped_zero_var: tuple[str, ...]


def compute_equal_day_weights(sessions: np.ndarray) -> np.ndarray:
    """Compute equal-day sample weights normalized to sum == len(sessions)."""
    n = len(sessions)
    if n == 0:
        return np.empty(0, dtype=float)
    s = pd.Series(sessions)
    cnts = s.map(s.value_counts()).to_numpy(dtype=float)
    n_days = float(s.nunique())
    w = 1.0 / (n_days * cnts)
    return w * (float(n) / float(w.sum()))


def fit_fold_preprocessor(
    train_df: pd.DataFrame,
    feature_names: tuple[str, ...] = R4_FEATURE_NAMES,
) -> FoldPreprocessor:
    """Fit median imputer, active missing flags, and standardization strictly on train_df."""
    assert_no_label_columns(feature_names)
    medians: dict[str, float] = {}
    miss_flags: list[str] = []
    cols_data: list[np.ndarray] = []
    out_names: list[str] = []

    for col in feature_names:
        arr = train_df[col].to_numpy(dtype=float)
        is_na = ~np.isfinite(arr)
        med = float(np.nanmedian(arr)) if np.any(~is_na) else 0.0
        medians[col] = med
        filled = np.where(is_na, med, arr)
        cols_data.append(filled)
        out_names.append(col)
        if np.any(is_na):
            miss_flags.append(col)
            cols_data.append(is_na.astype(float))
            out_names.append(f"isna_{col}")

    X_raw = np.column_stack(cols_data)
    mu_all = np.mean(X_raw, axis=0)
    sd_all = np.std(X_raw, axis=0, ddof=0)

    active_idx = [i for i in range(len(out_names)) if np.isfinite(sd_all[i]) and sd_all[i] > 1e-12]
    dropped = tuple(out_names[i] for i in range(len(out_names)) if i not in active_idx)
    active_cols = tuple(out_names[i] for i in active_idx)
    means = mu_all[active_idx].astype(np.float64)
    stds = sd_all[active_idx].astype(np.float64)

    return FoldPreprocessor(
        feature_names=feature_names,
        missing_flag_cols=tuple(miss_flags),
        medians=medians,
        active_cols=active_cols,
        means=means,
        stds=stds,
        dropped_zero_var=dropped,
    )


def transform_features(df: pd.DataFrame, prep: FoldPreprocessor) -> np.ndarray:
    """Apply frozen FoldPreprocessor to any split without refitting."""
    assert_no_label_columns(prep.feature_names)
    col_map: dict[str, np.ndarray] = {}
    for col in prep.feature_names:
        arr = df[col].to_numpy(dtype=float)
        is_na = ~np.isfinite(arr)
        col_map[col] = np.where(is_na, prep.medians[col], arr)
        if col in prep.missing_flag_cols:
            col_map[f"isna_{col}"] = is_na.astype(float)
    X_act = np.column_stack([col_map[c] for c in prep.active_cols])
    return (X_act - prep.means) / prep.stds


def fit_predict_m0(
    train_df: pd.DataFrame,
    train_y: np.ndarray,
    val_df: pd.DataFrame,
    score_df: pd.DataFrame,
    *,
    min_bucket_days: int = 20,
) -> tuple[np.ndarray, np.ndarray, float, dict[int, float]]:
    """M0: Equal-day train mean by ET 30-min bucket (fallback to M0_flat if <20 train days)."""
    tmp = pd.DataFrame({
        "session": train_df["session"].astype(str).to_numpy(),
        "bucket": train_df["et_half_hour"].to_numpy(dtype=int),
        "y": train_y,
    })
    m0_flat = float(tmp.groupby("session")["y"].mean().mean())
    b_map: dict[int, float] = {}
    for b_val, g in tmp.groupby("bucket"):
        n_d = int(g["session"].nunique())
        b_map[int(b_val)] = float(g.groupby("session")["y"].mean().mean()) if n_d >= min_bucket_days else m0_flat

    p_val = np.array([b_map.get(int(b), m0_flat) for b in val_df["et_half_hour"].to_numpy(dtype=int)], dtype=float)
    p_scr = np.array([b_map.get(int(b), m0_flat) for b in score_df["et_half_hour"].to_numpy(dtype=int)], dtype=float)
    return p_val, p_scr, m0_flat, b_map


def fit_predict_m1(
    X_train: np.ndarray,
    train_y: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray,
    X_score: np.ndarray,
    *,
    alpha: float = 10.0,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Ridge]:
    """M1: Standardized Ridge(alpha=10) + diagnostic LogisticRegression(C=1)."""
    ridge = Ridge(alpha=alpha, fit_intercept=True, random_state=seed)
    ridge.fit(X_train, train_y, sample_weight=w_train)
    p_val = ridge.predict(X_val).astype(float)
    p_scr = ridge.predict(X_score).astype(float)

    y_bin = (train_y > 0.0).astype(int)
    if len(np.unique(y_bin)) < 2:
        p_prob_scr = np.full(len(X_score), float(y_bin.mean()), dtype=float)
    else:
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(X_train, y_bin, sample_weight=w_train)
        p_prob_scr = clf.predict_proba(X_score)[:, 1].astype(float)
    return p_val, p_scr, p_prob_scr, ridge


def make_catboost_model(task_type: str = "CPU", *, seed: int = SEED) -> CatBoostRegressor:
    kwargs: dict[str, Any] = {
        "loss_function": "RMSE",
        "depth": 4,
        "iterations": 200,
        "learning_rate": 0.05,
        "l2_leaf_reg": 5.0,
        "random_seed": seed,
        "verbose": 0,
        "task_type": task_type,
    }
    if task_type == "GPU":
        kwargs["gpu_ram_part"] = 0.72
    else:
        kwargs["thread_count"] = 6
    return CatBoostRegressor(**kwargs)


def benchmark_catboost_cpu_vs_gpu(
    X_train: np.ndarray,
    train_y: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray,
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    """Fold-1 CPU vs RTX 4070 GPU benchmark (1 warmup + 3 timed runs each)."""
    results: dict[str, Any] = {}
    preds_by_backend: dict[str, np.ndarray] = {}

    for backend in ("CPU", "GPU"):
        try:
            # 1 warmup
            m0 = make_catboost_model(backend, seed=seed)
            m0.fit(X_train, train_y, sample_weight=w_train)
            _ = m0.predict(X_val)

            times_s = []
            gpu_summaries = []
            last_pred = None
            for _ in range(3):
                m = make_catboost_model(backend, seed=seed)
                with GPUMonitor(interval_sec=0.1) as mon:
                    m.fit(X_train, train_y, sample_weight=w_train)
                    pred = m.predict(X_val).astype(float)
                assert np.isfinite(pred).all(), f"Non-finite CatBoost {backend} predictions!"
                times_s.append(mon.summary["elapsed_sec"])
                gpu_summaries.append(mon.summary)
                last_pred = pred
            times_sorted = sorted(times_s)
            preds_by_backend[backend] = last_pred
            results[backend] = {
                "ok": True,
                "median_sec": round(times_sorted[1], 4),
                "all_sec": [round(t, 4) for t in times_s],
                "gpu_peak_vram_mib": max((s.get("vram_peak_mib") or 0.0) for s in gpu_summaries),
                "gpu_util_peak_pct": max((s.get("gpu_util_peak_pct") or 0.0) for s in gpu_summaries),
                "gpu_temp_peak_c": max((s.get("temp_peak_c") or 0.0) for s in gpu_summaries),
            }
        except Exception as exc:
            results[backend] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    max_diff = None
    if results.get("CPU", {}).get("ok") and results.get("GPU", {}).get("ok"):
        max_diff = float(np.max(np.abs(preds_by_backend["CPU"] - preds_by_backend["GPU"])))
        # Choose backend purely by reliability and speed (NEVER by returns!)
        chosen = "GPU" if results["GPU"]["median_sec"] < results["CPU"]["median_sec"] else "CPU"
    elif results.get("GPU", {}).get("ok"):
        chosen = "GPU"
    elif results.get("CPU", {}).get("ok"):
        chosen = "CPU"
    else:
        raise RuntimeError(f"Both CatBoost CPU and GPU failed: {results}")

    return {
        "backends": results,
        "max_abs_pred_diff_cpu_vs_gpu": round(max_diff, 6) if max_diff is not None else None,
        "chosen_backend": chosen,
        "selection_rule": "fastest_reliable_backend_ignoring_returns",
    }


def compute_daily_spearman_ic(
    sessions: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    min_rows_per_day: int = 20,
) -> pd.DataFrame:
    """Compute per-day Spearman IC with average ranks; constant pred -> 0.0 (counted)."""
    df = pd.DataFrame({"session": sessions, "y": y_true, "p": y_pred})
    rows = []
    for sess, g in df.groupby("session", sort=True):
        yv = g["y"].to_numpy(dtype=float)
        pv = g["p"].to_numpy(dtype=float)
        ok = np.isfinite(yv) & np.isfinite(pv)
        yv, pv = yv[ok], pv[ok]
        n = len(yv)
        if n < min_rows_per_day:
            rows.append({"session": str(sess), "n_rows": n, "ic": np.nan, "scoreable": False, "const_pred": False, "reason": "LT20_ROWS"})
            continue
        if np.all(yv == yv[0]):
            rows.append({"session": str(sess), "n_rows": n, "ic": np.nan, "scoreable": False, "const_pred": False, "reason": "CONST_LABEL"})
            continue
        if np.all(pv == pv[0]):
            rows.append({"session": str(sess), "n_rows": n, "ic": 0.0, "scoreable": True, "const_pred": True, "reason": "CONST_PRED_ZERO"})
            continue
        r_val = spearmanr(pv, yv).statistic
        ic = 0.0 if not np.isfinite(r_val) else float(r_val)
        rows.append({"session": str(sess), "n_rows": n, "ic": ic, "scoreable": True, "const_pred": False, "reason": "OK"})
    return pd.DataFrame(rows)


def paired_block_bootstrap(
    diff_series: np.ndarray,
    fold_labels: np.ndarray,
    *,
    block_len: int = 5,
    n_boot: int = 10000,
    seed: int = SEED,
    alpha_bonf: float = ALPHA_BONF,
) -> dict[str, Any]:
    """Within-fold circular moving-block bootstrap on daily IC differences."""
    df = pd.DataFrame({"d": diff_series, "f": fold_labels})
    df = df.loc[np.isfinite(df["d"].to_numpy(dtype=float))].reset_index(drop=True)
    if df.empty:
        return {"mean": np.nan, "ci_low_95": np.nan, "ci_high_95": np.nan, "lower_5": np.nan, "lower_bonf": np.nan}

    rng = np.random.default_rng(seed)
    boot_sum = np.zeros(n_boot, dtype=np.float64)
    total_n = 0
    for fv in sorted(df["f"].astype(str).unique()):
        vals = df.loc[df["f"].astype(str) == fv, "d"].to_numpy(dtype=float)
        n = len(vals)
        if n == 0:
            continue
        b = max(1, min(block_len, n))
        n_blocks = (n + b - 1) // b
        starts = rng.integers(0, n, size=(n_boot, n_blocks, 1))
        offs = np.arange(b)
        idx = ((starts + offs) % n).reshape(n_boot, -1)[:, :n]
        boot_sum += vals[idx].sum(axis=1)
        total_n += n
    means = boot_sum / float(total_n)
    return {
        "n_days": total_n,
        "mean": float(df["d"].mean()),
        "ci_low_95": float(np.quantile(means, 0.025)),
        "ci_high_95": float(np.quantile(means, 0.975)),
        "lower_5": float(np.quantile(means, 0.05)),
        "lower_bonf": float(np.quantile(means, alpha_bonf)),
    }


def compute_val_decile_table(
    score_df: pd.DataFrame,
    val_preds: dict[str, np.ndarray],
    score_preds: dict[str, np.ndarray],
    model_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute validation-frozen decile bin stats and dual-tail candidates across folds."""
    dec_rows: list[dict] = []
    tail_parts: list[pd.DataFrame] = []

    for fv, g in score_df.groupby("fold", sort=True):
        vp = val_preds[str(fv)]
        vp = vp[np.isfinite(vp)]
        if len(vp) < 20:
            continue
        edges = np.quantile(vp, np.linspace(0.0, 1.0, 11))
        q10, q90 = float(edges[1]), float(edges[9])
        sp = score_preds[str(fv)]
        idx_pos = g.index.to_numpy()
        sub = g.copy()
        sub["pred"] = sp
        sub["val_q10"] = q10
        sub["val_q90"] = q90
        sub["side"] = np.where((sp > q90) & (sp > 0.0), 1, np.where((sp < q10) & (sp < 0.0), -1, 0)).astype(np.int8)
        sub["model"] = model_name
        tail_parts.append(sub.loc[sub["side"] != 0].copy())

        # Assign decile bin strictly using validation edges (flag collapsed ties)
        for bi in range(10):
            lo, hi = float(edges[bi]), float(edges[bi + 1])
            if hi <= lo + 1e-12:
                dec_rows.append({"model": model_name, "fold": str(fv), "decile": bi + 1, "n_rows": 0, "n_days": 0, "y60_mean": np.nan, "tied_collapsed": True})
                continue
            m = (sp >= lo) & (sp <= hi) if bi == 9 else (sp >= lo) & (sp < hi)
            ms = sub.loc[m]
            if ms.empty:
                dec_rows.append({"model": model_name, "fold": str(fv), "decile": bi + 1, "n_rows": 0, "n_days": 0, "y60_mean": np.nan, "tied_collapsed": False})
                continue
            day_m = ms.groupby("session")["y60"].mean()
            dec_rows.append({
                "model": model_name,
                "fold": str(fv),
                "decile": bi + 1,
                "n_rows": int(len(ms)),
                "n_days": int(len(day_m)),
                "y60_mean": float(day_m.mean()),
                "y60_median": float(ms["y60"].median()),
                "tied_collapsed": False,
            })

    dec_df = pd.DataFrame(dec_rows)
    tail_df = pd.concat(tail_parts, ignore_index=True) if tail_parts else pd.DataFrame()
    return dec_df, tail_df


def classify_disc4_status(
    *,
    invalid_flag: bool = False,
    invalid_reason: str = "",
    scoreable_day_frac: float,
    total_tail_days: int,
    long_tail_days: int,
    short_tail_days: int,
    m2_raw_ic: float,
    m2_minus_m0_mean: float,
    m2_minus_m0_bonf_lb: float,
    pos_full_quarters: int,
    ex_best_q_delta: float,
    block_len_flipped: bool,
    dual_tail_net3_bps: float,
) -> tuple[str, str]:
    """Exact sequential DISC-4 gate from 09_DISCOVERY_PLAN.md."""
    if invalid_flag:
        return "INVALID", invalid_reason or "LEAKAGE_OR_ALIGNMENT_FAILURE"
    if scoreable_day_frac < 0.90 or total_tail_days < 100 or long_tail_days < 30 or short_tail_days < 30:
        return "INSUFFICIENT", f"day_frac={scoreable_day_frac:.3f},tail_days={total_tail_days}(L={long_tail_days},S={short_tail_days})"
    if not np.isfinite(m2_raw_ic) or m2_raw_ic <= 0.0 or not np.isfinite(m2_minus_m0_mean) or m2_minus_m0_mean <= 0.0:
        return "NO_SUPPORT", f"raw_ic={m2_raw_ic:+.4f},delta_m2_m0={m2_minus_m0_mean:+.4f}"
    unc = []
    if not np.isfinite(m2_minus_m0_bonf_lb) or m2_minus_m0_bonf_lb <= 0.0:
        unc.append(f"bonf_lb={m2_minus_m0_bonf_lb:+.4f}<=0")
    if pos_full_quarters < 7:
        unc.append(f"pos_q={pos_full_quarters}/11<7")
    if not np.isfinite(ex_best_q_delta) or ex_best_q_delta <= 0.0:
        unc.append(f"ex_best_q={ex_best_q_delta:+.4f}<=0")
    if block_len_flipped:
        unc.append("block_len_flipped")
    if unc:
        return "UNCERTAIN", ";".join(unc)
    if not np.isfinite(dual_tail_net3_bps) or dual_tail_net3_bps <= 0.0:
        return "INFORMATION_ONLY", f"dual_tail_net3={dual_tail_net3_bps:+.2f}bps<=0"
    return "REPLAY_CANDIDATE", f"passed_all_DISC4_net3={dual_tail_net3_bps:+.2f}bps"
