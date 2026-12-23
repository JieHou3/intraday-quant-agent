"""R5-A-SESSION Core: Causal 8-feature panel, dense 1m tensors, block-length sensitivity, and P1-P4 gates.

Strictly causal & zero intraday overlap:
- One decision per (symbol, full RTH session) at 09:45:00 ET.
- Features use ONLY 09:30..09:44 (15 x 1m bars) of day d and completed days <= d-1.
- Rolling 60-day per-symbol z-score uses strictly [d-60 .. d-1] (clipped to [-5, 5]).
- Entry = 09:45 bar open; Exit = 15:50 bar open; y = log(O_15:50 / O_09:45).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R5_FEATURE_NAMES: tuple[str, ...] = (
    "or_ret",
    "gap",
    "mkt_or",
    "or_range_atr",
    "or_rvol",
    "ret_1d",
    "ret_5d",
    "rv20",
)

BLOCK_LENGTHS: tuple[int, ...] = (1, 5, 10, 20)


def build_aligned_day_symbol_panel(
    panels_by_sym: dict[str, pd.DataFrame],
    symbols: tuple[str, ...],
    early_close_dates: set[str] | frozenset[str],
    *,
    start_date: str = "2021-01-04",
    end_date: str = "2026-05-22",
) -> dict[str, Any]:
    """Build dense aligned (D, S, 390) 1m arrays for synchronous Rademacher GPU simulation."""
    spy_df = panels_by_sym["SPY"]
    sessions = sorted(
        d for d in spy_df["session"].astype(str).unique()
        if (start_date <= d <= end_date) and (d not in early_close_dates)
    )
    D = len(sessions)
    S = len(symbols)
    sess_to_i = {s: i for i, s in enumerate(sessions)}

    O = np.full((D, S, 390), np.nan, dtype=np.float64)
    H = np.full((D, S, 390), np.nan, dtype=np.float64)
    L = np.full((D, S, 390), np.nan, dtype=np.float64)
    C = np.full((D, S, 390), np.nan, dtype=np.float64)
    V = np.zeros((D, S, 390), dtype=np.float64)

    for si, sym in enumerate(symbols):
        df = panels_by_sym[sym]
        sub = df.loc[df["session"].isin(sess_to_i)]
        if sub.empty:
            continue
        di = sub["session"].map(sess_to_i).to_numpy(dtype=np.int64)
        ki = sub["slot_1m"].to_numpy(dtype=np.int64)
        ok = (ki >= 0) & (ki < 390)
        di, ki = di[ok], ki[ok]
        O[di, si, ki] = sub["open"].to_numpy(dtype=np.float64)[ok]
        H[di, si, ki] = sub["high"].to_numpy(dtype=np.float64)[ok]
        L[di, si, ki] = sub["low"].to_numpy(dtype=np.float64)[ok]
        C[di, si, ki] = sub["close"].to_numpy(dtype=np.float64)[ok]
        V[di, si, ki] = sub["volume"].to_numpy(dtype=np.float64)[ok]

    return {
        "sessions": np.array(sessions, dtype=object),
        "symbols": np.array(symbols, dtype=object),
        "O": O, "H": H, "L": L, "C": C, "V": V,
    }


def compute_r5_raw_features_and_target(
    O: np.ndarray,
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    V: np.ndarray,
    spy_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal raw features (D, S, 8), target y (D, S), sigma_hat (D, S), valid_mask (D, S).

    Does NOT read any bar at slot >= 15 (09:45 ET) for features!
    """
    D, S, _ = O.shape
    X_raw = np.full((D, S, 8), np.nan, dtype=np.float64)
    y = np.full((D, S), np.nan, dtype=np.float64)
    sigma_hat = np.full((D, S), np.nan, dtype=np.float64)

    # Daily OHLC strictly from completed days (indexed d -> d-1 used on day d!)
    day_o = O[:, :, 0]
    day_c = C[:, :, 389]
    with np.errstate(invalid="ignore"):
        day_h = np.nanmax(H, axis=2)
        day_l = np.nanmin(L, axis=2)

    # Prev close for gap & TR
    prev_c = np.full((D, S), np.nan, dtype=np.float64)
    prev_c[1:] = day_c[:-1]
    prev_h = np.full((D, S), np.nan, dtype=np.float64)
    prev_h[1:] = day_h[:-1]
    prev_l = np.full((D, S), np.nan, dtype=np.float64)
    prev_l[1:] = day_l[:-1]
    prev2_c = np.full((D, S), np.nan, dtype=np.float64)
    prev2_c[2:] = day_c[:-2]

    # Daily TR_prev (from day d-1 relative to d-2)
    tr = np.maximum(
        prev_h - prev_l,
        np.maximum(np.abs(prev_h - prev2_c), np.abs(prev_l - prev2_c)),
    )
    # Daily log return of completed day d-1 (close[d-1]/close[d-2])
    r_1d = np.where((prev_c > 0) & (prev2_c > 0), np.log(prev_c / prev2_c), np.nan)
    # 5-day log return close[d-1]/close[d-6]
    prev6_c = np.full((D, S), np.nan, dtype=np.float64)
    prev6_c[6:] = day_c[:-6]
    r_5d = np.where((prev_c > 0) & (prev6_c > 0), np.log(prev_c / prev6_c), np.nan)

    # Session return y[d, s] = log(O[15:50] / O[09:45])
    o_0945 = O[:, :, 15]
    o_1550 = O[:, :, 380]
    y = np.where((o_0945 > 0) & (o_1550 > 0), np.log(o_1550 / o_0945), np.nan)
    prev_y = np.full((D, S), np.nan, dtype=np.float64)
    prev_y[1:] = y[:-1]

    # Trailing 20-day ATR20, rv20, sigma_hat (session vol), and OR volume mean
    or_ok = np.all(np.isfinite(O[:, :, :15]) & (O[:, :, :15] > 0) & np.isfinite(C[:, :, :15]) & (C[:, :, :15] > 0), axis=2)
    or_ret = np.where(or_ok, np.log(C[:, :, 14] / O[:, :, 0]), np.nan)
    or_h = np.where(or_ok, np.max(H[:, :, :15], axis=2), np.nan)
    or_l = np.where(or_ok, np.min(L[:, :, :15], axis=2), np.nan)
    or_vol = np.where(or_ok, np.sum(V[:, :, :15], axis=2), np.nan)
    gap = np.where((day_o > 0) & (prev_c > 0), np.log(day_o / prev_c), np.nan)

    atr20 = np.full((D, S), np.nan, dtype=np.float64)
    rv20 = np.full((D, S), np.nan, dtype=np.float64)
    or_vol_ma20 = np.full((D, S), np.nan, dtype=np.float64)
    for d in range(20, D):
        atr20[d] = np.nanmean(tr[d - 19 : d + 1], axis=0)  # tr[d] uses d-1..d-2 ONLY!
        rv20[d] = np.nanstd(r_1d[d - 19 : d + 1], axis=0, ddof=1)
        sigma_hat[d] = np.nanstd(prev_y[d - 19 : d + 1], axis=0, ddof=1)
        or_vol_ma20[d] = np.nanmean(or_vol[d - 20 : d], axis=0)

    mkt_or = np.broadcast_to(or_ret[:, spy_idx : spy_idx + 1], (D, S))
    or_range_atr = np.where((atr20 > 0) & or_ok, (or_h - or_l) / atr20, np.nan)
    or_rvol = np.where((or_vol_ma20 > 0) & or_ok, or_vol / or_vol_ma20, np.nan)

    X_raw[:, :, 0] = or_ret
    X_raw[:, :, 1] = gap
    X_raw[:, :, 2] = mkt_or
    X_raw[:, :, 3] = or_range_atr
    X_raw[:, :, 4] = or_rvol
    X_raw[:, :, 5] = r_1d
    X_raw[:, :, 6] = r_5d
    X_raw[:, :, 7] = rv20

    valid = np.all(np.isfinite(X_raw), axis=2) & np.isfinite(y) & np.isfinite(sigma_hat) & (sigma_hat > 1e-6)
    return X_raw, y, sigma_hat, valid


def rolling_zscore_features(X_raw: np.ndarray, *, window: int = 60, clip_val: float = 5.0) -> np.ndarray:
    """Strictly causal per-symbol rolling [d-window .. d-1] z-score, clipped to [-clip_val, clip_val]."""
    D, S, F = X_raw.shape
    Z = np.full_like(X_raw, np.nan, dtype=np.float64)
    for d in range(window, D):
        win = X_raw[d - window : d]
        mu = np.nanmean(win, axis=0)
        sd = np.nanstd(win, axis=0, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            z_d = (X_raw[d] - mu) / np.where(sd > 1e-12, sd, np.nan)
        Z[d] = np.clip(z_d, -clip_val, clip_val)
    return Z


def block_bootstrap_sensitivity(
    daily_series: np.ndarray,
    *,
    block_lengths: tuple[int, ...] = BLOCK_LENGTHS,
    n_boot: int = 2000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Moving-block bootstrap across b in {1, 5, 10, 20} trading days (worst-case LB & DEPENDENCE_FRAGILE)."""
    x = np.asarray(daily_series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {"n_days": n, "mean": np.nan, "worst_lb_95": np.nan, "dependence_fragile": True, "by_b": {}}

    rng = np.random.default_rng(seed)
    by_b: dict[str, dict[str, float]] = {}
    for b in block_lengths:
        bl = max(1, min(int(b), n))
        nb = (n + bl - 1) // bl
        starts = rng.integers(0, n, size=(n_boot, nb, 1))
        idx = ((starts + np.arange(bl)) % n).reshape(n_boot, -1)[:, :n]
        means = x[idx].mean(axis=1)
        lb5 = float(np.quantile(means, 0.05))
        lo95 = float(np.quantile(means, 0.025))
        hi95 = float(np.quantile(means, 0.975))
        p_pos = float(np.mean(means > 0.0))
        by_b[f"b{b}"] = {
            "lb_95_one_sided": round(lb5, 6),
            "ci_low_95": round(lo95, 6),
            "ci_high_95": round(hi95, 6),
            "width_95": round(hi95 - lo95, 6),
            "p_gt_0": round(p_pos, 4),
        }

    worst_lb = min(v["lb_95_one_sided"] for v in by_b.values())
    worst_p_pos = min(v["p_gt_0"] for v in by_b.values())
    fragile = (by_b["b1"]["lb_95_one_sided"] > 0.0) and (by_b["b20"]["lb_95_one_sided"] <= 0.0)
    w_ratio = by_b["b20"]["width_95"] / max(1e-12, by_b["b1"]["width_95"])

    # Newey-West HAC lag-20 t-stat if width ratio > 1.5
    nw_t = None
    if w_ratio > 1.5:
        xc = x - np.mean(x)
        g0 = float(np.dot(xc, xc) / n)
        var_nw = g0
        max_lag = min(20, n - 1)
        for lag in range(1, max_lag + 1):
            w = 1.0 - lag / (max_lag + 1.0)
            gl = float(np.dot(xc[lag:], xc[:-lag]) / n)
            var_nw += 2.0 * w * gl
        se_nw = math.sqrt(max(1e-18, var_nw / n))
        nw_t = round(float(np.mean(x) / se_nw), 4)

    return {
        "n_days": n,
        "mean": round(float(np.mean(x)), 6),
        "worst_lb_95": round(float(worst_lb), 6),
        "worst_p_gt_0": round(float(worst_p_pos), 4),
        "dependence_fragile": bool(fragile),
        "w20_over_w1": round(float(w_ratio), 4),
        "newey_west_t_lag20": nw_t,
        "by_b": by_b,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 5)
    return adj


def evaluate_r5_verdict(
    *,
    emp_p_holm: float,
    worst_lb_ic: float,
    net_at_eff_cost: float,
    worst_p_net_gt_0: float,
    net_at_5bps: float,
    loso_pos_count: int,
    n_symbols: int,
    max_sym_gross_share: float,
    pos_quarter_frac: float,
    beats_always_long: bool,
    short_leg_gross: float,
    gate_fpr: float,
    gate_power_065: float,
    dependence_fragile: bool,
) -> dict[str, Any]:
    """Claude Opus 5.5 Section 2.3 strict GO / PROVISIONAL / UNDERPOWERED / NO_GO gate."""
    p1 = (emp_p_holm <= 0.05) and (worst_lb_ic > 0.0)
    p2 = (net_at_eff_cost > 0.0) and (worst_p_net_gt_0 >= 0.80) and (net_at_5bps >= -250.0)
    p3 = (
        (loso_pos_count >= min(10, n_symbols))
        and (max_sym_gross_share <= 0.40)
        and (pos_quarter_frac >= 0.60)
        and bool(beats_always_long)
        and (short_leg_gross >= 0.0)
    )
    p4 = (gate_fpr <= 0.05) and (gate_power_065 >= 0.80) and (not dependence_fragile)

    if gate_power_065 < 0.80:
        verdict = "UNDERPOWERED"
    elif p1 and p2 and p3 and p4:
        verdict = "GO"
    elif p1 and (not p2 or not p3 or dependence_fragile):
        verdict = "PROVISIONAL"
    else:
        verdict = "NO_GO"

    return {
        "verdict": verdict,
        "P1_prediction": bool(p1),
        "P2_economic": bool(p2),
        "P3_robustness": bool(p3),
        "P4_governance": bool(p4),
        "dependence_fragile": bool(dependence_fragile),
    }
