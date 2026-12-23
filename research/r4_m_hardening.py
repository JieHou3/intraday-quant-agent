"""R4-M Methodological Hardening (non-alpha, non-promotional).

Addresses Claude Opus 5.5 Review #1 Blind Spots B1-B9 and Section 2.3/3.2:
- Synchronous 1-minute OHLC Rademacher sign-flip generator preserving |g|, |r|,
  intraday U-shape, volatility clustering, volume, and cross-asset beta.
- Day-clustered moving-block bootstrap ratio-of-sums CIs for overlapping event means.
- Self-contained causal 1m HOLD60_CAT180 simulator for 2x2 entry x exit attribution.
- Predictable-weight metric policy gate (downgrading within-day IC & triggered day_eq
  to DIAGNOSTIC_ONLY_ANTICIPATING).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research.data import get_session_info
from research.engine import EngineConfig, size_position
from research.r4_models import SEED


def make_rademacher_1m_world(
    frames_by_sym: dict[str, pd.DataFrame],
    *,
    rng: np.random.Generator | None = None,
    identity: bool = False,
) -> dict[str, pd.DataFrame]:
    """Rebuild synchronous 1m OHLC worlds via shared timestamp Rademacher sign flips.

    For each 1m bar k relative to prior close C_{k-1} (C_{-1} = O_0):
      g_k = log(O_k / C_{k-1}),  r_k = log(C_k / O_k)
      u_k = log(H_k / max(O_k, C_k)) >= 0,  l_k = log(min(O_k, C_k) / L_k) >= 0
    Shared signs xi_gap[t], xi_bar[t] in {-1, +1} flip g_k and r_k across all symbols
    simultaneously, swapping (u_k, l_k) whenever xi_bar[t] == -1.
    """
    all_ts = sorted({ts for df in frames_by_sym.values() for ts in df.index})
    ts_idx = pd.DatetimeIndex(all_ts)
    if identity or rng is None:
        xi_gap_map = np.ones(len(ts_idx), dtype=np.float64)
        xi_bar_map = np.ones(len(ts_idx), dtype=np.float64)
    else:
        xi_gap_map = rng.choice(np.array([-1.0, 1.0]), size=len(ts_idx))
        xi_bar_map = rng.choice(np.array([-1.0, 1.0]), size=len(ts_idx))
    ts_pos = {ts: i for i, ts in enumerate(ts_idx)}

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_by_sym.items():
        d = df.sort_index()
        o = d["open"].to_numpy(dtype=np.float64)
        h = d["high"].to_numpy(dtype=np.float64)
        l = d["low"].to_numpy(dtype=np.float64)
        c = d["close"].to_numpy(dtype=np.float64)
        n = len(d)
        if n == 0:
            out[sym] = d.copy()
            continue

        if identity or rng is None:
            out[sym] = d.copy()
            continue

        prev_c = np.empty(n, dtype=np.float64)
        prev_c[0] = o[0]
        prev_c[1:] = c[:-1]

        g = np.log(o / prev_c)
        r = np.log(c / o)
        hi_body = np.maximum(o, c)
        lo_body = np.minimum(o, c)
        u = np.maximum(0.0, np.log(h / hi_body))
        lw = np.maximum(0.0, np.log(lo_body / l))

        idxs = np.array([ts_pos[ts] for ts in d.index], dtype=np.int64)
        sg = xi_gap_map[idxs]
        sb = xi_bar_map[idxs]

        g_new = sg * g
        r_new = sb * r
        u_new = np.where(sb > 0.0, u, lw)
        lw_new = np.where(sb > 0.0, lw, u)

        # Cumulative log price from initial O_0
        # log(O_k) = log(O_0) + sum_{j<=k} g_j + sum_{j<k} r_j
        log_o0 = math.log(float(o[0]))
        cum_g = np.cumsum(g_new)
        cum_r = np.cumsum(r_new)
        log_o = log_o0 + cum_g + np.concatenate(([0.0], cum_r[:-1]))
        log_c = log_o + r_new
        log_hi_b = np.maximum(log_o, log_c)
        log_lo_b = np.minimum(log_o, log_c)

        nd = d.copy()
        nd["open"] = np.exp(log_o)
        nd["close"] = np.exp(log_c)
        nd["high"] = np.exp(log_hi_b + u_new)
        nd["low"] = np.exp(log_lo_b - lw_new)
        out[sym] = nd
    return out


def day_clustered_ratio_bootstrap(
    sessions: np.ndarray,
    folds: np.ndarray,
    values: np.ndarray,
    *,
    block_len: int = 5,
    n_boot: int = 10000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Within-fold moving-block bootstrap of ratio-of-cluster-sums (exact day-clustered event mean)."""
    df = pd.DataFrame({"session": sessions, "fold": folds, "v": values})
    df = df.loc[np.isfinite(df["v"].to_numpy(dtype=float))]
    if df.empty:
        return {"n_events": 0, "n_days": 0, "mean": np.nan, "se": np.nan, "ci_low_95": np.nan, "ci_high_95": np.nan, "lower_5": np.nan}

    gd = df.groupby("session", sort=True).agg(fold=("fold", "first"), s=("v", "sum"), k=("v", "count")).reset_index()
    rng = np.random.default_rng(seed)
    boot_s = np.zeros(n_boot, dtype=np.float64)
    boot_k = np.zeros(n_boot, dtype=np.float64)

    for fv in sorted(gd["fold"].astype(str).unique()):
        sub = gd.loc[gd["fold"].astype(str) == fv]
        sv = sub["s"].to_numpy(dtype=np.float64)
        kv = sub["k"].to_numpy(dtype=np.float64)
        n = len(sv)
        if n == 0:
            continue
        b = max(1, min(block_len, n))
        nb = (n + b - 1) // b
        starts = rng.integers(0, n, size=(n_boot, nb, 1))
        idx = ((starts + np.arange(b)) % n).reshape(n_boot, -1)[:, :n]
        boot_s += sv[idx].sum(axis=1)
        boot_k += kv[idx].sum(axis=1)

    reps = boot_s / np.maximum(1.0, boot_k)
    pt = float(df["v"].mean())
    return {
        "n_events": int(len(df)),
        "n_days": int(len(gd)),
        "mean": round(pt, 4),
        "se": round(float(np.std(reps, ddof=1)), 4),
        "ci_low_95": round(float(np.quantile(reps, 0.025)), 4),
        "ci_high_95": round(float(np.quantile(reps, 0.975)), 4),
        "lower_5": round(float(np.quantile(reps, 0.05)), 4),
    }


def day_clustered_corr_bootstrap(
    sessions: np.ndarray,
    folds: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    block_len: int = 5,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Within-fold day-block bootstrap CIs for pooled Pearson r and pooled Spearman IC."""
    df = pd.DataFrame({"session": sessions, "fold": folds, "x": x, "y": y})
    df = df.loc[np.isfinite(df["x"]) & np.isfinite(df["y"])].reset_index(drop=True)
    # Pre-rank globally for fast approximate day-block Spearman bootstrap
    pt_r = float(np.corrcoef(df["x"], df["y"])[0, 1])
    pt_s = float(spearmanr(df["x"], df["y"]).statistic)
    rx = df["x"].rank().to_numpy(dtype=np.float64)
    ry = df["y"].rank().to_numpy(dtype=np.float64)
    xv = df["x"].to_numpy(dtype=np.float64)
    yv = df["y"].to_numpy(dtype=np.float64)

    # Pre-aggregate sufficient statistics per day
    tmp = pd.DataFrame({
        "session": df["session"].to_numpy(),
        "fold": df["fold"].astype(str).to_numpy(),
        "n": 1.0,
        "sx": xv, "sy": yv, "sxx": xv * xv, "syy": yv * yv, "sxy": xv * yv,
        "srx": rx, "sry": ry, "srxx": rx * rx, "sryy": ry * ry, "srxy": rx * ry,
    })
    gd = tmp.groupby("session", sort=True, as_index=False).agg(
        fold=("fold", "first"),
        n=("n", "sum"),
        sx=("sx", "sum"), sy=("sy", "sum"), sxx=("sxx", "sum"), syy=("syy", "sum"), sxy=("sxy", "sum"),
        srx=("srx", "sum"), sry=("sry", "sum"), srxx=("srxx", "sum"), sryy=("sryy", "sum"), srxy=("srxy", "sum"),
    )

    rng = np.random.default_rng(seed)
    acc = {k: np.zeros(n_boot, dtype=np.float64) for k in ("n", "sx", "sy", "sxx", "syy", "sxy", "srx", "sry", "srxx", "sryy", "srxy")}
    for fv in sorted(gd["fold"].unique()):
        sub = gd.loc[gd["fold"] == fv]
        m = len(sub)
        if m == 0:
            continue
        b = max(1, min(block_len, m))
        nb = (m + b - 1) // b
        starts = rng.integers(0, m, size=(n_boot, nb, 1))
        idx = ((starts + np.arange(b)) % m).reshape(n_boot, -1)[:, :m]
        for k in acc:
            acc[k] += sub[k].to_numpy(dtype=np.float64)[idx].sum(axis=1)

    def _corr(n_, sx_, sy_, sxx_, syy_, sxy_):
        num = n_ * sxy_ - sx_ * sy_
        den = np.sqrt(np.maximum(1e-18, (n_ * sxx_ - sx_ * sx_) * (n_ * syy_ - sy_ * sy_)))
        return num / den

    r_reps = _corr(acc["n"], acc["sx"], acc["sy"], acc["sxx"], acc["syy"], acc["sxy"])
    s_reps = _corr(acc["n"], acc["srx"], acc["sry"], acc["srxx"], acc["sryy"], acc["srxy"])
    return {
        "n_rows": int(len(df)),
        "n_days": int(len(gd)),
        "pooled_pearson_r": {"point": round(pt_r, 5), "se": round(float(np.std(r_reps, ddof=1)), 5), "ci_low_95": round(float(np.quantile(r_reps, 0.025)), 5), "ci_high_95": round(float(np.quantile(r_reps, 0.975)), 5)},
        "pooled_spearman_ic": {"point": round(pt_s, 5), "se": round(float(np.std(s_reps, ddof=1)), 5), "ci_low_95": round(float(np.quantile(s_reps, 0.025)), 5), "ci_high_95": round(float(np.quantile(s_reps, 0.975)), 5), "note": "fixed-global-rank day-block approximation"},
    }


def evaluate_predictable_metric_gate(
    *,
    within_day_ic: float,
    triggered_day_eq_net3_bps: float,
    ev_eq_net3_lb5_bps: float,
    first_daily_net3_bps: float,
    nonoverlap_net3_bps: float,
    pooled_ic: float,
) -> dict[str, Any]:
    """Permanent R4-M policy gate: only F_t-measurable/predictable metrics may promote."""
    naive_would_pass = (within_day_ic > 0.0) and (triggered_day_eq_net3_bps > 0.0)
    if (ev_eq_net3_lb5_bps > 0.0) and (max(first_daily_net3_bps, nonoverlap_net3_bps) > 0.0) and (pooled_ic > 0.0):
        status = "REPLAY_CANDIDATE_UNBIASED"
        reason = "passed_predictable_weight_clustered_gate"
    elif pooled_ic > 0.0 and ev_eq_net3_lb5_bps <= 0.0:
        status = "INFORMATION_ONLY"
        reason = "unbiased_pooled_ic_pos_but_clustered_net3_lb<=0"
    else:
        status = "NO_SUPPORT"
        reason = "failed_predictable_weight_unbiased_gate"
    return {
        "status": status,
        "reason": reason,
        "diagnostic_only_anticipating": {
            "within_day_spearman_ic": round(float(within_day_ic), 5),
            "triggered_day_eq_net3_bps": round(float(triggered_day_eq_net3_bps), 4),
            "naive_gate_would_pass": bool(naive_would_pass),
        },
        "predictable_gate_inputs": {
            "pooled_ic": round(float(pooled_ic), 5),
            "ev_eq_net3_lb5_bps": round(float(ev_eq_net3_lb5_bps), 4),
            "first_daily_net3_bps": round(float(first_daily_net3_bps), 4),
            "nonoverlap_net3_bps": round(float(nonoverlap_net3_bps), 4),
        },
    }


def run_hold60_cat_simulation(
    rth_1m: pd.DataFrame,
    decisions_3m: pd.DataFrame,
    cfg: EngineConfig,
    *,
    sessions_filter: set[str] | None = None,
    hold_min: int = 60,
    cat_stop_frac: float = 0.018,
    first_daily_only: bool = False,
) -> dict[str, Any]:
    """Causal 1m fixed-60m-hold + catastrophe stop simulator (non-promotional 2x2 diagnostic)."""
    m_df = rth_1m.sort_index()
    d_df = decisions_3m.copy()
    if sessions_filter is not None:
        m_df = m_df.loc[m_df["session"].isin(sessions_filter)]
        d_df = d_df.loc[d_df["session"].isin(sessions_filter)]
    d_df = d_df.sort_values("bar_end").reset_index(drop=True)

    delay_ns = int(round(cfg.processing_delay_sec * 1e9))
    hold_ns = int(hold_min) * 60 * 1_000_000_000
    dec_by_sess: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not d_df.empty:
        for s, g in d_df.groupby("session", sort=False):
            bend_ns = pd.DatetimeIndex(pd.to_datetime(g["bar_end"], utc=True)).as_unit("ns").asi8
            dec_by_sess[str(s)] = (bend_ns + delay_ns, g["intent_side"].to_numpy(dtype=np.int8))

    cash = float(cfg.initial_cash)
    tot_buy = tot_sell = tot_fees = 0.0
    trades: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []

    for sess in sorted(m_df["session"].unique()):
        g1 = m_df.loc[m_df["session"] == sess]
        sinfo = get_session_info(str(sess))
        close_ns = int(sinfo.close_utc.value)
        entry_cut_ns = close_ns - cfg.eod_entry_cutoff_min * 60 * 1_000_000_000
        flatten_ns = close_ns - cfg.eod_flatten_min * 60 * 1_000_000_000

        t1_ns = pd.DatetimeIndex(g1.index).as_unit("ns").asi8
        op1 = g1["open"].to_numpy(dtype=float)
        hi1 = g1["high"].to_numpy(dtype=float)
        lo1 = g1["low"].to_numpy(dtype=float)
        n1 = len(t1_ns)

        eff_arr, side_arr = dec_by_sess.get(str(sess), (np.empty(0, np.int64), np.empty(0, np.int8)))
        d_ptr = 0
        d_n = len(eff_arr)

        pos_side = 0
        pos_qty = 0
        pos_epx = 0.0
        pos_efee = 0.0
        pos_ens = 0
        pos_stop = np.nan
        pos_exit_ns = 0
        entered_today = False
        pending: tuple[int, int] | None = None
        day_net = 0.0
        day_trades = 0

        def _close(px: float, cur_ns: int, rsn: str) -> None:
            nonlocal cash, tot_buy, tot_sell, tot_fees, pos_side, pos_qty, day_net, day_trades
            xfee = cfg.cost.one_way_cost(pos_qty, px)
            if pos_side == 1:
                cash += pos_qty * px - xfee
                tot_sell += pos_qty * px
            else:
                cash -= pos_qty * px + xfee
                tot_buy += pos_qty * px
            tot_fees += xfee
            gross = pos_side * pos_qty * (px - pos_epx)
            net = gross - pos_efee - xfee
            trades.append({
                "session": str(sess), "side": int(pos_side), "qty": int(pos_qty),
                "notional": float(pos_qty * pos_epx), "gross": float(gross),
                "fees": float(pos_efee + xfee), "net": float(net),
                "duration_min": float((cur_ns - pos_ens) / 60e9), "exit_reason": rsn,
            })
            day_net += net
            day_trades += 1
            pos_side = 0
            pos_qty = 0

        for i in range(n1):
            cur_ns = int(t1_ns[i])
            o_m, h_m, l_m = float(op1[i]), float(hi1[i]), float(lo1[i])

            while d_ptr < d_n and int(eff_arr[d_ptr]) <= cur_ns:
                si = int(side_arr[d_ptr])
                if si != 0 and pos_side == 0 and (not first_daily_only or not entered_today):
                    en_ns = ((int(eff_arr[d_ptr]) + 59_999_999_999) // 60_000_000_000) * 60_000_000_000
                    if en_ns < entry_cut_ns and en_ns == cur_ns:
                        pending = (si, en_ns)
                d_ptr += 1

            if cur_ns >= flatten_ns:
                pending = None
                if pos_side != 0:
                    _close(o_m, cur_ns, "EOD_FLATTEN")
                continue

            if pos_side != 0 and cur_ns >= pos_exit_ns:
                _close(o_m, cur_ns, "TIME_60M")

            if pending is not None and pos_side == 0:
                si, en_ns = pending
                pending = None
                if cur_ns == en_ns:
                    stop_px = o_m * (1.0 - si * cat_stop_frac)
                    q, _, rej = size_position(o_m, stop_px, si, cash, cfg)
                    if q > 0 and rej == "":
                        efee = cfg.cost.one_way_cost(q, o_m)
                        if si == 1:
                            cash -= q * o_m + efee
                            tot_buy += q * o_m
                        else:
                            cash += q * o_m - efee
                            tot_sell += q * o_m
                        tot_fees += efee
                        pos_side = si
                        pos_qty = q
                        pos_epx = o_m
                        pos_efee = efee
                        pos_ens = cur_ns
                        pos_stop = stop_px
                        pos_exit_ns = cur_ns + hold_ns
                        entered_today = True

            if pos_side == 1 and l_m <= pos_stop:
                _close(min(o_m, pos_stop), cur_ns, "CAT_STOP")
            elif pos_side == -1 and h_m >= pos_stop:
                _close(max(o_m, pos_stop), cur_ns, "CAT_STOP")

        if pos_side != 0:
            _close(float(op1[-1]), int(t1_ns[-1]), "FORCE_EOD")
        daily_rows.append({"session": str(sess), "net": float(day_net), "trades": int(day_trades)})

    exp_cash = float(cfg.initial_cash) - tot_buy + tot_sell - tot_fees
    cash_conserved = bool(abs(cash - exp_cash) < 1e-6)
    return {
        "trades": pd.DataFrame(trades),
        "daily": pd.DataFrame(daily_rows),
        "cash_end": float(cash),
        "cash_conserved": cash_conserved,
    }
