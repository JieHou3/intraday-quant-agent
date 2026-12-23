"""Unified evaluation, moving-block bootstrap, attribution, and review.py export."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.engine import SimResult


def moving_block_bootstrap_lower(
    series: np.ndarray,
    *,
    block_len: int = 5,
    n_boot: int = 10000,
    seed: int = 1729,
    alpha: float = 0.05,
) -> float:
    """One-sided lower bound (alpha-quantile) of mean via circular moving-block bootstrap."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(x[0])
    b = max(1, min(block_len, n))
    rng = np.random.default_rng(seed)
    n_blocks = (n + b - 1) // b
    starts = rng.integers(0, n, size=(n_boot, n_blocks, 1))
    offsets = np.arange(b)
    idx = ((starts + offsets) % n).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha))


def compute_drawdown_stats(
    equity_1m: pd.DataFrame,
    initial_cash: float,
    alloc_usd: float = 3000.0,
) -> dict:
    """Compute minute-by-minute mark-to-market drawdown anchored at initial_cash peak."""
    if equity_1m.empty:
        return {
            "max_dd_usd": 0.0,
            "max_dd_alloc_fraction": 0.0,
            "max_dd_account_fraction": 0.0,
            "max_dd_recovery_sessions": 0,
        }
    eq = equity_1m["equity"].to_numpy(dtype=float)
    sess = equity_1m["session"].to_numpy()
    # Include initial capital as starting peak
    eq_with_start = np.concatenate(([initial_cash], eq))
    peaks = np.maximum.accumulate(eq_with_start)[1:]
    dd_usd_arr = peaks - eq
    max_dd_usd = float(np.nanmax(dd_usd_arr)) if np.any(np.isfinite(dd_usd_arr)) else 0.0
    max_dd_usd = max(0.0, max_dd_usd)

    # Recovery in trading sessions from trough (or peak start)
    peak_sess = None
    in_dd = False
    seen_dd_sessions: set[str] = set()
    max_rec_sessions = 0
    for s_val, e_val, p_val in zip(sess, eq, peaks):
        if not np.isfinite(e_val):
            continue
        if e_val < p_val - 1e-6:
            in_dd = True
            seen_dd_sessions.add(str(s_val))
        else:
            if in_dd:
                max_rec_sessions = max(max_rec_sessions, len(seen_dd_sessions))
                seen_dd_sessions.clear()
                in_dd = False
    if in_dd:
        max_rec_sessions = max(max_rec_sessions, len(seen_dd_sessions))

    return {
        "max_dd_usd": max_dd_usd,
        "max_dd_alloc_fraction": max_dd_usd / alloc_usd if alloc_usd > 0 else float("nan"),
        "max_dd_account_fraction": max_dd_usd / initial_cash if initial_cash > 0 else float("nan"),
        "max_dd_recovery_sessions": int(max_rec_sessions),
    }


def compute_metrics(
    res: SimResult,
    *,
    initial_cash: float = 25000.0,
    alloc_usd: float = 3000.0,
    baseline_daily: pd.Series | None = None,
    seed: int = 1729,
) -> dict:
    """Compute standardized metrics conforming to 02_RESEARCH.md section 6 and review.py."""
    d = res.daily
    t = res.trades
    valid_d = d.loc[~d["invalid"]] if not d.empty else d
    days = int(len(valid_d))
    invalid_days = int(d["invalid"].sum()) if not d.empty else 0
    daily_net = valid_d["net"].to_numpy(dtype=float) if not valid_d.empty else np.array([], dtype=float)
    green_days = int((daily_net > 0).sum()) if days > 0 else 0
    active_days = int((valid_d["trades"] > 0).sum()) if days > 0 else 0
    zero_trade_days = days - active_days

    trades_n = int(len(t))
    if trades_n > 0:
        pnl = t["net_pnl"].to_numpy(dtype=float)
        gross_sum = float(t["gross_pnl"].sum())
        fees_sum = float(t["fees"].sum())
        net_sum = float(pnl.sum())
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        win_rate = float(len(wins) / trades_n)
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        loss_abs = float(-losses.sum())
        if loss_abs > 0:
            pf = float(wins.sum() / loss_abs)
            pf_defined = True
        else:
            pf = 0.0
            pf_defined = False
        payoff = float(avg_win / abs(avg_loss)) if (len(wins) > 0 and len(losses) > 0) else 0.0
        expectancy = float(pnl.mean())
        avg_dur = float(t["duration_min"].mean())
        med_dur = float(t["duration_min"].median())
        avg_mfe = float(t["mfe_usd"].mean())
        avg_mae = float(t["mae_usd"].mean())
        breach_2pct = int(t["breach_2pct"].sum())
        turnover_two_way = float((t["qty"] * (t["entry_price"] + t["exit_price"])).sum())
        avg_notional = float(t["notional"].mean())
        # Max consecutive losing trades
        max_consec_loss_t = cur = 0
        for v in pnl:
            if v < 0:
                cur += 1
                max_consec_loss_t = max(max_consec_loss_t, cur)
            else:
                cur = 0
    else:
        gross_sum = fees_sum = net_sum = 0.0
        win_rate = avg_win = avg_loss = pf = payoff = expectancy = 0.0
        pf_defined = False
        avg_dur = med_dur = avg_mfe = avg_mae = turnover_two_way = avg_notional = 0.0
        breach_2pct = max_consec_loss_t = 0

    dd = compute_drawdown_stats(res.equity_1m, initial_cash=initial_cash, alloc_usd=alloc_usd)

    if days > 0:
        best_day = float(np.max(daily_net))
        worst_day = float(np.min(daily_net))
        median_day = float(np.median(daily_net))
        mean_day = float(np.mean(daily_net))
        std_day = float(np.std(daily_net, ddof=1)) if days > 1 else 0.0
        ex_best_day = float(net_sum - best_day)
        k5 = max(1, int(np.ceil(0.05 * days)))
        cvar_5 = float(np.sort(daily_net)[:k5].mean())
        sharpe = float(np.sqrt(252.0) * mean_day / std_day) if std_day > 0 else 0.0
        neg_part = np.minimum(daily_net, 0.0)
        downside_rms = float(np.sqrt(np.mean(neg_part * neg_part)))
        sortino = float(np.sqrt(252.0) * mean_day / downside_rms) if downside_rms > 0 else 0.0
        max_consec_loss_d = cur = 0
        for v in daily_net:
            if v < 0:
                cur += 1
                max_consec_loss_d = max(max_consec_loss_d, cur)
            else:
                cur = 0
        boot_abs_b5 = moving_block_bootstrap_lower(daily_net, block_len=5, seed=seed)
        boot_abs_b3 = moving_block_bootstrap_lower(daily_net, block_len=3, seed=seed)
        boot_abs_b10 = moving_block_bootstrap_lower(daily_net, block_len=10, seed=seed)
    else:
        best_day = worst_day = median_day = mean_day = ex_best_day = cvar_5 = 0.0
        sharpe = sortino = 0.0
        max_consec_loss_d = 0
        boot_abs_b5 = boot_abs_b3 = boot_abs_b10 = float("nan")

    # Paired delta vs baseline (B0, or Cash C0 if baseline_daily is None)
    if baseline_daily is not None and not valid_d.empty:
        s_arm = valid_d.set_index("session")["net"]
        common = s_arm.index.intersection(baseline_daily.index)
        diff = (s_arm.loc[common] - baseline_daily.loc[common]).to_numpy(dtype=float)
        paired_mean = float(np.mean(diff)) if len(diff) > 0 else 0.0
        paired_lower_b5 = moving_block_bootstrap_lower(diff, block_len=5, seed=seed)
        paired_lower_b3 = moving_block_bootstrap_lower(diff, block_len=3, seed=seed)
        paired_lower_b10 = moving_block_bootstrap_lower(diff, block_len=10, seed=seed)
    else:
        paired_mean = mean_day
        paired_lower_b5 = boot_abs_b5
        paired_lower_b3 = boot_abs_b3
        paired_lower_b10 = boot_abs_b10

    return {
        "days": days,
        "invalid_days": invalid_days,
        "active_days": active_days,
        "zero_trade_days": zero_trade_days,
        "trades": trades_n,
        "trades_per_day": float(trades_n / days) if days > 0 else 0.0,
        "green_days": green_days,
        "green_day_pct": float(green_days / days) if days > 0 else 0.0,
        "active_green_pct": float(green_days / active_days) if active_days > 0 else 0.0,
        "gross": gross_sum,
        "fees": fees_sum,
        "net": net_sum,
        "pf": pf,
        "pf_defined": pf_defined,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": payoff,
        "expectancy": expectancy,
        "avg_notional": avg_notional,
        "turnover_two_way": turnover_two_way,
        "avg_bps_edge": float((net_sum / turnover_two_way) * 10000.0) if turnover_two_way > 0 else 0.0,
        "avg_dur_min": avg_dur,
        "med_dur_min": med_dur,
        "avg_mfe_usd": avg_mfe,
        "avg_mae_usd": avg_mae,
        "breach_2pct": breach_2pct,
        "max_consec_loss_trades": max_consec_loss_t,
        "max_consec_loss_days": max_consec_loss_d,
        "best_day": best_day,
        "worst_day": worst_day,
        "median_day": median_day,
        "mean_day": mean_day,
        "ex_best_day": ex_best_day,
        "cvar_5pct_day": cvar_5,
        "sharpe_desc": sharpe,
        "sortino_desc": sortino,
        "boot_abs_b5": boot_abs_b5,
        "boot_abs_b3": boot_abs_b3,
        "boot_abs_b10": boot_abs_b10,
        "paired_mean": paired_mean,
        "paired_lower": paired_lower_b5,
        "paired_lower_b3": paired_lower_b3,
        "paired_lower_b10": paired_lower_b10,
        **dd,
    }


def session_time_bucket(entry_time_series: pd.Series) -> pd.Series:
    """Bucket ET entry timestamps into 05_FINDINGS section 4.3 diagnostic windows."""
    et = pd.to_datetime(entry_time_series, utc=True).dt.tz_convert("America/New_York")
    mod = et.dt.hour * 60 + et.dt.minute
    bins = np.where(
        mod < 600, "[09:30,10:00)",
        np.where(mod < 690, "[10:00,11:30)",
                 np.where(mod < 840, "[11:30,14:00)", "[14:00,close)")),
    )
    return pd.Series(bins, index=entry_time_series.index)


def compute_bucket_attribution(trades: pd.DataFrame) -> pd.DataFrame:
    """Breakdown net PnL, count, win rate, payoff, and MFE/MAE by time bucket and side."""
    if trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["bucket"] = session_time_bucket(t["entry_time"])
    et = pd.to_datetime(t["entry_time"], utc=True).dt.tz_convert("America/New_York")
    t["pre_11"] = (et.dt.hour < 11)
    rows = []
    for key_col, val in [("ALL", "ALL")] + [("bucket", b) for b in ("[09:30,10:00)", "[10:00,11:30)", "[11:30,14:00)", "[14:00,close)")] + [("pre_11", True), ("pre_11", False)] + [("side", "LONG"), ("side", "SHORT")]:
        sub = t if key_col == "ALL" else t.loc[t[key_col] == val]
        if sub.empty:
            continue
        p = sub["net_pnl"].to_numpy(dtype=float)
        w = p[p > 0]
        l = p[p < 0]
        rows.append({
            "arm": str(sub["arm"].iloc[0]),
            "group_type": key_col,
            "group_val": str(val),
            "trades": int(len(sub)),
            "gross": float(sub["gross_pnl"].sum()),
            "fees": float(sub["fees"].sum()),
            "net": float(p.sum()),
            "win_rate": float(len(w) / len(p)),
            "pf": float(w.sum() / -l.sum()) if l.size and (-l.sum()) > 0 else float("nan"),
            "avg_mfe_usd": float(sub["mfe_usd"].mean()),
            "avg_mae_usd": float(sub["mae_usd"].mean()),
            "avg_dur_min": float(sub["duration_min"].mean()),
            "avg_r": float(sub["realized_r"].mean()) if sub["realized_r"].notna().any() else float("nan"),
        })
    return pd.DataFrame(rows)
