"""R6-ORMOM-OOU confirmatory evaluation engine.

Evaluates the preregistered R6-ORMOM-OOU protocol (locked in
artifacts/R6-ORMOM-OOU-20261224/prereg.json):
- Step 0 audit: O_1Day vs O_1m_0930 parity, R5 reconciliation, trailing Z05 check,
  and strict sealed-window assertion (<= 2026-05-22 ET).
- H1: U_ORIG (12 symbols) on untouched burn-in 2021-01-04..2023-05-31 (daily EW).
- G2: U_NEW (26 unseen symbols) on 2021-01-04..2026-05-22 + 5 cross-asset ETFs sub-table.
- G3: Exact per-trade NBBO (09:45:00.500 & 15:50:00.500 ET) + 0.50 bps/side impact.
- G4: IEX vs SIP opening-range signal parity (2025-01-02..2026-05-22), priced at SIP NBBO.
- G5: Robustness checks (4 items, >=3/4 required).
- Secondary Holm family: A0_MKT (SPY+QQQ), A0_Z05_TRAIL (strict trailing 60d sigma).
- 1,000-world synchronous Rademacher sign-flip null + cumulative 21-trial Holm/DSR note.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.r5_data_and_cost import R5_EARLY_CLOSE_DATES

ART_DIR = REPO_ROOT / "artifacts" / "R6-ORMOM-OOU-20261224"
CACHE_DIR = REPO_ROOT / "data" / "alpaca_cache"
DIR_1D = CACHE_DIR / "r6_sip_1d"
DIR_1M = CACHE_DIR / "r5_rth_1m"
DIR_IEX = CACHE_DIR / "r6_iex_or"
NBBO_PKL = CACHE_DIR / "r6_nbbo_quotes.pkl"


def moving_block_bootstrap_1d(
    values: np.ndarray,
    *,
    block_len: int,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Circular moving-block bootstrap on a 1D daily time series."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return {"mean": float("nan"), "se": float("nan"), "lb90": float("nan"), "lb95": float("nan"), "p_one_sided": 1.0, "p_gt_0": 0.0}
    b = max(1, min(int(block_len), n))
    n_blocks = int(math.ceil(n / b))
    rng = np.random.default_rng(seed + b * 17)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(b)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    se = float(means.std(ddof=1))
    return {
        "mean": float(x.mean()),
        "se": se,
        "t_stat": float(x.mean() / max(se, 1e-12)),
        "lb90": float(np.percentile(means, 10.0)),
        "lb95": float(np.percentile(means, 5.0)),
        "p_one_sided": float((np.sum(means <= 0.0) + 1) / (n_boot + 1)),
        "p_gt_0": float(np.mean(means > 0.0)),
    }


def worst_b_bootstrap(
    values: np.ndarray,
    block_lengths: list[int] = (1, 5, 10, 20),
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    by_b: dict[str, dict[str, float]] = {}
    for b in block_lengths:
        by_b[f"b{b}"] = moving_block_bootstrap_1d(values, block_len=b, n_boot=n_boot, seed=seed)
    worst_lb90 = min(v["lb90"] for v in by_b.values())
    worst_lb95 = min(v["lb95"] for v in by_b.values())
    worst_p = max(v["p_one_sided"] for v in by_b.values())
    worst_p_gt_0 = min(v["p_gt_0"] for v in by_b.values())
    return {
        "by_b": by_b,
        "worst_lb90": float(worst_lb90),
        "worst_lb95": float(worst_lb95),
        "worst_p_one_sided": float(worst_p),
        "worst_p_gt_0": float(worst_p_gt_0),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def synchronous_sign_flip_null(
    daily_sym_dir: np.ndarray,
    daily_sym_ret: np.ndarray,
    *,
    n_worlds: int = 1000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Synchronous cross-sectional Rademacher sign-flip null on (D, S) daily matrix."""
    d_mat = np.asarray(daily_sym_dir, dtype=np.float64)
    r_mat = np.asarray(daily_sym_ret, dtype=np.float64)
    valid = np.isfinite(d_mat) & np.isfinite(r_mat) & (d_mat != 0.0)
    prod = np.where(valid, d_mat * r_mat, 0.0)
    counts = valid.sum(axis=1)
    day_mask = counts > 0
    # Daily equal-weight signed return per day (D,)
    daily_ew = np.zeros(d_mat.shape[0], dtype=np.float64)
    daily_ew[day_mask] = prod[day_mask].sum(axis=1) / counts[day_mask]
    obs_ic = float(daily_ew[day_mask].mean()) if day_mask.any() else 0.0

    # Synchronous sign flip across all symbols on each day preserves full cross-sectional correlation
    rng = np.random.default_rng(seed)
    n_days = int(day_mask.sum())
    ew_valid = daily_ew[day_mask]
    flips = rng.choice([-1.0, 1.0], size=(n_worlds, n_days))
    null_means = (flips * ew_valid[None, :]).mean(axis=1)
    emp_p = float((np.sum(null_means >= obs_ic) + 1) / (n_worlds + 1))
    return {
        "obs_daily_ew_signed_ret": obs_ic,
        "null_std": float(null_means.std(ddof=1)),
        "null_p95": float(np.percentile(null_means, 95.0)),
        "emp_p_one_sided": emp_p,
        "n_worlds": int(n_worlds),
        "n_days": n_days,
    }


def evaluate_r6_verdict(
    *,
    h1_pass: bool,
    h1_ic: float,
    h1_gross_bps: float,
    h1_worst_p: float,
    g2_pass: bool,
    g3_pass: bool,
    g4_pass: bool,
    g5_passed_count: int,
    mkt_burnin_net_usd: float,
) -> str:
    """Frozen R6 verdict rules from 13_R6_PREREG_PLAN.md."""
    if h1_pass and g2_pass and g3_pass and g4_pass and g5_passed_count >= 3:
        return "GO"
    if h1_pass and (not g3_pass) and mkt_burnin_net_usd > 0.0:
        return "CONDITIONAL_GO_MKT"
    if h1_ic <= 0.0 or h1_gross_bps <= 0.0:
        return "NO_GO"
    if h1_ic > 0.0 and h1_worst_p > 0.10:
        return "INCONCLUSIVE"
    return "INCONCLUSIVE"


def _compute_metrics_from_trades(df: pd.DataFrame, *, impact_bps_per_side: float = 0.50) -> dict[str, Any]:
    if df.empty:
        return {
            "n_trades": 0, "n_days": 0, "gross_usd": 0.0, "net_usd": 0.0,
            "gross_bps_per_trade": 0.0, "net_bps_per_trade": 0.0,
            "median_cost_bps_per_side": 0.0, "breakeven_bps_per_side": 0.0,
            "daily_ew_ic": 0.0, "pooled_ic": 0.0,
        }
    gross_usd = float(df["gross_pnl_usd"].sum())
    net_usd = float(df["net_pnl_usd"].sum())
    notional_sum = float(df["notional_usd"].sum())
    gross_bps = (gross_usd / notional_sum * 1e4) if notional_sum > 0 else 0.0
    net_bps = (net_usd / notional_sum * 1e4) if notional_sum > 0 else 0.0
    med_cost = float(df["cost_bps_per_side"].median())
    be_bps = gross_bps / 2.0  # per side breakeven

    # Daily equal-weight signed vol-std return (proxy IC)
    d_ew = df.groupby("et_date")["dir_y_std"].mean()
    valid_ic = df["dir"].notna() & df["y_std"].notna() & (df["dir"] != 0)
    pooled_ic = float(np.corrcoef(df.loc[valid_ic, "dir"], df.loc[valid_ic, "y_std"])[0, 1]) if valid_ic.sum() > 2 else 0.0

    # Daily equal-weight gross & net bps
    d_gross_bps = df.groupby("et_date")["gross_bps"].mean()
    d_net_bps = df.groupby("et_date")["net_bps"].mean()
    return {
        "n_trades": int(len(df)),
        "n_days": int(df["et_date"].nunique()),
        "gross_usd": gross_usd,
        "net_usd": net_usd,
        "gross_bps_per_trade": float(gross_bps),
        "net_bps_per_trade": float(net_bps),
        "median_cost_bps_per_side": med_cost,
        "breakeven_bps_per_side": float(be_bps),
        "daily_ew_ic": float(d_ew.mean()),
        "pooled_ic": pooled_ic,
        "daily_ew_ic_series": d_ew.to_numpy(dtype=np.float64),
        "daily_ew_gross_bps_series": d_gross_bps.to_numpy(dtype=np.float64),
        "daily_ew_net_bps_series": d_net_bps.to_numpy(dtype=np.float64),
    }


def _strip_series(m: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in m.items() if not k.endswith("_series")}


def _verify_prereg_sha(prereg: dict[str, Any]) -> bool:
    stored = prereg.get("canonical_sha256")
    copy = {k: v for k, v in prereg.items() if k != "canonical_sha256"}
    canon = json.dumps(copy, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canon).hexdigest() == stored


def _ensure_et_cols(df: pd.DataFrame) -> pd.DataFrame:
    if "et_date" in df.columns and "hhmm" in df.columns:
        return df
    ts_et = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York")
    out = df.copy()
    out["et_date"] = ts_et.dt.strftime("%Y-%m-%d")
    out["hhmm"] = (ts_et.dt.hour * 100 + ts_et.dt.minute).astype(np.int16)
    return out


def build_trade_panel(
    symbols: list[str],
    nbbo_df: pd.DataFrame,
    *,
    impact_bps_per_side: float = 0.50,
    max_allowed_date: str = "2026-05-22",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build causal trade panel using uniform SPY exchange calendar, O_1Day (fallback O_0930_1m), & exact NBBO fills."""
    impact = impact_bps_per_side * 1e-4

    # Uniform exchange calendar built ONCE from SPY.pkl (excludes half-days incl. 2021-11-26)
    spy_df = _ensure_et_cols(pd.read_pickle(DIR_1M / "SPY.pkl"))
    full_dates = sorted(
        d for d in spy_df["et_date"].astype(str).unique()
        if ("2021-01-04" <= d <= max_allowed_date) and (d not in R5_EARLY_CLOSE_DATES)
    )
    idx = pd.Index(full_dates, name="et_date")

    # Pivot NBBO by (et_date, symbol)
    n0945 = nbbo_df.loc[nbbo_df["slot"] == "09:45"].set_index(["et_date", "symbol"])
    n1550 = nbbo_df.loc[nbbo_df["slot"] == "15:50"].set_index(["et_date", "symbol"])

    all_rows: list[pd.DataFrame] = []
    parity_diffs: list[np.ndarray] = []
    parity_exact = 0
    parity_total = 0
    sign_agree = 0
    fallback_count = 0
    exact_0944_present_count = 0
    nbbo_missing_count = 0
    or_missing_count = 0
    total_sym_days = 0

    for sym in symbols:
        df1m = _ensure_et_cols(pd.read_pickle(DIR_1M / f"{sym}.pkl"))
        assert df1m["et_date"].max() <= max_allowed_date, f"SEALED VIOLATION in 1m {sym}"

        # No post-09:44 1m bar counts are ever inspected for entry eligibility!
        d_sub = df1m.loc[df1m["et_date"].isin(full_dates)]
        or_sub = d_sub.loc[(d_sub["hhmm"] >= 930) & (d_sub["hhmm"] <= 944)].sort_values(["et_date", "hhmm"])
        b0930 = d_sub.loc[d_sub["hhmm"] == 930].set_index("et_date")["open"]
        b0944_exact = d_sub.loc[d_sub["hhmm"] == 944].set_index("et_date")["close"]
        b0944_causal = or_sub.groupby("et_date")["close"].last()
        # Post-09:44 1m bars used STRICTLY for Step 0 R5 1m-bar reconciliation diagnostic
        b0945 = d_sub.loc[d_sub["hhmm"] == 945].set_index("et_date")["open"]
        b1550 = d_sub.loc[d_sub["hhmm"] == 1550].set_index("et_date")["open"]

        df1d = pd.read_pickle(DIR_1D / f"{sym}.pkl")
        assert df1d["et_date"].max() <= max_allowed_date, f"SEALED VIOLATION in 1d {sym}"
        o1d = df1d.drop_duplicates("et_date").set_index("et_date")["open"]

        # Align on uniform full_dates
        s_o1d = o1d.reindex(idx).astype(float)
        s_o930 = b0930.reindex(idx).astype(float)
        s_c944 = b0944_causal.reindex(idx).astype(float)
        s_o945 = b0945.reindex(idx).astype(float)
        s_o1550 = b1550.reindex(idx).astype(float)

        total_sym_days += len(full_dates)
        exact_0944_present_count += int(b0944_exact.reindex(idx).notna().sum())
        or_missing_count += int(s_c944.isna().sum())

        # Step 0 parity stats
        both = s_o1d.notna() & s_o930.notna() & (s_o1d > 0) & (s_o930 > 0) & s_c944.notna()
        if both.any():
            diff_bps = np.abs(np.log(s_o930[both] / s_o1d[both])) * 1e4
            parity_diffs.append(diff_bps.to_numpy())
            parity_exact += int((diff_bps < 0.01).sum())
            parity_total += int(both.sum())
            sign_agree += int((np.sign(np.log(s_c944[both] / s_o1d[both])) == np.sign(np.log(s_c944[both] / s_o930[both]))).sum())

        use_fb = s_o1d.isna() | (s_o1d <= 0)
        fallback_count += int(use_fb.sum())
        o_open = np.where(use_fb, s_o930, s_o1d)

        # Join NBBO for this symbol
        sym_idx = pd.MultiIndex.from_product([full_dates, [sym]], names=["et_date", "symbol"])
        bid_en = n0945["bid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        ask_en = n0945["ask_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        mid_en = n0945["mid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        hs_en = n0945["half_spread_bps"].reindex(sym_idx).droplevel("symbol").astype(float)

        bid_ex = n1550["bid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        ask_ex = n1550["ask_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        mid_ex = n1550["mid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        hs_ex = n1550["half_spread_bps"].reindex(sym_idx).droplevel("symbol").astype(float)
        nbbo_missing_count += int((~(np.isfinite(bid_en) & np.isfinite(ask_en) & np.isfinite(bid_ex) & np.isfinite(ask_ex))).sum())

        # Log session return (mid-to-mid for strictly trailing volatility scaling)
        session_ret_mid = np.log(mid_ex / mid_en)
        sigma20 = session_ret_mid.rolling(20, min_periods=10).std(ddof=1).shift(1)
        # Bar-to-bar return for R5 reconciliation
        session_ret_1m = np.log(s_o1550 / s_o945)

        or_ret = np.log(s_c944 / pd.Series(o_open, index=idx))
        or_mu60 = or_ret.rolling(60, min_periods=20).mean().shift(1)
        or_sd60 = or_ret.rolling(60, min_periods=20).std(ddof=1).shift(1)
        or_z60 = (or_ret - or_mu60) / or_sd60.replace(0.0, np.nan)

        dir_s = np.sign(or_ret).astype(float)
        valid = (
            np.isfinite(or_ret)
            & np.isfinite(mid_en)
            & np.isfinite(mid_ex)
            & np.isfinite(bid_en)
            & np.isfinite(ask_en)
            & np.isfinite(bid_ex)
            & np.isfinite(ask_ex)
            & np.isfinite(sigma20)
            & (sigma20 > 1e-6)
            & (mid_en > 0)
            & (mid_ex > 0)
        )

        # Exact sizing: min($2000, $60 / sigma20), integer shares
        target_notional = np.minimum(2000.0, 60.0 / sigma20.clip(lower=1e-6))
        shares = np.floor(target_notional / mid_en)
        actual_notional = shares * mid_en

        # Long vs short NBBO execution prices + 0.50 bps impact
        entry_exec = np.where(dir_s > 0, ask_en * (1.0 + impact), bid_en * (1.0 - impact))
        exit_exec = np.where(dir_s > 0, bid_ex * (1.0 - impact), ask_ex * (1.0 + impact))

        gross_pnl = dir_s * shares * (mid_ex - mid_en)
        net_pnl = dir_s * shares * (exit_exec - entry_exec)
        gross_bps = np.where(actual_notional > 0, (gross_pnl / actual_notional) * 1e4, np.nan)
        net_bps = np.where(actual_notional > 0, (net_pnl / actual_notional) * 1e4, np.nan)
        cost_bps_per_side = 0.5 * (hs_en + hs_ex) + impact_bps_per_side
        y_std = session_ret_mid / sigma20

        sub = pd.DataFrame({
            "et_date": full_dates,
            "symbol": sym,
            "year": [d[:4] for d in full_dates],
            "or_ret": or_ret.to_numpy(),
            "or_z60_trail": or_z60.to_numpy(),
            "dir": dir_s.to_numpy(),
            "mid_en": mid_en.to_numpy(),
            "mid_ex": mid_ex.to_numpy(),
            "hs_en_bps": hs_en.to_numpy(),
            "hs_ex_bps": hs_ex.to_numpy(),
            "cost_bps_per_side": cost_bps_per_side.to_numpy(),
            "sigma20_trail": sigma20.to_numpy(),
            "shares": shares.to_numpy(),
            "notional_usd": actual_notional.to_numpy(),
            "gross_pnl_usd": gross_pnl.to_numpy(),
            "net_pnl_usd": net_pnl.to_numpy(),
            "gross_bps": gross_bps,
            "net_bps": net_bps,
            "session_ret_mid": session_ret_mid.to_numpy(),
            "session_ret_1m": session_ret_1m.to_numpy(),
            "y_std": y_std.to_numpy(),
            "dir_y_std": (dir_s * y_std).to_numpy(),
            "used_fallback": use_fb.to_numpy(),
            "valid": valid.to_numpy() & (shares >= 1) & (dir_s != 0),
        })
        all_rows.append(sub.loc[sub["valid"]].copy())

    panel = pd.concat(all_rows, ignore_index=True)
    all_diffs = np.concatenate(parity_diffs) if parity_diffs else np.array([0.0])
    parity = {
        "n_compared": int(parity_total),
        "exact_match_pct": float(parity_exact / max(1, parity_total) * 100.0),
        "median_abs_bps_diff": float(np.median(all_diffs)),
        "p90_abs_bps_diff": float(np.percentile(all_diffs, 90.0)),
        "or_ret_sign_agree_pct": float(sign_agree / max(1, parity_total) * 100.0),
        "fallback_days_total": int(fallback_count),
        "coverage_funnel": {
            "calendar_full_days": len(full_dates),
            "total_sym_days": int(total_sym_days),
            "exact_0944_present_count": int(exact_0944_present_count),
            "or_missing_count": int(or_missing_count),
            "nbbo_missing_count": int(nbbo_missing_count),
            "valid_traded_rows": int(len(panel)),
        },
    }
    return panel, parity


def run_g4_iex_parity(
    panel: pd.DataFrame,
    symbols: list[str],
    *,
    start_date: str = "2025-01-02",
    end_date: str = "2026-05-22",
) -> dict[str, Any]:
    """Compare causal IEX vs SIP sign(or_ret), pricing BOTH strictly at SIP NBBO."""
    sub = panel.loc[(panel["et_date"] >= start_date) & (panel["et_date"] <= end_date)].copy()
    iex_causal_rows: list[pd.DataFrame] = []
    iex_exact_rows: list[pd.DataFrame] = []
    for sym in symbols:
        p = DIR_IEX / f"{sym}.pkl"
        if not p.exists():
            continue
        df = pd.read_pickle(p)
        if df.empty:
            continue
        assert df["et_date"].max() <= end_date, f"SEALED VIOLATION in IEX {sym}"
        or_sub = df.loc[(df["hhmm"] >= 930) & (df["hhmm"] <= 944)].sort_values(["et_date", "hhmm"])
        if not or_sub.empty:
            grp = or_sub.groupby("et_date")
            o_first = grp["open"].first().astype(float)
            c_last = grp["close"].last().astype(float)
            bar_cnt = grp["hhmm"].count()
            ok = (bar_cnt >= 1) & (o_first > 0) & (c_last > 0)
            iex_or = np.log(c_last.loc[ok] / o_first.loc[ok])
            iex_causal_rows.append(pd.DataFrame({
                "et_date": iex_or.index,
                "symbol": sym,
                "iex_dir": np.sign(iex_or).to_numpy(),
            }))
        o930 = df.loc[df["hhmm"] == 930].set_index("et_date")["open"]
        c944 = df.loc[df["hhmm"] == 944].set_index("et_date")["close"]
        common = o930.index.intersection(c944.index)
        if len(common) > 0:
            iex_or_ex = np.log(c944.reindex(common).astype(float) / o930.reindex(common).astype(float))
            iex_exact_rows.append(pd.DataFrame({
                "et_date": common,
                "symbol": sym,
                "iex_dir_exact": np.sign(iex_or_ex).to_numpy(),
            }))
    if not iex_causal_rows:
        return {"pass": False, "error": "no_iex_data"}
    idf = pd.concat(iex_causal_rows, ignore_index=True)
    # Left-join so any missing IEX print is penalized as disagreement (0) and $0 gross PnL
    m = sub.merge(idf, on=["et_date", "symbol"], how="left")
    m["iex_dir"] = m["iex_dir"].fillna(0.0)
    if iex_exact_rows:
        iedf = pd.concat(iex_exact_rows, ignore_index=True)
        m = m.merge(iedf, on=["et_date", "symbol"], how="left")
    else:
        m["iex_dir_exact"] = np.nan

    spy_qqq = m.loc[m["symbol"].isin(["SPY", "QQQ"])]
    sq_agree = float((spy_qqq["dir"] == spy_qqq["iex_dir"]).mean()) if not spy_qqq.empty else 0.0
    panel_agree = float((m["dir"] == m["iex_dir"]).mean()) if not m.empty else 0.0
    n_missing_or_zero = int((m["iex_dir"] == 0.0).sum())

    # Strict exact 09:30 & 09:44 diagnostic
    ex_valid = m.loc[m["iex_dir_exact"].notna() & (m["iex_dir_exact"] != 0.0)]
    exact_panel_agree = float((ex_valid["dir"] == ex_valid["iex_dir_exact"]).mean()) if not ex_valid.empty else 0.0

    # Price BOTH signals at SIP NBBO mid-to-mid gross
    sip_gross = float((m["dir"] * m["shares"] * (m["mid_ex"] - m["mid_en"])).sum())
    iex_gross = float((m["iex_dir"] * m["shares"] * (m["mid_ex"] - m["mid_en"])).sum())
    ratio = (iex_gross / sip_gross) if sip_gross > 0 else (1.0 if iex_gross >= sip_gross else 0.0)
    return {
        "n_sip_trades": int(len(m)),
        "n_matched": int((m["iex_dir"] != 0.0).sum()),
        "n_iex_missing_or_zero": n_missing_or_zero,
        "spy_qqq_sign_agree": sq_agree,
        "panel_sign_agree": panel_agree,
        "strict_exact_0930_0944": {
            "n_exact_matched": int(len(ex_valid)),
            "panel_sign_agree": exact_panel_agree,
        },
        "sip_gross_usd": sip_gross,
        "iex_gross_usd": iex_gross,
        "iex_over_sip_gross_ratio": float(ratio),
        "pass": bool(sq_agree >= 0.97 and panel_agree >= 0.93 and (sip_gross > 0 and ratio >= 0.80)),
    }


def main() -> None:
    t0 = time.time()
    prereg = json.loads((ART_DIR / "prereg.json").read_text(encoding="utf-8"))
    assert _verify_prereg_sha(prereg), "PREREG SHA256 MISMATCH"

    u_orig: list[str] = prereg["u_orig"]
    u_new_cross: list[str] = prereg["u_new_cross_asset_etfs"]
    u_new_etf: list[str] = prereg["u_new_sector_broad_etfs"]
    u_new_eq: list[str] = prereg["u_new_nontech_equities"]
    u_new: list[str] = u_new_cross + u_new_etf + u_new_eq
    all_syms: list[str] = u_orig + u_new

    nbbo_df = pd.read_pickle(NBBO_PKL)
    assert nbbo_df["et_date"].max() <= prereg["max_allowed_date"], "SEALED VIOLATION in NBBO"

    print(f"[R6] Building exact NBBO trade panel for {len(all_syms)} symbols...")
    panel, parity = build_trade_panel(
        all_syms, nbbo_df,
        impact_bps_per_side=float(prereg["impact_bps_per_side"]),
        max_allowed_date=prereg["max_allowed_date"],
    )
    print(f"[R6] Panel rows={len(panel)}, dates={panel['et_date'].min()}..{panel['et_date'].max()}")

    # Slices
    h1_df = panel.loc[(panel["symbol"].isin(u_orig)) & (panel["et_date"] <= "2023-05-31")].copy()
    r5_rec_df = panel.loc[(panel["symbol"].isin(u_orig)) & (panel["et_date"] >= "2023-06-01")].copy()
    g2_df = panel.loc[panel["symbol"].isin(u_new)].copy()
    g3_df = pd.concat([h1_df, g2_df], ignore_index=True)

    # Step 0 Audit: R5 reconciliation + O_1Day parity + Z05 trailing check
    r5_1m_gross = float((r5_rec_df["dir"] * r5_rec_df["notional_usd"] * r5_rec_df["session_ret_1m"]).sum())
    r5_nbbo_m = _compute_metrics_from_trades(r5_rec_df)
    r5_z05_trail = r5_rec_df.loc[r5_rec_df["or_z60_trail"].abs() >= 0.5]
    r5_z05_m = _compute_metrics_from_trades(r5_z05_trail)
    step0_audit = {
        "prereg_sha256_verified": True,
        "prereg_sha256": prereg["canonical_sha256"],
        "max_date_in_panel": str(panel["et_date"].max()),
        "open_price_parity_1d_vs_1m0930": parity,
        "r5_reconcile_2023_06_to_2026_05": {
            "n_trades": r5_nbbo_m["n_trades"],
            "gross_1m_bar_usd": r5_1m_gross,
            "gross_nbbo_mid_usd": r5_nbbo_m["gross_usd"],
            "net_nbbo_exact_usd": r5_nbbo_m["net_usd"],
            "median_cost_bps_per_side": r5_nbbo_m["median_cost_bps_per_side"],
            "z05_trail60_trades": r5_z05_m["n_trades"],
            "z05_trail60_gross_usd": r5_z05_m["gross_usd"],
            "z05_trail60_net_nbbo_usd": r5_z05_m["net_usd"],
        },
        "contamination_disclosure": prereg["contamination_disclosure"],
    }
    (ART_DIR / "step0_audit.json").write_text(json.dumps(step0_audit, indent=2), encoding="utf-8")

    # H1 Evaluation
    h1_m = _compute_metrics_from_trades(h1_df)
    h1_boot = worst_b_bootstrap(h1_m["daily_ew_ic_series"], prereg["block_lengths"], prereg["bootstrap_reps"])
    h1_pass = bool(
        h1_m["daily_ew_ic"] > 0.0
        and h1_boot["worst_p_one_sided"] <= prereg["gates"]["h1_alpha_one_sided"]
        and h1_m["gross_bps_per_trade"] >= prereg["gates"]["h1_min_gross_bps_per_trade"]
    )

    # G2 Evaluation (26 unseen symbols, 2021-01..2026-05)
    g2_m = _compute_metrics_from_trades(g2_df)
    g2_boot = worst_b_bootstrap(g2_m["daily_ew_ic_series"], prereg["block_lengths"], prereg["bootstrap_reps"])
    g2_sym = g2_df.groupby("symbol").agg(
        trades=("gross_pnl_usd", "count"),
        gross_usd=("gross_pnl_usd", "sum"),
        net_usd=("net_pnl_usd", "sum"),
        median_cost_bps=("cost_bps_per_side", "median"),
        gross_bps=("gross_bps", "mean"),
    ).reset_index()
    g2_sym["bucket"] = g2_sym["symbol"].map(
        lambda s: "cross_asset_etf" if s in u_new_cross else ("sector_broad_etf" if s in u_new_etf else "nontech_equity")
    )
    g2_sym["short_borrow_note"] = g2_sym["symbol"].map(lambda s: "HTB_CHECK" if s in prereg["short_borrow_note"] else "ETB_TYPICAL")
    g2_sym.to_csv(ART_DIR / "g2_per_symbol.csv", index=False)
    g2_sym.loc[g2_sym["bucket"] == "cross_asset_etf"].to_csv(ART_DIR / "g2_cross_asset_etfs.csv", index=False)
    g2_pos_syms = int((g2_sym["gross_usd"] > 0.0).sum())
    g2_pass = bool(
        g2_m["daily_ew_ic"] > 0.0
        and g2_boot["worst_lb90"] > 0.0
        and g2_pos_syms >= prereg["gates"]["g2_min_pos_symbols"]
    )

    # G3 Evaluation (combined H1 + G2 under exact NBBO + 0.50 bps/side)
    g3_m = _compute_metrics_from_trades(g3_df)
    g3_ratio = g3_m["breakeven_bps_per_side"] / max(1e-6, g3_m["median_cost_bps_per_side"])
    g3_pass = bool(g3_m["net_usd"] > 0.0 and g3_ratio >= prereg["gates"]["g3_breakeven_over_median_cost_min"])

    # G4 Evaluation (IEX vs SIP, 2025-01-02..2026-05-22)
    g4_res = run_g4_iex_parity(panel, all_syms)

    # G5 Robustness (4 checks, >=3/4 required) on g3_df (combined untouched panel)
    yr_gross = g3_df.groupby("year")["gross_pnl_usd"].sum()
    yr_2022_gross = float(yr_gross.get("2022", 0.0))
    day_gross = g3_df.groupby("et_date")["gross_pnl_usd"].sum().sort_values(ascending=False)
    ex_top10_gross = float(day_gross.iloc[10:].sum()) if len(day_gross) > 10 else 0.0
    total_gross = float(yr_gross.sum())
    max_year_share = float(yr_gross.max() / total_gross) if total_gross > 0 else 1.0
    h1_long_gross = float(h1_df.loc[h1_df["dir"] > 0, "gross_pnl_usd"].sum())
    h1_short_gross = float(h1_df.loc[h1_df["dir"] < 0, "gross_pnl_usd"].sum())
    g5_checks = {
        "gross_2022_gt_0": bool(yr_2022_gross > 0.0),
        "ex_top10_days_gross_gt_0": bool(ex_top10_gross > 0.0),
        "max_year_share_le_50pct": bool(max_year_share <= prereg["gates"]["g5_max_year_gross_share"]),
        "burnin_long_and_short_ge_0": bool(h1_long_gross >= 0.0 and h1_short_gross >= 0.0),
    }
    g5_passed = int(sum(g5_checks.values()))
    g5_pass = bool(g5_passed >= prereg["gates"]["g5_min_passed"])

    # Secondary Holm family: A0_MKT (SPY+QQQ), A0_Z05_TRAIL
    mkt_h1 = _compute_metrics_from_trades(h1_df.loc[h1_df["symbol"].isin(["SPY", "QQQ"])])
    mkt_g3 = _compute_metrics_from_trades(panel.loc[panel["symbol"].isin(["SPY", "QQQ"])])
    mkt_boot = worst_b_bootstrap(mkt_h1["daily_ew_ic_series"], prereg["block_lengths"], prereg["bootstrap_reps"])

    z05_h1 = _compute_metrics_from_trades(h1_df.loc[h1_df["or_z60_trail"].abs() >= 0.5])
    z05_g3 = _compute_metrics_from_trades(g3_df.loc[g3_df["or_z60_trail"].abs() >= 0.5])
    z05_boot = worst_b_bootstrap(z05_h1["daily_ew_ic_series"], prereg["block_lengths"], prereg["bootstrap_reps"])

    sec_p_raw = [mkt_boot["worst_p_one_sided"], z05_boot["worst_p_one_sided"]]
    sec_p_holm = holm_adjust(sec_p_raw)

    # 1,000-world synchronous Rademacher sign-flip null on H1 (12 syms) and G3 (38 syms)
    def _build_pivot_null(df: pd.DataFrame, syms: list[str]) -> dict[str, Any]:
        p_d = df.pivot_table(index="et_date", columns="symbol", values="dir", aggfunc="first").reindex(columns=syms)
        p_y = df.pivot_table(index="et_date", columns="symbol", values="y_std", aggfunc="first").reindex(columns=syms)
        return synchronous_sign_flip_null(p_d.to_numpy(), p_y.to_numpy(), n_worlds=prereg["null_worlds_gpu"])

    null_h1 = _build_pivot_null(h1_df, u_orig)
    null_g2 = _build_pivot_null(g2_df, u_new)
    null_g3 = _build_pivot_null(g3_df, all_syms)

    # Cumulative 21-trial Holm / Bonferroni note
    cum_trials = int(prereg["cumulative_trials_through_r6"])
    bonf_h1_21 = min(1.0, h1_boot["worst_p_one_sided"] * cum_trials)

    verdict = evaluate_r6_verdict(
        h1_pass=h1_pass,
        h1_ic=h1_m["daily_ew_ic"],
        h1_gross_bps=h1_m["gross_bps_per_trade"],
        h1_worst_p=h1_boot["worst_p_one_sided"],
        g2_pass=g2_pass,
        g3_pass=g3_pass,
        g4_pass=bool(g4_res["pass"]),
        g5_passed_count=g5_passed,
        mkt_burnin_net_usd=mkt_h1["net_usd"],
    )

    # Save tables
    yr_df = g3_df.groupby("year").agg(
        trades=("gross_pnl_usd", "count"),
        gross_usd=("gross_pnl_usd", "sum"),
        net_usd=("net_pnl_usd", "sum"),
        gross_bps=("gross_bps", "mean"),
        net_bps=("net_bps", "mean"),
    ).reset_index()
    yr_df.to_csv(ART_DIR / "yearly_g3.csv", index=False)

    per_sym_all = panel.groupby("symbol").agg(
        trades=("gross_pnl_usd", "count"),
        gross_usd=("gross_pnl_usd", "sum"),
        net_usd=("net_pnl_usd", "sum"),
        gross_bps=("gross_bps", "mean"),
        net_bps=("net_bps", "mean"),
        median_cost_bps=("cost_bps_per_side", "median"),
    ).reset_index()
    per_sym_all.to_csv(ART_DIR / "all_symbols_summary.csv", index=False)

    # Diagnostic slices (NOT gate inputs)
    diag_38_burnin_df = panel.loc[panel["et_date"] <= "2023-05-31"].copy()
    diag_38_burnin_m = _compute_metrics_from_trades(diag_38_burnin_df)
    diag_38_full_m = _compute_metrics_from_trades(panel)

    yr_all = panel.groupby("year")["gross_pnl_usd"].sum()
    day_all = panel.groupby("et_date")["gross_pnl_usd"].sum().sort_values(ascending=False)
    tot_all = float(yr_all.sum())
    uniform_38sym_checks = {
        "gross_2022_gt_0": bool(float(yr_all.get("2022", 0.0)) > 0.0),
        "ex_top10_days_gross_gt_0": bool(float(day_all.iloc[10:].sum()) > 0.0 if len(day_all) > 10 else False),
        "max_year_share_le_50pct": bool((float(yr_all.max()) / tot_all <= prereg["gates"]["g5_max_year_gross_share"]) if tot_all > 0 else False),
        "burnin_long_and_short_ge_0": bool(
            float(diag_38_burnin_df.loc[diag_38_burnin_df["dir"] > 0, "gross_pnl_usd"].sum()) >= 0.0
            and float(diag_38_burnin_df.loc[diag_38_burnin_df["dir"] < 0, "gross_pnl_usd"].sum()) >= 0.0
        ),
    }

    summary_rows = [
        {"slice": "H1_U_ORIG_BURNIN", **_strip_series(h1_m)},
        {"slice": "R5_RECONCILE_U_ORIG_NBBO", **_strip_series(r5_nbbo_m)},
        {"slice": "G2_U_NEW_26", **_strip_series(g2_m)},
        {"slice": "G3_COMBINED_H1_G2", **_strip_series(g3_m)},
        {"slice": "SEC_A0_MKT_BURNIN", **_strip_series(mkt_h1)},
        {"slice": "SEC_A0_MKT_FULL", **_strip_series(mkt_g3)},
        {"slice": "SEC_A0_Z05_TRAIL_BURNIN", **_strip_series(z05_h1)},
        {"slice": "SEC_A0_Z05_TRAIL_G3", **_strip_series(z05_g3)},
        {"slice": "DIAG_PURE_OOT_38SYM_BURNIN", **_strip_series(diag_38_burnin_m)},
        {"slice": "DIAG_FULL_38SYM_2021_2026", **_strip_series(diag_38_full_m)},
    ]
    pd.DataFrame(summary_rows).to_csv(ART_DIR / "slice_summary.csv", index=False)

    decision = {
        "run_id": prereg["run_id"],
        "verdict": verdict,
        "cumulative_trials": cum_trials,
        "h1": {
            "pass": h1_pass,
            **_strip_series(h1_m),
            "bootstrap": h1_boot,
            "null_1000": null_h1,
            "bonferroni_21_p": float(bonf_h1_21),
            "long_gross_usd": h1_long_gross,
            "short_gross_usd": h1_short_gross,
        },
        "g2": {
            "pass": g2_pass,
            **_strip_series(g2_m),
            "pos_symbols": g2_pos_syms,
            "total_symbols": len(u_new),
            "bootstrap": g2_boot,
            "null_1000": null_g2,
        },
        "g3": {
            "pass": g3_pass,
            **_strip_series(g3_m),
            "breakeven_over_median_cost": float(g3_ratio),
            "null_1000": null_g3,
        },
        "g4": g4_res,
        "g5": {
            "pass": g5_pass,
            "passed_count": g5_passed,
            "checks": g5_checks,
            "uniform_38sym_checks": uniform_38sym_checks,
            "gross_2022_usd": yr_2022_gross,
            "ex_top10_days_gross_usd": ex_top10_gross,
            "max_year_share": max_year_share,
        },
        "secondary_holm": {
            "A0_MKT_burnin": {**_strip_series(mkt_h1), "worst_p_raw": sec_p_raw[0], "p_holm": sec_p_holm[0]},
            "A0_Z05_TRAIL_burnin": {**_strip_series(z05_h1), "worst_p_raw": sec_p_raw[1], "p_holm": sec_p_holm[1]},
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (ART_DIR / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(f"[R6] VERDICT: {verdict} (elapsed {time.time()-t0:.1f}s)")
    print(json.dumps({
        "verdict": verdict,
        "H1": {"pass": h1_pass, "ic": round(h1_m["daily_ew_ic"], 5), "worst_p": round(h1_boot["worst_p_one_sided"], 4), "gross_bps": round(h1_m["gross_bps_per_trade"], 2), "net_usd": round(h1_m["net_usd"], 2)},
        "G2": {"pass": g2_pass, "ic": round(g2_m["daily_ew_ic"], 5), "worst_lb90": round(g2_boot["worst_lb90"], 5), "pos_syms": f"{g2_pos_syms}/26", "net_usd": round(g2_m["net_usd"], 2)},
        "G3": {"pass": g3_pass, "net_usd": round(g3_m["net_usd"], 2), "be_bps": round(g3_m["breakeven_bps_per_side"], 2), "med_cost_bps": round(g3_m["median_cost_bps_per_side"], 2), "be_ratio": round(g3_ratio, 2)},
        "G4": {"pass": g4_res["pass"], "sq_agree": round(g4_res["spy_qqq_sign_agree"], 4), "panel_agree": round(g4_res["panel_sign_agree"], 4), "ratio": round(g4_res["iex_over_sip_gross_ratio"], 3)},
        "G5": {"pass": g5_pass, "passed": f"{g5_passed}/4", "checks": g5_checks},
        "A0_MKT_burnin_net": round(mkt_h1["net_usd"], 2),
    }, indent=2))


if __name__ == "__main__":
    main()
