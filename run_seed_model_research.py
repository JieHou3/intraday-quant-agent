from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.data import filter_market_hours, load_symbol_csv, resample_ohlcv


ET = "America/New_York"


@dataclass(frozen=True)
class ResearchTrade:
    symbol: str
    variant: str
    mode: str
    side: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: int
    pnl: float
    mfe_atr: float
    mae_atr: float
    bars_held: int
    exit_reason: str


def date_mask(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    dates = pd.Series(df.index.tz_convert(ET).date, index=df.index)
    return (dates >= start.date()) & (dates <= end.date())


def rq_kernel(series: pd.Series, session: pd.Series, lookback: int, rel_weight: float, start_bar: int) -> pd.Series:
    out = pd.Series(np.nan, index=series.index)
    lags = np.arange(lookback, dtype=float)
    weights = np.power(1.0 + (lags * lags) / (2.0 * rel_weight * lookback * lookback), -rel_weight)
    weights = weights / weights.sum()
    for _, idx in series.groupby(session).groups.items():
        loc = series.index.get_indexer(idx)
        values = series.iloc[loc].to_numpy(float)
        rq = np.full(len(values), np.nan)
        for i in range(max(start_bar, lookback - 1), len(values)):
            window = values[i - lookback + 1 : i + 1][::-1]
            if np.isfinite(window).all():
                rq[i] = float(np.dot(window, weights))
        out.iloc[loc] = rq
    return out


def kama(series: pd.Series, session: pd.Series, er_period: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    out = pd.Series(np.nan, index=series.index)
    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    for _, idx in series.groupby(session).groups.items():
        loc = series.index.get_indexer(idx)
        values = series.iloc[loc].to_numpy(float)
        k = np.full(len(values), np.nan)
        if len(values) <= er_period:
            continue
        k[er_period] = values[er_period]
        for i in range(er_period + 1, len(values)):
            change = abs(values[i] - values[i - er_period])
            volatility = np.sum(np.abs(np.diff(values[i - er_period : i + 1])))
            er = change / volatility if volatility > 0 else 0.0
            sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
            k[i] = k[i - 1] + sc * (values[i] - k[i - 1])
        out.iloc[loc] = k
    return out


def trail_direction(close: np.ndarray, long_raw: np.ndarray, short_raw: np.ndarray, initial_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    long_stop = np.full(len(close), np.nan)
    short_stop = np.full(len(close), np.nan)
    direction = np.zeros(len(close), dtype=int)
    cur_dir = 0
    for i in range(len(close)):
        if not np.isfinite(long_raw[i]) or not np.isfinite(short_raw[i]):
            continue
        if i == 0 or not np.isfinite(long_stop[i - 1]):
            long_stop[i] = long_raw[i]
            short_stop[i] = short_raw[i]
            cur_dir = int(initial_dir[i]) if initial_dir[i] else 0
        else:
            prev_long = long_stop[i - 1]
            prev_short = short_stop[i - 1]
            long_stop[i] = max(long_raw[i], prev_long) if close[i - 1] > prev_long else long_raw[i]
            short_stop[i] = min(short_raw[i], prev_short) if close[i - 1] < prev_short else short_raw[i]
            if close[i] > prev_short:
                cur_dir = 1
            elif close[i] < prev_long:
                cur_dir = -1
            elif cur_dir == 0:
                cur_dir = int(initial_dir[i]) if initial_dir[i] else 0
        direction[i] = cur_dir
    return long_stop, short_stop, direction


def add_features(
    bars: pd.DataFrame,
    rq_lookback: int,
    rq_rel_weight: float,
    rq_start_bar: int,
    atr_period: int,
    mult: float,
    ema_period: int,
) -> pd.DataFrame:
    out = bars.copy().sort_index()
    session = pd.Series(out.index.tz_convert(ET).date, index=out.index)
    out["session"] = session.astype(str)
    out["bar_in_session"] = out.groupby(session).cumcount()

    close = out["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.groupby(session).rolling(atr_period, min_periods=atr_period).mean().reset_index(level=0, drop=True)
    out["ema"] = close.groupby(session).ewm(span=ema_period, adjust=False).mean().reset_index(level=0, drop=True)
    out["rq"] = rq_kernel(close, session, rq_lookback, rq_rel_weight, rq_start_bar)
    out["rq_slope"] = out["rq"].groupby(session).diff()
    out["kama"] = kama(close, session)
    out["base_long"] = (out["rq_slope"] > 0) & (out["close"] > out["ema"])
    out["base_short"] = (out["rq_slope"] < 0) & (out["close"] < out["ema"])
    out["base_dir"] = np.select([out["base_long"], out["base_short"]], [1, -1], default=0)

    roll_high = out["high"].groupby(session).rolling(atr_period, min_periods=atr_period).max().reset_index(level=0, drop=True)
    roll_low = out["low"].groupby(session).rolling(atr_period, min_periods=atr_period).min().reset_index(level=0, drop=True)
    roll_close_high = out["close"].groupby(session).rolling(atr_period, min_periods=atr_period).max().reset_index(level=0, drop=True)
    roll_close_low = out["close"].groupby(session).rolling(atr_period, min_periods=atr_period).min().reset_index(level=0, drop=True)

    raw_variants = {
        "chandelier_hl": (roll_high - mult * out["atr"], roll_low + mult * out["atr"]),
        "highest_close_chandelier": (roll_close_high - mult * out["atr"], roll_close_low + mult * out["atr"]),
        "kama_atr_stop": (out["kama"] - mult * out["atr"], out["kama"] + mult * out["atr"]),
    }

    for name, (long_raw, short_raw) in raw_variants.items():
        out[f"{name}_long_stop"] = np.nan
        out[f"{name}_short_stop"] = np.nan
        out[f"{name}_dir"] = 0
        for _, idx in out.groupby(session).groups.items():
            loc = out.index.get_indexer(idx)
            ls, ss, direction = trail_direction(
                out["close"].iloc[loc].to_numpy(float),
                long_raw.iloc[loc].to_numpy(float),
                short_raw.iloc[loc].to_numpy(float),
                out["base_dir"].iloc[loc].to_numpy(int),
            )
            out.iloc[loc, out.columns.get_loc(f"{name}_long_stop")] = ls
            out.iloc[loc, out.columns.get_loc(f"{name}_short_stop")] = ss
            out.iloc[loc, out.columns.get_loc(f"{name}_dir")] = direction

    for anchor_name, price_col in [("anchored_chandelier_hl", "high"), ("anchored_close_chandelier", "close")]:
        out[f"{anchor_name}_long_stop"] = np.nan
        out[f"{anchor_name}_short_stop"] = np.nan
        out[f"{anchor_name}_dir"] = 0
        for _, idx in out.groupby(session).groups.items():
            loc = out.index.get_indexer(idx)
            highs = out["high"].iloc[loc].to_numpy(float)
            lows = out["low"].iloc[loc].to_numpy(float)
            closes = out["close"].iloc[loc].to_numpy(float)
            atr = out["atr"].iloc[loc].to_numpy(float)
            base_dir = out["base_dir"].iloc[loc].to_numpy(int)
            long_raw = np.full(len(loc), np.nan)
            short_raw = np.full(len(loc), np.nan)
            cur_base = 0
            anchor_high = np.nan
            anchor_low = np.nan
            for i in range(len(loc)):
                if base_dir[i] != 0 and base_dir[i] != cur_base:
                    cur_base = base_dir[i]
                    anchor_high = highs[i] if price_col == "high" else closes[i]
                    anchor_low = lows[i] if price_col == "high" else closes[i]
                elif cur_base != 0:
                    if price_col == "high":
                        anchor_high = np.nanmax([anchor_high, highs[i]])
                        anchor_low = np.nanmin([anchor_low, lows[i]])
                    else:
                        anchor_high = np.nanmax([anchor_high, closes[i]])
                        anchor_low = np.nanmin([anchor_low, closes[i]])
                if np.isfinite(atr[i]) and np.isfinite(anchor_high) and np.isfinite(anchor_low):
                    long_raw[i] = anchor_high - mult * atr[i]
                    short_raw[i] = anchor_low + mult * atr[i]
            ls, ss, direction = trail_direction(closes, long_raw, short_raw, base_dir)
            out.iloc[loc, out.columns.get_loc(f"{anchor_name}_long_stop")] = ls
            out.iloc[loc, out.columns.get_loc(f"{anchor_name}_short_stop")] = ss
            out.iloc[loc, out.columns.get_loc(f"{anchor_name}_dir")] = direction

    return out


def backtest_variant(
    df: pd.DataFrame,
    symbol: str,
    variant: str,
    mode: str,
    notional: float,
    round_trip_cost: float,
    fill_mode: str,
) -> pd.DataFrame:
    trades: list[ResearchTrade] = []
    position = None
    long_stop_col = f"{variant}_long_stop"
    short_stop_col = f"{variant}_short_stop"
    dir_col = f"{variant}_dir"

    for i in range(1, len(df) - 1):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        long_signal = bool(row["base_long"]) and int(row[dir_col]) == 1
        short_signal = bool(row["base_short"]) and int(row[dir_col]) == -1
        signal_side = "LONG" if long_signal else "SHORT" if short_signal else None

        if fill_mode == "signal_close":
            fill_time = df.index[i]
            fill_price = float(row["close"])
            fill_loc = i
        else:
            fill_time = df.index[i + 1]
            fill_price = float(df["open"].iloc[i + 1])
            fill_loc = i + 1

        if position is None:
            if signal_side is None:
                continue
            if mode == "flat_on_neutral":
                prev_same = (signal_side == "LONG" and bool(prev["base_long"]) and int(prev[dir_col]) == 1) or (
                    signal_side == "SHORT" and bool(prev["base_short"]) and int(prev[dir_col]) == -1
                )
                if prev_same:
                    continue
            shares = int(notional // fill_price)
            if shares <= 0:
                continue
            position = {
                "side": signal_side,
                "entry_time": fill_time,
                "entry_loc": fill_loc,
                "entry": fill_price,
                "shares": shares,
                "atr": max(float(row["atr"]), 1e-9),
            }
            continue

        side = position["side"]
        stop = float(row[long_stop_col] if side == "LONG" else row[short_stop_col])
        exit_price = None
        exit_reason = None
        if np.isfinite(stop):
            if side == "LONG" and float(row["low"]) <= stop:
                exit_price = stop
                exit_reason = "TRAIL_STOP"
            elif side == "SHORT" and float(row["high"]) >= stop:
                exit_price = stop
                exit_reason = "TRAIL_STOP"

        reverse = signal_side is not None and signal_side != side
        neutral_exit = mode == "flat_on_neutral" and signal_side is None
        if exit_price is None and (reverse or neutral_exit):
            exit_price = fill_price
            exit_reason = "REVERSE" if reverse else "NEUTRAL"

        if exit_price is None and df["session"].iloc[i] != df["session"].iloc[i + 1]:
            if mode == "flat_on_neutral":
                exit_price = float(row["close"])
                exit_reason = "SESSION_END"
            else:
                continue

        if exit_price is None:
            continue

        entry = float(position["entry"])
        shares = int(position["shares"])
        path = df.iloc[int(position["entry_loc"]) : i + 1]
        if side == "LONG":
            pnl = (float(exit_price) - entry) * shares - round_trip_cost
            mfe = float(path["high"].max() - entry)
            mae = float(entry - path["low"].min())
        else:
            pnl = (entry - float(exit_price)) * shares - round_trip_cost
            mfe = float(entry - path["low"].min())
            mae = float(path["high"].max() - entry)
        atr_ref = max(float(position["atr"]), 1e-9)
        trades.append(
            ResearchTrade(
                symbol=symbol,
                variant=variant,
                mode=mode,
                side=side,
                entry_time=position["entry_time"],
                exit_time=fill_time if exit_reason in {"REVERSE", "NEUTRAL"} else df.index[i],
                entry_price=entry,
                exit_price=float(exit_price),
                shares=shares,
                pnl=float(pnl),
                mfe_atr=float(mfe / atr_ref),
                mae_atr=float(mae / atr_ref),
                bars_held=int(i - int(position["entry_loc"]) + 1),
                exit_reason=exit_reason,
            )
        )
        position = None
        if mode == "always_in" and reverse:
            shares = int(notional // fill_price)
            if shares > 0:
                position = {
                    "side": signal_side,
                    "entry_time": fill_time,
                    "entry_loc": fill_loc,
                    "entry": fill_price,
                    "shares": shares,
                    "atr": max(float(row["atr"]), 1e-9),
                }

    return pd.DataFrame(asdict(t) for t in trades)


def summarize(trades: pd.DataFrame, notional: float) -> dict[str, float]:
    if trades.empty:
        return {
            "trades": 0,
            "active_days": 0,
            "avg_trades_per_day": 0.0,
            "net_pnl": 0.0,
            "return_pct": 0.0,
            "win_rate": np.nan,
            "profit_factor": np.nan,
            "max_drawdown": 0.0,
            "positive_day_rate": np.nan,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "avg_mfe_atr": np.nan,
            "avg_mae_atr": np.nan,
            "avg_bars_held": np.nan,
        }
    df = trades.copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    df["date"] = df["entry_time"].dt.tz_convert(ET).dt.date.astype(str)
    wins = df[df["pnl"] > 0]
    losses = df[df["pnl"] < 0]
    gross_profit = float(wins["pnl"].sum())
    gross_loss = float(abs(losses["pnl"].sum()))
    equity = df.sort_values("exit_time")["pnl"].cumsum()
    drawdown = equity - equity.cummax()
    daily = df.groupby("date")["pnl"].sum()
    active_days = int(len(daily))
    return {
        "trades": int(len(df)),
        "active_days": active_days,
        "avg_trades_per_day": float(len(df) / active_days) if active_days else 0.0,
        "net_pnl": float(df["pnl"].sum()),
        "return_pct": float(df["pnl"].sum() / notional * 100.0),
        "win_rate": float((df["pnl"] > 0).mean()),
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else np.inf,
        "max_drawdown": float(drawdown.min()),
        "positive_day_rate": float((daily > 0).mean()),
        "avg_win": float(wins["pnl"].mean()) if len(wins) else 0.0,
        "avg_loss": float(losses["pnl"].mean()) if len(losses) else 0.0,
        "avg_mfe_atr": float(df["mfe_atr"].mean()),
        "avg_mae_atr": float(df["mae_atr"].mean()),
        "avg_bars_held": float(df["bars_held"].mean()),
    }


def build_windows(latest_date: pd.Timestamp) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    test_end = latest_date.normalize()
    test_start = test_end - pd.DateOffset(months=3)
    valid_end = test_start - pd.Timedelta(days=1)
    valid_start = valid_end - pd.DateOffset(months=3)
    train_end = valid_start - pd.Timedelta(days=1)
    train_start = train_end - pd.DateOffset(months=3)
    return [
        ("train_3m", train_start, train_end),
        ("valid_3m", valid_start, valid_end),
        ("latest_3m", test_start, test_end),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Research RQK/EMA seed model with adaptive trailing-stop variants.")
    parser.add_argument("--data-dir", default="data/sip_3y")
    parser.add_argument("--symbol", default="TSLA")
    parser.add_argument("--session", default="rth", choices=["rth", "extended", "all"])
    parser.add_argument("--bar-size", default="3min")
    parser.add_argument("--notional", type=float, default=3000.0)
    parser.add_argument("--round-trip-cost", type=float, default=0.70)
    parser.add_argument("--out-dir", default="quant_research/results/seed_model_research")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    raw = load_symbol_csv(args.data_dir, args.symbol)
    bars = resample_ohlcv(filter_market_hours(raw, session=args.session), args.bar_size)
    latest_date = pd.Timestamp(bars.index.tz_convert(ET).date.max())
    windows = build_windows(latest_date)
    param_sets = []
    atr_periods = [23, 30] if args.quick else [14, 20, 23, 30]
    mults = [1.8, 2.1, 2.5] if args.quick else [1.8, 2.1, 2.5, 3.0]
    for atr_period in atr_periods:
        for mult in mults:
            param_sets.append((atr_period, mult))
    variants = ["chandelier_hl", "highest_close_chandelier", "anchored_close_chandelier", "kama_atr_stop"] if args.quick else [
        "chandelier_hl",
        "highest_close_chandelier",
        "anchored_chandelier_hl",
        "anchored_close_chandelier",
        "kama_atr_stop",
    ]
    modes = ["always_in", "flat_on_neutral"]

    rows = []
    out_dir = Path(args.out_dir) / args.symbol / args.session
    out_dir.mkdir(parents=True, exist_ok=True)

    tested_configs = 0
    for atr_period, mult in param_sets:
        features = add_features(
            bars,
            rq_lookback=8,
            rq_rel_weight=8.0,
            rq_start_bar=25,
            atr_period=atr_period,
            mult=mult,
            ema_period=24,
        )
        window_slices = [(name, start, end, features.loc[date_mask(features, start, end)]) for name, start, end in windows]
        for variant in variants:
            for mode in modes:
                tested_configs += 1
                for window_name, start, end, window_features in window_slices:
                    trades = backtest_variant(
                        window_features,
                        symbol=args.symbol,
                        variant=variant,
                        mode=mode,
                        notional=args.notional,
                        round_trip_cost=args.round_trip_cost,
                        fill_mode="next_open",
                    )
                    summary = summarize(trades, args.notional)
                    rows.append(
                        {
                            "symbol": args.symbol,
                            "session": args.session,
                            "bar_size": args.bar_size,
                            "window": window_name,
                            "start": start.date().isoformat(),
                            "end": end.date().isoformat(),
                            "atr_period": atr_period,
                            "mult": mult,
                            "variant": variant,
                            "mode": mode,
                            **summary,
                        }
                    )

    result = pd.DataFrame(rows)
    result.to_csv(out_dir / "all_window_results.csv", index=False)

    pivot = result.pivot_table(
        index=["atr_period", "mult", "variant", "mode"],
        columns="window",
        values=["profit_factor", "return_pct", "max_drawdown", "positive_day_rate", "avg_trades_per_day", "trades"],
        aggfunc="first",
    )
    pivot.columns = [f"{metric}_{window}" for metric, window in pivot.columns]
    pivot = pivot.reset_index()
    pivot["robust_score"] = (
        pivot["profit_factor_train_3m"].clip(0, 3)
        + 1.5 * pivot["profit_factor_valid_3m"].clip(0, 3)
        + 2.0 * pivot["profit_factor_latest_3m"].clip(0, 3)
        + 0.02 * pivot["return_pct_latest_3m"]
        - 0.002 * pivot["max_drawdown_latest_3m"].abs()
    )
    pivot = pivot.sort_values(
        ["profit_factor_latest_3m", "profit_factor_valid_3m", "return_pct_latest_3m"],
        ascending=[False, False, False],
    )
    pivot.to_csv(out_dir / "ranked_configs.csv", index=False)

    stable = pivot[
        (pivot["trades_train_3m"] >= 20)
        & (pivot["trades_valid_3m"] >= 20)
        & (pivot["trades_latest_3m"] >= 20)
        & (pivot["profit_factor_valid_3m"] > 1.0)
        & (pivot["profit_factor_latest_3m"] > 1.0)
    ].copy()
    stable = stable.sort_values(["profit_factor_latest_3m", "profit_factor_valid_3m"], ascending=[False, False])
    stable.to_csv(out_dir / "stable_candidates.csv", index=False)

    print(f"windows: {[(name, s.date().isoformat(), e.date().isoformat()) for name, s, e in windows]}")
    print(f"tested_configs: {tested_configs}")
    print("\nTop latest-3m configs:")
    cols = [
        "atr_period",
        "mult",
        "variant",
        "mode",
        "trades_latest_3m",
        "avg_trades_per_day_latest_3m",
        "return_pct_latest_3m",
        "profit_factor_latest_3m",
        "positive_day_rate_latest_3m",
        "max_drawdown_latest_3m",
        "profit_factor_valid_3m",
        "profit_factor_train_3m",
    ]
    print(pivot[cols].head(15).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nStable candidates:")
    print(stable[cols].head(15).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nWrote: {out_dir}")


if __name__ == "__main__":
    main()
