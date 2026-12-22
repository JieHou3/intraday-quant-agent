from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.data import filter_market_hours, load_symbol_csv, resample_ohlcv
from quant_research.metrics import summarize_daily, summarize_trades


@dataclass(frozen=True)
class IndicatorTrade:
    symbol: str
    strategy: str
    side: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    shares: int
    pnl: float
    r_multiple: float
    mfe_r: float
    mae_r: float
    max_favorable_move: float
    max_adverse_move: float
    exit_reason: str
    reason: str


def add_indicators(
    df: pd.DataFrame,
    rq_lookback: int = 8,
    rq_relative_weight: float = 8.0,
    rq_start_bar: int = 25,
    atr_period: int = 20,
    chandelier_mult: float = 2.1,
    ema_period: int = 24,
    require_ema_slope: bool = False,
) -> pd.DataFrame:
    out = df.copy().sort_index()
    session = pd.Series(out.index.tz_convert("America/New_York").date, index=out.index)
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
    out["ema24"] = close.groupby(session).ewm(span=ema_period, adjust=False).mean().reset_index(level=0, drop=True)
    out["ema24_slope"] = out["ema24"].groupby(session).diff(3)

    out["rq"] = np.nan
    lags = np.arange(rq_lookback, dtype=float)
    weights = np.power(1.0 + (lags * lags) / (2.0 * rq_relative_weight * rq_lookback * rq_lookback), -rq_relative_weight)
    weights = weights / weights.sum()
    for _, idx in out.groupby(session).groups.items():
        loc = out.index.get_indexer(idx)
        values = close.iloc[loc].to_numpy(float)
        rq = np.full(len(values), np.nan)
        for i in range(max(rq_start_bar, rq_lookback - 1), len(values)):
            window = values[i - rq_lookback + 1 : i + 1][::-1]
            if np.isfinite(window).all():
                rq[i] = float(np.dot(window, weights))
        out.iloc[loc, out.columns.get_loc("rq")] = rq
    out["rq_slope"] = out["rq"].groupby(session).diff(1)

    long_stop_raw = out["high"].groupby(session).rolling(atr_period, min_periods=atr_period).max().reset_index(level=0, drop=True) - chandelier_mult * out["atr"]
    short_stop_raw = out["low"].groupby(session).rolling(atr_period, min_periods=atr_period).min().reset_index(level=0, drop=True) + chandelier_mult * out["atr"]
    out["ce_long_stop"] = np.nan
    out["ce_short_stop"] = np.nan
    out["ce_dir"] = 0

    for _, idx in out.groupby(session).groups.items():
        loc = out.index.get_indexer(idx)
        closes = out["close"].iloc[loc].to_numpy(float)
        ls_raw = long_stop_raw.iloc[loc].to_numpy(float)
        ss_raw = short_stop_raw.iloc[loc].to_numpy(float)
        ls = np.full(len(loc), np.nan)
        ss = np.full(len(loc), np.nan)
        direction = np.zeros(len(loc), dtype=int)
        cur_dir = 0
        for i in range(len(loc)):
            if not np.isfinite(ls_raw[i]) or not np.isfinite(ss_raw[i]):
                continue
            if i == 0 or not np.isfinite(ls[i - 1]):
                ls[i] = ls_raw[i]
                ss[i] = ss_raw[i]
                cur_dir = 1 if closes[i] >= out["ema24"].iloc[loc[i]] else -1
            else:
                prev_long_stop = ls[i - 1]
                prev_short_stop = ss[i - 1]
                ls[i] = max(ls_raw[i], prev_long_stop) if closes[i - 1] > prev_long_stop else ls_raw[i]
                ss[i] = min(ss_raw[i], prev_short_stop) if closes[i - 1] < prev_short_stop else ss_raw[i]
                if closes[i] > prev_short_stop:
                    cur_dir = 1
                elif closes[i] < prev_long_stop:
                    cur_dir = -1
            direction[i] = cur_dir
        out.iloc[loc, out.columns.get_loc("ce_long_stop")] = ls
        out.iloc[loc, out.columns.get_loc("ce_short_stop")] = ss
        out.iloc[loc, out.columns.get_loc("ce_dir")] = direction

    long_signal = (out["rq_slope"] > 0) & (out["ce_dir"] == 1) & (out["close"] > out["ema24"])
    short_signal = (out["rq_slope"] < 0) & (out["ce_dir"] == -1) & (out["close"] < out["ema24"])
    if require_ema_slope:
        long_signal &= out["ema24_slope"] >= 0
        short_signal &= out["ema24_slope"] <= 0
    out["long_signal"] = long_signal
    out["short_signal"] = short_signal
    return out


def backtest_dynamic(
    df: pd.DataFrame,
    symbol: str = "QQQ",
    notional: float = 3000.0,
    commission: float = 0.35,
    max_risk_pct: float = 0.02,
    entry_mode: str = "transition",
    flat_at_session_end: bool = True,
    breakeven_after_r: float | None = 1.0,
    mfe_trail_start_r: float | None = None,
    mfe_lock_fraction: float = 0.5,
) -> pd.DataFrame:
    trades: list[IndicatorTrade] = []
    position = None

    for i in range(1, len(df) - 1):
        row = df.iloc[i]
        next_time = df.index[i + 1]
        next_open = float(df["open"].iloc[i + 1])
        prev = df.iloc[i - 1]
        if entry_mode == "transition":
            long_trigger = bool(row["long_signal"]) and not bool(prev["long_signal"])
            short_trigger = bool(row["short_signal"]) and not bool(prev["short_signal"])
        else:
            long_trigger = bool(row["long_signal"])
            short_trigger = bool(row["short_signal"])

        if position is None:
            if long_trigger:
                stop = float(row["ce_long_stop"])
                risk = next_open - stop
                if np.isfinite(stop) and risk > 0 and risk / next_open <= max_risk_pct:
                    shares = int(notional // next_open)
                    if shares > 0:
                        position = {
                            "side": "LONG",
                            "signal_time": df.index[i],
                            "entry_time": next_time,
                            "entry_loc": i + 1,
                            "entry": next_open,
                            "stop": stop,
                            "initial_stop": stop,
                            "initial_risk": risk,
                            "shares": shares,
                            "reason": "RQ up + CE long + close above EMA24",
                        }
            elif short_trigger:
                stop = float(row["ce_short_stop"])
                risk = stop - next_open
                if np.isfinite(stop) and risk > 0 and risk / next_open <= max_risk_pct:
                    shares = int(notional // next_open)
                    if shares > 0:
                        position = {
                            "side": "SHORT",
                            "signal_time": df.index[i],
                            "entry_time": next_time,
                            "entry_loc": i + 1,
                            "entry": next_open,
                            "stop": stop,
                            "initial_stop": stop,
                            "initial_risk": risk,
                            "shares": shares,
                            "reason": "RQ down + CE short + close below EMA24",
                        }
            continue

        side = position["side"]
        entry = position["entry"]
        stop = position["stop"]
        exit_price = None
        exit_reason = None
        exit_time = df.index[i]

        if side == "LONG":
            if row["low"] <= stop:
                exit_price = stop
                exit_reason = "TRAIL_STOP"
            elif row["short_signal"]:
                exit_price = next_open
                exit_reason = "OPPOSITE_SIGNAL"
                exit_time = next_time
        else:
            if row["high"] >= stop:
                exit_price = stop
                exit_reason = "TRAIL_STOP"
            elif row["long_signal"]:
                exit_price = next_open
                exit_reason = "OPPOSITE_SIGNAL"
                exit_time = next_time

        if exit_price is None and flat_at_session_end and df["session"].iloc[i] != df["session"].iloc[i + 1]:
            exit_price = float(row["close"])
            exit_reason = "SESSION_END"
            exit_time = df.index[i]

        if exit_price is None:
            initial_risk = max(float(position["initial_risk"]), 1e-9)
            if side == "LONG":
                favorable = max(float(position.get("best_favorable", 0.0)), float(row["high"] - entry))
                trail = row["ce_long_stop"]
                if np.isfinite(trail):
                    stop = max(stop, float(trail))
                if breakeven_after_r is not None and favorable >= breakeven_after_r * initial_risk:
                    stop = max(stop, entry)
                if mfe_trail_start_r is not None and favorable >= mfe_trail_start_r * initial_risk:
                    stop = max(stop, entry + favorable * mfe_lock_fraction)
            else:
                favorable = max(float(position.get("best_favorable", 0.0)), float(entry - row["low"]))
                trail = row["ce_short_stop"]
                if np.isfinite(trail):
                    stop = min(stop, float(trail))
                if breakeven_after_r is not None and favorable >= breakeven_after_r * initial_risk:
                    stop = min(stop, entry)
                if mfe_trail_start_r is not None and favorable >= mfe_trail_start_r * initial_risk:
                    stop = min(stop, entry - favorable * mfe_lock_fraction)
            position["best_favorable"] = favorable
            position["stop"] = stop
            continue

        path = df.iloc[position["entry_loc"] : i + 1]
        initial_risk = max(float(position["initial_risk"]), 1e-9)
        if side == "LONG":
            pnl = (exit_price - entry) * position["shares"] - 2 * commission
            mfe = float(path["high"].max() - entry)
            mae = float(entry - path["low"].min())
        else:
            pnl = (entry - exit_price) * position["shares"] - 2 * commission
            mfe = float(entry - path["low"].min())
            mae = float(path["high"].max() - entry)
        trades.append(
            IndicatorTrade(
                symbol=symbol,
                strategy=f"RQ_CE_EMA24_DYNAMIC_{entry_mode.upper()}",
                side=side,
                signal_time=position["signal_time"],
                entry_time=position["entry_time"],
                exit_time=exit_time,
                entry_price=entry,
                exit_price=float(exit_price),
                stop_price=float(position["stop"]),
                target_price=np.nan,
                shares=int(position["shares"]),
                pnl=float(pnl),
                r_multiple=float(pnl / (initial_risk * position["shares"])),
                mfe_r=float(mfe / initial_risk),
                mae_r=float(mae / initial_risk),
                max_favorable_move=mfe,
                max_adverse_move=mae,
                exit_reason=exit_reason,
                reason=position["reason"],
            )
        )
        position = None

    return pd.DataFrame(asdict(t) for t in trades)


def backtest_always_in(
    df: pd.DataFrame,
    symbol: str = "TSLA",
    notional: float = 3000.0,
    commission: float = 0.35,
    fill_mode: str = "next_open",
) -> pd.DataFrame:
    trades: list[IndicatorTrade] = []
    position = None

    for i in range(1, len(df) - 1):
        row = df.iloc[i]
        signal_side = None
        if bool(row["long_signal"]):
            signal_side = "LONG"
        elif bool(row["short_signal"]):
            signal_side = "SHORT"
        if signal_side is None:
            continue

        if fill_mode == "signal_close":
            fill_time = df.index[i]
            fill_price = float(row["close"])
            fill_loc = i
        else:
            fill_time = df.index[i + 1]
            fill_price = float(df["open"].iloc[i + 1])
            fill_loc = i + 1

        if position is None:
            shares = int(notional // fill_price)
            if shares <= 0:
                continue
            position = {
                "side": signal_side,
                "signal_time": df.index[i],
                "entry_time": fill_time,
                "entry_loc": fill_loc,
                "entry": fill_price,
                "shares": shares,
                "reason": "always-in confluence entry",
            }
            continue

        if signal_side == position["side"]:
            continue

        side = position["side"]
        entry = position["entry"]
        shares = int(position["shares"])
        exit_price = fill_price
        path = df.iloc[position["entry_loc"] : i + 1]
        if side == "LONG":
            pnl = (exit_price - entry) * shares - 2 * commission
            mfe = float(path["high"].max() - entry)
            mae = float(entry - path["low"].min())
        else:
            pnl = (entry - exit_price) * shares - 2 * commission
            mfe = float(entry - path["low"].min())
            mae = float(path["high"].max() - entry)
        risk_ref = max(float(df["atr"].iloc[position["entry_loc"]]), 1e-9)
        trades.append(
            IndicatorTrade(
                symbol=symbol,
                strategy="RQ_CE_EMA24_ALWAYS_IN",
                side=side,
                signal_time=position["signal_time"],
                entry_time=position["entry_time"],
                exit_time=fill_time,
                entry_price=entry,
                exit_price=float(exit_price),
                stop_price=np.nan,
                target_price=np.nan,
                shares=shares,
                pnl=float(pnl),
                r_multiple=float(pnl / (risk_ref * shares)),
                mfe_r=float(mfe / risk_ref),
                mae_r=float(mae / risk_ref),
                max_favorable_move=mfe,
                max_adverse_move=mae,
                exit_reason="REVERSE",
                reason=position["reason"],
            )
        )
        new_shares = int(notional // fill_price)
        position = {
            "side": signal_side,
            "signal_time": df.index[i],
            "entry_time": fill_time,
            "entry_loc": fill_loc,
            "entry": fill_price,
            "shares": new_shares,
            "reason": "always-in confluence reversal",
        }

    if position is not None and len(df) > position["entry_loc"]:
        side = position["side"]
        entry = position["entry"]
        shares = int(position["shares"])
        exit_price = float(df["close"].iloc[-1])
        path = df.iloc[position["entry_loc"] :]
        if side == "LONG":
            pnl = (exit_price - entry) * shares - 2 * commission
            mfe = float(path["high"].max() - entry)
            mae = float(entry - path["low"].min())
        else:
            pnl = (entry - exit_price) * shares - 2 * commission
            mfe = float(entry - path["low"].min())
            mae = float(path["high"].max() - entry)
        risk_ref = max(float(df["atr"].iloc[position["entry_loc"]]), 1e-9)
        trades.append(
            IndicatorTrade(
                symbol=symbol,
                strategy="RQ_CE_EMA24_ALWAYS_IN",
                side=side,
                signal_time=position["signal_time"],
                entry_time=position["entry_time"],
                exit_time=df.index[-1],
                entry_price=entry,
                exit_price=exit_price,
                stop_price=np.nan,
                target_price=np.nan,
                shares=shares,
                pnl=float(pnl),
                r_multiple=float(pnl / (risk_ref * shares)),
                mfe_r=float(mfe / risk_ref),
                mae_r=float(mae / risk_ref),
                max_favorable_move=mfe,
                max_adverse_move=mae,
                exit_reason="END_OF_DATA",
                reason=position["reason"],
            )
        )

    return pd.DataFrame(asdict(t) for t in trades)


def filter_date_range(df: pd.DataFrame, start_date: str | None, end_date: str | None) -> pd.DataFrame:
    if not start_date and not end_date:
        return df
    et_dates = pd.Series(df.index.tz_convert("America/New_York").date, index=df.index)
    mask = pd.Series(True, index=df.index)
    if start_date:
        mask &= et_dates >= pd.Timestamp(start_date).date()
    if end_date:
        mask &= et_dates <= pd.Timestamp(end_date).date()
    return df.loc[mask]


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest QQQ RQ kernel + Chandelier Exit + EMA24 dynamic strategy.")
    parser.add_argument("--data-dir", default="data/sip_3y")
    parser.add_argument("--symbol", default="QQQ")
    parser.add_argument("--session", default="rth", choices=["rth", "extended", "all", "custom"])
    parser.add_argument("--bar-size", default="3min")
    parser.add_argument("--out-dir", default="quant_research/results/qqq_rq_ce_ema")
    parser.add_argument("--strategy-mode", default="dynamic", choices=["dynamic", "always_in"])
    parser.add_argument("--entry-mode", default="transition", choices=["transition", "state"])
    parser.add_argument("--rq-lookback", type=int, default=8)
    parser.add_argument("--rq-relative-weight", type=float, default=8.0)
    parser.add_argument("--rq-start-bar", type=int, default=25)
    parser.add_argument("--atr-period", type=int, default=20)
    parser.add_argument("--chandelier-mult", type=float, default=2.1)
    parser.add_argument("--ema-period", type=int, default=24)
    parser.add_argument("--require-ema-slope", action="store_true")
    parser.add_argument("--notional", type=float, default=3000.0)
    parser.add_argument("--commission", type=float, default=0.35)
    parser.add_argument("--fill-mode", default="next_open", choices=["next_open", "signal_close"])
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--hold-overnight", action="store_true")
    parser.add_argument("--breakeven-after-r", type=float, default=1.0)
    parser.add_argument("--mfe-trail-start-r", type=float, default=None)
    parser.add_argument("--mfe-lock-fraction", type=float, default=0.5)
    args = parser.parse_args()

    raw = load_symbol_csv(args.data_dir, args.symbol)
    bars = resample_ohlcv(
        filter_date_range(filter_market_hours(raw, session=args.session), args.start_date, args.end_date),
        args.bar_size,
    )
    features = add_indicators(
        bars,
        rq_lookback=args.rq_lookback,
        rq_relative_weight=args.rq_relative_weight,
        rq_start_bar=args.rq_start_bar,
        atr_period=args.atr_period,
        chandelier_mult=args.chandelier_mult,
        ema_period=args.ema_period,
        require_ema_slope=args.require_ema_slope,
    )
    if args.strategy_mode == "always_in":
        trades = backtest_always_in(
            features,
            args.symbol,
            notional=args.notional,
            commission=args.commission,
            fill_mode=args.fill_mode,
        )
    else:
        breakeven_after_r = args.breakeven_after_r if args.breakeven_after_r > 0 else None
        mfe_trail_start_r = args.mfe_trail_start_r if args.mfe_trail_start_r and args.mfe_trail_start_r > 0 else None
        trades = backtest_dynamic(
            features,
            args.symbol,
            notional=args.notional,
            commission=args.commission,
            entry_mode=args.entry_mode,
            flat_at_session_end=not args.hold_overnight,
            breakeven_after_r=breakeven_after_r,
            mfe_trail_start_r=mfe_trail_start_r,
            mfe_lock_fraction=args.mfe_lock_fraction,
        )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    features.to_csv(out / "features.csv")
    trades.to_csv(out / "trades.csv", index=False)
    if trades.empty:
        print("No trades.")
        return
    summary = summarize_trades(trades)
    daily = summarize_daily(trades)
    active_days = daily["active_days"].iloc[0] if not daily.empty else 0
    avg_trades_per_day = len(trades) / active_days if active_days else 0.0
    summary["active_days"] = active_days
    summary["avg_trades_per_day"] = avg_trades_per_day
    summary["return_pct_on_notional"] = summary["net_pnl"] / args.notional * 100.0
    summary.to_csv(out / "summary.csv", index=False)
    daily.to_csv(out / "daily_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nDaily summary:")
    print(daily.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
