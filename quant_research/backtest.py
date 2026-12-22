from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd
import numpy as np

from .config import BacktestConfig
from .strategies import SetupSignal


@dataclass(frozen=True)
class TradeResult:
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


def run_event_backtest(
    df: pd.DataFrame,
    signals: list[SetupSignal],
    config: BacktestConfig,
) -> pd.DataFrame:
    trades: list[TradeResult] = []
    daily_counts: dict[str, int] = {}
    daily_symbol_counts: dict[tuple[str, str], int] = {}
    daily_strategy_counts: dict[tuple[str, str, str], int] = {}
    daily_pnl: dict[str, float] = {}
    daily_consecutive_losses: dict[str, int] = {}
    occupied_until: dict[str, pd.Timestamp] = {}

    for sig in signals:
        day = str(sig.entry_time.tz_convert("America/New_York").date()) if sig.entry_time.tzinfo else str(sig.entry_time.date())
        key = day
        symbol_key = (sig.symbol, day)
        strat_key = (sig.symbol, sig.strategy, day)
        if config.max_daily_loss is not None and daily_pnl.get(day, 0.0) <= -abs(config.max_daily_loss):
            continue
        if config.max_consecutive_losses is not None and daily_consecutive_losses.get(day, 0) >= config.max_consecutive_losses:
            continue
        if config.max_trades_per_day is not None and daily_counts.get(key, 0) >= config.max_trades_per_day:
            continue
        if config.max_symbol_trades_per_day is not None and daily_symbol_counts.get(symbol_key, 0) >= config.max_symbol_trades_per_day:
            continue
        if config.max_strategy_trades_per_day is not None and daily_strategy_counts.get(strat_key, 0) >= config.max_strategy_trades_per_day:
            continue
        if sig.symbol in occupied_until and sig.entry_time <= occupied_until[sig.symbol]:
            continue

        result = simulate_trade(df, sig, config)
        if result is None:
            continue
        trades.append(result)
        daily_counts[key] = daily_counts.get(key, 0) + 1
        daily_symbol_counts[symbol_key] = daily_symbol_counts.get(symbol_key, 0) + 1
        daily_strategy_counts[strat_key] = daily_strategy_counts.get(strat_key, 0) + 1
        daily_pnl[day] = daily_pnl.get(day, 0.0) + result.pnl
        daily_consecutive_losses[day] = daily_consecutive_losses.get(day, 0) + 1 if result.pnl < 0 else 0
        occupied_until[sig.symbol] = result.exit_time

    if not trades:
        return pd.DataFrame()
    return pd.DataFrame(asdict(t) for t in trades)


def simulate_trade(df: pd.DataFrame, sig: SetupSignal, config: BacktestConfig) -> TradeResult | None:
    if sig.entry_time not in df.index:
        return None
    entry_loc = df.index.get_loc(sig.entry_time)
    if isinstance(entry_loc, slice):
        entry_loc = entry_loc.start

    side_mult = 1 if sig.side == "LONG" else -1
    slip = config.cost.slippage_bps / 10_000.0
    entry = sig.entry_price * (1 + slip if sig.side == "LONG" else 1 - slip)
    if not np.isfinite(entry) or not np.isfinite(sig.stop_price) or not np.isfinite(sig.target_price):
        return None
    risk_per_share = abs(entry - sig.stop_price)
    if not np.isfinite(risk_per_share) or risk_per_share <= 0:
        return None
    if risk_per_share / entry > config.max_risk_pct_of_notional:
        return None
    reward_per_share = abs(sig.target_price - entry)
    if reward_per_share / risk_per_share < config.min_reward_r:
        return None
    shares_by_risk = int(config.risk_per_trade // risk_per_share)
    shares_by_notional = int(config.notional_cap // entry)
    shares = max(0, min(shares_by_risk, shares_by_notional))
    if shares <= 0:
        return None

    exit_price = float(df["close"].iloc[min(entry_loc + config.max_hold_bars, len(df) - 1)])
    exit_time = df.index[min(entry_loc + config.max_hold_bars, len(df) - 1)]
    exit_reason = "TIME"

    exit_loc = min(entry_loc + config.max_hold_bars, len(df) - 1)
    for j in range(entry_loc, min(len(df), entry_loc + config.max_hold_bars + 1)):
        bar = df.iloc[j]
        high = float(bar["high"])
        low = float(bar["low"])
        if sig.side == "LONG":
            hit_stop = low <= sig.stop_price
            hit_target = high >= sig.target_price
            if hit_stop and hit_target:
                exit_price = sig.stop_price
                exit_reason = "STOP_FIRST_CONSERVATIVE"
                exit_time = df.index[j]
                exit_loc = j
                break
            if hit_stop:
                exit_price = sig.stop_price
                exit_reason = "STOP"
                exit_time = df.index[j]
                exit_loc = j
                break
            if hit_target:
                exit_price = sig.target_price
                exit_reason = "TARGET"
                exit_time = df.index[j]
                exit_loc = j
                break
        else:
            hit_stop = high >= sig.stop_price
            hit_target = low <= sig.target_price
            if hit_stop and hit_target:
                exit_price = sig.stop_price
                exit_reason = "STOP_FIRST_CONSERVATIVE"
                exit_time = df.index[j]
                exit_loc = j
                break
            if hit_stop:
                exit_price = sig.stop_price
                exit_reason = "STOP"
                exit_time = df.index[j]
                exit_loc = j
                break
            if hit_target:
                exit_price = sig.target_price
                exit_reason = "TARGET"
                exit_time = df.index[j]
                exit_loc = j
                break

    path = df.iloc[entry_loc : exit_loc + 1]
    if sig.side == "LONG":
        max_favorable = float(path["high"].max() - entry)
        max_adverse = float(entry - path["low"].min())
    else:
        max_favorable = float(entry - path["low"].min())
        max_adverse = float(path["high"].max() - entry)
    mfe_r = max_favorable / risk_per_share
    mae_r = max_adverse / risk_per_share

    exit_price = exit_price * (1 - slip if sig.side == "LONG" else 1 + slip)
    gross = (exit_price - entry) * shares * side_mult
    pnl = gross - 2 * config.cost.commission_per_order
    r_multiple = pnl / (risk_per_share * shares) if shares else 0.0
    return TradeResult(
        symbol=sig.symbol,
        strategy=sig.strategy,
        side=sig.side,
        signal_time=sig.signal_time,
        entry_time=sig.entry_time,
        exit_time=exit_time,
        entry_price=float(entry),
        exit_price=float(exit_price),
        stop_price=float(sig.stop_price),
        target_price=float(sig.target_price),
        shares=shares,
        pnl=float(pnl),
        r_multiple=float(r_multiple),
        mfe_r=float(mfe_r),
        mae_r=float(mae_r),
        max_favorable_move=float(max_favorable),
        max_adverse_move=float(max_adverse),
        exit_reason=exit_reason,
        reason=sig.reason,
    )
