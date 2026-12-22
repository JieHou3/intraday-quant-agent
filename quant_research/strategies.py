from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SetupSignal:
    symbol: str
    strategy: str
    side: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry_price: float
    stop_price: float
    target_price: float
    reason: str


def _make_signal(
    symbol: str,
    strategy: str,
    side: str,
    df: pd.DataFrame,
    i: int,
    stop: float,
    target_r: float,
    reason: str,
) -> SetupSignal | None:
    if i + 1 >= len(df):
        return None
    entry = float(df["open"].iloc[i + 1])
    if side == "LONG":
        risk = entry - stop
        target = entry + target_r * risk
    else:
        risk = stop - entry
        target = entry - target_r * risk
    if risk <= 0:
        return None
    return SetupSignal(
        symbol=symbol,
        strategy=strategy,
        side=side,
        signal_time=df.index[i],
        entry_time=df.index[i + 1],
        entry_price=entry,
        stop_price=float(stop),
        target_price=float(target),
        reason=reason,
    )


def opening_range_breakout(
    symbol: str,
    df: pd.DataFrame,
    target_r: float = 1.5,
    min_rvol: float = 1.1,
) -> list[SetupSignal]:
    signals: list[SetupSignal] = []
    for i in range(1, len(df) - 1):
        row = df.iloc[i]
        if row["rth_bar_in_session"] < 5:
            continue
        if row["close"] > row["opening_range_high"] and row["above_vwap"] and row["rvol_20"] >= min_rvol:
            stop = min(row["opening_range_high"], row["low"] - 0.1 * row["atr_14"])
            sig = _make_signal(symbol, "ORB", "LONG", df, i, stop, target_r, "OR high breakout above VWAP")
            if sig:
                signals.append(sig)
        if row["close"] < row["opening_range_low"] and row["below_vwap"] and row["rvol_20"] >= min_rvol:
            stop = max(row["opening_range_low"], row["high"] + 0.1 * row["atr_14"])
            sig = _make_signal(symbol, "ORB", "SHORT", df, i, stop, target_r, "OR low breakdown below VWAP")
            if sig:
                signals.append(sig)
    return signals


def vwap_reclaim(
    symbol: str,
    df: pd.DataFrame,
    target_r: float = 1.5,
    lookback: int = 4,
    min_rvol: float = 1.0,
) -> list[SetupSignal]:
    signals: list[SetupSignal] = []
    for i in range(lookback, len(df) - 1):
        row = df.iloc[i]
        prev = df.iloc[i - lookback : i]
        if row["is_rth"] and row["rth_bar_in_session"] < 4:
            continue
        was_below = bool((prev["close"] < prev["vwap"]).all())
        was_above = bool((prev["close"] > prev["vwap"]).all())
        if was_below and row["close"] > row["vwap"] and row["rvol_20"] >= min_rvol:
            stop = min(row["low"], prev["low"].min()) - 0.1 * row["atr_14"]
            sig = _make_signal(symbol, "VWAP_RECLAIM", "LONG", df, i, stop, target_r, "VWAP reclaim after below-VWAP run")
            if sig:
                signals.append(sig)
        if was_above and row["close"] < row["vwap"] and row["rvol_20"] >= min_rvol:
            stop = max(row["high"], prev["high"].max()) + 0.1 * row["atr_14"]
            sig = _make_signal(symbol, "VWAP_REJECT", "SHORT", df, i, stop, target_r, "VWAP rejection after above-VWAP run")
            if sig:
                signals.append(sig)
    return signals


def liquidity_sweep(
    symbol: str,
    df: pd.DataFrame,
    target_r: float = 1.5,
    min_rvol: float = 1.0,
) -> list[SetupSignal]:
    signals: list[SetupSignal] = []
    for i in range(1, len(df) - 1):
        row = df.iloc[i]
        if row["is_rth"] and row["rth_bar_in_session"] < 3 or row["rvol_20"] < min_rvol:
            continue
        if (row["sweep_prev_day_low_reclaim"] or row["sweep_premarket_low_reclaim"]) and not row["below_opening_range"]:
            stop = row["low"] - 0.1 * row["atr_14"]
            sig = _make_signal(symbol, "LIQUIDITY_SWEEP", "LONG", df, i, stop, target_r, "Previous-day low sweep and reclaim")
            if sig:
                signals.append(sig)
        if (row["sweep_prev_day_high_reject"] or row["sweep_premarket_high_reject"]) and not row["above_opening_range"]:
            stop = row["high"] + 0.1 * row["atr_14"]
            sig = _make_signal(symbol, "LIQUIDITY_SWEEP", "SHORT", df, i, stop, target_r, "Previous-day high sweep and rejection")
            if sig:
                signals.append(sig)
    return signals


def opening_range_retest(symbol: str, df: pd.DataFrame, target_r: float = 1.3, min_rvol: float = 0.9) -> list[SetupSignal]:
    """Trade the first pullback after a clean opening-range break, instead of chasing the break."""

    signals: list[SetupSignal] = []
    for i in range(8, len(df) - 1):
        row = df.iloc[i]
        prev = df.iloc[max(0, i - 5) : i]
        if row["rvol_20"] < min_rvol:
            continue
        broke_up = bool((prev["close"] > prev["opening_range_high"]).any())
        broke_down = bool((prev["close"] < prev["opening_range_low"]).any())
        near_or_high = abs(row["low"] - row["opening_range_high"]) <= 0.35 * row["atr_14"]
        near_or_low = abs(row["high"] - row["opening_range_low"]) <= 0.35 * row["atr_14"]
        if broke_up and near_or_high and row["close"] > row["opening_range_high"] and row["above_vwap"]:
            stop = min(row["low"], row["opening_range_high"] - 0.15 * row["atr_14"])
            sig = _make_signal(symbol, "OR_RETEST", "LONG", df, i, stop, target_r, "Opening range breakout retest held")
            if sig:
                signals.append(sig)
        if broke_down and near_or_low and row["close"] < row["opening_range_low"] and row["below_vwap"]:
            stop = max(row["high"], row["opening_range_low"] + 0.15 * row["atr_14"])
            sig = _make_signal(symbol, "OR_RETEST", "SHORT", df, i, stop, target_r, "Opening range breakdown retest held")
            if sig:
                signals.append(sig)
    return signals


def trend_pullback(symbol: str, df: pd.DataFrame, target_r: float = 1.5, min_rvol: float = 0.8) -> list[SetupSignal]:
    """Continuation after a VWAP/EMA pullback in an intraday trend."""

    signals: list[SetupSignal] = []
    for i in range(10, len(df) - 1):
        row = df.iloc[i]
        prev = df.iloc[i - 5 : i]
        if row["is_rth"] and row["rth_bar_in_session"] < 8 or row["rvol_20"] < min_rvol:
            continue
        pulled_to_vwap = abs(row["low"] - row["vwap"]) <= 0.35 * row["atr_14"]
        pulled_to_ema = abs(row["low"] - row["ema_9"]) <= 0.35 * row["atr_14"]
        if row["above_vwap"] and row["above_ema_stack"] and row["trend_up_5"] and (pulled_to_vwap or pulled_to_ema):
            if row["close"] > row["open"] and prev["close"].iloc[-1] <= prev["close"].max():
                stop = min(row["low"], prev["low"].min()) - 0.1 * row["atr_14"]
                sig = _make_signal(symbol, "TREND_PULLBACK", "LONG", df, i, stop, target_r, "Trend pullback held VWAP/EMA")
                if sig:
                    signals.append(sig)
        pulled_to_vwap_short = abs(row["high"] - row["vwap"]) <= 0.35 * row["atr_14"]
        pulled_to_ema_short = abs(row["high"] - row["ema_9"]) <= 0.35 * row["atr_14"]
        if row["below_vwap"] and row["below_ema_stack"] and row["trend_down_5"] and (pulled_to_vwap_short or pulled_to_ema_short):
            if row["close"] < row["open"] and prev["close"].iloc[-1] >= prev["close"].min():
                stop = max(row["high"], prev["high"].max()) + 0.1 * row["atr_14"]
                sig = _make_signal(symbol, "TREND_PULLBACK", "SHORT", df, i, stop, target_r, "Trend pullback rejected VWAP/EMA")
                if sig:
                    signals.append(sig)
    return signals


def opening_drive_failure(symbol: str, df: pd.DataFrame, target_r: float = 1.2, min_rvol: float = 1.0) -> list[SetupSignal]:
    """Fade early opening-drive failures after price loses VWAP/opening range."""

    signals: list[SetupSignal] = []
    for i in range(7, len(df) - 1):
        row = df.iloc[i]
        prev = df.iloc[max(0, i - 4) : i]
        if not row["is_rth"] or row["rth_bar_in_session"] > 28 or row["rvol_20"] < min_rvol:
            continue
        had_up_drive = bool(prev["opening_drive_up"].any())
        had_down_drive = bool(prev["opening_drive_down"].any())
        if had_up_drive and row["close"] < row["opening_range_high"] and row["close"] < row["vwap"]:
            stop = max(row["high"], prev["high"].max()) + 0.1 * row["atr_14"]
            sig = _make_signal(symbol, "OPENING_DRIVE_FAILURE", "SHORT", df, i, stop, target_r, "Opening drive up failed back below OR/VWAP")
            if sig:
                signals.append(sig)
        if had_down_drive and row["close"] > row["opening_range_low"] and row["close"] > row["vwap"]:
            stop = min(row["low"], prev["low"].min()) - 0.1 * row["atr_14"]
            sig = _make_signal(symbol, "OPENING_DRIVE_FAILURE", "LONG", df, i, stop, target_r, "Opening drive down failed back above OR/VWAP")
            if sig:
                signals.append(sig)
    return signals


def session_extreme_sweep(symbol: str, df: pd.DataFrame, target_r: float = 1.1, min_rvol: float = 1.0) -> list[SetupSignal]:
    """Reversal after sweeping the current session high/low outside the first few bars."""

    signals: list[SetupSignal] = []
    for i in range(8, len(df) - 1):
        row = df.iloc[i]
        if row["rvol_20"] < min_rvol or row["bar_range_atr"] < 0.5:
            continue
        if row["sweep_session_low_reclaim"] and row["close"] > row["open"] and row["dist_vwap_atr"] > -1.2:
            stop = row["low"] - 0.1 * row["atr_14"]
            sig = _make_signal(symbol, "SESSION_SWEEP", "LONG", df, i, stop, target_r, "Session low sweep and reclaim")
            if sig:
                signals.append(sig)
        if row["sweep_session_high_reject"] and row["close"] < row["open"] and row["dist_vwap_atr"] < 1.2:
            stop = row["high"] + 0.1 * row["atr_14"]
            sig = _make_signal(symbol, "SESSION_SWEEP", "SHORT", df, i, stop, target_r, "Session high sweep and rejection")
            if sig:
                signals.append(sig)
    return signals


def generate_all_signals(
    symbol: str,
    df: pd.DataFrame,
    target_r: float = 1.5,
    vwap_lookback: int = 4,
    min_rvol: float = 1.0,
) -> list[SetupSignal]:
    signals = []
    signals.extend(opening_range_breakout(symbol, df, target_r=target_r, min_rvol=max(1.0, min_rvol)))
    signals.extend(vwap_reclaim(symbol, df, target_r=target_r, lookback=vwap_lookback, min_rvol=min_rvol))
    signals.extend(liquidity_sweep(symbol, df, target_r=target_r, min_rvol=min_rvol))
    signals.extend(opening_range_retest(symbol, df, target_r=target_r, min_rvol=min_rvol))
    signals.extend(trend_pullback(symbol, df, target_r=target_r, min_rvol=min_rvol))
    signals.extend(opening_drive_failure(symbol, df, target_r=target_r, min_rvol=max(1.0, min_rvol)))
    signals.extend(session_extreme_sweep(symbol, df, target_r=target_r, min_rvol=min_rvol))
    return sorted(signals, key=lambda s: s.entry_time)
