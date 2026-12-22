from __future__ import annotations

import numpy as np
import pandas as pd


def _session_key(index: pd.DatetimeIndex) -> pd.Series:
    if index.tz is None:
        index = index.tz_localize("UTC")
    et = index.tz_convert("America/New_York")
    return pd.Series(et.date, index=index)


def add_price_action_features(df: pd.DataFrame, opening_range_minutes: int = 15) -> pd.DataFrame:
    """Create structured price-action features from intraday OHLCV bars."""

    out = df.copy()
    out = out.sort_index()
    session = _session_key(out.index)
    out["session"] = session.astype(str)
    et_index = out.index.tz_convert("America/New_York") if out.index.tz is not None else out.index.tz_localize("UTC").tz_convert("America/New_York")
    minute_of_day = et_index.hour * 60 + et_index.minute
    out["minute_of_day"] = minute_of_day
    out["session_phase"] = "rth"
    out.loc[minute_of_day < 9 * 60 + 30, "session_phase"] = "premarket"
    out.loc[minute_of_day >= 16 * 60, "session_phase"] = "afterhours"
    out["is_premarket"] = out["session_phase"] == "premarket"
    out["is_rth"] = out["session_phase"] == "rth"
    out["is_afterhours"] = out["session_phase"] == "afterhours"

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.groupby(session).rolling(14, min_periods=5).mean().reset_index(level=0, drop=True)

    typical = (out["high"] + out["low"] + out["close"]) / 3.0
    pv = typical * out["volume"]
    out["vwap"] = pv.groupby(session).cumsum() / out["volume"].groupby(session).cumsum().replace(0, np.nan)
    out["dist_vwap_atr"] = (out["close"] - out["vwap"]) / out["atr_14"]

    out["rvol_20"] = out["volume"] / out["volume"].rolling(20, min_periods=5).mean()
    out["bar_range_atr"] = (out["high"] - out["low"]) / out["atr_14"]
    out["ema_9"] = out["close"].ewm(span=9, adjust=False).mean()
    out["ema_20"] = out["close"].ewm(span=20, adjust=False).mean()
    out["ema_9_slope"] = out["ema_9"].diff(3) / out["atr_14"]

    daily = out.groupby(session).agg(day_high=("high", "max"), day_low=("low", "min"), day_close=("close", "last"))
    daily["prev_day_high"] = daily["day_high"].shift(1)
    daily["prev_day_low"] = daily["day_low"].shift(1)
    daily["prev_day_close"] = daily["day_close"].shift(1)
    out = out.join(daily[["prev_day_high", "prev_day_low", "prev_day_close"]], on="session")

    bars_per_or = max(1, opening_range_minutes // infer_bar_minutes(out.index))
    out["bar_in_session"] = out.groupby(session).cumcount()
    rth_counter = out["is_rth"].groupby(session).cumsum() - 1
    out["rth_bar_in_session"] = rth_counter.where(out["is_rth"], -1).astype(int)
    out["session_open"] = out.groupby(session)["open"].transform("first")
    rth_open = out[out["is_rth"]].groupby(session)["open"].first().rename("rth_open")
    out = out.join(rth_open, on="session")
    out["rth_open"] = out["rth_open"].fillna(out["session_open"])
    out["dist_open_atr"] = (out["close"] - out["session_open"]) / out["atr_14"]
    out["dist_rth_open_atr"] = (out["close"] - out["rth_open"]) / out["atr_14"]
    out["session_high_so_far"] = out.groupby(session)["high"].cummax()
    out["session_low_so_far"] = out.groupby(session)["low"].cummin()
    premarket = out[out["is_premarket"]].groupby(session).agg(
        premarket_high=("high", "max"),
        premarket_low=("low", "min"),
    )
    out = out.join(premarket, on="session")
    opening = out[(out["is_rth"]) & (out["rth_bar_in_session"] >= 0) & (out["rth_bar_in_session"] < bars_per_or)].groupby(session).agg(
        opening_range_high=("high", "max"),
        opening_range_low=("low", "min"),
    )
    out = out.join(opening, on="session")
    out["opening_range_high"] = out["opening_range_high"].fillna(out["session_high_so_far"])
    out["opening_range_low"] = out["opening_range_low"].fillna(out["session_low_so_far"])

    rolling_high = out["high"].groupby(session).rolling(5, min_periods=2).max().reset_index(level=0, drop=True).shift(1)
    rolling_low = out["low"].groupby(session).rolling(5, min_periods=2).min().reset_index(level=0, drop=True).shift(1)
    out["break_prev_5_high"] = out["close"] > rolling_high
    out["break_prev_5_low"] = out["close"] < rolling_low

    out["above_vwap"] = out["close"] > out["vwap"]
    out["below_vwap"] = out["close"] < out["vwap"]
    out["above_ema_stack"] = (out["close"] > out["ema_9"]) & (out["ema_9"] > out["ema_20"])
    out["below_ema_stack"] = (out["close"] < out["ema_9"]) & (out["ema_9"] < out["ema_20"])
    out["above_opening_range"] = out["close"] > out["opening_range_high"]
    out["below_opening_range"] = out["close"] < out["opening_range_low"]

    out["sweep_prev_day_low_reclaim"] = (out["low"] < out["prev_day_low"]) & (out["close"] > out["prev_day_low"])
    out["sweep_prev_day_high_reject"] = (out["high"] > out["prev_day_high"]) & (out["close"] < out["prev_day_high"])
    out["sweep_premarket_low_reclaim"] = (out["low"] < out["premarket_low"]) & (out["close"] > out["premarket_low"])
    out["sweep_premarket_high_reject"] = (out["high"] > out["premarket_high"]) & (out["close"] < out["premarket_high"])
    prev_session_high = out["session_high_so_far"].groupby(session).shift(1)
    prev_session_low = out["session_low_so_far"].groupby(session).shift(1)
    out["sweep_session_low_reclaim"] = (out["low"] < prev_session_low) & (out["close"] > prev_session_low)
    out["sweep_session_high_reject"] = (out["high"] > prev_session_high) & (out["close"] < prev_session_high)

    out["trend_up_5"] = (
        out["close"].groupby(session).rolling(5, min_periods=5).apply(lambda x: float(x.iloc[-1] > x.iloc[0]), raw=False).reset_index(level=0, drop=True)
        == 1.0
    )
    out["trend_down_5"] = (
        out["close"].groupby(session).rolling(5, min_periods=5).apply(lambda x: float(x.iloc[-1] < x.iloc[0]), raw=False).reset_index(level=0, drop=True)
        == 1.0
    )
    out["opening_drive_up"] = (out["rth_bar_in_session"].between(bars_per_or, bars_per_or + 3)) & (out["close"] > out["opening_range_high"]) & out["above_vwap"]
    out["opening_drive_down"] = (out["rth_bar_in_session"].between(bars_per_or, bars_per_or + 3)) & (out["close"] < out["opening_range_low"]) & out["below_vwap"]

    body = (out["close"] - out["open"]).abs()
    out["compression_5"] = (
        (out["high"] - out["low"]).groupby(session).rolling(5, min_periods=5).mean().reset_index(level=0, drop=True)
        < 0.75 * out["atr_14"]
    )
    out["wide_body"] = body > 0.6 * (out["high"] - out["low"])
    return out


def infer_bar_minutes(index: pd.DatetimeIndex) -> int:
    if len(index) < 3:
        return 3
    delta = index.to_series().diff().dropna().median()
    minutes = int(round(delta.total_seconds() / 60))
    return max(1, minutes)
