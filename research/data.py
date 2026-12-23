"""T1: Market clock, session calendar, left-closed bar aggregation, and data audit.

All timestamps are stored internally as tz-aware UTC. Session dates and trading-hour
boundaries are derived strictly in America/New_York time.
No forward-filling of missing bars is performed.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")

# Official NYSE/Nasdaq 13:00 ET early-close sessions (2023-2026)
EARLY_CLOSE_DATES: frozenset[str] = frozenset({
    "2023-07-03",
    "2023-11-24",
    "2024-07-03",
    "2024-11-29",
    "2024-12-24",
    "2025-07-03",
    "2025-11-28",
    "2025-12-24",
    "2026-11-27",
    "2026-12-24",
})

REQUIRED_COLS = ("open", "high", "low", "close", "volume")
MAX_ALLOWED_DATE = "2026-05-22"  # Sealed-window boundary guardrail for dev research


@dataclass(frozen=True)
class SessionInfo:
    session: str
    open_utc: pd.Timestamp
    close_utc: pd.Timestamp
    is_early_close: bool
    expected_1m_slots: int
    expected_3m_slots: int
    expected_15m_slots: int
    expected_60m_full_slots: int


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def session_close_minute_et(session_str: str) -> int:
    """Return RTH close minute-of-day in ET (780 for 13:00, 960 for 16:00)."""
    return 13 * 60 if session_str in EARLY_CLOSE_DATES else 16 * 60


def get_session_info(session_str: str) -> SessionInfo:
    """Build exact UTC open/close boundaries for a NY trading session date."""
    d = pd.Timestamp(session_str).date()
    open_et = pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=9, minute=30, tz=NY_TZ)
    is_early = session_str in EARLY_CLOSE_DATES
    close_hour = 13 if is_early else 16
    close_et = pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=close_hour, minute=0, tz=NY_TZ)
    open_utc = open_et.tz_convert("UTC")
    close_utc = close_et.tz_convert("UTC")
    mins = int((close_utc - open_utc).total_seconds() // 60)
    return SessionInfo(
        session=session_str,
        open_utc=open_utc,
        close_utc=close_utc,
        is_early_close=is_early,
        expected_1m_slots=mins,
        expected_3m_slots=mins // 3,
        expected_15m_slots=mins // 15,
        expected_60m_full_slots=mins // 60,
    )


def load_1m_csv(
    path: str | Path,
    *,
    feed_label: str = "sip",
    max_date: str | None = MAX_ALLOWED_DATE,
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """Load raw 1-minute OHLCV CSV into tz-aware UTC DataFrame indexed by bar start time.

    Rejects duplicate timestamps, sorts chronologically, preserves raw OHLCV values,
    and enforces max_date guardrail in America/New_York session date.
    """
    p = Path(path)
    df = pd.read_csv(p)
    col_map = {c.lower().strip(): c for c in df.columns}
    if timestamp_col.lower() not in col_map:
        raise ValueError(f"{p}: missing timestamp column '{timestamp_col}'")
    ts_name = col_map[timestamp_col.lower()]
    ts = pd.to_datetime(df[ts_name], utc=True, errors="raise")
    out = pd.DataFrame(index=ts)
    out.index.name = "timestamp"
    for col in REQUIRED_COLS:
        if col not in col_map:
            raise ValueError(f"{p}: missing OHLCV column '{col}'")
        out[col] = df[col_map[col]].astype(float).to_numpy()
    out = out.sort_index()
    if out.index.duplicated().any():
        dup_n = int(out.index.duplicated().sum())
        raise ValueError(f"{p}: detected {dup_n} duplicate timestamps")
    if max_date is not None:
        et_dates = out.index.tz_convert(NY_TZ).strftime("%Y-%m-%d")
        out = out.loc[et_dates <= max_date].copy()
    out.attrs["feed_label"] = feed_label
    out.attrs["source_path"] = str(p)
    return out


def filter_rth_1m(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Filter 1m UTC-indexed bars strictly to RTH [09:30, close) in America/New_York.

    Automatically respects early-close 13:00 ET half-days.
    Adds columns: 'session' (str YYYY-MM-DD), 'minute_of_day' (int), 'slot_1m' (int),
    'bar_end' (UTC Timestamp), 'session_close_utc' (UTC Timestamp), 'is_early_close' (bool).
    """
    if df_1m.index.tz is None:
        raise ValueError("df_1m index must be timezone-aware UTC")
    idx_utc = df_1m.index.tz_convert("UTC")
    idx_et = idx_utc.tz_convert(NY_TZ)
    sessions = pd.Series(idx_et.strftime("%Y-%m-%d"), index=idx_utc)
    mod = idx_et.hour * 60 + idx_et.minute
    close_mod = sessions.map(session_close_minute_et).to_numpy()
    mask = (mod >= 9 * 60 + 30) & (mod < close_mod)
    out = df_1m.copy()
    out.index = idx_utc
    out = out.loc[mask].copy()
    et_f = out.index.tz_convert(NY_TZ)
    sess_f = et_f.strftime("%Y-%m-%d")
    out["session"] = sess_f
    out["minute_of_day"] = (et_f.hour * 60 + et_f.minute).astype(np.int32)
    out["slot_1m"] = (out["minute_of_day"] - 570).astype(np.int32)
    out["bar_end"] = out.index + pd.Timedelta(minutes=1)
    # Compute session close UTC vectorized per unique session
    unique_sessions = pd.unique(sess_f)
    close_map = {s: get_session_info(s).close_utc for s in unique_sessions}
    early_map = {s: (s in EARLY_CLOSE_DATES) for s in unique_sessions}
    out["session_close_utc"] = out["session"].map(close_map)
    out["is_early_close"] = out["session"].map(early_map).astype(bool)
    return out


def aggregate_session_bars(
    rth_1m: pd.DataFrame,
    minutes: int,
    *,
    require_complete: bool = False,
) -> pd.DataFrame:
    """Session-anchored, left-closed, left-labeled OHLCV aggregation from RTH 1m bars.

    Slot k spans [09:30 + k*minutes, 09:30 + (k+1)*minutes) in ET.
    For minutes=60, tail 30-min intervals ([15:30, 16:00) or [12:30, 13:00)) are marked
    is_stub=True and excluded from complete 60m structure.
    Missing 1m sub-bars are NEVER forward-filled; bars with n_1m < expected_n get is_complete=False.
    """
    if minutes not in (3, 15, 60):
        raise ValueError(f"Unsupported aggregation minutes: {minutes}")
    if rth_1m.empty:
        return pd.DataFrame(
            columns=["session", "slot_idx", "open", "high", "low", "close", "volume",
                     "n_1m", "expected_n", "is_complete", "is_stub", "bar_end",
                     "minute_of_day", "session_close_utc", "is_early_close"]
        )

    df = rth_1m.copy()
    if "session" not in df.columns or "slot_1m" not in df.columns:
        df = filter_rth_1m(df)

    df["slot_idx"] = (df["slot_1m"] // minutes).astype(np.int32)
    # Use the first 1m bar's aligned slot start time (not raw min if minute 0 missing)
    df["slot_offset_min"] = df["slot_idx"] * minutes

    grouped = df.groupby(["session", "slot_idx"], sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        n_1m=("open", "count"),
        min_slot_1m=("slot_1m", "min"),
        max_slot_1m=("slot_1m", "max"),
        is_early_close=("is_early_close", "first"),
        session_close_utc=("session_close_utc", "first"),
        slot_offset_min=("slot_offset_min", "first"),
    ).reset_index()

    # Exact slot start timestamp in UTC (handles missing first 1m sub-bar correctly!)
    unique_sessions = pd.unique(grouped["session"])
    open_map = {s: get_session_info(s).open_utc for s in unique_sessions}
    slot_open_utc = grouped["session"].map(open_map)
    start_utc = slot_open_utc + pd.to_timedelta(grouped["slot_offset_min"], unit="m")

    close_mod = np.where(grouped["is_early_close"].to_numpy(), 13 * 60, 16 * 60)
    slot_start_mod = 570 + grouped["slot_offset_min"].to_numpy()
    expected_n = np.minimum(minutes, close_mod - slot_start_mod)
    is_stub = expected_n < minutes
    is_complete = (grouped["n_1m"].to_numpy() == expected_n) & (~is_stub)

    grouped["expected_n"] = expected_n.astype(np.int32)
    grouped["is_stub"] = is_stub.astype(bool)
    grouped["is_complete"] = is_complete.astype(bool)
    grouped["minute_of_day"] = slot_start_mod.astype(np.int32)
    grouped["bar_end"] = start_utc + pd.to_timedelta(expected_n, unit="m")
    grouped["timestamp"] = start_utc

    grouped = grouped.drop(columns=["min_slot_1m", "max_slot_1m", "slot_offset_min"])
    grouped = grouped.set_index("timestamp").sort_index()
    grouped.index.name = "timestamp"

    if require_complete:
        grouped = grouped.loc[grouped["is_complete"]].copy()
    return grouped


def audit_symbol_csv(
    path: str | Path,
    symbol: str,
    feed_label: str = "sip",
    split_jump_threshold: float = 0.25,
) -> tuple[dict, pd.DataFrame]:
    """Read-only data integrity & corporate-action scan on a 1m OHLCV CSV."""
    p = Path(path)
    raw_df = load_1m_csv(p, feed_label=feed_label, max_date=None)
    sha = sha256_file(p)
    et_dates_all = raw_df.index.tz_convert(NY_TZ).strftime("%Y-%m-%d")
    after_boundary = int((et_dates_all > MAX_ALLOWED_DATE).sum())

    rth = filter_rth_1m(raw_df)
    nan_rows = int(raw_df[list(REQUIRED_COLS)].isna().any(axis=1).sum())
    neg_vol = int((raw_df["volume"] < 0).sum())
    ohlc_bad = int(
        (
            (raw_df["high"] < raw_df[["open", "low", "close"]].max(axis=1) - 1e-9)
            | (raw_df["low"] > raw_df[["open", "close"]].min(axis=1) + 1e-9)
        ).sum()
    )
    non_monotonic = not raw_df.index.is_monotonic_increasing

    # Session completeness
    sess_agg = rth.groupby("session").agg(
        n_1m=("open", "count"),
        open_px=("open", "first"),
        close_px=("close", "last"),
        is_early=("is_early_close", "first"),
        session_close_utc=("session_close_utc", "first"),
        last_1m_utc=("bar_end", "max"),
    ).reset_index()
    sess_agg["expected_1m"] = np.where(sess_agg["is_early"], 210, 390)
    sess_agg["missing_1m"] = sess_agg["expected_1m"] - sess_agg["n_1m"]
    sess_agg["missing_final_10m"] = sess_agg["last_1m_utc"] < (
        sess_agg["session_close_utc"] - pd.Timedelta(minutes=10)
    )
    # Count overnight close-to-open jumps (split / corporate action indicator)
    sess_agg["prev_close"] = sess_agg["close_px"].shift(1)
    sess_agg["overnight_ret"] = sess_agg["open_px"] / sess_agg["prev_close"] - 1.0
    jumps = sess_agg.loc[sess_agg["overnight_ret"].abs() > split_jump_threshold].copy()

    # Check if raw file had post-13:00 bars on official early-close sessions
    et_all = raw_df.index.tz_convert(NY_TZ)
    mod_all = et_all.hour * 60 + et_all.minute
    early_post13 = int(
        (np.isin(et_dates_all, list(EARLY_CLOSE_DATES)) & (mod_all >= 13 * 60) & (mod_all < 16 * 60)).sum()
    )

    summary = {
        "symbol": symbol,
        "feed_label": feed_label,
        "path": str(p.name),
        "sha256": sha,
        "rows_total": int(len(raw_df)),
        "rows_rth": int(len(rth)),
        "sessions": int(len(sess_agg)),
        "first_session": str(sess_agg["session"].iloc[0]) if not sess_agg.empty else "",
        "last_session": str(sess_agg["session"].iloc[-1]) if not sess_agg.empty else "",
        "rows_after_2026_05_22": after_boundary,
        "duplicate_ts": 0,  # load_1m_csv raises if >0
        "non_monotonic": bool(non_monotonic),
        "nan_rows": nan_rows,
        "neg_vol_rows": neg_vol,
        "ohlc_envelope_bad": ohlc_bad,
        "full_sessions_100pct": int((sess_agg["missing_1m"] == 0).sum()),
        "incomplete_sessions": int((sess_agg["missing_1m"] > 0).sum()),
        "total_missing_1m_slots": int(sess_agg["missing_1m"].sum()),
        "max_missing_1m_in_session": int(sess_agg["missing_1m"].max()) if not sess_agg.empty else 0,
        "sessions_missing_final_10m": int(sess_agg["missing_final_10m"].sum()),
        "early_close_sessions_present": int(sess_agg["is_early"].sum()),
        "raw_early_close_post13_bars": early_post13,
        "overnight_jumps_gt_25pct": int(len(jumps)),
        "jump_details": "; ".join(
            f"{r.session}:{r.overnight_ret:+.1%}" for r in jumps.itertuples()
        ) if not jumps.empty else "none",
    }
    return summary, sess_agg


def build_data_bundle(
    df_1m: pd.DataFrame,
    *,
    symbol: str,
    feed_label: str = "sip",
) -> dict[str, pd.DataFrame]:
    """Build aligned RTH 1m, 3m, 15m, and 60m bars from a loaded UTC 1m DataFrame."""
    rth_1m = filter_rth_1m(df_1m)
    bars_3m = aggregate_session_bars(rth_1m, 3, require_complete=False)
    bars_15m = aggregate_session_bars(rth_1m, 15, require_complete=False)
    bars_60m = aggregate_session_bars(rth_1m, 60, require_complete=False)
    return {
        "symbol": symbol,
        "feed_label": feed_label,
        "rth_1m": rth_1m,
        "bars_3m": bars_3m,
        "bars_15m": bars_15m,
        "bars_60m": bars_60m,
    }
