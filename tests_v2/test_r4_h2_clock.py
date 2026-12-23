"""Unit tests for Route A (R3-H2-clock) 15m boundary entry control."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.data import filter_rth_1m, get_session_info
from research.engine import CostSpec, EngineConfig
from research.r4_h2_clock import run_b1_h2_clock_simulation


def _make_flat_1m(sess: str, price: float = 100.0) -> pd.DataFrame:
    sinfo = get_session_info(sess)
    ts = pd.date_range(sinfo.open_utc, periods=sinfo.expected_1m_slots, freq="1min", tz="UTC")
    return filter_rth_1m(pd.DataFrame({
        "open": price, "high": price + 0.1, "low": price - 0.1, "close": price, "volume": 1000.0
    }, index=ts))


def test_h2_clock_0942_closes_only_0945_opens_and_cash_conserved():
    rth = _make_flat_1m("2024-01-03", price=100.0)
    sinfo = get_session_info("2024-01-03")
    # Build 3m bar_end timestamps:
    # 09:33 (non-15m), 09:42 (non-15m), 09:45 (15m!), 09:57 (non-15m), 10:00 (15m!)
    b_ends = [
        sinfo.open_utc + pd.Timedelta(minutes=3),   # 09:33
        sinfo.open_utc + pd.Timedelta(minutes=12),  # 09:42
        sinfo.open_utc + pd.Timedelta(minutes=15),  # 09:45
        sinfo.open_utc + pd.Timedelta(minutes=27),  # 09:57
        sinfo.open_utc + pd.Timedelta(minutes=30),  # 10:00
    ]
    # 1. Start LONG only allowed at 09:45 (NOT 09:33!)
    # 2. At 09:57 (non-15m) signal flips SHORT -> MUST close LONG (REVERSE_EXIT) to flat, NOT open SHORT!
    # 3. At 10:00 (15m) signal still SHORT -> opens SHORT at 10:01!
    dec = pd.DataFrame({
        "session": ["2024-01-03"] * 5,
        "bar_end": b_ends,
        "intent_side": [1, 1, 1, -1, -1],
        "init_stop": [99.0, 99.0, 99.0, 101.0, 101.0],
        "trail_stop_long": [99.0, 99.2, 99.3, np.nan, np.nan],
        "trail_stop_short": [np.nan, np.nan, np.nan, 101.0, 100.8],
        "reason": ["L", "L", "L", "S", "S"],
        "conflict": [False] * 5,
    })
    cfg = EngineConfig(cost=CostSpec(mode="bps", one_way_bps=3.0), processing_delay_sec=1.0)
    res = run_b1_h2_clock_simulation(rth, dec, cfg, enforce_15m_entry=True)
    assert res.cash_conserved is True
    assert len(res.trades) == 2

    t0, t1 = res.trades.iloc[0], res.trades.iloc[1]
    assert t0["side"] == "LONG"
    assert pd.Timestamp(t0["entry_time"]).tz_convert("America/New_York").strftime("%H:%M") == "09:46"
    assert pd.Timestamp(t0["exit_time"]).tz_convert("America/New_York").strftime("%H:%M") == "09:58"
    assert t0["exit_reason"] == "REVERSE_EXIT"

    assert t1["side"] == "SHORT"
    assert pd.Timestamp(t1["entry_time"]).tz_convert("America/New_York").strftime("%H:%M") == "10:01"
    assert t1["exit_reason"] == "EOD_FLATTEN"

    # Verify rejection codes
    cands = res.candidates
    assert cands.iloc[0]["reject_code"] == "NON_15M_BOUNDARY"
    assert cands.iloc[3]["reject_code"] == "REVERSE_EXIT_ONLY_NON_15M"
    assert cands.iloc[4]["status"] == "FILLED"


def test_h2_clock_non_boundary_stop_ratchet_and_early_close():
    # Early close 2024-07-03 (13:00 ET, flatten 12:50 ET)
    rth = _make_flat_1m("2024-07-03", price=100.0)
    sinfo = get_session_info("2024-07-03")
    # Enter LONG at 09:45 (fill 09:46); at 09:48 (non-15m) tighten stop to 99.95; at 09:55 drop low to 99.80 -> stopped!
    ts_drop = sinfo.open_utc + pd.Timedelta(minutes=25)  # 09:55 ET
    rth.loc[ts_drop, "low"] = 99.80
    dec = pd.DataFrame({
        "session": ["2024-07-03", "2024-07-03"],
        "bar_end": [sinfo.open_utc + pd.Timedelta(minutes=15), sinfo.open_utc + pd.Timedelta(minutes=18)],
        "intent_side": [1, 1],
        "init_stop": [99.0, 99.0],
        "trail_stop_long": [99.0, 99.95],
        "trail_stop_short": [np.nan, np.nan],
        "reason": ["L", "L"],
        "conflict": [False, False],
    })
    res = run_b1_h2_clock_simulation(rth, dec, EngineConfig(), enforce_15m_entry=True)
    assert res.cash_conserved is True
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["exit_reason"] == "STOP"
    assert res.trades.iloc[0]["exit_price"] == pytest.approx(99.95)
