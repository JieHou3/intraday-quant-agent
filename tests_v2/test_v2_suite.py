"""V2.0 Automated Causality, Data, Execution, and Review Tests (D01-D03, F01-F04, S01-S07, A01-A06)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from research.data import aggregate_session_bars, filter_rth_1m
from research.engine import CostSpec, EngineConfig, run_simulation, size_position
from research.evaluation import compute_metrics
from research.features import build_features
from research.strategies import generate_decisions
from review import plan

NY = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent.parent


def _make_1m_session(
    session_str: str,
    *,
    n_mins: int = 390,
    start_price: float = 100.0,
    drift: float = 0.02,
    vol: float = 1000.0,
    drop_indices: set[int] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    d = pd.Timestamp(session_str).date()
    start_et = pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=9, minute=30, tz=NY)
    idx_utc = pd.date_range(start_et.tz_convert("UTC"), periods=n_mins, freq="1min", tz="UTC")
    rng = np.random.default_rng(seed)
    steps = drift + rng.normal(0, 0.15, n_mins)
    op = start_price + np.concatenate(([0.0], np.cumsum(steps[:-1])))
    cl = op + steps
    hi = np.maximum(op, cl) + np.abs(rng.normal(0.05, 0.04, n_mins))
    lo = np.minimum(op, cl) - np.abs(rng.normal(0.05, 0.04, n_mins))
    v = np.full(n_mins, vol)
    df = pd.DataFrame({"open": op, "high": hi, "low": lo, "close": cl, "volume": v}, index=idx_utc)
    df.index.name = "timestamp"
    if drop_indices:
        keep = [i for i in range(n_mins) if i not in drop_indices]
        df = df.iloc[keep]
    return df


def _make_decision(session_str: str, bar_end_et_str: str, side: int, init_stop: float,
                   t_long: float = np.nan, t_short: float = np.nan, reason: str = "TEST",
                   conflict: bool = False) -> dict:
    be = pd.Timestamp(f"{session_str} {bar_end_et_str}", tz=NY).tz_convert("UTC")
    return {
        "session": session_str,
        "bar_end": be,
        "intent_side": side,
        "init_stop": init_stop,
        "trail_stop_long": t_long,
        "trail_stop_short": t_short,
        "reason": reason,
        "conflict": conflict,
    }


# ---------------------------------------------------------------------------
# D01 - D03: Data, Clock, Aggregation
# ---------------------------------------------------------------------------
def test_d01_normal_session_slots():
    raw = _make_1m_session("2026-05-11", n_mins=390)
    rth = filter_rth_1m(raw)
    b3 = aggregate_session_bars(rth, 3)
    b15 = aggregate_session_bars(rth, 15)
    b60 = aggregate_session_bars(rth, 60)

    assert len(rth) == 390
    assert len(b3) == 130 and b3["is_complete"].all()
    assert len(b15) == 26 and b15["is_complete"].all()
    # 6 full 60m bars + 1 tail 30m stub ([15:30, 16:00))
    assert len(b60) == 7
    assert int((b60["is_complete"] & ~b60["is_stub"]).sum()) == 6
    assert bool(b60["is_stub"].iloc[-1]) is True
    assert bool(b60["is_complete"].iloc[-1]) is False
    # First 3m bar left-closed [09:30, 09:33), end=09:33
    assert b3.index[0].tz_convert(NY).strftime("%H:%M") == "09:30"
    assert b3["bar_end"].iloc[0].tz_convert(NY).strftime("%H:%M") == "09:33"
    assert np.isclose(b3["open"].iloc[0], rth["open"].iloc[0])
    assert np.isclose(b3["close"].iloc[0], rth["close"].iloc[2])


def test_d02_early_close_and_dst():
    # Early close: 2025-11-28 (EST, 13:00 close = 210 mins = 70 3m bars) + stray post-13:00 bar
    half = _make_1m_session("2025-11-28", n_mins=260)
    rth_h = filter_rth_1m(half)
    assert len(rth_h) == 210
    b3_h = aggregate_session_bars(rth_h, 3)
    assert len(b3_h) == 70 and b3_h["is_complete"].all()
    assert b3_h["bar_end"].iloc[-1].tz_convert(NY).strftime("%H:%M") == "13:00"
    # DST transition check: 2026-03-06 (EST UTC-5) vs 2026-03-09 (EDT UTC-4)
    est = _make_1m_session("2026-03-06", n_mins=390)
    edt = _make_1m_session("2026-03-09", n_mins=390)
    assert est.index[0].hour == 14 and est.index[0].minute == 30  # 09:30 EST = 14:30 UTC
    assert edt.index[0].hour == 13 and edt.index[0].minute == 30  # 09:30 EDT = 13:30 UTC


def test_d03_missing_minute_invalidates_3m_and_rewarms():
    # Drop minute 35 (inside 3m slot 11: [10:03, 10:06))
    raw = _make_1m_session("2026-05-11", n_mins=390, drop_indices={34})
    rth = filter_rth_1m(raw)
    b3 = aggregate_session_bars(rth, 3)
    assert bool(b3.loc[b3["slot_idx"] == 11, "is_complete"].iloc[0]) is False
    feat = build_features(rth)
    # Indicator at slot 11 and slot 12..40 must be NaN (re-warming after gap)
    s11 = feat.loc[feat["slot_idx"] == 11, "cont_atr30"].iloc[0]
    s20 = feat.loc[feat["slot_idx"] == 20, "cont_atr30"].iloc[0]
    assert np.isnan(s11) and np.isnan(s20)
    # Should recover 30 complete bars after slot 11 => slot 41 (12 + 29 = 41)
    assert np.isnan(feat.loc[feat["slot_idx"] == 40, "cont_atr30"].iloc[0])
    assert np.isfinite(feat.loc[feat["slot_idx"] == 41, "cont_atr30"].iloc[0])


# ---------------------------------------------------------------------------
# F01 - F04: Causality & Feature Correctness
# ---------------------------------------------------------------------------
def test_f01_mutating_future_day_leaves_prefix_identical():
    d1 = _make_1m_session("2026-05-06", start_price=100.0, seed=1)
    d2 = _make_1m_session("2026-05-07", start_price=105.0, seed=2)
    d3_orig = _make_1m_session("2026-05-08", start_price=110.0, seed=3)
    d3_mut = d3_orig.copy()
    d3_mut[["open", "high", "low", "close"]] *= 5.0
    d3_mut["volume"] *= 20.0

    rth_a = filter_rth_1m(pd.concat([d1, d2, d3_orig]))
    rth_b = filter_rth_1m(pd.concat([d1, d2, d3_mut]))
    fa = build_features(rth_a)
    fb = build_features(rth_b)

    pa = fa.loc[fa["session"] <= "2026-05-07"]
    pb = fb.loc[fb["session"] <= "2026-05-07"]
    pd.testing.assert_frame_equal(pa, pb, check_exact=True)

    # Also verify strategy decisions are byte-identical on prefix for all arms
    for arm in ("B0", "B1", "PA01", "PA02", "PA03", "PA04", "PA05", "PA06"):
        da = generate_decisions(arm, fa, comp_q25=2.5)
        db = generate_decisions(arm, fb, comp_q25=2.5)
        da_p = da.loc[da["session"] <= "2026-05-07"].reset_index(drop=True)
        db_p = db.loc[db["session"] <= "2026-05-07"].reset_index(drop=True)
        pd.testing.assert_frame_equal(da_p, db_p, check_exact=True)


def test_f02_prev_day_join_and_or_mask():
    d1 = _make_1m_session("2026-05-11", start_price=100.0, seed=10)
    d2 = _make_1m_session("2026-05-12", start_price=110.0, seed=11)
    rth = filter_rth_1m(pd.concat([d1, d2]))
    feat = build_features(rth)

    f2 = feat.loc[feat["session"] == "2026-05-12"]
    # Fixes legacy P0 string/date join bug: prev_day levels MUST be populated!
    assert f2["prev_day_high"].notna().all()
    assert np.isclose(f2["prev_day_high"].iloc[0], d1["high"].max())
    assert np.isclose(f2["prev_day_low"].iloc[0], d1["low"].min())
    assert np.isclose(f2["prev_day_close"].iloc[0], d1["close"].iloc[-1])
    # OR MUST be NaN before 09:45 (slot_idx 0..4) and populated starting slot_idx 5
    assert f2.loc[f2["slot_idx"] < 5, "or_high"].isna().all()
    assert not f2.loc[f2["slot_idx"] < 5, "or_ready"].any()
    assert f2.loc[f2["slot_idx"] >= 5, "or_ready"].all()


def test_f03_b0_vs_b1_warmup():
    d1 = _make_1m_session("2026-05-11", start_price=100.0, seed=21)
    d2 = _make_1m_session("2026-05-12", start_price=102.0, seed=22)
    rth = filter_rth_1m(pd.concat([d1, d2]))
    feat = build_features(rth)
    f2 = feat.loc[feat["session"] == "2026-05-12"]
    # B0 ATR30 requires 30 bars in-session -> first finite at slot_idx == 29 (~11:00 ET)
    assert f2.loc[f2["slot_idx"] < 29, "b0_atr30"].isna().all()
    assert np.isfinite(f2.loc[f2["slot_idx"] == 29, "b0_atr30"].iloc[0])
    # B1 continuous ATR30 is already finite at slot_idx == 0 (09:30-09:33)!
    assert np.isfinite(f2.loc[f2["slot_idx"] == 0, "cont_atr30"].iloc[0])
    assert np.isfinite(f2.loc[f2["slot_idx"] == 0, "b1_long_stop"].iloc[0])


def test_f04_shadow_and_pa_determinism():
    # Double check PA01 retest state machine triggers only once per session breakout
    d1 = _make_1m_session("2026-05-11", start_price=100.0, drift=0.0, seed=5)
    # Build deterministic OR [99, 101] then break above 101, retest 100.9 close 101.5
    d1["open"] = 100.0
    d1["high"] = 101.0
    d1["low"] = 99.0
    d1["close"] = 100.0
    # Breakout on 3m slot 5 (minutes 15..17)
    d1.iloc[15:18, d1.columns.get_loc("close")] = 102.0
    d1.iloc[15:18, d1.columns.get_loc("high")] = 102.2
    d1.iloc[15:18, d1.columns.get_loc("low")] = 101.2
    # Retest on 3m slot 6 (minutes 18..20)
    d1.iloc[18:21, d1.columns.get_loc("low")] = 100.8
    d1.iloc[18:21, d1.columns.get_loc("close")] = 101.5
    d1.iloc[18:21, d1.columns.get_loc("high")] = 101.8
    # Repeat pattern on slot 7 & 8 — must NOT re-fire!
    d1.iloc[21:24, d1.columns.get_loc("low")] = 100.7
    d1.iloc[21:24, d1.columns.get_loc("close")] = 101.6
    # Prepend prior day for continuous ATR30
    d0 = _make_1m_session("2026-05-08", start_price=100.0, seed=4)
    feat = build_features(filter_rth_1m(pd.concat([d0, d1])))
    dec = generate_decisions("PA01", feat)
    d1_fires = dec.loc[(dec["session"] == "2026-05-11") & (dec["intent_side"] != 0)]
    assert len(d1_fires) == 1
    assert int(d1_fires["intent_side"].iloc[0]) == 1


# ---------------------------------------------------------------------------
# S01 - S07: Execution, Gaps, EOD, Risk Gate, Cash Conservation
# ---------------------------------------------------------------------------
def test_s01_no_out_of_bounds_stop_and_no_backfill():
    # Legacy counterexample: long bought 408.43, bar high 408.51, fake stop 409.0022 above high
    raw = _make_1m_session("2026-02-23", n_mins=390, start_price=408.43, drift=0.0)
    raw["open"] = 408.43
    raw["high"] = 408.51
    raw["low"] = 408.28
    raw["close"] = 408.45
    rth = filter_rth_1m(raw)
    # Enter at 09:34 open (decision 09:33 + 1s), initial stop 405.00
    # Then send tight stop 409.0022 at 09:36 bar_end (effective 09:37 open -> gap fill = min(408.43, 409.0022) = 408.43!)
    decs = pd.DataFrame([
        _make_decision("2026-02-23", "09:33:00", 1, 405.00),
        _make_decision("2026-02-23", "09:36:00", 0, np.nan, t_long=409.0022),
    ])
    cfg = EngineConfig(cost=CostSpec(mode="legacy_usd", one_way_usd=0.35), processing_delay_sec=1.0)
    res = run_simulation(rth, decs, cfg)
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    # Must fill at 408.43 (inside [408.28, 408.51]), NEVER at 409.0022!
    assert tr["exit_price"] <= 408.51
    assert np.isclose(tr["exit_price"], 408.43)
    assert np.isclose(tr["net_pnl"], -0.70)
    assert res.cash_conserved


@pytest.mark.parametrize("side,init_s,stop_upd,gap_open,expected_fill", [
    (1, 98.5, 99.0, 97.0, 97.0),   # LONG stop 99, open gaps down to 97 => fill 97
    (-1, 101.5, 101.0, 103.5, 103.5),  # SHORT stop 101, open gaps up to 103.5 => fill 103.5
])
def test_s02_adverse_gap_fill(side, init_s, stop_upd, gap_open, expected_fill):
    raw = _make_1m_session("2026-05-11", n_mins=390, start_price=100.0, drift=0.0)
    raw["open"] = 100.0
    raw["high"] = 100.5
    raw["low"] = 99.5
    raw["close"] = 100.0
    # At 09:37 (index 7) gap adversly
    raw.iloc[7, raw.columns.get_loc("open")] = gap_open
    raw.iloc[7, raw.columns.get_loc("high")] = gap_open + 0.5
    raw.iloc[7, raw.columns.get_loc("low")] = gap_open - 0.5
    raw.iloc[7, raw.columns.get_loc("close")] = gap_open
    rth = filter_rth_1m(raw)
    decs = pd.DataFrame([
        _make_decision("2026-05-11", "09:33:00", side, init_s),
        _make_decision("2026-05-11", "09:36:00", 0, np.nan,
                       t_long=stop_upd if side == 1 else np.nan,
                       t_short=stop_upd if side == -1 else np.nan),
    ])
    res = run_simulation(rth, decs, EngineConfig(cost=CostSpec(mode="bps", one_way_bps=0.0)))
    assert len(res.trades) == 1
    assert np.isclose(res.trades["exit_price"].iloc[0], expected_fill)
    assert res.cash_conserved


def test_s03_entry_past_stop_rejected_and_dual_bound():
    raw = _make_1m_session("2026-05-11", n_mins=390, start_price=100.0, drift=0.0)
    raw["open"] = 100.0
    raw["high"] = 101.0
    raw["low"] = 99.5
    raw["close"] = 100.0
    # Entry at 09:34 (index 4): bar low 98.5 hits stop 99.0; all later bars stay >= 99.5
    raw.iloc[4, raw.columns.get_loc("low")] = 98.5
    rth = filter_rth_1m(raw)

    # 1) Stop already breached at entry open
    d_bad = pd.DataFrame([_make_decision("2026-05-11", "09:33:00", 1, 100.5)])
    r_bad = run_simulation(rth, d_bad, EngineConfig())
    assert r_bad.trades.empty
    assert r_bad.candidates["reject_code"].iloc[0] == "STOP_ALREADY_BREACHED"

    # 2) Same 1m bar entry-stop: conservative stops immediately, optimistic holds
    d_ok = pd.DataFrame([_make_decision("2026-05-11", "09:33:00", 1, 99.0)])
    r_cons = run_simulation(rth, d_ok, EngineConfig(optimistic_entry_bar=False))
    r_opt = run_simulation(rth, d_ok, EngineConfig(optimistic_entry_bar=True))
    assert r_cons.trades["exit_reason"].iloc[0] == "STOP"
    assert bool(r_cons.trades["same_1m_entry_stop"].iloc[0]) is True
    assert r_opt.trades["exit_reason"].iloc[0] == "EOD_FLATTEN"


def test_s04_reversal_two_legs_and_eod_rules():
    raw = _make_1m_session("2026-05-11", n_mins=390, start_price=100.0, drift=0.0)
    raw["open"] = 100.0
    raw["high"] = 100.5
    raw["low"] = 99.5
    raw["close"] = 100.0
    rth = filter_rth_1m(raw)
    decs = pd.DataFrame([
        _make_decision("2026-05-11", "09:33:00", 1, 98.5),
        _make_decision("2026-05-11", "10:00:00", -1, 101.5),
        _make_decision("2026-05-11", "15:45:00", 1, 98.5),  # blocked by close-15m cutoff
    ])
    cfg = EngineConfig(cost=CostSpec(mode="legacy_usd", one_way_usd=0.35))
    res = run_simulation(rth, decs, cfg)
    assert len(res.trades) == 2
    assert res.trades["exit_reason"].tolist() == ["REVERSE_EXIT", "EOD_FLATTEN"]
    assert np.isclose(res.trades["fees"].sum(), 1.40)  # 2 legs × 2 sides × $0.35
    # EOD flatten happens at 15:50 open
    assert res.trades["exit_time"].iloc[1].tz_convert(NY).strftime("%H:%M") == "15:50"
    rej = res.candidates.loc[res.candidates["status"] == "REJECTED", "reject_code"].tolist()
    assert rej == ["EOD_ENTRY_CUTOFF"]
    assert res.cash_conserved


def test_s05_missing_final_10m_marks_invalid_no_fake_price():
    # Drop final 15 minutes [15:45, 16:00)
    raw = _make_1m_session("2026-05-11", n_mins=375, start_price=100.0, drift=0.0)
    raw["open"] = 100.0
    raw["high"] = 100.5
    raw["low"] = 99.5
    raw["close"] = 100.0
    rth = filter_rth_1m(raw)
    decs = pd.DataFrame([_make_decision("2026-05-11", "09:33:00", 1, 98.5)])
    res = run_simulation(rth, decs, EngineConfig())
    assert res.trades.empty  # NO fabricated closing fill!
    assert res.invalid_sessions == ["2026-05-11"]
    assert bool(res.daily["invalid"].iloc[0]) is True


def test_s06_zero_trade_days_and_initial_peak_dd():
    d1 = _make_1m_session("2026-05-11", start_price=100.0, drift=0.0)
    d2 = _make_1m_session("2026-05-12", start_price=100.0, drift=0.0)
    rth = filter_rth_1m(pd.concat([d1, d2]))
    res = run_simulation(rth, pd.DataFrame(), EngineConfig(initial_cash=25000.0))
    m = compute_metrics(res, initial_cash=25000.0, alloc_usd=3000.0)
    assert m["days"] == 2 and m["trades"] == 0 and m["zero_trade_days"] == 2
    assert m["max_dd_usd"] == 0.0 and res.cash_conserved


def test_s07_risk_budget_example_and_cash_conservation():
    # Exact worked example from 01_BUILD.md line 52!
    # P=400, q=7, S=394, C=0.70, G=1.40 => planned loss 44.10 <= 56.00 (ACCEPT)
    # S=391 => planned loss 65.10 > 56.00 (REJECT)
    cfg = EngineConfig(
        initial_cash=25000.0,
        max_notional_usd=3000.0,
        max_planned_loss_fraction=0.02,
        max_planned_risk_usd=60.0,
        gap_buffer_usd=1.40,
        cost=CostSpec(mode="legacy_usd", one_way_usd=0.35),
    )
    q1, loss1, r1 = size_position(400.0, 394.0, 1, 25000.0, cfg)
    assert q1 == 7 and np.isclose(loss1, 44.10) and r1 == ""

    q2, _, r2 = size_position(400.0, 391.0, 1, 25000.0, cfg)
    assert q2 == 0 and r2 == "RISK_BUDGET_EXCEEDED"


# ---------------------------------------------------------------------------
# A01 - A06: review.py v2 contract sanity checks
# ---------------------------------------------------------------------------
def test_a01_to_a06_review_contract():
    syn = json.loads((ROOT / "synthetic.json").read_text(encoding="utf-8"))
    # A01: missing field blocked
    bad = json.loads(json.dumps(syn))
    del bad["metrics"]["joint_net"]
    with pytest.raises(ValueError):
        plan(bad)
    # A02 & A03: idempotent + PARK on 2 revisions same diagnosis in isolated ledger
    db = sqlite3.connect(":memory:")
    r1 = plan(syn, db)
    assert r1["action"] == "COST"
    assert plan(syn, db) == r1
    syn2 = json.loads(json.dumps(syn))
    syn2["run_id"] = "synthetic-cost-example-02"
    syn2["revision"] = "PA02-demo-b"
    assert plan(syn2, db)["action"] == "PARK"
    db.close()
    # A04: INCIDENT overrides high metrics
    inc = json.loads(json.dumps(syn))
    inc["checks"]["reconciled"] = False
    assert plan(inc)["action"] == "INCIDENT"
    # A05: sealed accepts metadata only
    sealed_meta = {k: syn[k] for k in ("run_id", "revision", "source", "symbol", "mode")}
    sealed_meta["mode"] = "sealed"
    assert plan(sealed_meta)["action"] == "SEALED"
    # A06: order_authorized & deployment_authorized always False
    assert not r1["order_authorized"] and not r1["deployment_authorized"]
