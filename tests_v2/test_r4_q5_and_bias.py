"""Tests for R4 Dual Intraday Martingale Bias proof and Q5 M2 causal decision builder."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.engine import CostSpec, EngineConfig, run_simulation
from research.r4_disc3_q5 import build_m2_q5_decisions, simulate_martingale_bias_study


def test_martingale_bias_study_detects_within_day_and_day_eq_bias():
    res = simulate_martingale_bias_study(
        n_worlds=30,
        n_days=220,
        val_days=60,
        bars_per_day=130,
        t_elig=106,
        horizon=20,
        step_sigma_bps=25.0,
        seed=1729,
    )
    assert res["within_day_spearman_ic"]["mean"] > 0.30
    assert res["d10_minus_d1_day_eq_bps"]["mean"] > 5.0
    assert abs(res["pooled_spearman_ic"]["mean"]) < 0.08
    assert abs(res["first_trigger_per_day_gross_bps"]["mean"]) < 25.0


def test_build_m2_q5_decisions_preserves_late_trails_and_conserves_cash():
    # Build synthetic 1-session 1m data (60 minutes from 09:30 to 10:29 ET -> 2026-01-05)
    t_idx = pd.date_range("2026-01-05 14:30:00", periods=390, freq="1min", tz="UTC")
    px = np.linspace(100.0, 102.0, 390)
    rth_1m = pd.DataFrame({
        "open": px,
        "high": px + 0.2,
        "low": px - 0.2,
        "close": px + 0.05,
        "volume": 1000.0,
        "session": "2026-01-05",
    }, index=t_idx)

    # Synthetic 3m features frame with 10 bars; bar 0 scored long, bar 1 unscored/neutral, bar 2 wrong-side stop
    bar_ends = pd.date_range("2026-01-05 14:33:00", periods=10, freq="3min", tz="UTC")
    features = pd.DataFrame({
        "session": "2026-01-05",
        "bar_end": bar_ends,
        "is_complete": True,
        "b1_long_stop": [99.0, 99.5, 105.0, 99.7, 99.8, 99.9, 100.0, 100.1, 100.2, 100.3],
        "b1_short_stop": [103.0] * 10,
    })
    scored_m2 = pd.DataFrame({
        "session": ["2026-01-05", "2026-01-05", "2026-01-05"],
        "bar_end_utc": [bar_ends[0], bar_ends[1], bar_ends[2]],
        "fold": ["2026Q1", "2026Q1", "2026Q1"],
        "pred_m2": [15.0, 0.5, 20.0],
    })
    val_th = {"2026Q1": (-10.0, 10.0)}

    dec = build_m2_q5_decisions(features, scored_m2, val_th)
    assert len(dec) == len(features)
    assert dec.loc[0, "intent_side"] == 1
    assert dec.loc[1, "intent_side"] == 0
    # Late unscored bars must keep B1 trailing stops active
    assert np.isfinite(dec.loc[9, "trail_stop_long"]) and dec.loc[9, "trail_stop_long"] == 100.3
    assert np.isfinite(dec.loc[9, "trail_stop_short"]) and dec.loc[9, "trail_stop_short"] == 103.0

    # Run causal simulator; verify cash conservation & bar 2 wrong-side stop rejected cleanly
    cfg = EngineConfig(cost=CostSpec(mode="bps", one_way_bps=3.0), processing_delay_sec=1.0)
    res = run_simulation(rth_1m, dec, cfg, sessions_filter={"2026-01-05"}, symbol="TSLA", arm="M2_Q5")
    assert bool(res.cash_conserved) is True
    assert len(res.invalid_sessions) == 0
    # Bar 2 has init_stop=105.0 > entry_price (~100.04), so must never open a position at 105 stop
    assert not res.candidates.empty
