"""Regression tests for R4-M methodological hardening (sign-flip, bias-trap gate, HOLD60)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.engine import CostSpec, EngineConfig
from research.r4_disc3_q5 import simulate_martingale_bias_study
from research.r4_m_hardening import (
    evaluate_predictable_metric_gate,
    make_rademacher_1m_world,
    run_hold60_cat_simulation,
)


def test_rademacher_1m_world_preserves_geometry_and_abs_returns():
    t_idx = pd.date_range("2026-01-05 14:30:00", periods=30, freq="1min", tz="UTC")
    base = pd.DataFrame({
        "open": np.linspace(100.0, 102.9, 30),
        "high": np.linspace(100.4, 103.5, 30),
        "low": np.linspace(99.6, 102.4, 30),
        "close": np.linspace(100.1, 103.0, 30),
        "volume": np.arange(100, 130, dtype=float),
        "session": "2026-01-05",
    }, index=t_idx)
    ident = make_rademacher_1m_world({"TSLA": base}, identity=True)["TSLA"]
    assert np.allclose(ident["close"].to_numpy(), base["close"].to_numpy())

    rng = np.random.default_rng(1729)
    wf = make_rademacher_1m_world({"TSLA": base, "QQQ": base}, rng=rng)["TSLA"]
    assert (wf["high"] >= np.maximum(wf["open"], wf["close"]) - 1e-12).all()
    assert (wf["low"] <= np.minimum(wf["open"], wf["close"]) + 1e-12).all()
    assert (wf["low"] > 0).all()
    assert np.allclose(
        np.abs(np.log(wf["close"] / wf["open"])),
        np.abs(np.log(base["close"] / base["open"])),
        atol=1e-12,
    )
    assert np.allclose(wf["volume"].to_numpy(), base["volume"].to_numpy())


def test_bias_trap_positive_control_blocks_martingale_illusion():
    mc = simulate_martingale_bias_study(
        n_worlds=20, n_days=220, val_days=60, bars_per_day=130, t_elig=106, horizon=20, step_sigma_bps=25.0, seed=1729
    )
    gate = evaluate_predictable_metric_gate(
        within_day_ic=mc["within_day_spearman_ic"]["mean"],
        triggered_day_eq_net3_bps=mc["triggered_day_eq_dual_tail_gross_bps"]["mean"] - 6.0,
        ev_eq_net3_lb5_bps=mc["ev_eq_dual_tail_gross_bps"]["mean"] - 6.0,
        first_daily_net3_bps=mc["first_trigger_per_day_gross_bps"]["mean"] - 6.0,
        nonoverlap_net3_bps=-6.0,
        pooled_ic=mc["pooled_spearman_ic"]["mean"],
    )
    # Naive anticipating gate MUST fire on zero-alpha martingale; predictable gate MUST block!
    assert gate["diagnostic_only_anticipating"]["naive_gate_would_pass"] is True
    assert gate["status"] in ("NO_SUPPORT", "INFORMATION_ONLY")


def test_hold60_cat_simulation_exits_at_60m_and_conserves_cash():
    t_idx = pd.date_range("2026-01-05 14:30:00", periods=390, freq="1min", tz="UTC")
    px = np.linspace(100.0, 100.5, 390)
    rth_1m = pd.DataFrame({
        "open": px, "high": px + 0.05, "low": px - 0.05, "close": px + 0.01,
        "volume": 1000.0, "session": "2026-01-05",
    }, index=t_idx)
    dec = pd.DataFrame({
        "session": ["2026-01-05"],
        "bar_end": [pd.Timestamp("2026-01-05 14:33:00+00:00")],
        "intent_side": [1],
    })
    cfg = EngineConfig(cost=CostSpec(mode="bps", one_way_bps=3.0), processing_delay_sec=1.0)
    res = run_hold60_cat_simulation(rth_1m, dec, cfg, sessions_filter={"2026-01-05"})
    assert bool(res["cash_conserved"]) is True
    assert len(res["trades"]) == 1
    assert res["trades"].loc[0, "exit_reason"] == "TIME_60M"
    assert abs(res["trades"].loc[0, "duration_min"] - 60.0) < 1e-6
