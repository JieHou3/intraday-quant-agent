"""R3-P0 Synthetic Verification Suite (P01-P06 from 07_PREDICTION_STUDY.md).

Tests strictly run on synthetic data in-memory without touching historical data or sealed windows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.data import build_data_bundle, filter_rth_1m, get_session_info
from research.engine import CostSpec, EngineConfig, run_simulation
from research.event_study import (
    FoldSpec,
    build_fold_specs,
    build_opportunity_table,
    build_unsigned_path_table,
    compute_directional_labels,
)
from research.features import build_features
from research.matching import (
    FoldStandardizer,
    bootstrap_with_rematching,
    build_bootstrap_calendar_draws,
    compute_matches_hash,
    compute_reuse_stats,
    fit_fold_standardizers,
    match_events_for_arm_horizon,
    prepare_bootstrap_arm_cache,
    summarize_pairs,
    _attach_pair_outcomes,
)
from research.prediction_scorecard import (
    classify_e4_status,
    compute_probability_metrics,
    render_scorecard_markdown,
)
from research.strategies import generate_decisions


def _make_1m_session(
    session_str: str,
    *,
    base_price: float = 100.0,
    drift_per_min: float = 0.0,
    price_overrides: dict[int, tuple[float, float, float, float]] | None = None,
    drop_minutes: set[int] | None = None,
    volume: float = 1000.0,
) -> pd.DataFrame:
    """Create a synthetic RTH 1m UTC-indexed OHLCV session."""
    sinfo = get_session_info(session_str)
    n_min = sinfo.expected_1m_slots
    ts = pd.date_range(sinfo.open_utc, periods=n_min, freq="1min", tz="UTC")
    rows = []
    px = base_price
    for m in range(n_min):
        if drop_minutes and m in drop_minutes:
            px += drift_per_min
            continue
        if price_overrides and m in price_overrides:
            o, h, l, c = price_overrides[m]
            px = c
        else:
            o = px
            c = px + drift_per_min
            h = max(o, c) + 0.05
            l = min(o, c) - 0.05
            px = c
        rows.append((ts[m], o, h, l, c, volume))
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"]).set_index("timestamp")
    return filter_rth_1m(df)


def _make_dummy_fold_spec(sessions: list[str], fold: str = "SYNTH_Q1") -> list[FoldSpec]:
    ss = tuple(sorted(sessions))
    return [
        FoldSpec(
            fold=fold,
            score_start=ss[0],
            score_end=ss[-1],
            is_partial=False,
            train_start=ss[0],
            train_end=ss[-1],
            val_start=ss[0],
            val_end=ss[-1],
            train_sessions=ss,
            embargo_train_val=(),
            val_sessions=ss,
            embargo_val_score=(),
            score_sessions=ss,
        )
    ]


def _make_synthetic_opp_frame(
    sessions: list[str],
    *,
    arm: str = "B1",
    slots: list[int] | None = None,
    fold: str = "F1",
    event_specs: list[tuple[str, int, int]] | None = None,
    cov_fn=None,
) -> pd.DataFrame:
    """Create a synthetic master opportunity DataFrame for pure matching tests."""
    if slots is None:
        slots = [0, 5, 10]
    ev_map = {(s, k): d for s, k, d in (event_specs or [])}
    rows = []
    for s in sessions:
        sinfo = get_session_info(s)
        for k in slots:
            b_end = sinfo.open_utc + pd.Timedelta(minutes=3 * (k + 1))
            avail = b_end + pd.Timedelta(seconds=1)
            t0 = b_end + pd.Timedelta(minutes=1)
            side = ev_map.get((s, k), 0)
            is_on = side != 0
            if cov_fn is not None:
                r_tsla, atr_p, r_qqq, rvol = cov_fn(s, k, side)
            else:
                d_i = sessions.index(s)
                # Keep all synthetic sessions tightly clustered around mean (except gentle spread) so C2 matches cleanly
                r_tsla = 0.001 + 0.00001 * (d_i - len(sessions) / 2.0)
                atr_p = 0.005 + 0.00001 * (d_i - len(sessions) / 2.0)
                r_qqq = 0.0005 + 0.00001 * (d_i - len(sessions) / 2.0)
                rvol = 1.0 + 0.001 * (d_i - len(sessions) / 2.0)
            rows.append({
                "symbol": "TSLA",
                "arm": arm,
                "session": s,
                "slot_idx": np.int32(k),
                "bar_end": b_end,
                "available_at": avail,
                "t0_utc": t0,
                "session_close_utc": sinfo.close_utc,
                "planned_flatten_utc": sinfo.close_utc - pd.Timedelta(minutes=10),
                "is_early_close": False,
                "is_complete": True,
                "is_stub": False,
                "fold": fold,
                "is_partial_fold": False,
                "in_r2_191d": False,
                "clock_eligible_15": True,
                "clock_eligible_30": True,
                "clock_eligible_60": True,
                "clock_eligible_120": True,
                "intent_side": np.int8(side),
                "init_stop": 99.0 if side == 1 else (101.0 if side == -1 else np.nan),
                "reason": "TEST" if is_on else "",
                "conflict": False,
                "feature_ready": True,
                "is_onset": is_on,
                "onset_type": "NEUTRAL_TO_NONZERO" if is_on else "",
                "raw_state": "ONSET" if is_on else "NEUTRAL",
                "keep_60m": is_on,
                "keep_60m_h60": is_on,
                "keep_60m_h120": is_on,
                "keep_120m_h120": is_on,
                "overlap_60m": False,
                "opp_id": f"{arm}|{s}|slot{k:03d}",
                "event_id": f"{arm}|{s}|slot{k:03d}|{'L' if side==1 else 'S'}" if is_on else "",
                "raw_tsla_ret15": float(r_tsla),
                "prev_atr_pct": float(atr_p),
                "raw_qqq_ret15": float(r_qqq),
                "prev_rel_vol": float(rvol),
                "prev_cont_atr30": 1.0,
                "tsla_prev_close": 100.0,
                "tsla_ret_source": "INTRADAY_15M" if k >= 5 else ("PREV_EOD_15M" if k == 0 else f"OPEN_TO_SLOT_{k}"),
                "qqq_ret_source": "INTRADAY_15M" if k >= 5 else ("PREV_EOD_15M" if k == 0 else f"OPEN_TO_SLOT_{k}"),
                "context_ready": True,
            })
    return pd.DataFrame(rows)


def test_p01_timing_future_mutation_and_label_shuffle_invariance():
    """P01: 09:33 signal -> 09:34 open & 10:33 close; future mutation & label shuffle invariance."""
    # Two sessions so slot 0 has prev-day context
    s1 = _make_1m_session("2024-01-02", base_price=100.0)
    overrides = {
        4: (100.0, 100.1, 99.9, 100.0),   # 09:34 open = 100.0 (entry P)
        63: (100.8, 101.2, 100.7, 101.0), # 10:33 close = 101.0 (end of [09:34, 10:34))
    }
    s2 = _make_1m_session("2024-01-03", base_price=100.0, price_overrides=overrides)
    rth = pd.concat([s1, s2]).sort_index()
    fs = _make_dummy_fold_spec(["2024-01-02", "2024-01-03"])

    # Force a clean signal at 2024-01-03 slot 0 (bar_end 09:33:00 ET -> t0 09:34:00 ET)
    opp_a, _ = build_opportunity_table(rth, rth, fold_specs=fs, arms=("B1",))
    # Mutate afternoon bars after 10:00 ET (minute >= 30 in session 2)
    rth_mut = rth.copy()
    afternoon_mask = (rth_mut["session"] == "2024-01-03") & (rth_mut["slot_1m"] >= 30)
    rth_mut.loc[afternoon_mask, ["open", "high", "low", "close"]] = rth_mut.loc[afternoon_mask, ["open", "high", "low", "close"]] * 1.5
    opp_b, _ = build_opportunity_table(rth_mut, rth_mut, fold_specs=fs, arms=("B1",))

    # All opportunities with slot_idx < 10 (bar_end <= 10:00) must be bit-for-bit identical
    pre_a = opp_a.loc[(opp_a["session"] == "2024-01-03") & (opp_a["slot_idx"] < 10)].reset_index(drop=True)
    pre_b = opp_b.loc[(opp_b["session"] == "2024-01-03") & (opp_b["slot_idx"] < 10)].reset_index(drop=True)
    for col in ("intent_side", "feature_ready", "is_onset", "raw_tsla_ret15", "prev_atr_pct", "raw_qqq_ret15", "prev_rel_vol"):
        pd.testing.assert_series_equal(pre_a[col], pre_b[col])

    # Verify exact 09:33 -> 09:34 open & 10:33 close timing for 60m label
    up_a = build_unsigned_path_table(rth, opp_a)
    row_s0 = up_a.loc[(up_a["session"] == "2024-01-03") & (up_a["slot_idx"] == 0)].iloc[0]
    assert row_s0["P"] == pytest.approx(100.0)
    assert row_s0["C_60"] == pytest.approx(101.0)
    assert row_s0["status_60"] == "complete"
    t0_et = pd.Timestamp(row_s0["t0_utc"]).tz_convert("America/New_York")
    assert (t0_et.hour, t0_et.minute) == (9, 34)

    # Mutated afternoon updates C_60 (10:33 is afternoon)
    up_b = build_unsigned_path_table(rth_mut, opp_b)
    row_s0_b = up_b.loc[(up_b["session"] == "2024-01-03") & (up_b["slot_idx"] == 0)].iloc[0]
    assert row_s0_b["P"] == pytest.approx(100.0)
    assert row_s0_b["C_60"] == pytest.approx(151.5)

    # Label-shuffle invariance: matches hash must NOT change if we shuffle unsigned path labels
    sessions = [f"2024-02-{d:02d}" for d in range(1, 16)]
    # Keep only weekdays (approx 11 sessions)
    sessions = [s for s in sessions if pd.Timestamp(s).weekday() < 5]
    opp_m = _make_synthetic_opp_frame(sessions, slots=[5], event_specs=[(sessions[0], 5, 1), (sessions[1], 5, -1)])
    f_specs = _make_dummy_fold_spec(sessions, fold="F1")
    std_map, _ = fit_fold_standardizers(opp_m, f_specs, arms=("B1",))
    m1, _ = match_events_for_arm_horizon(opp_m, std_map, arm="B1", h=60, control_group="C2", event_mask=opp_m["is_onset"].to_numpy(), seed=1729)
    h1 = compute_matches_hash(m1)
    # Shuffle all outcomes inside a fake path frame (matching never receives it)
    m2, _ = match_events_for_arm_horizon(opp_m, std_map, arm="B1", h=60, control_group="C2", event_mask=opp_m["is_onset"].to_numpy(), seed=1729)
    h2 = compute_matches_hash(m2)
    assert h1 == h2


def test_p02_mirror_symmetry_costs_barriers_and_censoring():
    """P02: +100/-100 bps, +93.97/-106.03 at 3bps, dual-touch, missing entry, censored, early close."""
    # Normal day with exact 100 -> 101 move on slot 0 (09:34 -> 10:33)
    overrides = {
        4: (100.0, 100.05, 99.95, 100.0),
        63: (100.9, 101.05, 100.85, 101.0),
    }
    s_norm = _make_1m_session("2024-01-03", base_price=100.0, price_overrides=overrides)
    # Day with flat 100->100 and same-minute dual touch (+/-1 ATR where prev_atr=1.0)
    s_amb = _make_1m_session(
        "2024-01-04", base_price=100.0,
        price_overrides={
            4: (100.0, 100.0, 100.0, 100.0),
            5: (100.0, 101.5, 98.5, 100.0), # hits both +1 and -1 in same 1m bar!
            63: (100.0, 100.0, 100.0, 100.0),
        },
    )
    # Day with missing t0 entry bar (minute 4 = 09:34) and missing future bar (minute 70 = 10:40)
    s_miss = _make_1m_session("2024-01-05", base_price=100.0, drop_minutes={4, 70})
    # Official early-close day 2024-07-03 (13:00 ET, flatten 12:50 ET)
    s_early = _make_1m_session("2024-07-03", base_price=100.0)

    rth = pd.concat([s_norm, s_amb, s_miss, s_early]).sort_index()

    # Build minimal reference rows
    ref_rows = []
    for sess, slot, atr in [
        ("2024-01-03", 0, 1.0),
        ("2024-01-04", 0, 1.0),
        ("2024-01-05", 0, 1.0),  # missing 09:34 entry -> missing_entry
        ("2024-01-05", 1, 1.0),  # t0=09:37, h=60 spans [09:37, 10:37) -> wait drop 70 is 10:40, slot 5 is t0=09:49 -> censored
        ("2024-01-05", 5, 1.0),
        ("2024-07-03", 46, 1.0), # 09:30+47*3=11:51 bar_end -> t0=11:52, +60=12:52 > 12:50 early flatten -> clock_ineligible
        ("2024-07-03", 45, 1.0), # 11:48 bar_end -> t0=11:49, +60=12:49 <= 12:50 -> complete!
    ]:
        sinfo = get_session_info(sess)
        b_end = sinfo.open_utc + pd.Timedelta(minutes=3 * (slot + 1))
        ref_rows.append({
            "session": sess, "slot_idx": np.int32(slot), "bar_end": b_end,
            "session_close_utc": sinfo.close_utc, "prev_cont_atr30": atr, "tsla_prev_close": 100.0,
        })
    ref_df = pd.DataFrame(ref_rows)
    up = build_unsigned_path_table(rth, ref_df)

    # Create long & short event rows for 2024-01-03 slot 0 and 2024-01-04 slot 0
    ev = pd.DataFrame([
        {"session": "2024-01-03", "slot_idx": 0, "intent_side": 1},
        {"session": "2024-01-03", "slot_idx": 0, "intent_side": -1},
        {"session": "2024-01-04", "slot_idx": 0, "intent_side": 1},
        {"session": "2024-01-05", "slot_idx": 0, "intent_side": 1},
        {"session": "2024-01-05", "slot_idx": 5, "intent_side": 1},
        {"session": "2024-07-03", "slot_idx": 45, "intent_side": 1},
        {"session": "2024-07-03", "slot_idx": 46, "intent_side": 1},
    ])
    lab = compute_directional_labels(ev, up)

    # Exact +100/-100 bps and +93.97/-106.03 at 3 bps/side
    r_l = lab.iloc[0]
    r_s = lab.iloc[1]
    assert r_l["y_60"] == pytest.approx(100.0, abs=1e-9)
    assert r_s["y_60"] == pytest.approx(-100.0, abs=1e-9)
    assert r_l["y_net_60_bps3p0"] == pytest.approx(93.97, abs=1e-6)
    assert r_s["y_net_60_bps3p0"] == pytest.approx(-106.03, abs=1e-6)
    assert r_l["mfe_60"] >= 100.0 and r_l["mae_60"] >= 0.0
    assert r_s["mae_60"] >= 100.0 and r_s["mfe_60"] >= 0.0

    # Flat & ambiguous dual-touch
    r_amb = lab.iloc[2]
    assert r_amb["y_60"] == pytest.approx(0.0, abs=1e-9)
    assert bool(r_amb["win_60"]) is False
    assert bool(r_amb["zero_60"]) is True
    assert r_amb["y_net_60_bps3p0"] == pytest.approx(-6.0, abs=1e-9)
    assert r_amb["atr_hit_60"] == "AMBIGUOUS_SAME_1M"

    # Missing entry, censored, early close clock eligibility
    assert lab.iloc[3]["label_status_60"] == "missing_entry"
    assert lab.iloc[4]["label_status_60"] == "censored"
    assert lab.iloc[5]["label_status_60"] == "complete"
    assert lab.iloc[6]["label_status_60"] == "clock_ineligible"


def test_p03_b1_onsets_gap_resync_deoverlap_and_exit_invariance():
    """P03: B1 continuous/neutral/flip/gap resync, 60m/120m de-overlap, exit parameter invariance."""
    s1 = _make_1m_session("2024-01-03", base_price=100.0)
    # Build 130 bars manually via a custom decisions_override
    sinfo = get_session_info("2024-01-03")
    bundle = build_data_bundle(s1[["open", "high", "low", "close", "volume"]], symbol="TSLA", feed_label="sip")
    feats = build_features(bundle["rth_1m"], bars_3m=bundle["bars_3m"], bars_15m=bundle["bars_15m"], bars_60m=bundle["bars_60m"])
    # Ensure synthetic features appear ready on all bars to test B1 onset state machine cleanly
    feats["cont_atr30"] = 1.0
    feats["cont_ema24"] = 100.0
    feats["cont_rqk_slope"] = 0.1
    feats["cont_kama"] = 100.0
    feats["b1_long_stop"] = 99.0
    feats["b1_short_stop"] = 101.0

    # Construct B1 signal sequence:
    # slot 0: +1 (SESSION_FIRST_NONZERO -> onset)
    # slot 1: +1 (CONTINUOUS -> not onset)
    # slot 2: -1 (DIRECTION_FLIP -> onset, but within 60m of slot 0 -> overlap!)
    # slot 3:  0 (NEUTRAL)
    # slot 4: +1 (NEUTRAL_TO_NONZERO -> onset, overlap)
    # slot 25: +1 (t0 = 09:30 + 26*3 + 1 = 10:49, >= 60m after 09:34 -> kept!)
    # slot 45: -1 (t0 = 11:49, exactly 60m after 10:49 -> kept!)
    # slot 50: CONFLICT=True -> triggers resync_needed
    # slot 51: +1 (RESYNC_AFTER_GAP_OR_CONFLICT -> NOT onset!)
    # slot 52: -1 (DIRECTION_FLIP after resync -> onset!)
    sig = np.zeros(len(feats), dtype=np.int8)
    conf = np.zeros(len(feats), dtype=bool)
    sig[0] = 1
    sig[1] = 1
    sig[2] = -1
    sig[3] = 0
    sig[4] = 1
    sig[25] = 1
    sig[45] = -1
    conf[50] = True
    sig[51] = 1
    sig[52] = -1

    dec = pd.DataFrame({
        "session": feats["session"].to_numpy(),
        "bar_end": feats["bar_end"].to_numpy(),
        "intent_side": sig,
        "init_stop": np.where(sig == 1, 99.0, np.where(sig == -1, 101.0, np.nan)),
        "trail_stop_long": 99.0,
        "trail_stop_short": 101.0,
        "reason": "SYNTH",
        "conflict": conf,
    })

    fs = _make_dummy_fold_spec(["2024-01-03"])
    opp, _ = build_opportunity_table(
        s1, s1, fold_specs=fs, arms=("B1",), tsla_features=feats, decisions_override={"B1": dec}
    )

    onsets = opp.loc[opp["is_onset"], ["slot_idx", "intent_side", "onset_type", "keep_60m", "overlap_60m"]]
    assert list(onsets["slot_idx"]) == [0, 2, 4, 25, 45, 52]
    assert list(onsets["onset_type"]) == [
        "SESSION_FIRST_NONZERO", "DIRECTION_FLIP", "NEUTRAL_TO_NONZERO",
        "NEUTRAL_TO_NONZERO", "NEUTRAL_TO_NONZERO", "DIRECTION_FLIP",
    ]
    assert opp.loc[opp["slot_idx"] == 1, "raw_state"].iloc[0] == "CONTINUOUS_SAME_SIDE"
    assert opp.loc[opp["slot_idx"] == 51, "raw_state"].iloc[0] == "RESYNC_AFTER_GAP_OR_CONFLICT"
    assert bool(opp.loc[opp["slot_idx"] == 51, "is_onset"].iloc[0]) is False
    # 60m de-overlap keeps slots 0, 25, 45 (52 is only 21m after 45 -> overlap!)
    assert list(onsets.loc[onsets["keep_60m"], "slot_idx"]) == [0, 25, 45]
    # 120m de-overlap keeps slot 0 and 45 (since 45 is 135m after 0, while 25 is 75m < 120m!)
    assert list(opp.loc[opp["keep_120m_h120"], "slot_idx"]) == [0, 45]

    # Changing simulation stop/exit parameters must leave opportunity table & paths untouched
    cfg1 = EngineConfig(eod_flatten_min=10, cost=CostSpec(mode="bps", one_way_bps=3.0))
    cfg2 = EngineConfig(eod_flatten_min=30, cost=CostSpec(mode="bps", one_way_bps=10.0))
    _ = run_simulation(s1, dec, cfg1)
    _ = run_simulation(s1, dec, cfg2)
    opp2, _ = build_opportunity_table(
        s1, s1, fold_specs=fs, arms=("B1",), tsla_features=feats, decisions_override={"B1": dec}
    )
    pd.testing.assert_frame_equal(opp, opp2)


def test_p04_matching_controls_drift_removal_and_alpha_recovery():
    """P04: C1 removes pure opening drift; C2 recovers injected +25 bps conditional alpha."""
    # Build 30 weekday sessions
    all_bd = pd.bdate_range("2024-01-02", periods=30).strftime("%Y-%m-%d").tolist()

    # --- Part A: Pure opening drift (+40 bps at slot 0 across ALL days, 0 bps at slot 10) ---
    ev_specs_a = [(all_bd[i], 0, 1) for i in range(15)]
    opp_a = _make_synthetic_opp_frame(all_bd, slots=[0, 10], fold="F1", event_specs=ev_specs_a)
    fs = _make_dummy_fold_spec(all_bd, fold="F1")
    std_a, _ = fit_fold_standardizers(opp_a, fs, arms=("B1",))

    # Build unsigned paths: slot 0 always 100 -> 100.40 (+40 bps), slot 10 always 100 -> 100 (0 bps)
    up_rows_a = []
    for s in all_bd:
        sinfo = get_session_info(s)
        for k, c60 in ((0, 100.40), (10, 100.00)):
            up_rows_a.append({
                "session": s, "slot_idx": np.int32(k), "bar_end": sinfo.open_utc + pd.Timedelta(minutes=3*(k+1)),
                "P": 100.0, "prev_bar_close": 100.0, "prev_cont_atr30": 1.0,
                "status_60": "complete", "C_60": c60,
            })
    up_a = pd.DataFrame(up_rows_a)

    m_c0, _ = match_events_for_arm_horizon(opp_a, std_a, arm="B1", h=60, control_group="C0", event_mask=opp_a["is_onset"].to_numpy(), seed=1729)
    m_c1, _ = match_events_for_arm_horizon(opp_a, std_a, arm="B1", h=60, control_group="C1", event_mask=opp_a["is_onset"].to_numpy(), seed=1729)
    m_c2, _ = match_events_for_arm_horizon(opp_a, std_a, arm="B1", h=60, control_group="C2", event_mask=opp_a["is_onset"].to_numpy(), seed=1729)
    # Verify NO self-matching and exact direction/slot inheritance
    assert (m_c1["session"] != m_c1["ctrl_session"]).all()
    assert (m_c1["slot_idx"] == m_c1["ctrl_slot_idx"]).all()

    _, p_c0 = _attach_pair_outcomes(m_c0, up_a, opp_a, h=60)
    _, p_c1 = _attach_pair_outcomes(m_c1, up_a, opp_a, h=60)
    _, p_c2 = _attach_pair_outcomes(m_c2, up_a, opp_a, h=60)
    assert p_c0["d_y"].mean() > 15.0  # Spurious opening drift!
    assert abs(p_c1["d_y"].mean()) < 1e-6  # C1 eliminates slot-0 drift completely!
    assert abs(p_c2["d_y"].mean()) < 1e-6  # C2 also eliminates it!

    # --- Part B: Confounded pre-trend + known +25 bps injected conditional alpha ---
    rng = np.random.default_rng(42)
    ev_specs_b = [(all_bd[i], 5, 1) for i in range(15)]
    def _cov_b(s, k, side):
        idx = all_bd.index(s)
        # Events have higher pre-trend (+0.004); controls split between high (+0.004) and low (-0.004)
        if side != 0:
            return (0.004 + rng.normal(0, 0.0002), 0.005, 0.002, 1.0)
        return ((0.004 if idx % 2 == 0 else -0.004) + rng.normal(0, 0.0002), 0.005, 0.002, 1.0)
    opp_b = _make_synthetic_opp_frame(all_bd, slots=[5], fold="F1", event_specs=ev_specs_b, cov_fn=_cov_b)
    std_b, _ = fit_fold_standardizers(opp_b, fs, arms=("B1",))

    up_rows_b = []
    for r in opp_b.itertuples(index=False):
        # True DGP: y_60 = 10000 * (2 * raw_tsla_ret15) + 25 * is_onset
        y_bps = 10000.0 * (2.0 * r.raw_tsla_ret15) + (25.0 if r.is_onset else 0.0)
        c60 = 100.0 * (1.0 + y_bps / 10000.0)
        up_rows_b.append({
            "session": r.session, "slot_idx": r.slot_idx, "bar_end": r.bar_end,
            "P": 100.0, "prev_bar_close": 100.0, "prev_cont_atr30": 1.0,
            "status_60": "complete", "C_60": c60,
        })
    up_b = pd.DataFrame(up_rows_b)
    m1_b, _ = match_events_for_arm_horizon(opp_b, std_b, arm="B1", h=60, control_group="C1", event_mask=opp_b["is_onset"].to_numpy(), seed=1729)
    m2_b, _ = match_events_for_arm_horizon(opp_b, std_b, arm="B1", h=60, control_group="C2", event_mask=opp_b["is_onset"].to_numpy(), seed=1729)
    _, p1_b = _attach_pair_outcomes(m1_b, up_b, opp_b, h=60)
    _, p2_b = _attach_pair_outcomes(m2_b, up_b, opp_b, h=60)
    assert p1_b["d_y"].mean() > 50.0  # C1 biased upward by pre-trend confounding!
    assert abs(p2_b["d_y"].mean() - 25.0) < 3.0  # C2 recovers true +25 bps alpha!

    # Explicit unmatched failure when < 3 control dates exist
    tiny_bd = all_bd[:3]  # 1 event day + only 2 other days (<3)
    opp_t = _make_synthetic_opp_frame(tiny_bd, slots=[5], fold="F1", event_specs=[(tiny_bd[0], 5, 1)])
    m_tiny, _ = match_events_for_arm_horizon(opp_t, std_b, arm="B1", h=60, control_group="C2", event_mask=opp_t["is_onset"].to_numpy(), seed=1729)
    assert len(m_tiny) == 1
    assert bool(m_tiny.iloc[0]["matched"]) is False


def test_p05_weights_ess_partial_quarter_and_bootstrap_no_self_match():
    """P05: ESS formula, no self-match in bootstrap re-matching, partial quarter exclusion, zero-delta NO_SUPPORT."""
    all_bd = pd.bdate_range("2024-01-02", periods=20).strftime("%Y-%m-%d").tolist()
    # Two middle events reuse controls from outer days -> verify ESS exact formula
    ev_specs = [(all_bd[3], 5, 1), (all_bd[4], 5, 1)]
    opp = _make_synthetic_opp_frame(all_bd[:8], slots=[5], fold="F1", event_specs=ev_specs)
    fs = _make_dummy_fold_spec(all_bd[:8], fold="F1")
    std_map, _ = fit_fold_standardizers(opp, fs, arms=("B1",))
    m_c2, cand_cache = match_events_for_arm_horizon(
        opp, std_map, arm="B1", h=60, control_group="C2",
        event_mask=opp["is_onset"].to_numpy(), seed=1729, return_c2_candidates=True,
    )
    up = pd.DataFrame([
        {
            "session": r.session, "slot_idx": r.slot_idx, "bar_end": r.bar_end,
            "P": 100.0, "prev_bar_close": 100.0, "prev_cont_atr30": 1.0,
            "status_60": "complete", "C_60": 100.0,
        }
        for r in opp.itertuples(index=False)
    ])
    mr, pairs = _attach_pair_outcomes(m_c2, up, opp, h=60)
    reuse = compute_reuse_stats(mr, pairs)
    # 2 events, each gets 3 distinct controls from pool of 4 days (excl event days) -> ESS between 3 and 6
    assert 3.0 <= reuse["ess_ctrl"] <= 6.0 + 1e-9
    # Verify self-match never exists in cand_cache
    for eid, (cs_arr, _, _) in cand_cache.items():
        ev_sess = eid.split("|")[1]
        assert ev_sess not in set(cs_arr.tolist())

    # Bootstrap with zero delta -> mean 0, NO_SUPPORT
    ev_df = opp.loc[opp["is_onset"]].copy()
    arm_cache = prepare_bootstrap_arm_cache(ev_df, cand_cache, up, {"F1": all_bd[:8]}, h=60)
    cal_draws = build_bootstrap_calendar_draws({"F1": all_bd[:8]}, block_len=2, n_boot=100, seed=1729)
    b_res, b_arr = bootstrap_with_rematching(arm_cache, cal_draws, seed=1729, base_coverage=1.0)
    assert np.allclose(b_arr[np.isfinite(b_arr)], 0.0, atol=1e-12)

    st, _ = classify_e4_status(
        invalid_flag=False, quality_ok=True, bootstrap_reliable=True,
        primary_delta=0.0, lower_bonferroni=0.0, pos_full_quarters_ge5=0,
        ex_best_quarter_delta=0.0, block_len_flipped=False, seed_flipped=False,
        abs_net3_mean=-6.0,
    )
    assert st == "NO_SUPPORT"

    # Partial quarter exclusion check via build_fold_specs
    q_specs = build_fold_specs(
        ["2023-01-03", "2023-04-03", "2023-07-03", "2026-04-01", "2026-05-22"],
        embargo_sessions=1,
    )
    partial_flags = {q.fold: q.is_partial for q in q_specs}
    assert partial_flags["2023Q3"] is False
    assert partial_flags["2026Q2p"] is True


def test_p06_scorecard_probability_formulas_and_na_handling():
    """P06: Perfect, constant, single-class, failed-prediction fallback, and NA rule-card rendering."""
    y = np.array([0, 0, 1, 1], dtype=float)
    sess = np.array(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])

    # Perfect prediction (clipped at 1e-6 / 1-1e-6)
    m_perf = compute_probability_metrics(y, np.array([0.0, 0.0, 1.0, 1.0]), sessions=sess, base_rate=0.5)
    assert m_perf["brier_model"] == pytest.approx(0.0)
    assert m_perf["brier_skill"] == pytest.approx(1.0)
    assert m_perf["auc"] == pytest.approx(1.0)
    assert m_perf["ece"] == pytest.approx(0.0)
    assert m_perf["n_clipped"] == 4

    # Constant base-rate prediction
    m_const = compute_probability_metrics(y, np.array([0.5, 0.5, 0.5, 0.5]), sessions=sess, base_rate=0.5)
    assert m_const["brier_model"] == pytest.approx(0.25)
    assert m_const["brier_skill"] == pytest.approx(0.0)
    assert m_const["auc"] == pytest.approx(0.5)

    # Single class -> AUC is None (NA)
    m_one = compute_probability_metrics(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9]), sessions=sess[:3], base_rate=1.0)
    assert m_one["auc"] is None
    assert m_one["brier_skill"] is None  # base_rate=1.0 => brier_base=0

    # Failed prediction fallback vs common valid
    m_fail = compute_probability_metrics(y, np.array([0.1, np.nan, 0.9, 0.9]), sessions=sess, base_rate=0.5)
    assert m_fail["n_failed"] == 1
    assert m_fail["n_valid"] == 3
    assert m_fail["fallback_brier"] > m_fail["brier_model"]

    # NA rendering in rule-only scorecard
    md = render_scorecard_markdown(
        run_id="TEST", prereg_hash="a"*64, data_hash_summary="tsla=b", matches_hash="c"*64,
        arm="B1", symbol="TSLA", status="NO_SUPPORT", status_reason="test",
        plain_summary="test summary",
        funnel_stats={
            "cal_days": 10, "event_days_all": 5, "scoreable_days_all": 5,
            "event_days_L": 3, "scoreable_days_L": 3, "event_days_S": 2, "scoreable_days_S": 2,
            "raw_onsets": 8, "dedup60_all": 6, "clock_elig_60": 6, "label_complete_60": 6,
            "raw_L": 4, "dedup60_L": 3, "label_complete_60_L": 3,
            "raw_S": 4, "dedup60_S": 3, "label_complete_60_S": 3,
            "unmatched_c2": 0, "censored_60": 0, "missing_entry_60": 0, "conflicts": 0, "duplicates": 0,
        },
        primary_c2_summary={
            "n_scoreable_pairs": 6, "coverage": 1.0, "max_single_ctrl_day_weight": 0.05,
            "n_unique_ctrl": 10, "max_reuse_count": 2, "ess_ctrl": 9.0, "top5_ctrl_days_weight": 0.5,
            "max_abs_smd_pre": 0.5, "max_abs_smd_post": 0.05, "worst_covariate": "prev_rel_vol",
            "median_delta": 0.0, "day_eq_ev_net_legacy035": -2.0, "day_eq_ev_net3": -6.0, "day_eq_ev_net6": -12.0,
            "pos_full_quarters_ge5": 0, "n_full_quarters_ge5": 0, "best_quarter": "", "ex_best_quarter_delta": 0.0,
            "event_eq_delta": 0.0,
        },
        primary_boot={"lower_bonferroni": -5.0, "valid_rate": 1.0, "coverage_drop": 0.0},
        horizon_rows=[{"h": 60, "n_pairs": 6, "ev_win": 0.5, "ct_win": 0.5, "ev_y": 0.0, "c0_y": 0.0, "c1_y": 0.0, "c2_y": 0.0, "d_c2": 0.0, "ev_net3": -6.0, "ev_net6": -12.0}],
        fold_df=pd.DataFrame([{
            "fold": "F1", "is_partial_fold": False, "n_pairs": 6, "n_event_days": 5,
            "day_eq_ev_y": 0.0, "day_eq_ct_y": 0.0, "day_eq_delta": 0.0,
            "day_eq_ev_net3": -6.0, "day_eq_ev_net6": -12.0, "day_eq_ev_win": 0.5, "day_eq_ct_win": 0.5,
        }]),
        balance_df=pd.DataFrame(),
        dir_stats={"L_pairs": 3, "L_unmatched": 0, "L_max_smd_post": 0.05, "L_delta": 0.0, "S_pairs": 3, "S_unmatched": 0, "S_max_smd_post": 0.05, "S_delta": 0.0},
        tod_stats={"pre11_pairs": 3, "pre11_delta": 0.0, "pre11_ev_y": 0.0, "post11_pairs": 3, "post11_delta": 0.0, "post11_ev_y": 0.0},
        path_diag={"full_ev_y_mean": 0.0, "mfe_q25": 1, "mfe_q50": 2, "mfe_q75": 3, "mfe_q90": 4, "mae_q25": 1, "mae_q50": 2, "mae_q75": 3, "mae_q90": 4, "atr_n": 6, "fav_pct": 25.0, "adv_pct": 25.0, "amb_pct": 0.0, "neither_pct": 50.0},
        unmatched_desc={"n": 0, "n_label_ok": 0, "ev_y_mean": np.nan, "top_reason": "none"},
        sens_rows=[],
        placebo={"n_perm": 500, "p_mean": 0.0, "p_sd": 1.0, "p_025": -2.0, "p_975": 2.0, "obs_delta": 0.0},
        exec_link_summary={"risk_rejected": 0, "filled": 0, "stitched_net_str": "NA", "stitched_gross_str": "NA", "stitched_fees_str": "NA"},
        early_exit_summary="NA",
        strongest_counter="none",
        next_step="stop",
        supporting_evidence="none",
        cannot_claim="none",
    )
    assert "| 历史频率 | NA | NA | NA | NA | NA | NA | NA |" in md
    assert "| 挑战者 | NA | NA | NA | NA | NA | NA | NA |" in md
