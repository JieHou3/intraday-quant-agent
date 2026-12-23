"""R4 Route B (DISC-0 & DISC-1): Signal-free 3m universe, 32 causal features, and separate labels.

Strictly causal:
- Primary key: (symbol, session, bar_end_utc).
- decision_at = bar_end_utc + 1s; expected_entry_at = bar_end_utc + 1min;
  label_end = expected_entry_at + 60min <= session_close_utc - 10min.
- NEVER reads t0 open price, post-trigger impulse, future bars, or current-day `is_full_session`
  in any feature or eligibility column.
- Labels live in a separate DataFrame (`labels_df`) and are NEVER merged into `R4_FEATURE_NAMES`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from research.data import (
    aggregate_session_bars,
    build_data_bundle,
    filter_rth_1m,
    get_session_info,
)
from research.event_study import (
    FOLD_DEFS,
    FoldSpec,
    build_fold_specs,
    build_unsigned_path_table,
)
from research.features import build_features

R4_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "time_pos": (
        "tp_frac_day",
        "tp_sin_day",
        "tp_cos_day",
        "tp_dist_open_atr",
        "tp_dist_prev_high_atr",
        "tp_dist_prev_low_atr",
        "tp_dist_prev_close_atr",
        "tp_dist_or_high_atr",
        "tp_dist_or_low_atr",
    ),
    "trend": (
        "tr_logret_1",
        "tr_logret_5",
        "tr_logret_10",
        "tr_logret_20",
        "tr_er_10",
        "tr_dist_ema24_atr",
        "tr_ret_15m_last",
        "tr_ret_60m_last",
    ),
    "volatility": (
        "vo_atr30_pct",
        "vo_range_atr",
        "vo_rv5_rv20_ratio",
        "vo_open_gap_prev_close",
    ),
    "price_action": (
        "pa_signed_body_frac",
        "pa_upper_wick_frac",
        "pa_lower_wick_frac",
        "pa_dist_prev10_high_atr",
        "pa_dist_prev10_low_atr",
        "pa_dist_latest_swing_atr",
    ),
    "volume": (
        "vl_rel_slot_med20",
        "vl_vol5_prev5_ratio",
    ),
    "market": (
        "mk_qqq_ret15",
        "mk_spy_ret15",
        "mk_tsla_minus_qqq_ret15",
    ),
}

R4_FEATURE_NAMES: tuple[str, ...] = tuple(
    col for grp in R4_FEATURE_GROUPS.values() for col in grp
)
assert len(R4_FEATURE_NAMES) == 32, f"Expected 32 features, got {len(R4_FEATURE_NAMES)}"

FORBIDDEN_FEATURE_TOKENS: tuple[str, ...] = (
    "y30", "y60", "y120", "label_", "mfe_", "mae_", "rv60", "atr_hit",
    "is_full_session", "trigger_impulse", "matched", "ctrl_", "c60",
)

FEATURE_DESCRIPTIONS: dict[str, tuple[str, str, str]] = {
    "tp_frac_day": ("time_pos", "fraction", "(bar_end - open) / (close - open)"),
    "tp_sin_day": ("time_pos", "unitless", "sin(2*pi*tp_frac_day)"),
    "tp_cos_day": ("time_pos", "unitless", "cos(2*pi*tp_frac_day)"),
    "tp_dist_open_atr": ("time_pos", "ATR", "(close - session_open_px) / cont_atr30"),
    "tp_dist_prev_high_atr": ("time_pos", "ATR", "(close - prev_day_high) / cont_atr30"),
    "tp_dist_prev_low_atr": ("time_pos", "ATR", "(close - prev_day_low) / cont_atr30"),
    "tp_dist_prev_close_atr": ("time_pos", "ATR", "(close - prev_day_close) / cont_atr30"),
    "tp_dist_or_high_atr": ("time_pos", "ATR", "(close - or_high) / cont_atr30; NaN before 09:48 bar_end"),
    "tp_dist_or_low_atr": ("time_pos", "ATR", "(close - or_low) / cont_atr30; NaN before 09:48 bar_end"),
    "tr_logret_1": ("trend", "log_ret", "3m 1-bar contiguous log return"),
    "tr_logret_5": ("trend", "log_ret", "3m 5-bar (15m) contiguous log return"),
    "tr_logret_10": ("trend", "log_ret", "3m 10-bar (30m) contiguous log return"),
    "tr_logret_20": ("trend", "log_ret", "3m 20-bar (60m) contiguous log return"),
    "tr_er_10": ("trend", "ratio", "10-bar Kaufman efficiency ratio"),
    "tr_dist_ema24_atr": ("trend", "ATR", "(close - cont_ema24) / cont_atr30"),
    "tr_ret_15m_last": ("trend", "log_ret", "log(close/open) of latest completed 15m bar <= bar_end"),
    "tr_ret_60m_last": ("trend", "log_ret", "log(close/open) of latest completed non-stub 60m bar <= bar_end"),
    "vo_atr30_pct": ("volatility", "ratio", "cont_atr30 / close"),
    "vo_range_atr": ("volatility", "ATR", "(high - low) / cont_atr30"),
    "vo_rv5_rv20_ratio": ("volatility", "ratio", "sqrt(sum r^2 last 5) / sqrt(sum r^2 last 20)"),
    "vo_open_gap_prev_close": ("volatility", "log_ret", "log(session_open_px / prev_day_close)"),
    "pa_signed_body_frac": ("price_action", "fraction", "(close - open) / (high - low)"),
    "pa_upper_wick_frac": ("price_action", "fraction", "(high - max(open, close)) / (high - low)"),
    "pa_lower_wick_frac": ("price_action", "fraction", "(min(open, close) - low) / (high - low)"),
    "pa_dist_prev10_high_atr": ("price_action", "ATR", "(close - prev10_high) / cont_atr30"),
    "pa_dist_prev10_low_atr": ("price_action", "ATR", "(close - prev10_low) / cont_atr30"),
    "pa_dist_latest_swing_atr": ("price_action", "ATR", "(close - latest_confirmed_s3_pivot) / cont_atr30"),
    "vl_rel_slot_med20": ("volume", "ratio", "volume / 20-complete-day same-slot median"),
    "vl_vol5_prev5_ratio": ("volume", "ratio", "sum(vol[t-4..t]) / sum(vol[t-9..t-5])"),
    "mk_qqq_ret15": ("market", "log_ret", "QQQ synchronous 5-bar (15m) complete log return ending at bar_end"),
    "mk_spy_ret15": ("market", "log_ret", "SPY synchronous 5-bar (15m) complete log return ending at bar_end"),
    "mk_tsla_minus_qqq_ret15": ("market", "log_ret", "tr_logret_5 - mk_qqq_ret15"),
}


def build_feature_dictionary() -> pd.DataFrame:
    rows = []
    for idx, col in enumerate(R4_FEATURE_NAMES, start=1):
        grp, unit, desc = FEATURE_DESCRIPTIONS[col]
        rows.append({"idx": idx, "feature": col, "group": grp, "unit": unit, "formula": desc})
    return pd.DataFrame(rows)


def assert_no_label_columns(cols: list[str] | tuple[str, ...] | pd.Index) -> None:
    """Hard guardrail preventing any label/future column from entering a feature matrix."""
    for c in cols:
        cl = str(c).lower()
        for tok in FORBIDDEN_FEATURE_TOKENS:
            if tok in cl:
                raise AssertionError(f"Forbidden label/future column detected in features: {c}")


def _contiguous_lag_logret(close: np.ndarray, is_comp: np.ndarray, sessions: np.ndarray, slots: np.ndarray, is_early: np.ndarray, lag: int) -> np.ndarray:
    """Compute log(close[t] / close[t-lag]) strictly across contiguous complete RTH 3m bars."""
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    # Track run-length of contiguous complete bars
    run_len = np.zeros(n, dtype=np.int32)
    for i in range(n):
        if not is_comp[i]:
            continue
        if i == 0 or not is_comp[i - 1]:
            run_len[i] = 1
        else:
            if sessions[i] == sessions[i - 1]:
                contig = (slots[i] == slots[i - 1] + 1)
            else:
                prev_last = 69 if is_early[i - 1] else 129
                contig = (slots[i - 1] == prev_last) and (slots[i] == 0)
            run_len[i] = (run_len[i - 1] + 1) if contig else 1
        if run_len[i] > lag and np.isfinite(close[i]) and np.isfinite(close[i - lag]) and close[i] > 0 and close[i - lag] > 0:
            out[i] = math.log(close[i] / close[i - lag])
    return out


def _contiguous_rv_ratio(r1: np.ndarray, is_comp: np.ndarray, sessions: np.ndarray, slots: np.ndarray, is_early: np.ndarray) -> np.ndarray:
    n = len(r1)
    out = np.full(n, np.nan, dtype=float)
    r_ok = np.isfinite(r1)
    run_len = np.zeros(n, dtype=np.int32)
    for i in range(n):
        if not (is_comp[i] and r_ok[i]):
            continue
        if i == 0 or not (is_comp[i - 1] and r_ok[i - 1]):
            run_len[i] = 1
        else:
            if sessions[i] == sessions[i - 1]:
                contig = (slots[i] == slots[i - 1] + 1)
            else:
                prev_last = 69 if is_early[i - 1] else 129
                contig = (slots[i - 1] == prev_last) and (slots[i] == 0)
            run_len[i] = (run_len[i - 1] + 1) if contig else 1
        if run_len[i] >= 20:
            rv5_sq = float(np.sum(r1[i - 4 : i + 1] ** 2))
            rv20_sq = float(np.sum(r1[i - 19 : i + 1] ** 2))
            if rv20_sq > 0.0:
                out[i] = math.sqrt(rv5_sq / rv20_sq)
    return out


def _contiguous_vol5_ratio(vol: np.ndarray, is_comp: np.ndarray, sessions: np.ndarray, slots: np.ndarray, is_early: np.ndarray) -> np.ndarray:
    n = len(vol)
    out = np.full(n, np.nan, dtype=float)
    run_len = np.zeros(n, dtype=np.int32)
    for i in range(n):
        if not (is_comp[i] and np.isfinite(vol[i])):
            continue
        if i == 0 or not (is_comp[i - 1] and np.isfinite(vol[i - 1])):
            run_len[i] = 1
        else:
            if sessions[i] == sessions[i - 1]:
                contig = (slots[i] == slots[i - 1] + 1)
            else:
                prev_last = 69 if is_early[i - 1] else 129
                contig = (slots[i - 1] == prev_last) and (slots[i] == 0)
            run_len[i] = (run_len[i - 1] + 1) if contig else 1
        if run_len[i] >= 10:
            v_cur = float(np.sum(vol[i - 4 : i + 1]))
            v_prv = float(np.sum(vol[i - 9 : i - 4]))
            if v_prv > 0.0:
                out[i] = v_cur / v_prv
    return out


def _compute_aux_ret15(aux_rth_1m: pd.DataFrame | None, col_name: str) -> pd.DataFrame:
    """Compute strictly synchronous 5-bar (15m) RTH 3m log return keyed by bar_end_utc."""
    if aux_rth_1m is None or aux_rth_1m.empty:
        return pd.DataFrame(columns=["bar_end_utc", col_name])
    rth = aux_rth_1m if "session" in aux_rth_1m.columns else filter_rth_1m(aux_rth_1m)
    b3 = aggregate_session_bars(rth, 3, require_complete=False).sort_index().reset_index(drop=True)
    ret5 = _contiguous_lag_logret(
        b3["close"].to_numpy(dtype=float),
        b3["is_complete"].to_numpy(dtype=bool),
        b3["session"].astype(str).to_numpy(),
        b3["slot_idx"].to_numpy(dtype=np.int32),
        b3["is_early_close"].to_numpy(dtype=bool),
        lag=5,
    )
    return pd.DataFrame({
        "bar_end_utc": pd.to_datetime(b3["bar_end"], utc=True),
        col_name: ret5,
    })


def _compute_realized_vol_60m_bps(rth_1m: pd.DataFrame, ref_df: pd.DataFrame, processing_delay_sec: float = 1.0) -> np.ndarray:
    """Compute realized 1m log-return volatility (bps) over [t0, t0+60m) for complete windows."""
    n = len(ref_df)
    rv = np.full(n, np.nan, dtype=float)
    avail_ns = pd.DatetimeIndex(pd.to_datetime(ref_df["bar_end_utc"], utc=True) + pd.to_timedelta(processing_delay_sec, unit="s")).as_unit("ns").asi8
    t0_ns = ((avail_ns + 59_999_999_999) // 60_000_000_000) * 60_000_000_000
    min_ns = 60_000_000_000
    sess_np = ref_df["session"].astype(str).to_numpy()

    m_by_sess: dict[str, tuple[int, int, np.ndarray, np.ndarray]] = {}
    for sess, g in rth_1m.groupby("session", sort=False):
        ts_ns = pd.DatetimeIndex(g.index).as_unit("ns").asi8
        cl = g["close"].to_numpy(dtype=float)
        t_base = int(ts_ns[0])
        span = int((int(ts_ns[-1]) - t_base) // min_ns) + 1
        d_cl = np.full(span, np.nan, dtype=float)
        offs = ((ts_ns - t_base) // min_ns).astype(np.int64)
        d_cl[offs] = cl
        m_by_sess[str(sess)] = (t_base, span, d_cl, np.isfinite(d_cl) & (d_cl > 0))

    for i in range(n):
        md = m_by_sess.get(sess_np[i])
        if md is None:
            continue
        t_base, span, d_cl, d_ok = md
        k0 = (int(t0_ns[i]) - t_base) // min_ns
        k1 = k0 + 60
        if k0 >= 0 and k1 <= span and d_ok[k0:k1].all():
            lr = np.diff(np.log(d_cl[k0:k1]))
            rv[i] = float(np.sqrt(np.sum(lr * lr)) * 10000.0)
    return rv


def build_r4_universe_and_labels(
    symbol_1m_raw: pd.DataFrame,
    qqq_1m_raw: pd.DataFrame | None = None,
    spy_1m_raw: pd.DataFrame | None = None,
    *,
    symbol: str = "TSLA",
    fold_defs: tuple[tuple[str, str, str, bool], ...] = FOLD_DEFS,
    processing_delay_sec: float = 1.0,
    eod_flatten_min: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, list[FoldSpec]]:
    """Build strictly separated (universe_df, labels_df, fold_specs) for Route B.

    - `universe_df` contains primary key, timestamps, fold, eligibility flags, and the exact
      32 causal numerical features (`R4_FEATURE_NAMES`). ZERO outcome/future columns.
    - `labels_df` contains primary key (`symbol`, `session`, `bar_end_utc`), `y60` primary label,
      and secondary diagnostic labels (`y30`, `y120`, `mfe_60`, `mae_60`, `rv60_bps`, `atr_hit_60`).
    """
    bundle = build_data_bundle(symbol_1m_raw, symbol=symbol, feed_label="sip")
    rth_1m = bundle["rth_1m"]
    bars_3m = bundle["bars_3m"]
    bars_15m = bundle["bars_15m"]
    bars_60m = bundle["bars_60m"]
    f = build_features(rth_1m, bars_3m=bars_3m, bars_15m=bars_15m, bars_60m=bars_60m).sort_index().reset_index(drop=True)

    all_sessions = sorted(f["session"].astype(str).unique())
    fold_specs = build_fold_specs(all_sessions, embargo_sessions=1, fold_defs=fold_defs)
    sess_to_fold: dict[str, str] = {}
    sess_to_partial: dict[str, bool] = {}
    for fs in fold_specs:
        for s in fs.score_sessions:
            sess_to_fold[s] = fs.fold
            sess_to_partial[s] = fs.is_partial

    sess_arr = f["session"].astype(str).to_numpy()
    slot_arr = f["slot_idx"].to_numpy(dtype=np.int32)
    is_comp = f["is_complete"].to_numpy(dtype=bool)
    is_early = f["is_early_close"].to_numpy(dtype=bool)
    o = f["open"].to_numpy(dtype=float)
    h = f["high"].to_numpy(dtype=float)
    l = f["low"].to_numpy(dtype=float)
    c = f["close"].to_numpy(dtype=float)
    vol = f["volume"].to_numpy(dtype=float)
    atr = f["cont_atr30"].to_numpy(dtype=float)
    ema = f["cont_ema24"].to_numpy(dtype=float)
    er10 = f["cont_er10"].to_numpy(dtype=float)

    bar_end_utc = pd.to_datetime(f["bar_end"], utc=True)
    sess_open_utc = pd.Series([get_session_info(s).open_utc for s in sess_arr])
    sess_close_utc = pd.to_datetime(f["session_close_utc"], utc=True)
    decision_at = bar_end_utc + pd.to_timedelta(processing_delay_sec, unit="s")
    avail_ns = pd.DatetimeIndex(decision_at).as_unit("ns").asi8
    t0_ns = ((avail_ns + 59_999_999_999) // 60_000_000_000) * 60_000_000_000
    expected_entry_at = pd.DatetimeIndex(t0_ns, tz="UTC")
    label_end_60 = expected_entry_at + pd.Timedelta(minutes=60)
    planned_flat = sess_close_utc - pd.Timedelta(minutes=eod_flatten_min)
    clock_elig_60 = np.asarray(label_end_60 <= planned_flat, dtype=bool)

    # Session open price strictly known by current bar (slot 0 open only!)
    slot0_open_map = {}
    for i in range(len(f)):
        if slot_arr[i] == 0 and np.isfinite(o[i]) and o[i] > 0:
            slot0_open_map[sess_arr[i]] = float(o[i])
    sess_open_px = np.array([slot0_open_map.get(s, np.nan) for s in sess_arr], dtype=float)

    # Safe ATR denominator
    atr_ok = np.isfinite(atr) & (atr > 0.0)
    atr_s = np.where(atr_ok, atr, np.nan)
    rng = h - l
    rng_ok = np.isfinite(rng) & (rng > 0.0)

    # Group 1: time_pos
    dur_sec = (sess_close_utc - sess_open_utc).dt.total_seconds().to_numpy(dtype=float)
    tp_frac = (bar_end_utc - sess_open_utc).dt.total_seconds().to_numpy(dtype=float) / dur_sec
    tp_sin = np.sin(2.0 * math.pi * tp_frac)
    tp_cos = np.cos(2.0 * math.pi * tp_frac)
    tp_d_open = (c - sess_open_px) / atr_s
    tp_d_pdh = (c - f["prev_day_high"].to_numpy(dtype=float)) / atr_s
    tp_d_pdl = (c - f["prev_day_low"].to_numpy(dtype=float)) / atr_s
    tp_d_pdc = (c - f["prev_day_close"].to_numpy(dtype=float)) / atr_s
    # OR is strictly NaN before slot_idx >= 5 (already enforced by build_features, double-guard here!)
    or_vis = slot_arr >= 5
    tp_d_orh = np.where(or_vis, (c - f["or_high"].to_numpy(dtype=float)) / atr_s, np.nan)
    tp_d_orl = np.where(or_vis, (c - f["or_low"].to_numpy(dtype=float)) / atr_s, np.nan)

    # Group 2: trend
    tr_r1 = _contiguous_lag_logret(c, is_comp, sess_arr, slot_arr, is_early, 1)
    tr_r5 = _contiguous_lag_logret(c, is_comp, sess_arr, slot_arr, is_early, 5)
    tr_r10 = _contiguous_lag_logret(c, is_comp, sess_arr, slot_arr, is_early, 10)
    tr_r20 = _contiguous_lag_logret(c, is_comp, sess_arr, slot_arr, is_early, 20)
    tr_d_ema = (c - ema) / atr_s

    # Latest completed 15m and non-stub 60m log(close/open) backward merge_asof
    be_df = pd.DataFrame({"bar_end_utc": bar_end_utc}).sort_values("bar_end_utc").reset_index()
    for bdf, out_col, drop_stub in ((bars_15m, "tr_ret_15m_last", False), (bars_60m, "tr_ret_60m_last", True)):
        if bdf.empty:
            be_df[out_col] = np.nan
            continue
        valid_m = bdf["is_complete"].to_numpy(dtype=bool)
        if drop_stub:
            valid_m = valid_m & (~bdf["is_stub"].to_numpy(dtype=bool))
        sub = bdf.loc[valid_m].copy()
        if sub.empty:
            be_df[out_col] = np.nan
            continue
        sub["bar_end_utc"] = pd.to_datetime(sub["bar_end"], utc=True)
        sub[out_col] = np.where(
            (sub["open"].to_numpy(dtype=float) > 0) & (sub["close"].to_numpy(dtype=float) > 0),
            np.log(sub["close"].to_numpy(dtype=float) / sub["open"].to_numpy(dtype=float)),
            np.nan,
        )
        be_df = pd.merge_asof(
            be_df,
            sub[["bar_end_utc", out_col]].sort_values("bar_end_utc"),
            on="bar_end_utc",
            direction="backward",
            allow_exact_matches=True,
        )
    be_df = be_df.sort_values("index").reset_index(drop=True)
    tr_r15m_last = be_df["tr_ret_15m_last"].to_numpy(dtype=float)
    tr_r60m_last = be_df["tr_ret_60m_last"].to_numpy(dtype=float)

    # Group 3: volatility
    vo_atr_pct = np.where(c > 0, atr_s / c, np.nan)
    vo_rng_atr = rng / atr_s
    vo_rv_ratio = _contiguous_rv_ratio(tr_r1, is_comp, sess_arr, slot_arr, is_early)
    pdc_np = f["prev_day_close"].to_numpy(dtype=float)
    vo_gap = np.where((sess_open_px > 0) & (pdc_np > 0), np.log(sess_open_px / pdc_np), np.nan)

    # Group 4: price_action
    pa_body = np.where(rng_ok, (c - o) / np.where(rng_ok, rng, 1.0), 0.0)
    pa_uwick = np.where(rng_ok, (h - np.maximum(o, c)) / np.where(rng_ok, rng, 1.0), 0.0)
    pa_lwick = np.where(rng_ok, (np.minimum(o, c) - l) / np.where(rng_ok, rng, 1.0), 0.0)
    pa_d_p10h = (c - f["prev10_high"].to_numpy(dtype=float)) / atr_s
    pa_d_p10l = (c - f["prev10_low"].to_numpy(dtype=float)) / atr_s
    sh1 = f["s3_sh1"].to_numpy(dtype=float)
    sl1 = f["s3_sl1"].to_numpy(dtype=float)
    sh1_id = f["s3_sh1_id"].to_numpy(dtype=np.int64)
    sl1_id = f["s3_sl1_id"].to_numpy(dtype=np.int64)
    latest_piv = np.where(
        (sh1_id > sl1_id) & np.isfinite(sh1), sh1,
        np.where((sl1_id > sh1_id) & np.isfinite(sl1), sl1,
                 np.where((sh1_id >= 0) & (sh1_id == sl1_id) & np.isfinite(sh1) & np.isfinite(sl1), 0.5 * (sh1 + sl1), np.nan))
    )
    pa_d_piv = (c - latest_piv) / atr_s

    # Group 5: volume
    vl_rel = f["slot_vol_ratio"].to_numpy(dtype=float)
    vl_v5 = _contiguous_vol5_ratio(vol, is_comp, sess_arr, slot_arr, is_early)

    # Group 6: market (synchronous exact bar_end_utc join — NEVER looks forward!)
    qqq_rth = filter_rth_1m(qqq_1m_raw) if (qqq_1m_raw is not None and not qqq_1m_raw.empty) else None
    spy_rth = filter_rth_1m(spy_1m_raw) if (spy_1m_raw is not None and not spy_1m_raw.empty) else None
    qqq_df = _compute_aux_ret15(qqq_rth, "mk_qqq_ret15")
    spy_df = _compute_aux_ret15(spy_rth, "mk_spy_ret15")
    mkt_m = pd.DataFrame({"bar_end_utc": bar_end_utc}).merge(qqq_df, on="bar_end_utc", how="left").merge(spy_df, on="bar_end_utc", how="left")
    mk_qqq = mkt_m["mk_qqq_ret15"].to_numpy(dtype=float)
    mk_spy = mkt_m["mk_spy_ret15"].to_numpy(dtype=float)
    mk_spread = tr_r5 - mk_qqq

    # Hard ex-ante feature_ready (NEVER depends on future 1m bars or is_full_session!)
    px_ok = np.isfinite(c) & (c > 0.0) & np.isfinite(h) & np.isfinite(l) & (h >= l)
    feature_ready = is_comp & px_ok & atr_ok
    elig_reason = np.where(
        ~is_comp, "INCOMPLETE_3M_BAR",
        np.where(~px_ok, "INVALID_PRICE",
                 np.where(~atr_ok, "WARMUP_ATR30",
                          np.where(~clock_elig_60, "EOD_CLOCK_CUTOFF", "OK"))),
    )

    # Ex-ante 60m non-overlapping clock subset indicator
    is_nonov = np.zeros(len(f), dtype=bool)
    last_s = None
    last_t0 = -1
    win_ns = 60 * 60 * 1_000_000_000
    for i in range(len(f)):
        if not (feature_ready[i] and clock_elig_60[i]):
            continue
        if sess_arr[i] != last_s:
            last_s = sess_arr[i]
            last_t0 = int(t0_ns[i])
            is_nonov[i] = True
        elif int(t0_ns[i]) - last_t0 >= win_ns:
            last_t0 = int(t0_ns[i])
            is_nonov[i] = True

    universe_df = pd.DataFrame({
        "symbol": symbol,
        "session": sess_arr,
        "bar_end_utc": bar_end_utc,
        "slot_idx": slot_arr,
        "minute_of_day": f["minute_of_day"].to_numpy(dtype=np.int32),
        "et_half_hour": (f["minute_of_day"].to_numpy(dtype=np.int32) // 30).astype(np.int32),
        "is_early_close": is_early,
        "fold": pd.Series(sess_arr).map(sess_to_fold).fillna("").to_numpy(),
        "is_partial_fold": pd.Series(sess_arr).map(sess_to_partial).eq(True).to_numpy(dtype=bool),
        "decision_at": decision_at,
        "expected_entry_at": expected_entry_at,
        "label_end": label_end_60,
        "label_available_at": label_end_60,
        "feature_ready": feature_ready,
        "clock_eligible_60": clock_elig_60,
        "is_nonoverlap_60m": is_nonov,
        "eligibility_reason": elig_reason,
        # Exact 32 features
        "tp_frac_day": tp_frac,
        "tp_sin_day": tp_sin,
        "tp_cos_day": tp_cos,
        "tp_dist_open_atr": tp_d_open,
        "tp_dist_prev_high_atr": tp_d_pdh,
        "tp_dist_prev_low_atr": tp_d_pdl,
        "tp_dist_prev_close_atr": tp_d_pdc,
        "tp_dist_or_high_atr": tp_d_orh,
        "tp_dist_or_low_atr": tp_d_orl,
        "tr_logret_1": tr_r1,
        "tr_logret_5": tr_r5,
        "tr_logret_10": tr_r10,
        "tr_logret_20": tr_r20,
        "tr_er_10": er10,
        "tr_dist_ema24_atr": tr_d_ema,
        "tr_ret_15m_last": tr_r15m_last,
        "tr_ret_60m_last": tr_r60m_last,
        "vo_atr30_pct": vo_atr_pct,
        "vo_range_atr": vo_rng_atr,
        "vo_rv5_rv20_ratio": vo_rv_ratio,
        "vo_open_gap_prev_close": vo_gap,
        "pa_signed_body_frac": pa_body,
        "pa_upper_wick_frac": pa_uwick,
        "pa_lower_wick_frac": pa_lwick,
        "pa_dist_prev10_high_atr": pa_d_p10h,
        "pa_dist_prev10_low_atr": pa_d_p10l,
        "pa_dist_latest_swing_atr": pa_d_piv,
        "vl_rel_slot_med20": vl_rel,
        "vl_vol5_prev5_ratio": vl_v5,
        "mk_qqq_ret15": mk_qqq,
        "mk_spy_ret15": mk_spy,
        "mk_tsla_minus_qqq_ret15": mk_spread,
    })
    assert_no_label_columns(R4_FEATURE_NAMES)

    # Strictly separate labels table (NEVER merged into R4_FEATURE_NAMES!)
    prev_atr_arr = f["cont_atr30"].shift(1).to_numpy(dtype=float)
    prev_cl_arr = f["close"].shift(1).to_numpy(dtype=float)
    ref_df = pd.DataFrame({
        "session": sess_arr,
        "slot_idx": slot_arr,
        "bar_end": bar_end_utc,
        "bar_end_utc": bar_end_utc,
        "session_close_utc": sess_close_utc,
        "prev_cont_atr30": prev_atr_arr,
        "tsla_prev_close": prev_cl_arr,
    })
    up = build_unsigned_path_table(
        rth_1m, ref_df, horizons=(30, 60, 120),
        processing_delay_sec=processing_delay_sec, eod_flatten_min=eod_flatten_min,
    )
    rv60_bps = _compute_realized_vol_60m_bps(rth_1m, ref_df, processing_delay_sec=processing_delay_sec)

    p0 = up["P"].to_numpy(dtype=float)
    c30 = up["C_30"].to_numpy(dtype=float)
    c60 = up["C_60"].to_numpy(dtype=float)
    c120 = up["C_120"].to_numpy(dtype=float)
    st30 = up["status_30"].to_numpy()
    st60 = up["status_60"].to_numpy()
    st120 = up["status_120"].to_numpy()
    ok60 = (st60 == "complete") & np.isfinite(p0) & (p0 > 0) & np.isfinite(c60)

    # Long & short 60m MFE/MAE in bps
    h60 = up["Hmax_60"].to_numpy(dtype=float)
    l60 = up["Lmin_60"].to_numpy(dtype=float)
    up_m = up["up_atr_min_60"].to_numpy(dtype=np.int32)
    dn_m = up["dn_atr_min_60"].to_numpy(dtype=np.int32)
    atr_hit_long = np.full(len(up), "NA_STATUS", dtype=object)
    for i in range(len(up)):
        if not ok60[i]:
            continue
        if not (np.isfinite(prev_atr_arr[i]) and prev_atr_arr[i] > 0):
            atr_hit_long[i] = "NA_NO_ATR"
            continue
        u, d = int(up_m[i]), int(dn_m[i])
        if u > 0 and d > 0:
            atr_hit_long[i] = "UP_FIRST" if u < d else ("DOWN_FIRST" if d < u else "AMBIGUOUS_SAME_1M")
        elif u > 0:
            atr_hit_long[i] = "UP_FIRST"
        elif d > 0:
            atr_hit_long[i] = "DOWN_FIRST"
        else:
            atr_hit_long[i] = "NEITHER"

    labels_df = pd.DataFrame({
        "symbol": symbol,
        "session": sess_arr,
        "bar_end_utc": bar_end_utc,
        "P": p0,
        "C60_over_P": np.where(ok60, c60 / p0, np.nan),
        "label_status_60": st60,
        "censored": (st60 == "censored") | (st60 == "missing_entry"),
        "y60": np.where(ok60, 10000.0 * (c60 / p0 - 1.0), np.nan),
        "y30": np.where((st30 == "complete") & np.isfinite(p0) & (p0 > 0), 10000.0 * (c30 / p0 - 1.0), np.nan),
        "y120": np.where((st120 == "complete") & np.isfinite(p0) & (p0 > 0), 10000.0 * (c120 / p0 - 1.0), np.nan),
        "long_mfe_60": np.where(ok60, np.maximum(0.0, 10000.0 * (h60 / p0 - 1.0)), np.nan),
        "long_mae_60": np.where(ok60, np.maximum(0.0, 10000.0 * (1.0 - l60 / p0)), np.nan),
        "short_mfe_60": np.where(ok60, np.maximum(0.0, 10000.0 * (1.0 - l60 / p0)), np.nan),
        "short_mae_60": np.where(ok60, np.maximum(0.0, 10000.0 * (h60 / p0 - 1.0)), np.nan),
        "rv60_bps": np.where(ok60, rv60_bps, np.nan),
        "atr_hit_60": atr_hit_long,
    })

    return universe_df, labels_df, fold_specs
