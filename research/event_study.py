"""R3-P0 Event Study: Opportunity universe, causal covariates, event extraction, and fixed-horizon labels.

Implements E0-E1 of 07_PREDICTION_STUDY.md strictly offline and causally:
- Reads only exposed RTH SIP data (<= 2026-05-22 ET).
- Never reads current-day `is_full_session` or future bars for eligibility, event detection,
  pre-trigger covariates, or de-overlapping.
- Computes unsigned 1m forward path arrays once per (session, slot_idx) for speed, then applies
  direction s in {+1, -1} vectorized when evaluating events or matched controls.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from research.data import (
    EARLY_CLOSE_DATES,
    aggregate_session_bars,
    build_data_bundle,
    filter_rth_1m,
)
from research.engine import CostSpec, EngineConfig, run_simulation
from research.features import build_features
from research.strategies import generate_decisions

PRIMARY_ARMS: tuple[str, ...] = ("B1", "PA02", "PA06")
HORIZONS: tuple[int, ...] = (15, 30, 60, 120)
COST_BPS_LEVELS: tuple[float, ...] = (0.0, 1.5, 3.0, 6.0)
R2_191D_START = "2025-08-20"
R2_191D_END = "2026-05-22"

# Exact mirror of research/run_r2_experiment.py WF_FOLDS (11 complete + 1 partial supplement)
FOLD_DEFS: tuple[tuple[str, str, str, bool], ...] = (
    ("2023Q3", "2023-07-01", "2023-09-30", False),
    ("2023Q4", "2023-10-01", "2023-12-31", False),
    ("2024Q1", "2024-01-01", "2024-03-31", False),
    ("2024Q2", "2024-04-01", "2024-06-30", False),
    ("2024Q3", "2024-07-01", "2024-09-30", False),
    ("2024Q4", "2024-10-01", "2024-12-31", False),
    ("2025Q1", "2025-01-01", "2025-03-31", False),
    ("2025Q2", "2025-04-01", "2025-06-30", False),
    ("2025Q3", "2025-07-01", "2025-09-30", False),
    ("2025Q4", "2025-10-01", "2025-12-31", False),
    ("2026Q1", "2026-01-01", "2026-03-31", False),
    ("2026Q2p", "2026-04-01", "2026-05-22", True),
)

_PREV_QUARTER_MAP: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "2023Q3": (("2023-01-01", "2023-03-31"), ("2023-04-01", "2023-06-30")),
    "2023Q4": (("2023-04-01", "2023-06-30"), ("2023-07-01", "2023-09-30")),
    "2024Q1": (("2023-07-01", "2023-09-30"), ("2023-10-01", "2023-12-31")),
    "2024Q2": (("2023-10-01", "2023-12-31"), ("2024-01-01", "2024-03-31")),
    "2024Q3": (("2024-01-01", "2024-03-31"), ("2024-04-01", "2024-06-30")),
    "2024Q4": (("2024-04-01", "2024-06-30"), ("2024-07-01", "2024-09-30")),
    "2025Q1": (("2024-07-01", "2024-09-30"), ("2024-10-01", "2024-12-31")),
    "2025Q2": (("2024-10-01", "2024-12-31"), ("2025-01-01", "2025-03-31")),
    "2025Q3": (("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30")),
    "2025Q4": (("2025-04-01", "2025-06-30"), ("2025-07-01", "2025-09-30")),
    "2026Q1": (("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31")),
    "2026Q2p": (("2025-10-01", "2025-12-31"), ("2026-01-01", "2026-03-31")),
}


@dataclass(frozen=True)
class FoldSpec:
    fold: str
    score_start: str
    score_end: str
    is_partial: bool
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    train_sessions: tuple[str, ...]
    embargo_train_val: tuple[str, ...]
    val_sessions: tuple[str, ...]
    embargo_val_score: tuple[str, ...]
    score_sessions: tuple[str, ...]


def build_fold_specs(
    all_sessions: Iterable[str],
    *,
    embargo_sessions: int = 1,
    fold_defs: tuple[tuple[str, str, str, bool], ...] = FOLD_DEFS,
) -> list[FoldSpec]:
    """Build quarterly walk-forward fold specs with 1-session embargoes at train|val and val|score."""
    sess_sorted = sorted(set(str(s) for s in all_sessions))
    specs: list[FoldSpec] = []
    for f_name, s_start, s_end, is_partial in fold_defs:
        score_s = tuple(s for s in sess_sorted if s_start <= s <= s_end)
        if not score_s:
            continue
        if f_name in _PREV_QUARTER_MAP:
            (tr_start, tr_end), (va_start, va_end) = _PREV_QUARTER_MAP[f_name]
            tr_raw = [s for s in sess_sorted if tr_start <= s <= tr_end]
            va_raw = [s for s in sess_sorted if va_start <= s <= va_end]
        else:
            prior = [s for s in sess_sorted if s < s_start]
            mid = len(prior) // 2
            tr_raw = prior[:mid]
            va_raw = prior[mid:]
            tr_start = tr_raw[0] if tr_raw else ""
            tr_end = tr_raw[-1] if tr_raw else ""
            va_start = va_raw[0] if va_raw else ""
            va_end = va_raw[-1] if va_raw else ""

        if embargo_sessions > 0 and len(tr_raw) > embargo_sessions:
            emb_tv = tuple(tr_raw[-embargo_sessions:])
            tr_s = tuple(tr_raw[:-embargo_sessions])
        else:
            emb_tv = ()
            tr_s = tuple(tr_raw)

        if embargo_sessions > 0 and len(va_raw) > embargo_sessions:
            emb_vs = tuple(va_raw[-embargo_sessions:])
            va_s = tuple(va_raw[:-embargo_sessions])
        else:
            emb_vs = ()
            va_s = tuple(va_raw)

        specs.append(
            FoldSpec(
                fold=f_name,
                score_start=s_start,
                score_end=s_end,
                is_partial=is_partial,
                train_start=tr_start,
                train_end=tr_end,
                val_start=va_start,
                val_end=va_end,
                train_sessions=tr_s,
                embargo_train_val=emb_tv,
                val_sessions=va_s,
                embargo_val_score=emb_vs,
                score_sessions=score_s,
            )
        )
    return specs


def _expected_last_3m_slot(session_str: str) -> int:
    return 69 if session_str in EARLY_CLOSE_DATES else 129


def _compute_single_symbol_pre_trigger(bars_3m: pd.DataFrame, *, prefix: str) -> pd.DataFrame:
    """Compute strictly causal pre-trigger 15m return (with source tag) at bar_start = bar_end - 3m.

    For each row (session d, slot_idx k), looks ONLY at completed 3m bars strictly prior to slot k:
      - k >= 5: close[d, k-1] / open[d, k-5] - 1, requiring all 5 bars k-5..k-1 complete -> INTRADAY_15M
      - k in 1..4: close[d, k-1] / open[d, 0] - 1, requiring all k bars 0..k-1 complete -> OPEN_TO_SLOT_{k}
      - k == 0: close[d_prev, last] / open[d_prev, last-4] - 1, requiring last-4..last complete -> PREV_EOD_15M
    Also returns prev_close (for trigger-bar impulse), prev_volume, prev_bar_end, and prev_slot_key.
    Never fills missing bars with 0.
    """
    if bars_3m.empty:
        return pd.DataFrame(
            columns=[
                "session", "slot_idx", f"{prefix}_ret15", f"{prefix}_ret_source",
                f"{prefix}_prev_close", f"{prefix}_prev_volume", f"{prefix}_prev_bar_end",
                f"{prefix}_prev_slot_idx", f"{prefix}_prev_session", f"{prefix}_prev_complete",
            ]
        )

    df = bars_3m.sort_values(["session", "slot_idx"]).reset_index(drop=True)
    sessions = sorted(df["session"].astype(str).unique())
    prev_sess_map: dict[str, str | None] = {sessions[0]: None}
    for i in range(1, len(sessions)):
        prev_sess_map[sessions[i]] = sessions[i - 1]

    # Fast lookup dict keyed by (session_str, int slot_idx) -> (open, close, volume, is_complete, bar_end)
    s_arr = df["session"].astype(str).to_numpy()
    k_arr = df["slot_idx"].to_numpy(dtype=np.int32)
    o_arr = df["open"].to_numpy(dtype=float)
    c_arr = df["close"].to_numpy(dtype=float)
    v_arr = df["volume"].to_numpy(dtype=float)
    comp_arr = df["is_complete"].to_numpy(dtype=bool)
    bend_ns = pd.DatetimeIndex(pd.to_datetime(df["bar_end"], utc=True)).as_unit("ns").asi8

    # Optional extra columns (for TSLA features)
    has_atr = "cont_atr30" in df.columns
    has_vmed = "slot_vol_med20" in df.columns
    atr_arr = df["cont_atr30"].to_numpy(dtype=float) if has_atr else None
    vmed_arr = df["slot_vol_med20"].to_numpy(dtype=float) if has_vmed else None

    lookup: dict[tuple[str, int], int] = {(s_arr[i], int(k_arr[i])): i for i in range(len(df))}

    n = len(df)
    ret15 = np.full(n, np.nan, dtype=float)
    ret_src = np.full(n, "MISSING", dtype=object)
    p_close = np.full(n, np.nan, dtype=float)
    p_vol = np.full(n, np.nan, dtype=float)
    p_bend_ns = np.full(n, np.iinfo(np.int64).min, dtype=np.int64)
    p_slot = np.full(n, -1, dtype=np.int32)
    p_sess = np.full(n, "", dtype=object)
    p_comp = np.zeros(n, dtype=bool)
    p_atr = np.full(n, np.nan, dtype=float) if has_atr else None
    p_vmed = np.full(n, np.nan, dtype=float) if has_vmed else None

    for i in range(n):
        d = s_arr[i]
        k = int(k_arr[i])
        if k >= 1:
            idx_prev = lookup.get((d, k - 1))
            if idx_prev is None or not comp_arr[idx_prev]:
                continue
            p_close[i] = c_arr[idx_prev]
            p_vol[i] = v_arr[idx_prev]
            p_bend_ns[i] = bend_ns[idx_prev]
            p_slot[i] = k - 1
            p_sess[i] = d
            p_comp[i] = True
            if has_atr:
                p_atr[i] = atr_arr[idx_prev]
            if has_vmed:
                p_vmed[i] = vmed_arr[idx_prev]

            if k >= 5:
                ok_win = True
                for j in range(k - 5, k):
                    idx_j = lookup.get((d, j))
                    if idx_j is None or not comp_arr[idx_j]:
                        ok_win = False
                        break
                if ok_win:
                    idx_start = lookup[(d, k - 5)]
                    o0 = o_arr[idx_start]
                    if np.isfinite(o0) and o0 > 0 and np.isfinite(c_arr[idx_prev]):
                        ret15[i] = c_arr[idx_prev] / o0 - 1.0
                        ret_src[i] = "INTRADAY_15M"
            else:
                ok_win = True
                for j in range(0, k):
                    idx_j = lookup.get((d, j))
                    if idx_j is None or not comp_arr[idx_j]:
                        ok_win = False
                        break
                if ok_win:
                    idx_start = lookup[(d, 0)]
                    o0 = o_arr[idx_start]
                    if np.isfinite(o0) and o0 > 0 and np.isfinite(c_arr[idx_prev]):
                        ret15[i] = c_arr[idx_prev] / o0 - 1.0
                        ret_src[i] = f"OPEN_TO_SLOT_{k}"
        else:
            d_prev = prev_sess_map.get(d)
            if d_prev is None:
                continue
            last_k = _expected_last_3m_slot(d_prev)
            idx_prev = lookup.get((d_prev, last_k))
            if idx_prev is None or not comp_arr[idx_prev]:
                continue
            p_close[i] = c_arr[idx_prev]
            p_vol[i] = v_arr[idx_prev]
            p_bend_ns[i] = bend_ns[idx_prev]
            p_slot[i] = last_k
            p_sess[i] = d_prev
            p_comp[i] = True
            if has_atr:
                p_atr[i] = atr_arr[idx_prev]
            if has_vmed:
                p_vmed[i] = vmed_arr[idx_prev]

            ok_win = True
            for j in range(last_k - 4, last_k + 1):
                idx_j = lookup.get((d_prev, j))
                if idx_j is None or not comp_arr[idx_j]:
                    ok_win = False
                    break
            if ok_win:
                idx_start = lookup[(d_prev, last_k - 4)]
                o0 = o_arr[idx_start]
                if np.isfinite(o0) and o0 > 0 and np.isfinite(c_arr[idx_prev]):
                    ret15[i] = c_arr[idx_prev] / o0 - 1.0
                    ret_src[i] = "PREV_EOD_15M"

    out = pd.DataFrame({
        "session": s_arr,
        "slot_idx": k_arr,
        f"{prefix}_ret15": ret15,
        f"{prefix}_ret_source": ret_src,
        f"{prefix}_prev_close": p_close,
        f"{prefix}_prev_volume": p_vol,
        f"{prefix}_prev_bar_end": pd.to_datetime(p_bend_ns, unit="ns", utc=True),
        f"{prefix}_prev_slot_idx": p_slot,
        f"{prefix}_prev_session": p_sess,
        f"{prefix}_prev_complete": p_comp,
    })
    if has_atr:
        out["prev_cont_atr30"] = p_atr
    if has_vmed:
        out["prev_slot_vol_med20"] = p_vmed
    return out


def compute_feature_ready(arm: str, f: pd.DataFrame) -> np.ndarray:
    """Exact prerequisite readiness indicator distinct from whether pattern triggered."""
    is_comp = f["is_complete"].to_numpy(dtype=bool)
    atr_ok = np.isfinite(f["cont_atr30"].to_numpy(dtype=float)) & (f["cont_atr30"].to_numpy(dtype=float) > 0)
    if arm == "B1":
        return (
            is_comp
            & atr_ok
            & np.isfinite(f["cont_ema24"].to_numpy(dtype=float))
            & np.isfinite(f["cont_rqk_slope"].to_numpy(dtype=float))
            & np.isfinite(f["cont_kama"].to_numpy(dtype=float))
            & np.isfinite(f["b1_long_stop"].to_numpy(dtype=float))
            & np.isfinite(f["b1_short_stop"].to_numpy(dtype=float))
        )
    if arm == "PA02":
        vmed = f["slot_vol_med20"].to_numpy(dtype=float)
        pdl = f["prev_day_low"].to_numpy(dtype=float)
        pdh = f["prev_day_high"].to_numpy(dtype=float)
        or_ok = f["or_ready"].to_numpy(dtype=bool)
        return is_comp & atr_ok & np.isfinite(vmed) & (vmed > 0) & ((np.isfinite(pdl) & np.isfinite(pdh)) | or_ok)
    if arm == "PA06":
        return (
            is_comp
            & atr_ok
            & np.isfinite(f["s3_sh1"].to_numpy(dtype=float))
            & np.isfinite(f["s3_sl1"].to_numpy(dtype=float))
            & np.isfinite(f["s15_sh2"].to_numpy(dtype=float))
            & np.isfinite(f["s15_sl2"].to_numpy(dtype=float))
            & np.isfinite(f["s60_sh2"].to_numpy(dtype=float))
            & np.isfinite(f["s60_sl2"].to_numpy(dtype=float))
        )
    raise ValueError(f"Unsupported arm for R3-P0 feature_ready: {arm}")


def build_base_bar_context(
    tsla_rth_1m: pd.DataFrame,
    qqq_rth_1m: pd.DataFrame | None = None,
    *,
    tsla_features: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build TSLA causal 3m feature frame and pre-trigger covariate context frame."""
    if "session" not in tsla_rth_1m.columns:
        tsla_rth_1m = filter_rth_1m(tsla_rth_1m)
    if tsla_features is None:
        bundle = build_data_bundle(tsla_rth_1m[["open", "high", "low", "close", "volume"]], symbol="TSLA", feed_label="sip")
        tsla_features = build_features(
            bundle["rth_1m"],
            bars_3m=bundle["bars_3m"],
            bars_15m=bundle["bars_15m"],
            bars_60m=bundle["bars_60m"],
        )

    tsla_pre = _compute_single_symbol_pre_trigger(tsla_features, prefix="tsla")
    tsla_pre["prev_atr_pct"] = np.where(
        np.isfinite(tsla_pre["tsla_prev_close"]) & (tsla_pre["tsla_prev_close"] > 0),
        tsla_pre["prev_cont_atr30"] / tsla_pre["tsla_prev_close"],
        np.nan,
    )
    tsla_pre["prev_rel_vol"] = np.where(
        np.isfinite(tsla_pre["prev_slot_vol_med20"]) & (tsla_pre["prev_slot_vol_med20"] > 0),
        tsla_pre["tsla_prev_volume"] / tsla_pre["prev_slot_vol_med20"],
        np.nan,
    )

    if qqq_rth_1m is not None and not qqq_rth_1m.empty:
        if "session" not in qqq_rth_1m.columns:
            qqq_rth_1m = filter_rth_1m(qqq_rth_1m)
        qqq_3m = aggregate_session_bars(qqq_rth_1m, 3, require_complete=False)
        qqq_pre = _compute_single_symbol_pre_trigger(qqq_3m, prefix="qqq")
        ctx = tsla_pre.merge(
            qqq_pre[["session", "slot_idx", "qqq_ret15", "qqq_ret_source", "qqq_prev_bar_end"]],
            on=["session", "slot_idx"],
            how="left",
        )
        ctx["qqq_ret_source"] = ctx["qqq_ret_source"].fillna("MISSING")
    else:
        ctx = tsla_pre.copy()
        ctx["qqq_ret15"] = np.nan
        ctx["qqq_ret_source"] = "MISSING"
        ctx["qqq_prev_bar_end"] = pd.NaT

    # Strict cross-symbol availability check: QQQ prev_bar_end must be <= TSLA bar_start (bar_end - 3m)
    # Wait: bar_end - 3m == tsla_prev_bar_end for contiguous slots; enforce exact match when both exist
    qqq_ok_time = (
        ctx["qqq_prev_bar_end"].notna()
        & ctx["tsla_prev_bar_end"].notna()
        & (pd.to_datetime(ctx["qqq_prev_bar_end"], utc=True) <= pd.to_datetime(ctx["tsla_prev_bar_end"], utc=True))
    )
    ctx.loc[~qqq_ok_time, ["qqq_ret15"]] = np.nan
    ctx.loc[~qqq_ok_time, ["qqq_ret_source"]] = "MISSING"

    ctx["raw_tsla_ret15"] = ctx["tsla_ret15"]
    ctx["raw_qqq_ret15"] = ctx["qqq_ret15"]
    ctx["tsla_ret_source"] = ctx["tsla_ret_source"].astype(str)
    ctx["qqq_ret_source"] = ctx["qqq_ret_source"].astype(str)
    ctx["context_ready"] = (
        np.isfinite(ctx["raw_tsla_ret15"].to_numpy(dtype=float))
        & np.isfinite(ctx["prev_atr_pct"].to_numpy(dtype=float))
        & np.isfinite(ctx["raw_qqq_ret15"].to_numpy(dtype=float))
        & np.isfinite(ctx["prev_rel_vol"].to_numpy(dtype=float))
        & (ctx["tsla_ret_source"].to_numpy() == ctx["qqq_ret_source"].to_numpy())
        & (ctx["tsla_ret_source"].to_numpy() != "MISSING")
    )
    return tsla_features, ctx


def _extract_arm_onsets(
    arm: str,
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute (is_onset, onset_type, raw_state, dup_count) strictly causally per session."""
    n = len(df)
    is_onset = np.zeros(n, dtype=bool)
    onset_type = np.full(n, "", dtype=object)
    raw_state = np.full(n, "", dtype=object)
    dup_count = 0

    sess_arr = df["session"].astype(str).to_numpy()
    slot_arr = df["slot_idx"].to_numpy(dtype=np.int32)
    comp_arr = df["is_complete"].to_numpy(dtype=bool)
    ready_arr = df["feature_ready"].to_numpy(dtype=bool)
    conf_arr = df["conflict"].to_numpy(dtype=bool)
    side_arr = df["intent_side"].to_numpy(dtype=np.int8)
    bend_arr = df["bar_end"].to_numpy()

    if arm == "B1":
        prev_sess = None
        expected_slot = 0
        known_prev_side: int | None = 0
        resync_needed = False
        session_had_ready = False

        for i in range(n):
            d = sess_arr[i]
            k = int(slot_arr[i])
            if d != prev_sess:
                prev_sess = d
                expected_slot = 0
                known_prev_side = 0
                resync_needed = False
                session_had_ready = False

            if k != expected_slot:
                resync_needed = True
                known_prev_side = None
            expected_slot = k + 1

            if (not comp_arr[i]) or conf_arr[i]:
                raw_state[i] = "CONFLICT" if conf_arr[i] else "INCOMPLETE_BAR"
                resync_needed = True
                known_prev_side = None
                continue

            if not ready_arr[i]:
                raw_state[i] = "NOT_READY_WARMUP" if not session_had_ready else "NOT_READY_GAP"
                if session_had_ready:
                    resync_needed = True
                    known_prev_side = None
                continue

            session_had_ready = True
            s = int(side_arr[i])
            if resync_needed:
                raw_state[i] = "RESYNC_AFTER_GAP_OR_CONFLICT"
                known_prev_side = s
                resync_needed = False
                continue

            if s == 0:
                raw_state[i] = "NEUTRAL"
                known_prev_side = 0
            elif k == 0 and known_prev_side == 0:
                is_onset[i] = True
                onset_type[i] = "SESSION_FIRST_NONZERO"
                raw_state[i] = "ONSET_FIRST"
                known_prev_side = s
            elif known_prev_side == 0:
                is_onset[i] = True
                onset_type[i] = "NEUTRAL_TO_NONZERO"
                raw_state[i] = "ONSET_FROM_NEUTRAL"
                known_prev_side = s
            elif known_prev_side == -s:
                is_onset[i] = True
                onset_type[i] = "DIRECTION_FLIP"
                raw_state[i] = "ONSET_FLIP"
                known_prev_side = s
            else:
                raw_state[i] = "CONTINUOUS_SAME_SIDE"
                known_prev_side = s
    else:
        seen: set[tuple[str, int]] = set()
        for i in range(n):
            if conf_arr[i]:
                raw_state[i] = "CONFLICT"
                continue
            if not comp_arr[i]:
                raw_state[i] = "INCOMPLETE_BAR"
                continue
            if not ready_arr[i]:
                raw_state[i] = "NOT_READY"
                continue
            s = int(side_arr[i])
            if s == 0:
                raw_state[i] = "NEUTRAL"
                continue
            key = (str(bend_arr[i]), s)
            if key in seen:
                dup_count += 1
                raw_state[i] = "DUPLICATE_TRIGGER"
                continue
            seen.add(key)
            is_onset[i] = True
            onset_type[i] = "SINGLE_TRIGGER"
            raw_state[i] = "ONSET_TRIGGER"

    return is_onset, onset_type, raw_state, dup_count


def _apply_clock_deoverlap(
    sessions: np.ndarray,
    t0_ns: np.ndarray,
    eligible_mask: np.ndarray,
    window_min: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure time-based de-overlapping within session, regardless of direction.

    Returns (kept_mask, overlap_mask).
    """
    n = len(sessions)
    kept = np.zeros(n, dtype=bool)
    overlap = np.zeros(n, dtype=bool)
    win_ns = int(window_min) * 60 * 1_000_000_000

    idx_el = np.flatnonzero(eligible_mask)
    if len(idx_el) == 0:
        return kept, overlap

    last_sess: str | None = None
    last_t0: int = -1
    for i in idx_el:
        s = str(sessions[i])
        t = int(t0_ns[i])
        if s != last_sess:
            last_sess = s
            last_t0 = t
            kept[i] = True
        else:
            if (t - last_t0) < win_ns:
                overlap[i] = True
            else:
                kept[i] = True
                last_t0 = t
    return kept, overlap


def build_opportunity_table(
    tsla_rth_1m: pd.DataFrame,
    qqq_rth_1m: pd.DataFrame | None,
    *,
    fold_specs: list[FoldSpec],
    arms: tuple[str, ...] = PRIMARY_ARMS,
    symbol: str = "TSLA",
    processing_delay_sec: float = 1.0,
    eod_flatten_min: int = 10,
    input_version: str = "R3-P0-v1",
    tsla_features: pd.DataFrame | None = None,
    bar_context: pd.DataFrame | None = None,
    decisions_override: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build the master opportunity table covering every (arm, session, slot_idx) 3m bar.

    Also assigns event onsets and pure clock-based de-overlapping flags strictly BEFORE any
    forward outcome data is loaded or attached.
    """
    if tsla_features is None or bar_context is None:
        tsla_features, bar_context = build_base_bar_context(tsla_rth_1m, qqq_rth_1m, tsla_features=tsla_features)

    # Map session -> scoring fold & partial flag
    sess_to_fold: dict[str, str] = {}
    sess_to_partial: dict[str, bool] = {}
    for fs in fold_specs:
        for s in fs.score_sessions:
            sess_to_fold[s] = fs.fold
            sess_to_partial[s] = fs.is_partial

    # Base 3m bar table (strictly NO is_full_session!)
    base = tsla_features[[
        "session", "slot_idx", "open", "high", "low", "close", "volume",
        "is_complete", "is_stub", "bar_end", "minute_of_day", "session_close_utc", "is_early_close",
    ]].copy().reset_index(drop=True)
    base["session"] = base["session"].astype(str)
    base["slot_idx"] = base["slot_idx"].astype(np.int32)
    base["bar_end"] = pd.to_datetime(base["bar_end"], utc=True)
    base["session_close_utc"] = pd.to_datetime(base["session_close_utc"], utc=True)
    base["available_at"] = base["bar_end"] + pd.to_timedelta(processing_delay_sec, unit="s")
    # First 1m bar strictly after available_at (ceil to minute; 09:33:01 -> 09:34:00)
    avail_ns = pd.DatetimeIndex(base["available_at"]).as_unit("ns").asi8
    t0_ns = ((avail_ns + 59_999_999_999) // 60_000_000_000) * 60_000_000_000
    base["t0_utc"] = pd.DatetimeIndex(t0_ns, tz="UTC")
    base["planned_flatten_utc"] = base["session_close_utc"] - pd.Timedelta(minutes=eod_flatten_min)
    base["fold"] = base["session"].map(sess_to_fold).fillna("")
    base["is_partial_fold"] = base["session"].map(sess_to_partial).eq(True).to_numpy(dtype=bool)
    base["in_r2_191d"] = (base["session"] >= R2_191D_START) & (base["session"] <= R2_191D_END)
    base["symbol"] = symbol
    base["input_version"] = input_version

    for h in HORIZONS:
        base[f"clock_eligible_{h}"] = (base["t0_utc"] + pd.Timedelta(minutes=h)) <= base["planned_flatten_utc"]

    # Join pre-trigger covariates strictly by (session, slot_idx)
    ctx_cols = [
        "session", "slot_idx",
        "raw_tsla_ret15", "prev_atr_pct", "raw_qqq_ret15", "prev_rel_vol",
        "prev_cont_atr30", "tsla_prev_close", "tsla_ret_source", "qqq_ret_source",
        "tsla_prev_bar_end", "qqq_prev_bar_end", "context_ready",
    ]
    base = base.merge(bar_context[ctx_cols], on=["session", "slot_idx"], how="left")
    base["context_ready"] = base["context_ready"].eq(True).to_numpy(dtype=bool)
    base["tsla_ret_source"] = base["tsla_ret_source"].fillna("MISSING").astype(str)
    base["qqq_ret_source"] = base["qqq_ret_source"].fillna("MISSING").astype(str)

    opp_frames: list[pd.DataFrame] = []
    dup_counts: dict[str, int] = {}

    for arm in arms:
        if decisions_override is not None and arm in decisions_override:
            dec = decisions_override[arm].copy()
        else:
            dec = generate_decisions(arm, tsla_features)
        dec = dec.reset_index(drop=True)
        assert len(dec) == len(base), f"Decision length mismatch for {arm}: {len(dec)} vs {len(base)}"

        g = base.copy()
        g["arm"] = arm
        g["intent_side"] = dec["intent_side"].to_numpy(dtype=np.int8)
        g["init_stop"] = dec["init_stop"].to_numpy(dtype=float)
        g["reason"] = dec["reason"].astype(str).to_numpy()
        g["conflict"] = dec["conflict"].to_numpy(dtype=bool)
        g["feature_ready"] = compute_feature_ready(arm, tsla_features)

        # Invariant: no signal may ever fire when feature_ready is False
        bad_ready = int(((g["intent_side"] != 0) & (~g["feature_ready"])).sum())
        if bad_ready > 0:
            raise AssertionError(f"{arm}: {bad_ready} rows fired intent_side!=0 while feature_ready==False")

        # Sort chronologically before session state machine & clock de-overlap
        g = g.sort_values(["session", "slot_idx"]).reset_index(drop=True)
        is_onset, onset_type, raw_state, dup_n = _extract_arm_onsets(arm, g)
        dup_counts[arm] = dup_n
        g["is_onset"] = is_onset
        g["onset_type"] = onset_type
        g["raw_state"] = raw_state

        sess_np = g["session"].to_numpy()
        t0_np = pd.DatetimeIndex(g["t0_utc"]).as_unit("ns").asi8

        for h in HORIZONS:
            k_h, o_h = _apply_clock_deoverlap(sess_np, t0_np, is_onset & g[f"clock_eligible_{h}"].to_numpy(dtype=bool), window_min=60)
            g[f"keep_60m_h{h}"] = k_h
            g[f"overlap_60m_h{h}"] = o_h
        k120, o120 = _apply_clock_deoverlap(sess_np, t0_np, is_onset & g["clock_eligible_120"].to_numpy(dtype=bool), window_min=120)
        g["keep_120m_h120"] = k120
        g["overlap_120m_h120"] = o120
        g["keep_60m"] = g["keep_60m_h60"]
        g["overlap_60m"] = g["overlap_60m_h60"]

        # Deterministic identifiers
        g["opp_id"] = [f"{arm}|{s}|slot{int(k):03d}" for s, k in zip(g["session"], g["slot_idx"])]
        side_np = g["intent_side"].to_numpy(dtype=np.int8)
        g["event_id"] = [
            f"{arm}|{s}|slot{int(k):03d}|{'L' if sd == 1 else 'S'}" if on else ""
            for s, k, sd, on in zip(g["session"], g["slot_idx"], side_np, is_onset)
        ]

        # Ensure directional covariates NaN when no direction (assigned per-event or per-control direction later)
        opp_frames.append(g)

    opp = pd.concat(opp_frames, ignore_index=True)
    return opp, dup_counts


def build_unsigned_path_table(
    tsla_rth_1m: pd.DataFrame,
    bars_3m_ref: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = HORIZONS,
    processing_delay_sec: float = 1.0,
    eod_flatten_min: int = 10,
) -> pd.DataFrame:
    """Compute exact unsigned 1m forward path quantities once per (session, slot_idx).

    Stores strictly causal boundary checks:
      - `missing_entry` if the exact t0 1m bar is absent
      - `clock_ineligible` if t0 + h > planned_flatten_utc
      - `censored` if any 1m bar in [t0, t0 + h - 1m] is absent (NEVER fills or crosses overnight)
      - `complete` with exact P, C_h, Hmax, Lmin, first-Hmax min, first-Lmin min, and
        first +1/-1 prev_cont_atr30 barrier hit minutes.
    """
    if "session" not in tsla_rth_1m.columns:
        tsla_rth_1m = filter_rth_1m(tsla_rth_1m)

    # Deduplicate (session, slot_idx) reference bars
    ref = bars_3m_ref[[
        "session", "slot_idx", "bar_end", "session_close_utc", "prev_cont_atr30", "tsla_prev_close",
    ]].drop_duplicates(subset=["session", "slot_idx"]).sort_values(["session", "slot_idx"]).reset_index(drop=True)
    ref["session"] = ref["session"].astype(str)
    ref["slot_idx"] = ref["slot_idx"].astype(np.int32)
    ref["bar_end"] = pd.to_datetime(ref["bar_end"], utc=True)
    ref["session_close_utc"] = pd.to_datetime(ref["session_close_utc"], utc=True)

    avail_ns = pd.DatetimeIndex(ref["bar_end"] + pd.to_timedelta(processing_delay_sec, unit="s")).as_unit("ns").asi8
    t0_ns = ((avail_ns + 59_999_999_999) // 60_000_000_000) * 60_000_000_000
    flat_ns = pd.DatetimeIndex(ref["session_close_utc"] - pd.Timedelta(minutes=eod_flatten_min)).as_unit("ns").asi8

    n = len(ref)
    entry_p = np.full(n, np.nan, dtype=float)
    out: dict[str, np.ndarray] = {
        "session": ref["session"].to_numpy(),
        "slot_idx": ref["slot_idx"].to_numpy(dtype=np.int32),
        "bar_end": ref["bar_end"].to_numpy(),
        "t0_utc": pd.DatetimeIndex(t0_ns, tz="UTC").to_numpy(),
        "prev_cont_atr30": ref["prev_cont_atr30"].to_numpy(dtype=float),
        "prev_bar_close": ref["tsla_prev_close"].to_numpy(dtype=float),
        "P": entry_p,
    }
    for h in horizons:
        out[f"status_{h}"] = np.full(n, "missing_entry", dtype=object)
        out[f"C_{h}"] = np.full(n, np.nan, dtype=float)
        out[f"Hmax_{h}"] = np.full(n, np.nan, dtype=float)
        out[f"Lmin_{h}"] = np.full(n, np.nan, dtype=float)
        out[f"first_H_min_{h}"] = np.full(n, -1, dtype=np.int32)
        out[f"first_L_min_{h}"] = np.full(n, -1, dtype=np.int32)
        out[f"up_atr_min_{h}"] = np.full(n, -1, dtype=np.int32)
        out[f"dn_atr_min_{h}"] = np.full(n, -1, dtype=np.int32)

    # Pre-group 1m bars by session into dense arrays indexed by minute offset from session open
    m_by_sess: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for sess, g in tsla_rth_1m.groupby("session", sort=False):
        s_str = str(sess)
        ts_ns = pd.DatetimeIndex(g.index).as_unit("ns").asi8
        op = g["open"].to_numpy(dtype=float)
        hi = g["high"].to_numpy(dtype=float)
        lo = g["low"].to_numpy(dtype=float)
        cl = g["close"].to_numpy(dtype=float)
        m_by_sess[s_str] = (ts_ns, op, hi, lo, cl)

    sess_np = ref["session"].to_numpy()
    prev_atr_np = ref["prev_cont_atr30"].to_numpy(dtype=float)
    min_ns = 60_000_000_000

    # Process grouped by session for maximum cache locality
    sess_starts = np.r_[0, np.flatnonzero(sess_np[1:] != sess_np[:-1]) + 1, n]
    for s_idx in range(len(sess_starts) - 1):
        i0, i1 = int(sess_starts[s_idx]), int(sess_starts[s_idx + 1])
        s_str = str(sess_np[i0])
        mdata = m_by_sess.get(s_str)
        if mdata is None:
            for h in horizons:
                for i in range(i0, i1):
                    if t0_ns[i] + h * min_ns > flat_ns[i]:
                        out[f"status_{h}"][i] = "clock_ineligible"
            continue
        ts_ns, op, hi, lo, cl = mdata
        # Dense minute array spanning [ts_ns[0], ts_ns[-1]]
        t_base = int(ts_ns[0])
        n_span = int((int(ts_ns[-1]) - t_base) // min_ns) + 1
        d_op = np.full(n_span, np.nan, dtype=float)
        d_hi = np.full(n_span, np.nan, dtype=float)
        d_lo = np.full(n_span, np.nan, dtype=float)
        d_cl = np.full(n_span, np.nan, dtype=float)
        d_ok = np.zeros(n_span, dtype=bool)
        offs = ((ts_ns - t_base) // min_ns).astype(np.int64)
        d_op[offs] = op
        d_hi[offs] = hi
        d_lo[offs] = lo
        d_cl[offs] = cl
        d_ok[offs] = np.isfinite(op) & np.isfinite(hi) & np.isfinite(lo) & np.isfinite(cl)
        # Prefix sum of valid bars to test contiguity in O(1)
        pref_ok = np.zeros(n_span + 1, dtype=np.int32)
        pref_ok[1:] = np.cumsum(d_ok)

        for i in range(i0, i1):
            t0 = int(t0_ns[i])
            k0 = (t0 - t_base) // min_ns
            has_t0 = (0 <= k0 < n_span) and bool(d_ok[k0])
            if has_t0:
                p_i = float(d_op[k0])
                entry_p[i] = p_i
            else:
                p_i = np.nan

            atr_i = prev_atr_np[i]
            atr_valid = np.isfinite(atr_i) and atr_i > 0 and np.isfinite(p_i)
            up_lvl = (p_i + atr_i) if atr_valid else np.inf
            dn_lvl = (p_i - atr_i) if atr_valid else -np.inf

            for h in horizons:
                if t0 + h * min_ns > flat_ns[i]:
                    out[f"status_{h}"][i] = "clock_ineligible"
                    continue
                if not has_t0:
                    out[f"status_{h}"][i] = "missing_entry"
                    continue
                k1 = k0 + h
                if k1 > n_span or (pref_ok[k1] - pref_ok[k0]) != h:
                    out[f"status_{h}"][i] = "censored"
                    continue
                out[f"status_{h}"][i] = "complete"
                out[f"C_{h}"][i] = d_cl[k1 - 1]
                hw = d_hi[k0:k1]
                lw = d_lo[k0:k1]
                idx_h = int(np.argmax(hw))
                idx_l = int(np.argmin(lw))
                out[f"Hmax_{h}"][i] = hw[idx_h]
                out[f"Lmin_{h}"][i] = lw[idx_l]
                out[f"first_H_min_{h}"][i] = idx_h + 1
                out[f"first_L_min_{h}"][i] = idx_l + 1
                if atr_valid:
                    up_hits = np.flatnonzero(hw >= up_lvl)
                    dn_hits = np.flatnonzero(lw <= dn_lvl)
                    out[f"up_atr_min_{h}"][i] = int(up_hits[0] + 1) if up_hits.size > 0 else -1
                    out[f"dn_atr_min_{h}"][i] = int(dn_hits[0] + 1) if dn_hits.size > 0 else -1

    return pd.DataFrame(out)


def _classify_atr_hit_vec(
    side: np.ndarray,
    up_min: np.ndarray,
    dn_min: np.ndarray,
    prev_atr: np.ndarray,
    status_complete: np.ndarray,
) -> np.ndarray:
    n = len(side)
    res = np.full(n, "NA_STATUS", dtype=object)
    atr_ok = np.isfinite(prev_atr) & (prev_atr > 0)
    fav_min = np.where(side == 1, up_min, dn_min)
    adv_min = np.where(side == 1, dn_min, up_min)
    for i in range(n):
        if not status_complete[i]:
            continue
        if not atr_ok[i]:
            res[i] = "NA_NO_ATR"
            continue
        fm = int(fav_min[i])
        am = int(adv_min[i])
        if fm > 0 and am > 0:
            if fm < am:
                res[i] = "FAV_FIRST"
            elif am < fm:
                res[i] = "ADV_FIRST"
            else:
                res[i] = "AMBIGUOUS_SAME_1M"
        elif fm > 0:
            res[i] = "FAV_FIRST"
        elif am > 0:
            res[i] = "ADV_FIRST"
        else:
            res[i] = "NEITHER"
    return res


def compute_directional_labels(
    events_df: pd.DataFrame,
    unsigned_paths: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = HORIZONS,
    notional_usd: float = 3000.0,
) -> pd.DataFrame:
    """Attach exact signed directional labels, costs, MFE/MAE, and +-1 ATR barrier hits."""
    p_cols = ["session", "slot_idx", "P", "prev_cont_atr30", "prev_bar_close"]
    for h in horizons:
        p_cols.extend([
            f"status_{h}", f"C_{h}", f"Hmax_{h}", f"Lmin_{h}",
            f"first_H_min_{h}", f"first_L_min_{h}", f"up_atr_min_{h}", f"dn_atr_min_{h}",
        ])
    ev = events_df.copy().reset_index(drop=True)
    # Drop duplicate columns if already present
    drop_cols = [c for c in p_cols if c not in ("session", "slot_idx") and c in ev.columns]
    if drop_cols:
        ev = ev.drop(columns=drop_cols)
    merged = ev.merge(unsigned_paths[p_cols], on=["session", "slot_idx"], how="left")

    s = merged["intent_side"].to_numpy(dtype=float)
    p = merged["P"].to_numpy(dtype=float)
    p_prev = merged["prev_bar_close"].to_numpy(dtype=float)
    atr = merged["prev_cont_atr30"].to_numpy(dtype=float)

    merged["trigger_impulse_bps"] = np.where(
        np.isfinite(p) & np.isfinite(p_prev) & (p_prev > 0),
        10000.0 * s * (p / p_prev - 1.0),
        np.nan,
    )
    merged["trigger_impulse_atr"] = np.where(
        np.isfinite(p) & np.isfinite(p_prev) & np.isfinite(atr) & (atr > 0),
        s * (p - p_prev) / atr,
        np.nan,
    )
    q_leg = np.where(np.isfinite(p) & (p > 0), np.floor(notional_usd / p), 0.0)
    legacy_fee_bps = np.where(q_leg > 0, 10000.0 * 0.70 / (q_leg * p), np.nan)
    merged["legacy_roundtrip_bps"] = legacy_fee_bps

    for h in horizons:
        st = merged[f"status_{h}"].fillna("missing_entry").to_numpy()
        comp = (st == "complete")
        c_h = merged[f"C_{h}"].to_numpy(dtype=float)
        hmax = merged[f"Hmax_{h}"].to_numpy(dtype=float)
        lmin = merged[f"Lmin_{h}"].to_numpy(dtype=float)
        ratio = np.where(comp & np.isfinite(p) & (p > 0), c_h / p, np.nan)
        y_h = np.where(comp & np.isfinite(ratio), 10000.0 * s * (ratio - 1.0), np.nan)
        merged[f"label_status_{h}"] = st
        merged[f"y_{h}"] = y_h
        merged[f"win_{h}"] = np.where(comp & np.isfinite(y_h), y_h > 0.0, False)
        merged[f"zero_{h}"] = np.where(comp & np.isfinite(y_h), y_h == 0.0, False)

        for b in COST_BPS_LEVELS:
            tag = str(b).replace(".", "p")
            merged[f"y_net_{h}_bps{tag}"] = np.where(
                comp & np.isfinite(y_h),
                y_h - b * (1.0 + ratio),
                np.nan,
            )
        merged[f"y_net_{h}_legacy035"] = np.where(
            comp & np.isfinite(y_h) & np.isfinite(legacy_fee_bps),
            y_h - legacy_fee_bps,
            np.nan,
        )

        # Non-negative MFE / MAE in bps
        long_mfe = np.maximum(0.0, 10000.0 * (hmax / p - 1.0))
        long_mae = np.maximum(0.0, 10000.0 * (1.0 - lmin / p))
        short_mfe = np.maximum(0.0, 10000.0 * (1.0 - lmin / p))
        short_mae = np.maximum(0.0, 10000.0 * (hmax / p - 1.0))
        merged[f"mfe_{h}"] = np.where(comp, np.where(s == 1, long_mfe, short_mfe), np.nan)
        merged[f"mae_{h}"] = np.where(comp, np.where(s == 1, long_mae, short_mae), np.nan)
        merged[f"mfe_min_{h}"] = np.where(
            comp,
            np.where(s == 1, merged[f"first_H_min_{h}"].to_numpy(), merged[f"first_L_min_{h}"].to_numpy()),
            -1,
        )
        merged[f"mae_min_{h}"] = np.where(
            comp,
            np.where(s == 1, merged[f"first_L_min_{h}"].to_numpy(), merged[f"first_H_min_{h}"].to_numpy()),
            -1,
        )
        merged[f"atr_hit_{h}"] = _classify_atr_hit_vec(
            s.astype(np.int8),
            merged[f"up_atr_min_{h}"].to_numpy(dtype=np.int32),
            merged[f"dn_atr_min_{h}"].to_numpy(dtype=np.int32),
            atr,
            comp,
        )
    return merged


def compute_execution_side_table(
    tsla_rth_1m: pd.DataFrame,
    tsla_features: pd.DataFrame,
    events_labeled: pd.DataFrame,
    fold_specs: list[FoldSpec],
    *,
    arms: tuple[str, ...] = PRIMARY_ARMS,
    one_way_bps: float = 3.0,
    processing_delay_sec: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run read-only 726-day R2 simulation trace for attribution & post-stop 60m path diagnostics.

    Returns:
      - exec_summary: stitched per-arm trade count / gross / fees / net matching R2
      - event_exec_link: per-event execution link table (FILLED / REJECTED / NOT_IN_CANDIDATES)
      - early_exit_diag: all FILLED entries traced to t0 + 60m (post-stop rebound vs continuation)
    """
    if "session" not in tsla_rth_1m.columns:
        tsla_rth_1m = filter_rth_1m(tsla_rth_1m)

    cfg = EngineConfig(cost=CostSpec(mode="bps", one_way_bps=one_way_bps), processing_delay_sec=processing_delay_sec)
    static_decs = {arm: generate_decisions(arm, tsla_features) for arm in arms}

    cand_parts: list[pd.DataFrame] = []
    trade_parts: list[pd.DataFrame] = []
    summary_rows: list[dict] = []

    for arm in arms:
        arm_trades_all = []
        arm_cands_all = []
        for fs in fold_specs:
            f_sess = set(fs.score_sessions)
            res = run_simulation(tsla_rth_1m, static_decs[arm], cfg, sessions_filter=f_sess, symbol="TSLA", arm=arm)
            assert res.cash_conserved, f"Cash conservation failed for {arm} {fs.fold}"
            if not res.candidates.empty:
                c_df = res.candidates.copy()
                c_df["fold"] = fs.fold
                arm_cands_all.append(c_df)
            if not res.trades.empty:
                t_df = res.trades.copy()
                t_df["fold"] = fs.fold
                arm_trades_all.append(t_df)
        ac = pd.concat(arm_cands_all, ignore_index=True) if arm_cands_all else pd.DataFrame()
        at = pd.concat(arm_trades_all, ignore_index=True) if arm_trades_all else pd.DataFrame()
        if not ac.empty:
            cand_parts.append(ac)
        if not at.empty:
            trade_parts.append(at)
        summary_rows.append({
            "arm": arm,
            "folds": len(fold_specs),
            "sessions": sum(len(fs.score_sessions) for fs in fold_specs),
            "candidates": int(len(ac)),
            "trades": int(len(at)),
            "gross_usd": float(at["gross_pnl"].sum()) if not at.empty else 0.0,
            "fees_usd": float(at["fees"].sum()) if not at.empty else 0.0,
            "net_usd": float(at["net_pnl"].sum()) if not at.empty else 0.0,
        })

    exec_summary = pd.DataFrame(summary_rows)
    all_cands = pd.concat(cand_parts, ignore_index=True) if cand_parts else pd.DataFrame()
    all_trades = pd.concat(trade_parts, ignore_index=True) if trade_parts else pd.DataFrame()

    # Link candidates & trades to events
    if not all_cands.empty:
        all_cands["bar_end_utc"] = pd.to_datetime(all_cands["decision_bar_end"], utc=True)
        all_cands["side_int"] = np.where(all_cands["side"] == "LONG", 1, np.where(all_cands["side"] == "SHORT", -1, 0))
        all_cands["exec_status"] = np.where(
            all_cands["status"] == "FILLED",
            "FILLED",
            "REJECTED:" + all_cands["reject_code"].astype(str),
        )
        c_link = all_cands[["arm", "bar_end_utc", "side_int", "exec_status", "status", "reject_code", "qty", "entry_price"]].drop_duplicates(
            subset=["arm", "bar_end_utc", "side_int"], keep="first"
        )
    else:
        c_link = pd.DataFrame(columns=["arm", "bar_end_utc", "side_int", "exec_status", "status", "reject_code", "qty", "entry_price"])

    ev = events_labeled.copy()
    ev["bar_end_utc"] = pd.to_datetime(ev["bar_end"], utc=True)
    ev["side_int"] = ev["intent_side"].astype(int)
    event_exec_link = ev.merge(c_link, on=["arm", "bar_end_utc", "side_int"], how="left")
    event_exec_link["exec_status"] = event_exec_link["exec_status"].fillna("NOT_IN_CANDIDATES")

    # Early-exit diagnostic across ALL FILLED entries traced to t0 + 60m
    early_rows: list[dict] = []
    if not all_trades.empty:
        # Index 1m bars per session
        m_by_sess: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for sess, g in tsla_rth_1m.groupby("session", sort=False):
            m_by_sess[str(sess)] = (
                pd.DatetimeIndex(g.index).as_unit("ns").asi8,
                g["high"].to_numpy(dtype=float),
                g["low"].to_numpy(dtype=float),
                g["close"].to_numpy(dtype=float),
            )

        # Map filled events by (arm, t0_utc, side_int) -> event info
        ev_map: dict[tuple[str, int, int], tuple[str, bool, float, str]] = {}
        t0_ev_ns = pd.DatetimeIndex(pd.to_datetime(ev["t0_utc"], utc=True)).as_unit("ns").asi8
        for r_arm, r_t0, r_s, r_eid, r_k60, r_y60, r_st60 in zip(
            ev["arm"], t0_ev_ns, ev["side_int"], ev["event_id"], ev["keep_60m"], ev["y_60"], ev["label_status_60"]
        ):
            ev_map[(str(r_arm), int(r_t0), int(r_s))] = (str(r_eid), bool(r_k60), float(r_y60), str(r_st60))

        min_ns = 60_000_000_000
        for row in all_trades.itertuples(index=False):
            entry_ts = pd.Timestamp(row.entry_time).tz_convert("UTC")
            exit_ts = pd.Timestamp(row.exit_time).tz_convert("UTC")
            t0_i = int(entry_ts.value)
            ex_i = int(exit_ts.value)
            s_i = 1 if row.side == "LONG" else -1
            p_e = float(row.entry_price)
            p_x = float(row.exit_price)
            ev_info = ev_map.get((str(row.arm), t0_i, s_i))
            mdata = m_by_sess.get(str(row.session))
            exit_gross_bps = 10000.0 * s_i * (p_x / p_e - 1.0)
            dur_min = (ex_i - t0_i) / min_ns

            path_cat = "MISSING_PATH"
            y60_bps = np.nan
            post_to_60_bps = np.nan
            post_fav_rebound_bps = np.nan
            post_adv_cont_bps = np.nan

            if mdata is not None:
                ts_ns, hi, lo, cl = mdata
                t_end = t0_i + 59 * min_ns
                # Check if 60 complete 1m bars exist in [t0_i, t0_i + 59m]
                mask_60 = (ts_ns >= t0_i) & (ts_ns <= t_end)
                if int(mask_60.sum()) == 60:
                    c60 = float(cl[mask_60][-1])
                    y60_bps = 10000.0 * s_i * (c60 / p_e - 1.0)
                    if ex_i >= t0_i + 60 * min_ns:
                        path_cat = "HELD_THROUGH_60M"
                    else:
                        if row.exit_reason == "STOP":
                            path_cat = "STOPPED_BEFORE_60M"
                        else:
                            path_cat = "EXITED_OTHER_BEFORE_60M"
                        post_to_60_bps = 10000.0 * s_i * ((c60 - p_x) / p_e)
                        # Observe post-exit window strictly after exit minute up to t0+59m
                        mask_post = (ts_ns > ex_i) & (ts_ns <= t_end)
                        if mask_post.any():
                            h_post = float(np.max(hi[mask_post]))
                            l_post = float(np.min(lo[mask_post]))
                            if s_i == 1:
                                post_fav_rebound_bps = max(0.0, 10000.0 * (h_post - p_x) / p_e)
                                post_adv_cont_bps = max(0.0, 10000.0 * (p_x - l_post) / p_e)
                            else:
                                post_fav_rebound_bps = max(0.0, 10000.0 * (p_x - l_post) / p_e)
                                post_adv_cont_bps = max(0.0, 10000.0 * (h_post - p_x) / p_e)
                        else:
                            post_fav_rebound_bps = 0.0
                            post_adv_cont_bps = 0.0
                else:
                    path_cat = "CENSORED_OR_LATE_60M"

            early_rows.append({
                "arm": str(row.arm),
                "fold": str(row.fold),
                "session": str(row.session),
                "side": str(row.side),
                "trade_id": int(row.trade_id),
                "event_id": ev_info[0] if ev_info else "",
                "is_primary_keep60": bool(ev_info[1]) if ev_info else False,
                "entry_time": entry_ts,
                "exit_time": exit_ts,
                "entry_price": p_e,
                "exit_price": p_x,
                "exit_reason": str(row.exit_reason),
                "duration_min": dur_min,
                "exit_gross_bps": exit_gross_bps,
                "net_pnl_usd": float(row.net_pnl),
                "path_category": path_cat,
                "y60_bps": y60_bps,
                "post_exit_to_60m_close_bps": post_to_60_bps,
                "post_exit_fav_rebound_bps": post_fav_rebound_bps,
                "post_exit_adv_cont_bps": post_adv_cont_bps,
                "rebound_beats_loss": bool(np.isfinite(y60_bps) and (y60_bps > 0.0) and (exit_gross_bps < 0.0)),
            })

    early_exit_diag = pd.DataFrame(early_rows)
    return exec_summary, event_exec_link, early_exit_diag
