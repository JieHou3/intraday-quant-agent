"""T2: Strictly causal feature engineering for B0, B1, and PA01-PA06.

All features at bar index i depend exclusively on data with bar_end <= bar_end[i].
Unified session string key ('YYYY-MM-DD', America/New_York) is enforced on all joins.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.data import EARLY_CLOSE_DATES, aggregate_session_bars, filter_rth_1m

# Precompute RQK(8, 8.0) weights (lag 0 = newest, lag 7 = oldest)
_RQK_LAGS = np.arange(8, dtype=float)
_RQK_W = np.power(1.0 + (_RQK_LAGS * _RQK_LAGS) / (2.0 * 8.0 * 8.0 * 8.0), -8.0)
_RQK_W = _RQK_W / _RQK_W.sum()


def _compute_rqk_segment(close: np.ndarray, start_bar: int = 25, lookback: int = 8) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    w = _RQK_W if lookback == 8 else _make_rqk_weights(lookback, 8.0)
    begin = max(start_bar, lookback - 1)
    for i in range(begin, n):
        window = close[i - lookback + 1 : i + 1][::-1]
        if np.isfinite(window).all():
            out[i] = float(np.dot(window, w))
    return out


def _make_rqk_weights(lookback: int, rel_weight: float) -> np.ndarray:
    lags = np.arange(lookback, dtype=float)
    w = np.power(1.0 + (lags * lags) / (2.0 * rel_weight * lookback * lookback), -rel_weight)
    return w / w.sum()


def _compute_kama_segment(close: np.ndarray, er_period: int = 10, fast: int = 2, slow: int = 30) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n <= er_period:
        return out
    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    out[er_period] = close[er_period]
    for i in range(er_period + 1, n):
        change = abs(close[i] - close[i - er_period])
        vol = float(np.sum(np.abs(np.diff(close[i - er_period : i + 1]))))
        er = change / vol if vol > 0.0 else 0.0
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        out[i] = out[i - 1] + sc * (close[i] - out[i - 1])
    return out


def _compute_er_segment(close: np.ndarray, period: int = 10) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n <= period:
        return out
    for i in range(period, n):
        change = abs(close[i] - close[i - period])
        vol = float(np.sum(np.abs(np.diff(close[i - period : i + 1]))))
        out[i] = change / vol if vol > 0.0 else 0.0
    return out


def _compute_ema_segment(close: np.ndarray, span: int = 24) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = close[0]
    for i in range(1, n):
        out[i] = alpha * close[i] + (1.0 - alpha) * out[i - 1]
    return out


def _compute_atr_sma_segment(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 30,
    prev_close_before_seg: float = np.nan,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(high)
    tr = np.full(n, np.nan, dtype=float)
    atr = np.full(n, np.nan, dtype=float)
    if n == 0:
        return tr, atr
    if np.isfinite(prev_close_before_seg):
        tr[0] = max(
            high[0] - low[0],
            abs(high[0] - prev_close_before_seg),
            abs(low[0] - prev_close_before_seg),
        )
    else:
        tr[0] = high[0] - low[0]
    for i in range(1, n):
        pc = close[i - 1]
        tr[i] = max(high[i] - low[i], abs(high[i] - pc), abs(low[i] - pc))
    if n >= period:
        csum = np.cumsum(tr)
        atr[period - 1] = csum[period - 1] / period
        if n > period:
            atr[period:] = (csum[period:] - csum[:-period]) / period
    return tr, atr


def _compute_trail_session(
    close: np.ndarray,
    kama_arr: np.ndarray,
    atr_arr: np.ndarray,
    base_dir: np.ndarray,
    mult: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute B0/B1 trailing stop levels and direction within a single session.

    Matches 02_RESEARCH.md section 2 exactly.
    """
    n = len(close)
    long_stop = np.full(n, np.nan, dtype=float)
    short_stop = np.full(n, np.nan, dtype=float)
    tdir = np.zeros(n, dtype=np.int8)
    cur_dir = 0
    for i in range(n):
        k = kama_arr[i]
        a = atr_arr[i]
        if not (np.isfinite(k) and np.isfinite(a)):
            continue
        raw_l = k - mult * a
        raw_s = k + mult * a
        if i == 0 or not np.isfinite(long_stop[i - 1]):
            long_stop[i] = raw_l
            short_stop[i] = raw_s
            cur_dir = int(base_dir[i]) if base_dir[i] != 0 else 0
        else:
            pl = long_stop[i - 1]
            ps = short_stop[i - 1]
            long_stop[i] = max(raw_l, pl) if close[i - 1] > pl else raw_l
            short_stop[i] = min(raw_s, ps) if close[i - 1] < ps else raw_s
            if close[i] > ps:
                cur_dir = 1
            elif close[i] < pl:
                cur_dir = -1
            elif cur_dir == 0:
                cur_dir = int(base_dir[i]) if base_dir[i] != 0 else 0
        tdir[i] = cur_dir
    return long_stop, short_stop, tdir


def compute_causal_swings(bars: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Compute strictly causal 2-left / 2-right confirmed swing points on complete non-stub bars.

    A pivot at index k is confirmed ONLY when bar k+2 closes (at bar_end[k+2]).
    Returns a DataFrame indexed by bar_end (UTC) containing the latest 2 confirmed swing
    highs/lows and HH/HL or LH/LL structure flags visible at that bar_end.
    """
    cols = [
        f"{prefix}_sh1", f"{prefix}_sh2", f"{prefix}_sh1_id",
        f"{prefix}_sl1", f"{prefix}_sl2", f"{prefix}_sl1_id",
        f"{prefix}_hh_hl", f"{prefix}_lh_ll",
    ]
    if bars.empty:
        out = pd.DataFrame(columns=["bar_end"] + cols)
        return out

    valid = bars.loc[bars["is_complete"] & (~bars["is_stub"])].sort_index()
    n = len(valid)
    if n == 0:
        return pd.DataFrame(columns=["bar_end"] + cols)

    h = valid["high"].to_numpy(dtype=float)
    l = valid["low"].to_numpy(dtype=float)
    bar_end = valid["bar_end"].to_numpy()
    sessions = valid["session"].to_numpy()
    slot_idx = valid["slot_idx"].to_numpy(dtype=int)

    # Track whether bar i is contiguous with bar i-1 (either same session slot+1, or next session slot 0)
    def _is_contig(i: int) -> bool:
        if i <= 0:
            return False
        if sessions[i] == sessions[i - 1]:
            return slot_idx[i] == slot_idx[i - 1] + 1
        # Cross-session boundary: allow if current bar is first bar of new session
        return slot_idx[i] == 0

    sh1 = np.full(n, np.nan)
    sh2 = np.full(n, np.nan)
    sh1_id = np.full(n, -1, dtype=np.int64)
    sl1 = np.full(n, np.nan)
    sl2 = np.full(n, np.nan)
    sl1_id = np.full(n, -1, dtype=np.int64)
    hh_hl = np.zeros(n, dtype=bool)
    lh_ll = np.zeros(n, dtype=bool)

    cur_sh1 = np.nan
    cur_sh2 = np.nan
    cur_sh1_id = -1
    cur_sl1 = np.nan
    cur_sl2 = np.nan
    cur_sl1_id = -1

    for t in range(n):
        k = t - 2
        if k >= 2:
            # Verify no intraday missing bar broke the 5-bar pivot window [k-2..k+2]
            if _is_contig(k - 1) and _is_contig(k) and _is_contig(k + 1) and _is_contig(k + 2):
                hk = h[k]
                if hk > h[k - 2] and hk > h[k - 1] and hk > h[k + 1] and hk > h[k + 2]:
                    cur_sh2 = cur_sh1
                    cur_sh1 = hk
                    cur_sh1_id = k
                lk = l[k]
                if lk < l[k - 2] and lk < l[k - 1] and lk < l[k + 1] and lk < l[k + 2]:
                    cur_sl2 = cur_sl1
                    cur_sl1 = lk
                    cur_sl1_id = k

        sh1[t] = cur_sh1
        sh2[t] = cur_sh2
        sh1_id[t] = cur_sh1_id
        sl1[t] = cur_sl1
        sl2[t] = cur_sl2
        sl1_id[t] = cur_sl1_id
        if np.isfinite(cur_sh1) and np.isfinite(cur_sh2) and np.isfinite(cur_sl1) and np.isfinite(cur_sl2):
            hh_hl[t] = (cur_sh1 > cur_sh2) and (cur_sl1 > cur_sl2)
            lh_ll[t] = (cur_sh1 < cur_sh2) and (cur_sl1 < cur_sl2)

    return pd.DataFrame({
        "bar_end": pd.DatetimeIndex(bar_end).tz_convert("UTC") if getattr(pd.DatetimeIndex(bar_end), "tz", None) else pd.to_datetime(bar_end, utc=True),
        f"{prefix}_sh1": sh1,
        f"{prefix}_sh2": sh2,
        f"{prefix}_sh1_id": sh1_id,
        f"{prefix}_sl1": sl1,
        f"{prefix}_sl2": sl2,
        f"{prefix}_sl1_id": sl1_id,
        f"{prefix}_hh_hl": hh_hl,
        f"{prefix}_lh_ll": lh_ll,
    })


def build_features(
    rth_1m: pd.DataFrame,
    *,
    bars_3m: pd.DataFrame | None = None,
    bars_15m: pd.DataFrame | None = None,
    bars_60m: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build full causal feature table on session-anchored 3-minute bars."""
    if rth_1m.empty:
        return pd.DataFrame()
    if "session" not in rth_1m.columns:
        rth_1m = filter_rth_1m(rth_1m)
    if bars_3m is None:
        bars_3m = aggregate_session_bars(rth_1m, 3, require_complete=False)
    if bars_15m is None:
        bars_15m = aggregate_session_bars(rth_1m, 15, require_complete=False)
    if bars_60m is None:
        bars_60m = aggregate_session_bars(rth_1m, 60, require_complete=False)

    f = bars_3m.copy().sort_index()
    f["session"] = f["session"].astype(str)

    # 1. Previous trading day RTH levels (unified string session key!)
    daily_rth = rth_1m.groupby("session", sort=True).agg(
        day_high=("high", "max"),
        day_low=("low", "min"),
        day_close=("close", "last"),
        n_1m=("open", "count"),
        is_early=("is_early_close", "first"),
    )
    daily_rth.index = daily_rth.index.astype(str)
    daily_rth["expected_1m"] = np.where(daily_rth["is_early"], 210, 390)
    daily_rth["is_full_session"] = daily_rth["n_1m"] == daily_rth["expected_1m"]
    daily_rth["prev_day_high"] = daily_rth["day_high"].shift(1)
    daily_rth["prev_day_low"] = daily_rth["day_low"].shift(1)
    daily_rth["prev_day_close"] = daily_rth["day_close"].shift(1)
    f = f.join(
        daily_rth[["prev_day_high", "prev_day_low", "prev_day_close", "is_full_session"]],
        on="session",
    )

    # 2. Opening Range [09:30, 09:45) = slots 0..4, requires ALL 5 complete 3m bars!
    or_bars = f.loc[(f["slot_idx"] < 5) & (f["is_complete"])]
    or_agg = or_bars.groupby("session", sort=True).agg(
        or_n=("open", "count"),
        _or_high=("high", "max"),
        _or_low=("low", "min"),
    )
    or_agg.index = or_agg.index.astype(str)
    or_agg["or_high"] = np.where(or_agg["or_n"] == 5, or_agg["_or_high"], np.nan)
    or_agg["or_low"] = np.where(or_agg["or_n"] == 5, or_agg["_or_low"], np.nan)
    f = f.join(or_agg[["or_high", "or_low"]], on="session")
    # Strictly mask OR until after 09:45 (slot_idx >= 5; bar_end >= 09:48 for post-OR closes)
    or_visible = f["slot_idx"].to_numpy() >= 5
    f["or_ready"] = or_visible & f["or_high"].notna().to_numpy() & f["or_low"].notna().to_numpy()
    f.loc[~or_visible, ["or_high", "or_low"]] = np.nan

    # 3. Same-slot relative volume median over prior 20 COMPLETE trading sessions
    vol_complete = f.loc[f["is_complete"] & f["is_full_session"].fillna(False), ["session", "slot_idx", "volume"]]
    if not vol_complete.empty:
        # Build full session index so shift(1) never skips an incomplete day unexpectedly
        all_sessions = sorted(f["session"].unique())
        piv = vol_complete.pivot(index="session", columns="slot_idx", values="volume").reindex(all_sessions)
        med20 = piv.shift(1).rolling(window=20, min_periods=20).median()
        cnt20 = piv.shift(1).rolling(window=20, min_periods=1).count()
        med_long = med20.reset_index().melt(id_vars="session", var_name="slot_idx", value_name="slot_vol_med20")
        cnt_long = cnt20.reset_index().melt(id_vars="session", var_name="slot_idx", value_name="slot_vol_n20")
        med_long["session"] = med_long["session"].astype(str)
        med_long["slot_idx"] = med_long["slot_idx"].astype(np.int32)
        cnt_long["session"] = cnt_long["session"].astype(str)
        cnt_long["slot_idx"] = cnt_long["slot_idx"].astype(np.int32)
        orig_index = f.index
        f = f.merge(med_long, on=["session", "slot_idx"], how="left")
        f = f.merge(cnt_long, on=["session", "slot_idx"], how="left")
        f.index = orig_index
        f.index.name = "timestamp"
    else:
        f["slot_vol_med20"] = np.nan
        f["slot_vol_n20"] = 0.0
    f["slot_vol_ratio"] = np.where(
        f["slot_vol_med20"].to_numpy() > 0,
        f["volume"].to_numpy() / f["slot_vol_med20"].to_numpy(),
        np.nan,
    )

    # 4. Allocate arrays for B0 (daily-reset) and B1/PA (continuous RTH) indicators
    n = len(f)
    h = f["high"].to_numpy(dtype=float)
    l = f["low"].to_numpy(dtype=float)
    c = f["close"].to_numpy(dtype=float)
    is_comp = f["is_complete"].to_numpy(dtype=bool)
    sessions = f["session"].to_numpy()
    slots = f["slot_idx"].to_numpy(dtype=int)
    prev_day_c = f["prev_day_close"].to_numpy(dtype=float)
    is_early = f["is_early_close"].to_numpy(dtype=bool)

    b0_atr30 = np.full(n, np.nan)
    b0_ema24 = np.full(n, np.nan)
    b0_rqk = np.full(n, np.nan)
    b0_rqk_slope = np.full(n, np.nan)
    b0_kama = np.full(n, np.nan)
    b0_base_dir = np.zeros(n, dtype=np.int8)
    b0_long_stop = np.full(n, np.nan)
    b0_short_stop = np.full(n, np.nan)
    b0_trail_dir = np.zeros(n, dtype=np.int8)
    b0_signal = np.zeros(n, dtype=np.int8)
    b0_no_prev_close = np.zeros(n, dtype=bool)

    cont_atr30 = np.full(n, np.nan)
    cont_ema24 = np.full(n, np.nan)
    cont_rqk = np.full(n, np.nan)
    cont_rqk_slope = np.full(n, np.nan)
    cont_kama = np.full(n, np.nan)
    cont_er10 = np.full(n, np.nan)
    b1_base_dir = np.zeros(n, dtype=np.int8)
    b1_long_stop = np.full(n, np.nan)
    b1_short_stop = np.full(n, np.nan)
    b1_trail_dir = np.zeros(n, dtype=np.int8)
    b1_signal = np.zeros(n, dtype=np.int8)

    # Intraday previous 10 complete 3m bars (excluding current bar!)
    prev10_high = np.full(n, np.nan)
    prev10_low = np.full(n, np.nan)

    # 4a. Daily-reset B0 segments (reset on session change OR incomplete bar gap)
    comp_idx = np.flatnonzero(is_comp)
    if len(comp_idx) > 0:
        # Build contiguous intraday segments among complete bars
        seg_starts = [0]
        for k in range(1, len(comp_idx)):
            p_i = comp_idx[k - 1]
            c_i = comp_idx[k]
            if sessions[c_i] != sessions[p_i] or slots[c_i] != slots[p_i] + 1:
                seg_starts.append(k)
        seg_starts.append(len(comp_idx))

        for s_k in range(len(seg_starts) - 1):
            idxs = comp_idx[seg_starts[s_k] : seg_starts[s_k + 1]]
            sc_h = h[idxs]
            sc_l = l[idxs]
            sc_c = c[idxs]
            is_session_first = (slots[idxs[0]] == 0)
            pdc = prev_day_c[idxs[0]] if is_session_first else np.nan
            if is_session_first and not np.isfinite(pdc):
                b0_no_prev_close[idxs[0]] = True

            _, atr_s = _compute_atr_sma_segment(sc_h, sc_l, sc_c, period=30, prev_close_before_seg=pdc)
            ema_s = _compute_ema_segment(sc_c, span=24)
            rq_s = _compute_rqk_segment(sc_c, start_bar=25, lookback=8)
            rqs_s = np.full(len(idxs), np.nan)
            if len(idxs) > 1:
                rqs_s[1:] = np.diff(rq_s)
            kama_s = _compute_kama_segment(sc_c, er_period=10, fast=2, slow=30)
            bdir_s = np.where((rqs_s > 0) & (sc_c > ema_s), 1, np.where((rqs_s < 0) & (sc_c < ema_s), -1, 0)).astype(np.int8)
            ls_s, ss_s, tdir_s = _compute_trail_session(sc_c, kama_s, atr_s, bdir_s, mult=2.5)
            sig_s = np.where((bdir_s != 0) & (bdir_s == tdir_s), bdir_s, 0).astype(np.int8)

            b0_atr30[idxs] = atr_s
            b0_ema24[idxs] = ema_s
            b0_rqk[idxs] = rq_s
            b0_rqk_slope[idxs] = rqs_s
            b0_kama[idxs] = kama_s
            b0_base_dir[idxs] = bdir_s
            b0_long_stop[idxs] = ls_s
            b0_short_stop[idxs] = ss_s
            b0_trail_dir[idxs] = tdir_s
            b0_signal[idxs] = sig_s

            # Intraday prev10 high/low strictly excluding current bar
            if len(idxs) > 10:
                for j in range(10, len(idxs)):
                    prev10_high[idxs[j]] = float(np.max(sc_h[j - 10 : j]))
                    prev10_low[idxs[j]] = float(np.min(sc_l[j - 10 : j]))

        # 4b. Continuous cross-session RTH segments (B1 & PA01-PA06)
        # Contiguous if same session slot+1, OR next session starts cleanly at slot 0
        # and prior session ended cleanly at its last expected slot.
        cseg_starts = [0]
        for k in range(1, len(comp_idx)):
            p_i = comp_idx[k - 1]
            c_i = comp_idx[k]
            if sessions[c_i] == sessions[p_i]:
                contig = (slots[c_i] == slots[p_i] + 1)
            else:
                prev_last_slot = 69 if is_early[p_i] else 129
                contig = (slots[p_i] == prev_last_slot) and (slots[c_i] == 0)
            if not contig:
                cseg_starts.append(k)
        cseg_starts.append(len(comp_idx))

        for s_k in range(len(cseg_starts) - 1):
            idxs = comp_idx[cseg_starts[s_k] : cseg_starts[s_k + 1]]
            sc_h = h[idxs]
            sc_l = l[idxs]
            sc_c = c[idxs]
            _, atr_s = _compute_atr_sma_segment(sc_h, sc_l, sc_c, period=30, prev_close_before_seg=np.nan)
            ema_s = _compute_ema_segment(sc_c, span=24)
            rq_s = _compute_rqk_segment(sc_c, start_bar=25, lookback=8)
            rqs_s = np.full(len(idxs), np.nan)
            if len(idxs) > 1:
                rqs_s[1:] = np.diff(rq_s)
            kama_s = _compute_kama_segment(sc_c, er_period=10, fast=2, slow=30)
            er_s = _compute_er_segment(sc_c, period=10)
            bdir_s = np.where((rqs_s > 0) & (sc_c > ema_s), 1, np.where((rqs_s < 0) & (sc_c < ema_s), -1, 0)).astype(np.int8)

            cont_atr30[idxs] = atr_s
            cont_ema24[idxs] = ema_s
            cont_rqk[idxs] = rq_s
            cont_rqk_slope[idxs] = rqs_s
            cont_kama[idxs] = kama_s
            cont_er10[idxs] = er_s
            b1_base_dir[idxs] = bdir_s

        # B1 trail state resets fresh at the start of every session (05_FINDINGS.md line 89)
        for s_k in range(len(seg_starts) - 1):
            idxs = comp_idx[seg_starts[s_k] : seg_starts[s_k + 1]]
            ls_s, ss_s, tdir_s = _compute_trail_session(
                c[idxs], cont_kama[idxs], cont_atr30[idxs], b1_base_dir[idxs], mult=2.5
            )
            sig_s = np.where((b1_base_dir[idxs] != 0) & (b1_base_dir[idxs] == tdir_s), b1_base_dir[idxs], 0).astype(np.int8)
            b1_long_stop[idxs] = ls_s
            b1_short_stop[idxs] = ss_s
            b1_trail_dir[idxs] = tdir_s
            b1_signal[idxs] = sig_s

    f["b0_atr30"] = b0_atr30
    f["b0_ema24"] = b0_ema24
    f["b0_rqk"] = b0_rqk
    f["b0_rqk_slope"] = b0_rqk_slope
    f["b0_kama"] = b0_kama
    f["b0_base_dir"] = b0_base_dir
    f["b0_long_stop"] = b0_long_stop
    f["b0_short_stop"] = b0_short_stop
    f["b0_trail_dir"] = b0_trail_dir
    f["b0_signal"] = b0_signal
    f["b0_no_prev_close"] = b0_no_prev_close

    f["cont_atr30"] = cont_atr30
    f["cont_ema24"] = cont_ema24
    f["cont_rqk"] = cont_rqk
    f["cont_rqk_slope"] = cont_rqk_slope
    f["cont_kama"] = cont_kama
    f["cont_er10"] = cont_er10
    f["b1_base_dir"] = b1_base_dir
    f["b1_long_stop"] = b1_long_stop
    f["b1_short_stop"] = b1_short_stop
    f["b1_trail_dir"] = b1_trail_dir
    f["b1_signal"] = b1_signal

    f["prev10_high"] = prev10_high
    f["prev10_low"] = prev10_low
    f["comp_ratio_10"] = np.where(
        cont_atr30 > 0,
        (prev10_high - prev10_low) / cont_atr30,
        np.nan,
    )
    f["atr_pct"] = np.where(c > 0, cont_atr30 / c, np.nan)

    # 5. Strictly causal confirmed swings: 3m, 15m, and 60m (non-stub)
    sw3 = compute_causal_swings(f, "s3")
    sw15 = compute_causal_swings(bars_15m, "s15")
    sw60 = compute_causal_swings(bars_60m, "s60")

    orig_idx = f.index
    f_reset = f.reset_index()
    f_reset["bar_end_utc"] = pd.to_datetime(f_reset["bar_end"], utc=True)
    f_reset = f_reset.sort_values("bar_end_utc")

    for sw, pfx in ((sw3, "s3"), (sw15, "s15"), (sw60, "s60")):
        if not sw.empty:
            sw_m = sw.copy()
            sw_m["bar_end_utc"] = pd.to_datetime(sw_m["bar_end"], utc=True)
            sw_m = sw_m.drop(columns=["bar_end"]).sort_values("bar_end_utc")
            f_reset = pd.merge_asof(
                f_reset,
                sw_m,
                on="bar_end_utc",
                direction="backward",
                allow_exact_matches=True,
            )
        else:
            f_reset[f"{pfx}_sh1"] = np.nan
            f_reset[f"{pfx}_sh2"] = np.nan
            f_reset[f"{pfx}_sh1_id"] = -1
            f_reset[f"{pfx}_sl1"] = np.nan
            f_reset[f"{pfx}_sl2"] = np.nan
            f_reset[f"{pfx}_sl1_id"] = -1
            f_reset[f"{pfx}_hh_hl"] = False
            f_reset[f"{pfx}_lh_ll"] = False

    f_reset = f_reset.sort_values("timestamp").set_index("timestamp")
    f_reset.drop(columns=["bar_end_utc"], inplace=True)
    for pfx in ("s3", "s15", "s60"):
        f_reset[f"{pfx}_hh_hl"] = f_reset[f"{pfx}_hh_hl"].eq(True).to_numpy(dtype=bool)
        f_reset[f"{pfx}_lh_ll"] = f_reset[f"{pfx}_lh_ll"].eq(True).to_numpy(dtype=bool)
        f_reset[f"{pfx}_sh1_id"] = f_reset[f"{pfx}_sh1_id"].fillna(-1).astype(np.int64)
        f_reset[f"{pfx}_sl1_id"] = f_reset[f"{pfx}_sl1_id"].fillna(-1).astype(np.int64)
    assert f_reset.index.equals(orig_idx)
    return f_reset
