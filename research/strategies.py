"""T3: Eight frozen, symmetric TSLA RTH strategy definitions (05_FINDINGS.md section 4.2).

Arms:
  B0   : Daily-reset RQK(8,8,25) + EMA24 + KAMA(10,2,30) + ATR30*2.5 trail
  B1   : Continuous cross-session RTH indicators, session-reset trail/position
  PA01 : Opening Range Breakout Retest
  PA02 : Key-Level Liquidity Sweep (prev_day or OR, vol > slot_vol_med20, 15m filter)
  PA03 : Trend Pullback Continuation (3m & 15m HH/HL, break swing high, pullback, resume)
  PA04 : Compression Breakout Retest (10-bar width/ATR <= train_q25)
  PA05 : Failed 10-Bar Breakout
  PA06 : Multi-Timeframe Structure Breakout (15m & 60m non-stub HH/HL + 3m swing break)

All PA01-PA06 share continuous ATR30 and causal confirmed 3m swing-ratchet protection
(swing extreme -/+ 0.1 * ATR30, updated only after right-2 confirmation completes).
Pending intraday setups reset at end of session; firing once requires a fresh setup.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ARM_NAMES: tuple[str, ...] = ("B0", "B1", "PA01", "PA02", "PA03", "PA04", "PA05", "PA06")


def _empty_decision_frame(f: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "session": f["session"].astype(str).to_numpy(),
        "bar_end": pd.to_datetime(f["bar_end"], utc=True).to_numpy(),
        "intent_side": np.zeros(len(f), dtype=np.int8),
        "init_stop": np.full(len(f), np.nan, dtype=float),
        "trail_stop_long": np.full(len(f), np.nan, dtype=float),
        "trail_stop_short": np.full(len(f), np.nan, dtype=float),
        "reason": np.full(len(f), "", dtype=object),
        "conflict": np.zeros(len(f), dtype=bool),
    })


def _attach_pa_swing_trail(out: pd.DataFrame, f: pd.DataFrame, atr_buf: float = 0.1) -> pd.DataFrame:
    """Attach causal confirmed 3m swing-ratchet trailing stops for PA01-PA06."""
    atr = f["cont_atr30"].to_numpy(dtype=float)
    sl1 = f["s3_sl1"].to_numpy(dtype=float)
    sh1 = f["s3_sh1"].to_numpy(dtype=float)
    is_comp = f["is_complete"].to_numpy(dtype=bool)
    ok = is_comp & np.isfinite(atr) & (atr > 0)
    out["trail_stop_long"] = np.where(ok & np.isfinite(sl1), sl1 - atr_buf * atr, np.nan)
    out["trail_stop_short"] = np.where(ok & np.isfinite(sh1), sh1 + atr_buf * atr, np.nan)
    return out


def generate_b0_decisions(f: pd.DataFrame) -> pd.DataFrame:
    """B0: Daily-reset RQK + EMA24 + KAMA + 2.5*ATR30."""
    out = _empty_decision_frame(f)
    sig = f["b0_signal"].to_numpy(dtype=np.int8)
    ls = f["b0_long_stop"].to_numpy(dtype=float)
    ss = f["b0_short_stop"].to_numpy(dtype=float)
    is_comp = f["is_complete"].to_numpy(dtype=bool)

    init_s = np.where(sig == 1, ls, np.where(sig == -1, ss, np.nan))
    out["intent_side"] = np.where(is_comp, sig, 0).astype(np.int8)
    out["init_stop"] = np.where(is_comp, init_s, np.nan)
    out["trail_stop_long"] = np.where(is_comp, ls, np.nan)
    out["trail_stop_short"] = np.where(is_comp, ss, np.nan)
    out["reason"] = np.where(
        (sig == 1) & is_comp, "B0_LONG",
        np.where((sig == -1) & is_comp, "B0_SHORT", ""),
    )
    return out


def generate_b1_decisions(f: pd.DataFrame) -> pd.DataFrame:
    """B1: Continuous cross-session RTH indicators, session-reset trail/position."""
    out = _empty_decision_frame(f)
    sig = f["b1_signal"].to_numpy(dtype=np.int8)
    ls = f["b1_long_stop"].to_numpy(dtype=float)
    ss = f["b1_short_stop"].to_numpy(dtype=float)
    is_comp = f["is_complete"].to_numpy(dtype=bool)

    init_s = np.where(sig == 1, ls, np.where(sig == -1, ss, np.nan))
    out["intent_side"] = np.where(is_comp, sig, 0).astype(np.int8)
    out["init_stop"] = np.where(is_comp, init_s, np.nan)
    out["trail_stop_long"] = np.where(is_comp, ls, np.nan)
    out["trail_stop_short"] = np.where(is_comp, ss, np.nan)
    out["reason"] = np.where(
        (sig == 1) & is_comp, "B1_LONG",
        np.where((sig == -1) & is_comp, "B1_SHORT", ""),
    )
    return out


def _finalize_signal(
    long_ok: bool,
    long_stop: float,
    long_reason: str,
    short_ok: bool,
    short_stop: float,
    short_reason: str,
) -> tuple[int, float, str, bool]:
    if long_ok and short_ok:
        return 0, np.nan, "CONFLICT_BOTH", True
    if long_ok:
        return 1, long_stop, long_reason, False
    if short_ok:
        return -1, short_stop, short_reason, False
    return 0, np.nan, "", False


def generate_pa01_decisions(f: pd.DataFrame) -> pd.DataFrame:
    """PA01: Opening Range Breakout Retest.

    After 09:45 (or_ready):
      Long : first close > or_high arms breakout -> first subsequent bar with low <= or_high
             and close > or_high fires LONG (stop = retest bar low - 0.1*ATR30).
             Closing <= or_high while armed invalidates breakout (must arm fresh).
      Short: exact mirror below or_low.
    """
    out = _empty_decision_frame(f)
    n = len(f)
    sess = f["session"].to_numpy()
    h = f["high"].to_numpy(dtype=float)
    l = f["low"].to_numpy(dtype=float)
    c = f["close"].to_numpy(dtype=float)
    atr = f["cont_atr30"].to_numpy(dtype=float)
    or_h = f["or_high"].to_numpy(dtype=float)
    or_l = f["or_low"].to_numpy(dtype=float)
    or_ok = f["or_ready"].to_numpy(dtype=bool)
    is_comp = f["is_complete"].to_numpy(dtype=bool)

    sides = np.zeros(n, dtype=np.int8)
    stops = np.full(n, np.nan)
    reasons = np.full(n, "", dtype=object)
    conflicts = np.zeros(n, dtype=bool)

    prev_sess = None
    long_state = 0  # 0=idle, 1=armed breakout above or_high
    short_state = 0  # 0=idle, 1=armed breakout below or_low
    long_done_once = False
    short_done_once = False

    for i in range(n):
        if sess[i] != prev_sess:
            prev_sess = sess[i]
            long_state = 0
            short_state = 0
            long_done_once = False
            short_done_once = False
        if not (is_comp[i] and or_ok[i] and np.isfinite(atr[i]) and atr[i] > 0):
            continue

        lo_fire = False
        lo_stop = np.nan
        if long_state == 0:
            if not long_done_once and c[i] > or_h[i]:
                long_state = 1
        elif long_state == 1:
            if c[i] <= or_h[i]:
                long_state = 0  # failed breakout
            elif l[i] <= or_h[i] and c[i] > or_h[i]:
                lo_fire = True
                lo_stop = l[i] - 0.1 * atr[i]
                long_state = 0
                long_done_once = True  # requires fresh session event ("首次")

        sh_fire = False
        sh_stop = np.nan
        if short_state == 0:
            if not short_done_once and c[i] < or_l[i]:
                short_state = 1
        elif short_state == 1:
            if c[i] >= or_l[i]:
                short_state = 0
            elif h[i] >= or_l[i] and c[i] < or_l[i]:
                sh_fire = True
                sh_stop = h[i] + 0.1 * atr[i]
                short_state = 0
                short_done_once = True

        s_i, st_i, r_i, cf_i = _finalize_signal(lo_fire, lo_stop, "PA01_ORB_RETEST_L", sh_fire, sh_stop, "PA01_ORB_RETEST_S")
        sides[i], stops[i], reasons[i], conflicts[i] = s_i, st_i, r_i, cf_i

    out["intent_side"] = sides
    out["init_stop"] = stops
    out["reason"] = reasons
    out["conflict"] = conflicts
    return _attach_pa_swing_trail(out, f)


def generate_pa02_decisions(f: pd.DataFrame) -> pd.DataFrame:
    """PA02: Key-Level Liquidity Sweep (prev_day or active OR).

    Long : low pierces below prev_day_low or or_low, reclaims (close > level) within 0..2 bars,
           confirm bar volume > slot_vol_med20, excluded if visible 15m structure is LH/LL.
           Stop = pierce-to-reclaim minimum low - 0.1*ATR30.
    Short: exact mirror above prev_day_high or or_high.
    """
    out = _empty_decision_frame(f)
    n = len(f)
    sess = f["session"].to_numpy()
    h = f["high"].to_numpy(dtype=float)
    l = f["low"].to_numpy(dtype=float)
    c = f["close"].to_numpy(dtype=float)
    vol = f["volume"].to_numpy(dtype=float)
    vmed = f["slot_vol_med20"].to_numpy(dtype=float)
    atr = f["cont_atr30"].to_numpy(dtype=float)
    pdl = f["prev_day_low"].to_numpy(dtype=float)
    pdh = f["prev_day_high"].to_numpy(dtype=float)
    orl = f["or_low"].to_numpy(dtype=float)
    orh = f["or_high"].to_numpy(dtype=float)
    or_ok = f["or_ready"].to_numpy(dtype=bool)
    s15_lh_ll = f["s15_lh_ll"].to_numpy(dtype=bool)
    s15_hh_hl = f["s15_hh_hl"].to_numpy(dtype=bool)
    is_comp = f["is_complete"].to_numpy(dtype=bool)

    sides = np.zeros(n, dtype=np.int8)
    stops = np.full(n, np.nan)
    reasons = np.full(n, "", dtype=object)
    conflicts = np.zeros(n, dtype=bool)

    prev_sess = None
    # Pending sweep trackers: [active, level, age, extreme]
    l_pdl = [False, np.nan, 0, np.nan]
    l_orl = [False, np.nan, 0, np.nan]
    s_pdh = [False, np.nan, 0, np.nan]
    s_orh = [False, np.nan, 0, np.nan]

    for i in range(n):
        if sess[i] != prev_sess:
            prev_sess = sess[i]
            l_pdl = [False, np.nan, 0, np.nan]
            l_orl = [False, np.nan, 0, np.nan]
            s_pdh = [False, np.nan, 0, np.nan]
            s_orh = [False, np.nan, 0, np.nan]
        if not (is_comp[i] and np.isfinite(atr[i]) and atr[i] > 0):
            continue

        vol_ok = np.isfinite(vmed[i]) and vmed[i] > 0 and vol[i] > vmed[i]

        def _step_long(tracker: list, lvl: float) -> tuple[bool, float]:
            if not np.isfinite(lvl):
                tracker[0] = False
                return False, np.nan
            if not tracker[0]:
                if l[i] < lvl:
                    if c[i] > lvl:
                        # Same-bar sweep & reclaim (age 0)
                        if vol_ok and (not s15_lh_ll[i]):
                            return True, l[i] - 0.1 * atr[i]
                        return False, np.nan
                    tracker[0], tracker[1], tracker[2], tracker[3] = True, lvl, 0, l[i]
                return False, np.nan
            else:
                tracker[2] += 1
                tracker[3] = min(tracker[3], l[i])
                if tracker[2] > 2:
                    tracker[0] = False
                    return False, np.nan
                if c[i] > tracker[1]:
                    ext = tracker[3]
                    tracker[0] = False
                    if vol_ok and (not s15_lh_ll[i]):
                        return True, ext - 0.1 * atr[i]
                return False, np.nan

        def _step_short(tracker: list, lvl: float) -> tuple[bool, float]:
            if not np.isfinite(lvl):
                tracker[0] = False
                return False, np.nan
            if not tracker[0]:
                if h[i] > lvl:
                    if c[i] < lvl:
                        if vol_ok and (not s15_hh_hl[i]):
                            return True, h[i] + 0.1 * atr[i]
                        return False, np.nan
                    tracker[0], tracker[1], tracker[2], tracker[3] = True, lvl, 0, h[i]
                return False, np.nan
            else:
                tracker[2] += 1
                tracker[3] = max(tracker[3], h[i])
                if tracker[2] > 2:
                    tracker[0] = False
                    return False, np.nan
                if c[i] < tracker[1]:
                    ext = tracker[3]
                    tracker[0] = False
                    if vol_ok and (not s15_hh_hl[i]):
                        return True, ext + 0.1 * atr[i]
                return False, np.nan

        f1, st1 = _step_long(l_pdl, pdl[i])
        f2, st2 = _step_long(l_orl, orl[i] if or_ok[i] else np.nan)
        lo_fire = f1 or f2
        lo_stop = np.nanmin([st1, st2]) if lo_fire else np.nan
        lo_rsn = "PA02_SWEEP_PDL_L" if f1 else ("PA02_SWEEP_ORL_L" if f2 else "")

        g1, gt1 = _step_short(s_pdh, pdh[i])
        g2, gt2 = _step_short(s_orh, orh[i] if or_ok[i] else np.nan)
        sh_fire = g1 or g2
        sh_stop = np.nanmax([gt1, gt2]) if sh_fire else np.nan
        sh_rsn = "PA02_SWEEP_PDH_S" if g1 else ("PA02_SWEEP_ORH_S" if g2 else "")

        s_i, st_i, r_i, cf_i = _finalize_signal(lo_fire, lo_stop, lo_rsn, sh_fire, sh_stop, sh_rsn)
        sides[i], stops[i], reasons[i], conflicts[i] = s_i, st_i, r_i, cf_i

    out["intent_side"] = sides
    out["init_stop"] = stops
    out["reason"] = reasons
    out["conflict"] = conflicts
    return _attach_pa_swing_trail(out, f)


def generate_pa03_decisions(f: pd.DataFrame) -> pd.DataFrame:
    """PA03: Trend Pullback Continuation.

    Long : 3m & visible 15m confirmed HH/HL, 3m closes > confirmed swing high (b_lvl, ref sl_ref),
           subsequent bar pulls back low <= b_lvl without closing < sl_ref, then a bar closes
           > prev bar high while 3m & 15m remain HH/HL. Stop = latest confirmed 3m swing low - 0.1*ATR30.
    Short: exact mirror.
    """
    out = _empty_decision_frame(f)
    n = len(f)
    sess = f["session"].to_numpy()
    h = f["high"].to_numpy(dtype=float)
    l = f["low"].to_numpy(dtype=float)
    c = f["close"].to_numpy(dtype=float)
    atr = f["cont_atr30"].to_numpy(dtype=float)
    s3_hh = f["s3_hh_hl"].to_numpy(dtype=bool)
    s3_lh = f["s3_lh_ll"].to_numpy(dtype=bool)
    s15_hh = f["s15_hh_hl"].to_numpy(dtype=bool)
    s15_lh = f["s15_lh_ll"].to_numpy(dtype=bool)
    s3_sh1 = f["s3_sh1"].to_numpy(dtype=float)
    s3_sl1 = f["s3_sl1"].to_numpy(dtype=float)
    s3_sh1_id = f["s3_sh1_id"].to_numpy(dtype=np.int64)
    s3_sl1_id = f["s3_sl1_id"].to_numpy(dtype=np.int64)
    is_comp = f["is_complete"].to_numpy(dtype=bool)

    sides = np.zeros(n, dtype=np.int8)
    stops = np.full(n, np.nan)
    reasons = np.full(n, "", dtype=object)
    conflicts = np.zeros(n, dtype=bool)

    prev_sess = None
    l_state = 0  # 0=idle, 1=broken waiting pullback, 2=pulled back waiting trigger
    l_b_lvl = np.nan
    l_sl_ref = np.nan
    l_used_sh_id = -999
    s_state = 0
    s_b_lvl = np.nan
    s_sh_ref = np.nan
    s_used_sl_id = -999
    prev_h = np.nan
    prev_l = np.nan

    for i in range(n):
        if sess[i] != prev_sess:
            prev_sess = sess[i]
            l_state = 0
            s_state = 0
            l_used_sh_id = -999
            s_used_sl_id = -999
            prev_h = np.nan
            prev_l = np.nan
        if not (is_comp[i] and np.isfinite(atr[i]) and atr[i] > 0):
            prev_h, prev_l = np.nan, np.nan
            continue

        lo_fire, lo_stop = False, np.nan
        if l_state == 0:
            if (s3_hh[i] and s15_hh[i] and np.isfinite(s3_sh1[i]) and np.isfinite(s3_sl1[i])
                    and s3_sh1_id[i] != l_used_sh_id and c[i] > s3_sh1[i]):
                l_state = 1
                l_b_lvl = s3_sh1[i]
                l_sl_ref = s3_sl1[i]
                l_used_sh_id = int(s3_sh1_id[i])
        else:
            if not (s3_hh[i] and s15_hh[i]) or c[i] < l_sl_ref:
                l_state = 0
            elif l_state == 1:
                if l[i] <= l_b_lvl:
                    l_state = 2
            elif l_state == 2:
                if np.isfinite(prev_h) and c[i] > prev_h and np.isfinite(s3_sl1[i]):
                    lo_fire = True
                    lo_stop = s3_sl1[i] - 0.1 * atr[i]
                    l_state = 0

        sh_fire, sh_stop = False, np.nan
        if s_state == 0:
            if (s3_lh[i] and s15_lh[i] and np.isfinite(s3_sl1[i]) and np.isfinite(s3_sh1[i])
                    and s3_sl1_id[i] != s_used_sl_id and c[i] < s3_sl1[i]):
                s_state = 1
                s_b_lvl = s3_sl1[i]
                s_sh_ref = s3_sh1[i]
                s_used_sl_id = int(s3_sl1_id[i])
        else:
            if not (s3_lh[i] and s15_lh[i]) or c[i] > s_sh_ref:
                s_state = 0
            elif s_state == 1:
                if h[i] >= s_b_lvl:
                    s_state = 2
            elif s_state == 2:
                if np.isfinite(prev_l) and c[i] < prev_l and np.isfinite(s3_sh1[i]):
                    sh_fire = True
                    sh_stop = s3_sh1[i] + 0.1 * atr[i]
                    s_state = 0

        s_i, st_i, r_i, cf_i = _finalize_signal(lo_fire, lo_stop, "PA03_PB_CONT_L", sh_fire, sh_stop, "PA03_PB_CONT_S")
        sides[i], stops[i], reasons[i], conflicts[i] = s_i, st_i, r_i, cf_i
        prev_h, prev_l = h[i], l[i]

    out["intent_side"] = sides
    out["init_stop"] = stops
    out["reason"] = reasons
    out["conflict"] = conflicts
    return _attach_pa_swing_trail(out, f)


def generate_pa04_decisions(f: pd.DataFrame, comp_q25: float) -> pd.DataFrame:
    """PA04: Compression Breakout Retest.

    comp_q25 MUST come strictly from the preceding training window!
    Long : comp_ratio_10 <= comp_q25 and close > prev10_high arms breakout (box_hi, box_lo, brk_hi)
           -> subsequent pullback bar touches <= brk_hi (or low <= box_hi) while closing > box_hi
           -> subsequent bar closes > brk_hi fires LONG (stop = min pullback low - 0.1*ATR30).
           Closing back inside box (<= box_hi) cancels the setup.
    Short: exact mirror.
    """
    out = _empty_decision_frame(f)
    if not np.isfinite(comp_q25):
        return _attach_pa_swing_trail(out, f)

    n = len(f)
    sess = f["session"].to_numpy()
    h = f["high"].to_numpy(dtype=float)
    l = f["low"].to_numpy(dtype=float)
    c = f["close"].to_numpy(dtype=float)
    atr = f["cont_atr30"].to_numpy(dtype=float)
    p10_h = f["prev10_high"].to_numpy(dtype=float)
    p10_l = f["prev10_low"].to_numpy(dtype=float)
    comp_r = f["comp_ratio_10"].to_numpy(dtype=float)
    is_comp = f["is_complete"].to_numpy(dtype=bool)

    sides = np.zeros(n, dtype=np.int8)
    stops = np.full(n, np.nan)
    reasons = np.full(n, "", dtype=object)
    conflicts = np.zeros(n, dtype=bool)

    prev_sess = None
    l_state = 0  # 0=idle, 1=breakout armed waiting pullback, 2=pulled back waiting break of brk_hi
    l_box_hi = l_brk_hi = l_pb_lo = np.nan
    s_state = 0
    s_box_lo = s_brk_lo = s_pb_hi = np.nan

    for i in range(n):
        if sess[i] != prev_sess:
            prev_sess = sess[i]
            l_state = 0
            s_state = 0
        if not (is_comp[i] and np.isfinite(atr[i]) and atr[i] > 0):
            continue

        lo_fire, lo_stop = False, np.nan
        if l_state == 0:
            if np.isfinite(comp_r[i]) and comp_r[i] <= comp_q25 and np.isfinite(p10_h[i]) and c[i] > p10_h[i]:
                l_state = 1
                l_box_hi = p10_h[i]
                l_brk_hi = h[i]
                l_pb_lo = np.nan
        elif l_state == 1:
            if c[i] <= l_box_hi:
                l_state = 0
            elif c[i] <= l_brk_hi:
                # Pullback bar staying outside box (close > box_hi)
                l_state = 2
                l_pb_lo = l[i]
            else:
                # Continued breakout bar before pullback — cancel or keep earliest? Update extreme only if not armed?
                # Keep original box_hi & track first pullback relative to breakout high per 05_FINDINGS line 93
                l_brk_hi = max(l_brk_hi, h[i])
        elif l_state == 2:
            if c[i] <= l_box_hi:
                l_state = 0
            else:
                l_pb_lo = min(l_pb_lo, l[i])
                if c[i] > l_brk_hi:
                    lo_fire = True
                    lo_stop = l_pb_lo - 0.1 * atr[i]
                    l_state = 0

        sh_fire, sh_stop = False, np.nan
        if s_state == 0:
            if np.isfinite(comp_r[i]) and comp_r[i] <= comp_q25 and np.isfinite(p10_l[i]) and c[i] < p10_l[i]:
                s_state = 1
                s_box_lo = p10_l[i]
                s_brk_lo = l[i]
                s_pb_hi = np.nan
        elif s_state == 1:
            if c[i] >= s_box_lo:
                s_state = 0
            elif c[i] >= s_brk_lo:
                s_state = 2
                s_pb_hi = h[i]
            else:
                s_brk_lo = min(s_brk_lo, l[i])
        elif s_state == 2:
            if c[i] >= s_box_lo:
                s_state = 0
            else:
                s_pb_hi = max(s_pb_hi, h[i])
                if c[i] < s_brk_lo:
                    sh_fire = True
                    sh_stop = s_pb_hi + 0.1 * atr[i]
                    s_state = 0

        s_i, st_i, r_i, cf_i = _finalize_signal(lo_fire, lo_stop, "PA04_COMP_BRK_L", sh_fire, sh_stop, "PA04_COMP_BRK_S")
        sides[i], stops[i], reasons[i], conflicts[i] = s_i, st_i, r_i, cf_i

    out["intent_side"] = sides
    out["init_stop"] = stops
    out["reason"] = reasons
    out["conflict"] = conflicts
    return _attach_pa_swing_trail(out, f)


def generate_pa05_decisions(f: pd.DataFrame) -> pd.DataFrame:
    """PA05: Failed 10-Bar Breakout.

    Long : bar t0 closes strictly below prev10_low (frozen bound) -> bar t1 in {t0+1, t0+2}
           closes back > frozen bound -> next bar t2 = t1+1 closes > high[t1] fires LONG.
           Stop = min low across t0..t2 - 0.1*ATR30.
    Short: exact mirror above prev10_high.
    """
    out = _empty_decision_frame(f)
    n = len(f)
    sess = f["session"].to_numpy()
    h = f["high"].to_numpy(dtype=float)
    l = f["low"].to_numpy(dtype=float)
    c = f["close"].to_numpy(dtype=float)
    atr = f["cont_atr30"].to_numpy(dtype=float)
    p10_h = f["prev10_high"].to_numpy(dtype=float)
    p10_l = f["prev10_low"].to_numpy(dtype=float)
    is_comp = f["is_complete"].to_numpy(dtype=bool)

    sides = np.zeros(n, dtype=np.int8)
    stops = np.full(n, np.nan)
    reasons = np.full(n, "", dtype=object)
    conflicts = np.zeros(n, dtype=bool)

    prev_sess = None
    l_state = 0  # 0=idle, 1=outside awaiting reclaim (age 1..2), 2=reclaimed awaiting confirm next bar
    l_lvl = l_ext = l_t1_h = np.nan
    l_age = 0
    s_state = 0
    s_lvl = s_ext = s_t1_l = np.nan
    s_age = 0

    for i in range(n):
        if sess[i] != prev_sess:
            prev_sess = sess[i]
            l_state = 0
            s_state = 0
        if not (is_comp[i] and np.isfinite(atr[i]) and atr[i] > 0):
            l_state = 0
            s_state = 0
            continue

        lo_fire, lo_stop = False, np.nan
        if l_state == 0:
            if np.isfinite(p10_l[i]) and c[i] < p10_l[i]:
                l_state = 1
                l_lvl = p10_l[i]
                l_ext = l[i]
                l_age = 0
        elif l_state == 1:
            l_age += 1
            l_ext = min(l_ext, l[i])
            if l_age > 2:
                l_state = 0
            elif c[i] > l_lvl:
                l_state = 2
                l_t1_h = h[i]
        elif l_state == 2:
            l_ext = min(l_ext, l[i])
            if c[i] > l_t1_h:
                lo_fire = True
                lo_stop = l_ext - 0.1 * atr[i]
            l_state = 0  # strictly next bar t2 = t1 + 1

        sh_fire, sh_stop = False, np.nan
        if s_state == 0:
            if np.isfinite(p10_h[i]) and c[i] > p10_h[i]:
                s_state = 1
                s_lvl = p10_h[i]
                s_ext = h[i]
                s_age = 0
        elif s_state == 1:
            s_age += 1
            s_ext = max(s_ext, h[i])
            if s_age > 2:
                s_state = 0
            elif c[i] < s_lvl:
                s_state = 2
                s_t1_l = l[i]
        elif s_state == 2:
            s_ext = max(s_ext, h[i])
            if c[i] < s_t1_l:
                sh_fire = True
                sh_stop = s_ext + 0.1 * atr[i]
            s_state = 0

        s_i, st_i, r_i, cf_i = _finalize_signal(lo_fire, lo_stop, "PA05_FAIL_BRK_L", sh_fire, sh_stop, "PA05_FAIL_BRK_S")
        sides[i], stops[i], reasons[i], conflicts[i] = s_i, st_i, r_i, cf_i

    out["intent_side"] = sides
    out["init_stop"] = stops
    out["reason"] = reasons
    out["conflict"] = conflicts
    return _attach_pa_swing_trail(out, f)


def generate_pa06_decisions(f: pd.DataFrame) -> pd.DataFrame:
    """PA06: Multi-Timeframe Structure Breakout.

    Long : visible complete 15m AND complete 60m (non-stub) both confirmed HH/HL,
           first 3m close beyond latest confirmed 3m swing high (with valid swing low).
           Stop = latest confirmed 3m swing low - 0.1*ATR30.
    Short: exact mirror.
    """
    out = _empty_decision_frame(f)
    n = len(f)
    c = f["close"].to_numpy(dtype=float)
    atr = f["cont_atr30"].to_numpy(dtype=float)
    s15_hh = f["s15_hh_hl"].to_numpy(dtype=bool)
    s15_lh = f["s15_lh_ll"].to_numpy(dtype=bool)
    s60_hh = f["s60_hh_hl"].to_numpy(dtype=bool)
    s60_lh = f["s60_lh_ll"].to_numpy(dtype=bool)
    s3_sh1 = f["s3_sh1"].to_numpy(dtype=float)
    s3_sl1 = f["s3_sl1"].to_numpy(dtype=float)
    s3_sh1_id = f["s3_sh1_id"].to_numpy(dtype=np.int64)
    s3_sl1_id = f["s3_sl1_id"].to_numpy(dtype=np.int64)
    is_comp = f["is_complete"].to_numpy(dtype=bool)

    sides = np.zeros(n, dtype=np.int8)
    stops = np.full(n, np.nan)
    reasons = np.full(n, "", dtype=object)
    conflicts = np.zeros(n, dtype=bool)

    used_sh_id = -999
    used_sl_id = -999
    for i in range(n):
        if not (is_comp[i] and np.isfinite(atr[i]) and atr[i] > 0):
            continue
        lo_fire, lo_stop = False, np.nan
        if (s15_hh[i] and s60_hh[i] and np.isfinite(s3_sh1[i]) and np.isfinite(s3_sl1[i])
                and s3_sh1_id[i] != used_sh_id and c[i] > s3_sh1[i]):
            lo_fire = True
            lo_stop = s3_sl1[i] - 0.1 * atr[i]
            used_sh_id = int(s3_sh1_id[i])

        sh_fire, sh_stop = False, np.nan
        if (s15_lh[i] and s60_lh[i] and np.isfinite(s3_sl1[i]) and np.isfinite(s3_sh1[i])
                and s3_sl1_id[i] != used_sl_id and c[i] < s3_sl1[i]):
            sh_fire = True
            sh_stop = s3_sh1[i] + 0.1 * atr[i]
            used_sl_id = int(s3_sl1_id[i])

        s_i, st_i, r_i, cf_i = _finalize_signal(lo_fire, lo_stop, "PA06_MTF_STR_L", sh_fire, sh_stop, "PA06_MTF_STR_S")
        sides[i], stops[i], reasons[i], conflicts[i] = s_i, st_i, r_i, cf_i

    out["intent_side"] = sides
    out["init_stop"] = stops
    out["reason"] = reasons
    out["conflict"] = conflicts
    return _attach_pa_swing_trail(out, f)


def generate_decisions(arm: str, features: pd.DataFrame, *, comp_q25: float = np.nan) -> pd.DataFrame:
    """Dispatch frozen strategy decision generator by arm ID."""
    if arm == "B0":
        return generate_b0_decisions(features)
    if arm == "B1":
        return generate_b1_decisions(features)
    if arm == "PA01":
        return generate_pa01_decisions(features)
    if arm == "PA02":
        return generate_pa02_decisions(features)
    if arm == "PA03":
        return generate_pa03_decisions(features)
    if arm == "PA04":
        return generate_pa04_decisions(features, comp_q25=comp_q25)
    if arm == "PA05":
        return generate_pa05_decisions(features)
    if arm == "PA06":
        return generate_pa06_decisions(features)
    raise ValueError(f"Unknown strategy arm: {arm}")
