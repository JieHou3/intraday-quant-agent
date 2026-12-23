"""R4 Route A (R3-H2-clock): Single-change 15m boundary entry control for B1.

Preserves EVERYTHING from R2 B1:
- Exact same 3m B1 features, parameters, daily trail reset, 1m execution matching,
  processing delay, monotonic trailing stop ratchet on ALL 3m bars, close-15m entry cutoff,
  close-10m EOD flatten, and 2%/$60 risk sizing.
- ONLY difference: Opening a NEW position (from flat OR the reverse leg of a reversal)
  is permitted ONLY when the 3m decision bar closes on an ET 15-minute boundary
  (09:45, 10:00, 10:15, ... => (slot_idx + 1) % 5 == 0, earliest fill 09:46 1m open).
  On non-boundary 3m bars, opposite signals STILL close the open position (REVERSE_EXIT -> flat),
  while flat entry intents are rejected as NON_15M_BOUNDARY without queuing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.data import get_session_info
from research.engine import EngineConfig, SimResult, size_position


def is_et_15m_boundary(bar_end_utc: pd.Timestamp) -> bool:
    """True iff bar_end in America/New_York lands strictly on :00, :15, :30, or :45."""
    et = pd.Timestamp(bar_end_utc).tz_convert("America/New_York")
    return (et.minute % 15 == 0) and (et.second == 0)


def run_b1_h2_clock_simulation(
    rth_1m: pd.DataFrame,
    decisions_3m: pd.DataFrame,
    cfg: EngineConfig,
    *,
    sessions_filter: set[str] | None = None,
    symbol: str = "TSLA",
    arm: str = "B1_H2_15M",
    enforce_15m_entry: bool = True,
) -> SimResult:
    """Causal 1m simulator matching research/engine.py with optional 15m-boundary new-entry gate."""
    if rth_1m.empty:
        return SimResult(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), cfg.initial_cash, [], True)

    m_df = rth_1m.sort_index()
    if sessions_filter is not None:
        m_df = m_df.loc[m_df["session"].isin(sessions_filter)]
    if m_df.empty:
        return SimResult(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), cfg.initial_cash, [], True)

    d_df = decisions_3m.copy() if (decisions_3m is not None and not decisions_3m.empty) else pd.DataFrame()
    if not d_df.empty:
        if sessions_filter is not None:
            d_df = d_df.loc[d_df["session"].isin(sessions_filter)]
        d_df = d_df.sort_values("bar_end").reset_index(drop=True)

    sess_list = sorted(m_df["session"].unique())
    dec_by_sess: dict[str, dict] = {}
    if not d_df.empty:
        delay_ns = int(round(cfg.processing_delay_sec * 1e9))
        for s, g in d_df.groupby("session", sort=False):
            bar_end_idx = pd.DatetimeIndex(pd.to_datetime(g["bar_end"], utc=True)).as_unit("ns")
            bar_end_ns = bar_end_idx.asi8
            et_idx = bar_end_idx.tz_convert("America/New_York")
            is_15m = ((et_idx.minute % 15 == 0) & (et_idx.second == 0)).astype(bool)
            dec_by_sess[str(s)] = {
                "bar_end_ns": bar_end_ns,
                "eff_ns": bar_end_ns + delay_ns,
                "bar_end": bar_end_idx.to_numpy(),
                "is_15m": is_15m,
                "intent_side": g["intent_side"].to_numpy(dtype=np.int8),
                "init_stop": g["init_stop"].to_numpy(dtype=float),
                "trail_long": g["trail_stop_long"].to_numpy(dtype=float),
                "trail_short": g["trail_stop_short"].to_numpy(dtype=float),
                "reason": g["reason"].astype(str).to_numpy(),
                "conflict": g["conflict"].to_numpy(dtype=bool) if "conflict" in g.columns else np.zeros(len(g), dtype=bool),
            }

    cash = float(cfg.initial_cash)
    total_buy = 0.0
    total_sell = 0.0
    total_fees = 0.0
    candidates_log: list[dict] = []
    trades_log: list[dict] = []
    equity_ts: list[pd.Timestamp] = []
    equity_vals: list[float] = []
    equity_sess: list[str] = []
    daily_log: list[dict] = []
    invalid_sessions: list[str] = []
    risk_halted_global = False
    trade_id = 0

    for sess in sess_list:
        g1 = m_df.loc[m_df["session"] == sess]
        sinfo = get_session_info(sess)
        close_ns = int(sinfo.close_utc.value)
        entry_cutoff_ns = close_ns - cfg.eod_entry_cutoff_min * 60 * 1_000_000_000
        flatten_ns = close_ns - cfg.eod_flatten_min * 60 * 1_000_000_000

        t1_ts = g1.index
        t1_ns = pd.DatetimeIndex(t1_ts).as_unit("ns").asi8
        op1 = g1["open"].to_numpy(dtype=float)
        hi1 = g1["high"].to_numpy(dtype=float)
        lo1 = g1["low"].to_numpy(dtype=float)
        cl1 = g1["close"].to_numpy(dtype=float)
        n1 = len(t1_ns)
        t1_ns_set = set(t1_ns.tolist()) if cfg.enforce_expected_slot else None

        dec = dec_by_sess.get(sess)
        d_ptr = 0
        d_n = len(dec["eff_ns"]) if dec is not None else 0

        open_eq = cash
        session_invalid = False
        session_trades = 0
        pos_side = 0
        pos_qty = 0
        pos_entry_px = 0.0
        pos_entry_ns = 0
        pos_entry_ts: pd.Timestamp | None = None
        pos_entry_fee = 0.0
        pos_init_stop = np.nan
        pos_active_stop = np.nan
        pos_planned_loss = 0.0
        pos_reason = ""
        pos_mfe = 0.0
        pos_mae = 0.0
        pending_intent: dict | None = None
        has_flatten_bar = bool(np.any(t1_ns >= flatten_ns))

        def _close_pos(exit_px: float, exit_ts: pd.Timestamp, exit_ns: int, exit_reason: str, is_same_bar: bool = False) -> None:
            nonlocal cash, total_buy, total_sell, total_fees
            nonlocal pos_side, pos_qty, pos_entry_px, pos_entry_fee, pos_init_stop, pos_active_stop
            nonlocal pos_planned_loss, pos_mfe, pos_mae, session_trades, trade_id
            fee_exit = cfg.cost.one_way_cost(pos_qty, exit_px)
            if pos_side == 1:
                cash += pos_qty * exit_px - fee_exit
                total_sell += pos_qty * exit_px
            else:
                cash -= pos_qty * exit_px + fee_exit
                total_buy += pos_qty * exit_px
            total_fees += fee_exit
            gross = pos_side * pos_qty * (exit_px - pos_entry_px)
            fees_total = pos_entry_fee + fee_exit
            net = gross - fees_total
            dur_min = (exit_ns - pos_entry_ns) / 60e9
            init_r = pos_qty * abs(pos_entry_px - pos_init_stop) if np.isfinite(pos_init_stop) else np.nan
            realized_r = (net / init_r) if (np.isfinite(init_r) and init_r > 0) else np.nan
            notional = pos_qty * pos_entry_px
            breach_2pct = net < (-cfg.max_planned_loss_fraction * notional - 1e-7)
            trade_id += 1
            trades_log.append({
                "trade_id": trade_id, "symbol": symbol, "arm": arm, "session": sess,
                "side": "LONG" if pos_side == 1 else "SHORT", "qty": int(pos_qty),
                "entry_time": pos_entry_ts, "exit_time": exit_ts,
                "entry_price": pos_entry_px, "exit_price": exit_px,
                "init_stop": pos_init_stop, "final_stop": pos_active_stop,
                "entry_fee": pos_entry_fee, "exit_fee": fee_exit, "fees": fees_total,
                "gross_pnl": gross, "net_pnl": net, "notional": notional,
                "planned_loss": pos_planned_loss, "breach_2pct": bool(breach_2pct),
                "mfe_usd": pos_mfe, "mae_usd": pos_mae, "realized_r": realized_r,
                "duration_min": dur_min, "entry_reason": pos_reason, "exit_reason": exit_reason,
                "same_1m_entry_stop": bool(is_same_bar),
            })
            session_trades += 1
            pos_side = 0
            pos_qty = 0
            pos_entry_px = 0.0
            pos_entry_fee = 0.0
            pos_init_stop = np.nan
            pos_active_stop = np.nan
            pos_planned_loss = 0.0
            pos_mfe = 0.0
            pos_mae = 0.0

        for m_i in range(n1):
            cur_ns = int(t1_ns[m_i])
            cur_ts = t1_ts[m_i]
            o_m, h_m, l_m, c_m = op1[m_i], hi1[m_i], lo1[m_i], cl1[m_i]

            while d_ptr < d_n and dec["eff_ns"][d_ptr] <= cur_ns:
                eff_ns = int(dec["eff_ns"][d_ptr])
                b_end_ts = pd.Timestamp(dec["bar_end"][d_ptr])
                side_i = int(dec["intent_side"][d_ptr])
                init_s = float(dec["init_stop"][d_ptr])
                t_long = float(dec["trail_long"][d_ptr])
                t_short = float(dec["trail_short"][d_ptr])
                rsn = str(dec["reason"][d_ptr])
                is_conf = bool(dec["conflict"][d_ptr])
                is_15m_b = bool(dec["is_15m"][d_ptr])

                # Trailing stop ratchet ALWAYS runs on every 3m bar!
                if pos_side == 1 and np.isfinite(t_long):
                    if not np.isfinite(pos_active_stop) or t_long > pos_active_stop:
                        pos_active_stop = t_long
                elif pos_side == -1 and np.isfinite(t_short):
                    if not np.isfinite(pos_active_stop) or t_short < pos_active_stop:
                        pos_active_stop = t_short

                next_min_ns = ((eff_ns + 59_999_999_999) // 60_000_000_000) * 60_000_000_000

                if is_conf:
                    candidates_log.append({
                        "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": b_end_ts,
                        "side": "BOTH", "status": "REJECTED", "reject_code": "CONFLICT_BOTH_SIDES",
                        "is_15m_boundary": is_15m_b,
                    })
                elif side_i != 0:
                    if risk_halted_global:
                        candidates_log.append({
                            "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": b_end_ts,
                            "side": "LONG" if side_i == 1 else "SHORT", "status": "REJECTED", "reject_code": "RISK_HALTED",
                            "is_15m_boundary": is_15m_b,
                        })
                    elif eff_ns >= entry_cutoff_ns or next_min_ns >= entry_cutoff_ns:
                        candidates_log.append({
                            "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": b_end_ts,
                            "side": "LONG" if side_i == 1 else "SHORT", "status": "REJECTED", "reject_code": "EOD_ENTRY_CUTOFF",
                            "is_15m_boundary": is_15m_b,
                        })
                    elif cfg.enforce_expected_slot and (next_min_ns not in t1_ns_set):
                        candidates_log.append({
                            "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": b_end_ts,
                            "side": "LONG" if side_i == 1 else "SHORT", "status": "REJECTED", "reject_code": "MISSING_EXEC_1M_BAR",
                            "is_15m_boundary": is_15m_b,
                        })
                    else:
                        if pending_intent is not None:
                            candidates_log.append({
                                "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": pending_intent["bar_end_ts"],
                                "side": "LONG" if pending_intent["side"] == 1 else "SHORT", "status": "REJECTED",
                                "reject_code": "SUPERSEDED_OR_EXPIRED", "is_15m_boundary": pending_intent["is_15m"],
                            })
                        pending_intent = {
                            "bar_end_ts": b_end_ts, "eff_ns": eff_ns, "expected_ns": next_min_ns,
                            "side": side_i, "init_stop": init_s, "reason": rsn, "is_15m": is_15m_b,
                        }
                d_ptr += 1

            if pending_intent is not None and cfg.enforce_expected_slot and cur_ns > pending_intent["expected_ns"]:
                candidates_log.append({
                    "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": pending_intent["bar_end_ts"],
                    "side": "LONG" if pending_intent["side"] == 1 else "SHORT", "status": "REJECTED",
                    "reject_code": "MISSING_EXEC_1M_BAR", "is_15m_boundary": pending_intent["is_15m"],
                })
                pending_intent = None

            if cur_ns >= flatten_ns:
                if pending_intent is not None:
                    candidates_log.append({
                        "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": pending_intent["bar_end_ts"],
                        "side": "LONG" if pending_intent["side"] == 1 else "SHORT", "status": "REJECTED",
                        "reject_code": "EOD_FLATTEN_CANCEL", "is_15m_boundary": pending_intent["is_15m"],
                    })
                    pending_intent = None
                if pos_side != 0:
                    _close_pos(o_m, cur_ts, cur_ns, "EOD_FLATTEN")
                equity_ts.append(cur_ts)
                equity_vals.append(cash)
                equity_sess.append(sess)
                continue

            entered_this_bar = False
            if pending_intent is not None and (not cfg.enforce_expected_slot or cur_ns == pending_intent["expected_ns"]):
                pi = pending_intent
                pending_intent = None
                tgt_side = pi["side"]
                allow_open = (not enforce_15m_entry) or bool(pi["is_15m"])

                if pos_side == tgt_side:
                    candidates_log.append({
                        "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": pi["bar_end_ts"],
                        "side": "LONG" if tgt_side == 1 else "SHORT", "status": "REJECTED",
                        "reject_code": "ALREADY_SAME_SIDE", "is_15m_boundary": pi["is_15m"],
                    })
                else:
                    # Opposite signal ALWAYS exits existing position on its original 3m clock!
                    exited_opp = False
                    if pos_side != 0 and pos_side == -tgt_side:
                        _close_pos(o_m, cur_ts, cur_ns, "REVERSE_EXIT")
                        exited_opp = True

                    if not allow_open:
                        candidates_log.append({
                            "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": pi["bar_end_ts"],
                            "side": "LONG" if tgt_side == 1 else "SHORT", "status": "REJECTED",
                            "reject_code": "REVERSE_EXIT_ONLY_NON_15M" if exited_opp else "NON_15M_BOUNDARY",
                            "is_15m_boundary": pi["is_15m"],
                        })
                    else:
                        q, ploss, rej = size_position(o_m, pi["init_stop"], tgt_side, cash, cfg)
                        if q <= 0:
                            candidates_log.append({
                                "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": pi["bar_end_ts"],
                                "side": "LONG" if tgt_side == 1 else "SHORT", "status": "REJECTED",
                                "reject_code": rej, "is_15m_boundary": pi["is_15m"],
                            })
                        else:
                            fee_entry = cfg.cost.one_way_cost(q, o_m)
                            if tgt_side == 1:
                                cash -= q * o_m + fee_entry
                                total_buy += q * o_m
                            else:
                                cash += q * o_m - fee_entry
                                total_sell += q * o_m
                            total_fees += fee_entry
                            pos_side = tgt_side
                            pos_qty = q
                            pos_entry_px = o_m
                            pos_entry_ns = cur_ns
                            pos_entry_ts = cur_ts
                            pos_entry_fee = fee_entry
                            pos_init_stop = pi["init_stop"]
                            pos_active_stop = pi["init_stop"]
                            pos_planned_loss = ploss
                            pos_reason = pi["reason"]
                            pos_mfe = 0.0
                            pos_mae = 0.0
                            entered_this_bar = True
                            candidates_log.append({
                                "symbol": symbol, "arm": arm, "session": sess, "decision_bar_end": pi["bar_end_ts"],
                                "side": "LONG" if tgt_side == 1 else "SHORT", "status": "FILLED",
                                "reject_code": "", "is_15m_boundary": pi["is_15m"],
                            })

            if pos_side != 0:
                if pos_side == 1:
                    pos_mfe = max(pos_mfe, (h_m - pos_entry_px) * pos_qty)
                    pos_mae = max(pos_mae, (pos_entry_px - l_m) * pos_qty)
                else:
                    pos_mfe = max(pos_mfe, (pos_entry_px - l_m) * pos_qty)
                    pos_mae = max(pos_mae, (h_m - pos_entry_px) * pos_qty)

                if np.isfinite(pos_active_stop):
                    check_stop = (not entered_this_bar) or (not cfg.optimistic_entry_bar)
                    if check_stop:
                        if pos_side == 1 and l_m <= pos_active_stop:
                            fill_px = min(o_m, pos_active_stop)
                            _close_pos(fill_px, cur_ts, cur_ns, "STOP", is_same_bar=entered_this_bar)
                        elif pos_side == -1 and h_m >= pos_active_stop:
                            fill_px = max(o_m, pos_active_stop)
                            _close_pos(fill_px, cur_ts, cur_ns, "STOP", is_same_bar=entered_this_bar)

            if pos_side != 0:
                est_exit_fee = cfg.cost.one_way_cost(pos_qty, c_m)
                mtm = cash + pos_side * pos_qty * c_m - est_exit_fee
            else:
                mtm = cash
            equity_ts.append(cur_ts)
            equity_vals.append(mtm)
            equity_sess.append(sess)

        if pos_side != 0:
            session_invalid = True
            invalid_sessions.append(sess)
            risk_halted_global = True
            close_eq = np.nan
            daily_net = np.nan
        else:
            close_eq = cash
            daily_net = close_eq - open_eq

        daily_log.append({
            "session": sess, "symbol": symbol, "arm": arm,
            "open_equity": open_eq, "close_equity": close_eq, "net": daily_net,
            "trades": session_trades, "green": (daily_net > 0) if np.isfinite(daily_net) else False,
            "invalid": bool(session_invalid), "missing_final_10m": not has_flatten_bar,
        })

    expected_cash = cfg.initial_cash + total_sell - total_buy - total_fees
    cash_conserved = bool(abs(cash - expected_cash) < 1e-6)
    return SimResult(
        candidates=pd.DataFrame(candidates_log),
        trades=pd.DataFrame(trades_log),
        equity_1m=pd.DataFrame({"session": equity_sess, "equity": equity_vals}, index=pd.DatetimeIndex(equity_ts, name="timestamp")),
        daily=pd.DataFrame(daily_log),
        cash_end=cash,
        invalid_sessions=invalid_sessions,
        cash_conserved=cash_conserved,
    )
