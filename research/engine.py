"""T2: Single causal 1-minute event execution and risk engine.

Enforces:
- Executable entry strictly at the first 1m bar whose open time > bar_3m_end + delay_sec
  (and rejects if the expected immediate 1m slot is missing — never chases later fills).
- Stop levels only apply strictly after their activating 3m bar closes + delay_sec.
- Monotonic stop tightening while in position; adverse open-gap fill pricing.
- Conservative same-1m entry-bar stop check (with optional optimistic bound flag for S03).
- Relative session EOD rules: no entries >= close-15m, active flatten >= close-10m.
- Missing final 10m bars while holding marks session invalid=True (no fabricated fill price).
- Exact integer-share risk sizing: planned_loss <= min(2% * q * P, max_risk_usd).
- Fixed-dollar or bps-per-side cost models; reversals execute as 2 distinct legs.
- Minute-by-minute mark-to-market equity curve and exact cash conservation assertion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from research.data import get_session_info


@dataclass(frozen=True)
class CostSpec:
    mode: Literal["bps", "legacy_usd"] = "bps"
    one_way_bps: float = 3.0
    one_way_usd: float = 0.35

    def one_way_cost(self, qty: int, price: float) -> float:
        if self.mode == "legacy_usd":
            return float(self.one_way_usd)
        return float(qty) * float(price) * float(self.one_way_bps) / 10000.0


@dataclass(frozen=True)
class EngineConfig:
    initial_cash: float = 25000.0
    max_notional_usd: float = 3000.0
    max_planned_loss_fraction: float = 0.02
    max_planned_risk_usd: float = 60.0
    gap_buffer_usd: float = 0.0
    processing_delay_sec: float = 1.0  # 1.0s => 09:33:00 bar_end fills at 09:34:00 1m open
    eod_entry_cutoff_min: int = 15
    eod_flatten_min: int = 10
    optimistic_entry_bar: bool = False  # S03 dual-bound toggle; False = conservative
    cost: CostSpec = CostSpec()
    enforce_expected_slot: bool = True  # False only for explicit diagnostic comparisons


@dataclass(frozen=True)
class SimResult:
    candidates: pd.DataFrame
    trades: pd.DataFrame
    equity_1m: pd.DataFrame
    daily: pd.DataFrame
    cash_end: float
    invalid_sessions: list[str]
    cash_conserved: bool


def size_position(
    entry_price: float,
    stop_price: float,
    side: int,
    available_cash: float,
    cfg: EngineConfig,
) -> tuple[int, float, str]:
    """Compute max integer shares satisfying notional cap, cash, and 2%/$60 planned loss gate.

    Returns (qty, planned_loss_usd, reject_reason). reject_reason == '' iff accepted.
    """
    if not (np.isfinite(entry_price) and np.isfinite(stop_price) and entry_price > 0):
        return 0, 0.0, "INVALID_PRICE_OR_STOP"
    if side == 1 and entry_price <= stop_price:
        return 0, 0.0, "STOP_ALREADY_BREACHED"
    if side == -1 and entry_price >= stop_price:
        return 0, 0.0, "STOP_ALREADY_BREACHED"

    notional_cap = min(cfg.max_notional_usd, max(0.0, available_cash))
    q_max = int(notional_cap // entry_price)
    if q_max <= 0:
        return 0, 0.0, "INSUFFICIENT_CASH_OR_CAP"

    stop_dist = abs(entry_price - stop_price)
    for q in range(q_max, 0, -1):
        c_entry = cfg.cost.one_way_cost(q, entry_price)
        c_exit = cfg.cost.one_way_cost(q, stop_price)
        planned_loss = q * stop_dist + c_entry + c_exit + cfg.gap_buffer_usd
        budget = min(cfg.max_planned_loss_fraction * q * entry_price, cfg.max_planned_risk_usd)
        if planned_loss <= budget + 1e-12:
            return q, planned_loss, ""
    return 0, 0.0, "RISK_BUDGET_EXCEEDED"


def run_simulation(
    rth_1m: pd.DataFrame,
    decisions_3m: pd.DataFrame,
    cfg: EngineConfig,
    *,
    sessions_filter: set[str] | None = None,
    symbol: str = "TSLA",
    arm: str = "B0",
) -> SimResult:
    """Run causal 1-minute event-driven simulation for a single symbol and strategy arm.

    decisions_3m must be sorted chronologically and contain columns:
      - session (str YYYY-MM-DD)
      - bar_end (tz-aware UTC Timestamp — when the 3m bar finishes)
      - intent_side (int: +1 LONG, -1 SHORT, 0 HOLD/FLAT)
      - init_stop (float: initial stop price if opening a position, NaN otherwise)
      - trail_stop_long (float: updated candidate stop for existing LONG, NaN = no update)
      - trail_stop_short (float: updated candidate stop for existing SHORT, NaN = no update)
      - reason (str)
      - conflict (bool, optional): True if both LONG & SHORT triggered on same bar
    """
    if rth_1m.empty:
        return SimResult(
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            cfg.initial_cash, [], True,
        )

    m_df = rth_1m.sort_index()
    if sessions_filter is not None:
        m_df = m_df.loc[m_df["session"].isin(sessions_filter)]
    if m_df.empty:
        return SimResult(
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            cfg.initial_cash, [], True,
        )

    # Filter decisions to same sessions
    if decisions_3m is not None and not decisions_3m.empty:
        d_df = decisions_3m.copy()
        if sessions_filter is not None:
            d_df = d_df.loc[d_df["session"].isin(sessions_filter)]
        d_df = d_df.sort_values("bar_end").reset_index(drop=True)
    else:
        d_df = pd.DataFrame(columns=[
            "session", "bar_end", "intent_side", "init_stop",
            "trail_stop_long", "trail_stop_short", "reason",
        ])

    # Pre-group 1m arrays and decision indices by session for speed
    sess_list = sorted(m_df["session"].unique())
    dec_by_sess: dict[str, dict] = {}
    if not d_df.empty:
        for s, g in d_df.groupby("session", sort=False):
            bar_end_idx = pd.DatetimeIndex(pd.to_datetime(g["bar_end"], utc=True)).as_unit("ns")
            bar_end_ns = bar_end_idx.asi8
            delay_ns = int(round(cfg.processing_delay_sec * 1e9))
            eff_ns = bar_end_ns + delay_ns
            dec_by_sess[str(s)] = {
                "bar_end_ns": bar_end_ns,
                "eff_ns": eff_ns,
                "bar_end": bar_end_idx.to_numpy(),
                "intent_side": g["intent_side"].to_numpy(dtype=np.int8),
                "init_stop": g["init_stop"].to_numpy(dtype=float),
                "trail_long": g["trail_stop_long"].to_numpy(dtype=float),
                "trail_short": g["trail_stop_short"].to_numpy(dtype=float),
                "reason": g["reason"].astype(str).to_numpy(),
                "conflict": g["conflict"].to_numpy(dtype=bool) if "conflict" in g.columns else np.zeros(len(g), dtype=bool),
                "orig_idx": g.index.to_numpy(),
            }

    cash = float(cfg.initial_cash)
    total_buy_notional = 0.0
    total_sell_notional = 0.0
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

        # Build fast lookup set of 1m bar timestamps (in ns) for expected slot check
        t1_ns_set = set(t1_ns.tolist()) if cfg.enforce_expected_slot else None

        dec = dec_by_sess.get(sess)
        d_ptr = 0
        d_n = len(dec["eff_ns"]) if dec is not None else 0

        open_equity = cash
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
        pos_same_bar_entry_stop = False
        pending_intent: dict | None = None

        # Precompute whether this session has at least one 1m bar in [flatten_ns, close_ns)
        has_flatten_bar = bool(np.any(t1_ns >= flatten_ns))

        # Keep track of active stop effective ONLY after the decision's eff_ns < bar open time
        def _close_pos(exit_px: float, exit_ts: pd.Timestamp, exit_ns: int, exit_reason: str, is_same_bar: bool = False) -> None:
            nonlocal cash, total_buy_notional, total_sell_notional, total_fees
            nonlocal pos_side, pos_qty, pos_entry_px, pos_entry_fee, pos_init_stop, pos_active_stop
            nonlocal pos_planned_loss, pos_mfe, pos_mae, pos_same_bar_entry_stop, session_trades, trade_id
            # Sanity invariant: simulated fills MUST sit inside bar [low, high] — checked by caller
            fee_exit = cfg.cost.one_way_cost(pos_qty, exit_px)
            if pos_side == 1:
                cash += pos_qty * exit_px - fee_exit
                total_sell_notional += pos_qty * exit_px
            else:
                cash -= pos_qty * exit_px + fee_exit
                total_buy_notional += pos_qty * exit_px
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
                "trade_id": trade_id,
                "symbol": symbol,
                "arm": arm,
                "session": sess,
                "side": "LONG" if pos_side == 1 else "SHORT",
                "qty": int(pos_qty),
                "entry_time": pos_entry_ts,
                "exit_time": exit_ts,
                "entry_price": pos_entry_px,
                "exit_price": exit_px,
                "init_stop": pos_init_stop,
                "final_stop": pos_active_stop,
                "entry_fee": pos_entry_fee,
                "exit_fee": fee_exit,
                "fees": fees_total,
                "gross_pnl": gross,
                "net_pnl": net,
                "notional": notional,
                "planned_loss": pos_planned_loss,
                "breach_2pct": bool(breach_2pct),
                "mfe_usd": pos_mfe,
                "mae_usd": pos_mae,
                "realized_r": realized_r,
                "duration_min": dur_min,
                "entry_reason": pos_reason,
                "exit_reason": exit_reason,
                "same_1m_entry_stop": bool(is_same_bar or pos_same_bar_entry_stop),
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
            pos_same_bar_entry_stop = False

        # Iterate through 1m bars chronologically
        for m_i in range(n1):
            cur_ns = int(t1_ns[m_i])
            cur_ts = t1_ts[m_i]
            o_m = op1[m_i]
            h_m = hi1[m_i]
            l_m = lo1[m_i]
            c_m = cl1[m_i]

            # 1. Activate all 3m decisions whose eff_ns <= cur_ns (strictly causal:
            #    delay=0s at 09:33:00 bar_end fills at 09:33:00; delay=1s => 09:34:00; delay=181s => 09:37:00)
            while d_ptr < d_n and dec["eff_ns"][d_ptr] <= cur_ns:
                eff_ns = int(dec["eff_ns"][d_ptr])
                b_end_ts = pd.Timestamp(dec["bar_end"][d_ptr])
                side_i = int(dec["intent_side"][d_ptr])
                init_s = float(dec["init_stop"][d_ptr])
                t_long = float(dec["trail_long"][d_ptr])
                t_short = float(dec["trail_short"][d_ptr])
                rsn = str(dec["reason"][d_ptr])
                is_conf = bool(dec["conflict"][d_ptr])

                # Monotonic trailing stop update for existing position (only tightens!)
                if pos_side == 1 and np.isfinite(t_long):
                    if not np.isfinite(pos_active_stop) or t_long > pos_active_stop:
                        pos_active_stop = t_long
                elif pos_side == -1 and np.isfinite(t_short):
                    if not np.isfinite(pos_active_stop) or t_short < pos_active_stop:
                        pos_active_stop = t_short

                # Ceiling eff_ns to the first executable 1m bar open >= eff_ns
                next_min_ns = ((eff_ns + 59_999_999_999) // 60_000_000_000) * 60_000_000_000

                if is_conf:
                    candidates_log.append({
                        "symbol": symbol, "arm": arm, "session": sess,
                        "decision_bar_end": b_end_ts, "side": "BOTH",
                        "init_stop": np.nan, "reason": rsn,
                        "status": "REJECTED", "reject_code": "CONFLICT_BOTH_SIDES",
                        "qty": 0, "entry_price": np.nan, "planned_loss": 0.0,
                    })
                elif side_i != 0:
                    if risk_halted_global:
                        candidates_log.append({
                            "symbol": symbol, "arm": arm, "session": sess,
                            "decision_bar_end": b_end_ts, "side": "LONG" if side_i == 1 else "SHORT",
                            "init_stop": init_s, "reason": rsn,
                            "status": "REJECTED", "reject_code": "RISK_HALTED",
                            "qty": 0, "entry_price": np.nan, "planned_loss": 0.0,
                        })
                    elif eff_ns >= entry_cutoff_ns or next_min_ns >= entry_cutoff_ns:
                        candidates_log.append({
                            "symbol": symbol, "arm": arm, "session": sess,
                            "decision_bar_end": b_end_ts, "side": "LONG" if side_i == 1 else "SHORT",
                            "init_stop": init_s, "reason": rsn,
                            "status": "REJECTED", "reject_code": "EOD_ENTRY_CUTOFF",
                            "qty": 0, "entry_price": np.nan, "planned_loss": 0.0,
                        })
                    elif cfg.enforce_expected_slot and (next_min_ns not in t1_ns_set):
                        candidates_log.append({
                            "symbol": symbol, "arm": arm, "session": sess,
                            "decision_bar_end": b_end_ts, "side": "LONG" if side_i == 1 else "SHORT",
                            "init_stop": init_s, "reason": rsn,
                            "status": "REJECTED", "reject_code": "MISSING_EXEC_1M_BAR",
                            "qty": 0, "entry_price": np.nan, "planned_loss": 0.0,
                        })
                    else:
                        # Queue intent for execution strictly at next_min_ns (if not expired)
                        # If a previous pending intent was somehow unexecuted, mark expired.
                        if pending_intent is not None:
                            candidates_log.append({
                                "symbol": symbol, "arm": arm, "session": sess,
                                "decision_bar_end": pending_intent["bar_end_ts"],
                                "side": "LONG" if pending_intent["side"] == 1 else "SHORT",
                                "init_stop": pending_intent["init_stop"],
                                "reason": pending_intent["reason"],
                                "status": "REJECTED", "reject_code": "SUPERSEDED_OR_EXPIRED",
                                "qty": 0, "entry_price": np.nan, "planned_loss": 0.0,
                            })
                        pending_intent = {
                            "bar_end_ts": b_end_ts,
                            "eff_ns": eff_ns,
                            "expected_ns": next_min_ns,
                            "side": side_i,
                            "init_stop": init_s,
                            "reason": rsn,
                        }
                d_ptr += 1

            # Check if pending_intent expired (missed expected_ns)
            if pending_intent is not None and cfg.enforce_expected_slot and cur_ns > pending_intent["expected_ns"]:
                candidates_log.append({
                    "symbol": symbol, "arm": arm, "session": sess,
                    "decision_bar_end": pending_intent["bar_end_ts"],
                    "side": "LONG" if pending_intent["side"] == 1 else "SHORT",
                    "init_stop": pending_intent["init_stop"],
                    "reason": pending_intent["reason"],
                    "status": "REJECTED", "reject_code": "MISSING_EXEC_1M_BAR",
                    "qty": 0, "entry_price": np.nan, "planned_loss": 0.0,
                })
                pending_intent = None

            # 2. EOD flatten window: cancel pending entries and flatten open position at bar open
            if cur_ns >= flatten_ns:
                if pending_intent is not None:
                    candidates_log.append({
                        "symbol": symbol, "arm": arm, "session": sess,
                        "decision_bar_end": pending_intent["bar_end_ts"],
                        "side": "LONG" if pending_intent["side"] == 1 else "SHORT",
                        "init_stop": pending_intent["init_stop"],
                        "reason": pending_intent["reason"],
                        "status": "REJECTED", "reject_code": "EOD_FLATTEN_CANCEL",
                        "qty": 0, "entry_price": np.nan, "planned_loss": 0.0,
                    })
                    pending_intent = None
                if pos_side != 0:
                    _close_pos(o_m, cur_ts, cur_ns, "EOD_FLATTEN")
                equity_ts.append(cur_ts)
                equity_vals.append(cash)
                equity_sess.append(sess)
                continue

            # 3. Execute pending intent at open of this 1m bar (prior to intrabar stop check)
            entered_this_bar = False
            if pending_intent is not None and (not cfg.enforce_expected_slot or cur_ns == pending_intent["expected_ns"]):
                pi = pending_intent
                pending_intent = None
                tgt_side = pi["side"]
                # If already holding same direction, no pyramiding
                if pos_side == tgt_side:
                    candidates_log.append({
                        "symbol": symbol, "arm": arm, "session": sess,
                        "decision_bar_end": pi["bar_end_ts"],
                        "side": "LONG" if tgt_side == 1 else "SHORT",
                        "init_stop": pi["init_stop"], "reason": pi["reason"],
                        "status": "REJECTED", "reject_code": "ALREADY_SAME_SIDE",
                        "qty": 0, "entry_price": o_m, "planned_loss": 0.0,
                    })
                else:
                    # Reversal: first close old leg, pay exit fee, then re-check risk for new leg
                    if pos_side != 0 and pos_side == -tgt_side:
                        _close_pos(o_m, cur_ts, cur_ns, "REVERSE_EXIT")
                    # Size new leg using fill price o_m (open of executable 1m bar)
                    q, ploss, rej = size_position(o_m, pi["init_stop"], tgt_side, cash, cfg)
                    if q <= 0:
                        candidates_log.append({
                            "symbol": symbol, "arm": arm, "session": sess,
                            "decision_bar_end": pi["bar_end_ts"],
                            "side": "LONG" if tgt_side == 1 else "SHORT",
                            "init_stop": pi["init_stop"], "reason": pi["reason"],
                            "status": "REJECTED", "reject_code": rej,
                            "qty": 0, "entry_price": o_m, "planned_loss": ploss,
                        })
                    else:
                        fee_entry = cfg.cost.one_way_cost(q, o_m)
                        if tgt_side == 1:
                            cash -= q * o_m + fee_entry
                            total_buy_notional += q * o_m
                        else:
                            cash += q * o_m - fee_entry
                            total_sell_notional += q * o_m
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
                        pos_same_bar_entry_stop = False
                        entered_this_bar = True
                        candidates_log.append({
                            "symbol": symbol, "arm": arm, "session": sess,
                            "decision_bar_end": pi["bar_end_ts"],
                            "side": "LONG" if tgt_side == 1 else "SHORT",
                            "init_stop": pi["init_stop"], "reason": pi["reason"],
                            "status": "FILLED", "reject_code": "",
                            "qty": int(q), "entry_price": o_m, "planned_loss": ploss,
                        })

            # 4. Evaluate active stop protection on this 1m bar (NEVER backfilled!)
            if pos_side != 0:
                # Update MFE / MAE conservatively before potential stop check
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
                            # Gap fill strictly clamped inside [l_m, h_m]
                            fill_px = min(o_m, pos_active_stop)
                            if not (l_m - 1e-9 <= fill_px <= h_m + 1e-9):
                                raise AssertionError(f"LONG stop fill {fill_px} outside [{l_m}, {h_m}] at {cur_ts}")
                            # Cap MAE at actual stop fill if stopped out on entry bar or gap
                            _close_pos(fill_px, cur_ts, cur_ns, "STOP", is_same_bar=entered_this_bar)
                        elif pos_side == -1 and h_m >= pos_active_stop:
                            fill_px = max(o_m, pos_active_stop)
                            if not (l_m - 1e-9 <= fill_px <= h_m + 1e-9):
                                raise AssertionError(f"SHORT stop fill {fill_px} outside [{l_m}, {h_m}] at {cur_ts}")
                            _close_pos(fill_px, cur_ts, cur_ns, "STOP", is_same_bar=entered_this_bar)

            # 5. Minute-end mark-to-market equity
            if pos_side != 0:
                est_exit_fee = cfg.cost.one_way_cost(pos_qty, c_m)
                mtm = cash + pos_side * pos_qty * c_m - est_exit_fee
            else:
                mtm = cash
            equity_ts.append(cur_ts)
            equity_vals.append(mtm)
            equity_sess.append(sess)

        # Unexecuted pending intent remaining at end of session
        if pending_intent is not None:
            candidates_log.append({
                "symbol": symbol, "arm": arm, "session": sess,
                "decision_bar_end": pending_intent["bar_end_ts"],
                "side": "LONG" if pending_intent["side"] == 1 else "SHORT",
                "init_stop": pending_intent["init_stop"],
                "reason": pending_intent["reason"],
                "status": "REJECTED", "reject_code": "SESSION_ENDED_NO_FLATTEN_BAR",
                "qty": 0, "entry_price": np.nan, "planned_loss": 0.0,
            })
            pending_intent = None

        # Any trailing decisions in this session after the last 1m bar
        while d_ptr < d_n:
            side_i = int(dec["intent_side"][d_ptr])
            if side_i != 0:
                candidates_log.append({
                    "symbol": symbol, "arm": arm, "session": sess,
                    "decision_bar_end": pd.Timestamp(dec["bar_end"][d_ptr]),
                    "side": "LONG" if side_i == 1 else "SHORT",
                    "init_stop": float(dec["init_stop"][d_ptr]),
                    "reason": str(dec["reason"][d_ptr]),
                    "status": "REJECTED", "reject_code": "EOD_ENTRY_CUTOFF",
                    "qty": 0, "entry_price": np.nan, "planned_loss": 0.0,
                })
            d_ptr += 1

        # S05: Holding position at session end because final 10m bars were missing!
        # NEVER fabricate a fake sell price; mark invalid and halt future new risk!
        if pos_side != 0 or (not has_flatten_bar and session_trades > 0 and pos_side != 0):
            session_invalid = True
            invalid_sessions.append(sess)
            risk_halted_global = True
            close_equity = np.nan
            daily_net = np.nan
        else:
            close_equity = cash
            daily_net = close_equity - open_equity

        daily_log.append({
            "session": sess,
            "symbol": symbol,
            "arm": arm,
            "open_equity": open_equity,
            "close_equity": close_equity,
            "net": daily_net,
            "trades": session_trades,
            "green": (daily_net > 0) if np.isfinite(daily_net) else False,
            "invalid": bool(session_invalid),
            "missing_final_10m": not has_flatten_bar,
        })

    # Verify exact cash conservation whenever flat (no unresolved halt)
    expected_cash = cfg.initial_cash + total_sell_notional - total_buy_notional - total_fees
    cash_conserved = abs(cash - expected_cash) < 1e-6

    df_cand = pd.DataFrame(candidates_log)
    df_trades = pd.DataFrame(trades_log)
    df_eq = pd.DataFrame({"session": equity_sess, "equity": equity_vals}, index=pd.DatetimeIndex(equity_ts, name="timestamp"))
    df_daily = pd.DataFrame(daily_log)
    return SimResult(
        candidates=df_cand,
        trades=df_trades,
        equity_1m=df_eq,
        daily=df_daily,
        cash_end=cash,
        invalid_sessions=invalid_sessions,
        cash_conserved=cash_conserved,
    )
