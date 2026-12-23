"""R4 Route A (R3-H2-clock) Runner: Single 15m-boundary entry control vs R2 B1 3m baseline.

Writes compact summary CSVs into artifacts/TSLA-R4-20261223/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.data import MAX_ALLOWED_DATE, build_data_bundle, load_1m_csv
from research.engine import CostSpec, EngineConfig
from research.evaluation import compute_metrics, moving_block_bootstrap_lower
from research.event_study import FOLD_DEFS, build_fold_specs
from research.features import build_features
from research.r4_h2_clock import run_b1_h2_clock_simulation
from research.strategies import generate_decisions

RUN_ID = "TSLA-R4-20261223"
OUT_DIR = ROOT / "artifacts" / RUN_ID
SEED = 1729

SCENARIOS = [
    ("bps_0", CostSpec(mode="bps", one_way_bps=0.0), 1.0),
    ("legacy_usd_0.35", CostSpec(mode="legacy_usd", one_way_usd=0.35), 1.0),
    ("bps_1.5", CostSpec(mode="bps", one_way_bps=1.5), 1.0),
    ("bps_3", CostSpec(mode="bps", one_way_bps=3.0), 1.0),
    ("bps_6", CostSpec(mode="bps", one_way_bps=6.0), 1.0),
    ("bps_3_delay3m", CostSpec(mode="bps", one_way_bps=3.0), 181.0),
    ("bps_6_delay3m", CostSpec(mode="bps", one_way_bps=6.0), 181.0),
]


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== R4 Route A (R3-H2-clock) Run: {RUN_ID} ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tsla_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "TSLA.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    bundle = build_data_bundle(tsla_raw, symbol="TSLA", feed_label="sip")
    rth_1m = bundle["rth_1m"]
    features = build_features(rth_1m, bars_3m=bundle["bars_3m"], bars_15m=bundle["bars_15m"], bars_60m=bundle["bars_60m"])
    dec_b1 = generate_decisions("B1", features)
    all_sessions = sorted(rth_1m["session"].unique())
    fold_specs = build_fold_specs(all_sessions, embargo_sessions=1, fold_defs=FOLD_DEFS)

    full_quarters = [fs.fold for fs in fold_specs if not fs.is_partial]
    fq_sess = {s for fs in fold_specs if not fs.is_partial for s in fs.score_sessions}
    all_726_sess = {s for fs in fold_specs for s in fs.score_sessions}

    # First verify baseline 3m B1 matches R2 726d exact numbers (within $0.01)
    cfg_3 = EngineConfig(cost=CostSpec(mode="bps", one_way_bps=3.0), processing_delay_sec=1.0)
    b1_gross = b1_fees = b1_net = 0.0
    b1_trades = 0
    for fs in fold_specs:
        r_f = run_b1_h2_clock_simulation(rth_1m, dec_b1, cfg_3, sessions_filter=set(fs.score_sessions), arm="B1_3M", enforce_15m_entry=False)
        assert r_f.cash_conserved
        b1_trades += len(r_f.trades)
        if not r_f.trades.empty:
            b1_gross += float(r_f.trades["gross_pnl"].sum())
            b1_fees += float(r_f.trades["fees"].sum())
            b1_net += float(r_f.trades["net_pnl"].sum())
    print(f"Baseline 3m B1 726d check: trades={b1_trades} gross={b1_gross:+.2f} fees={b1_fees:.2f} net={b1_net:+.2f}", flush=True)
    assert b1_trades == 2295, f"Expected 2295 trades, got {b1_trades}"
    assert abs(b1_gross - 3262.114580) < 0.02
    assert abs(b1_fees - 3916.963386) < 0.02
    assert abs(b1_net - (-654.848807)) < 0.02

    sum_rows = []
    fold_rows = []

    for scen_name, cost_spec, delay_sec in SCENARIOS:
        cfg = EngineConfig(cost=cost_spec, processing_delay_sec=delay_sec)
        for win_name, target_folds in (("11Q_PRIMARY", [f for f in fold_specs if not f.is_partial]), ("726D_ALL", fold_specs)):
            b_daily_list, h_daily_list = [], []
            b_trades_list, h_trades_list = [], []
            b_mdd = h_mdd = 0.0
            for fs in target_folds:
                f_sess = set(fs.score_sessions)
                rb = run_b1_h2_clock_simulation(rth_1m, dec_b1, cfg, sessions_filter=f_sess, arm="B1_3M", enforce_15m_entry=False)
                rh = run_b1_h2_clock_simulation(rth_1m, dec_b1, cfg, sessions_filter=f_sess, arm="B1_H2_15M", enforce_15m_entry=True)
                assert rb.cash_conserved and rh.cash_conserved
                mb = compute_metrics(rb, initial_cash=25000.0, alloc_usd=3000.0, seed=SEED)
                mh = compute_metrics(rh, initial_cash=25000.0, alloc_usd=3000.0, seed=SEED)
                b_mdd = max(b_mdd, mb["max_dd_usd"])
                h_mdd = max(h_mdd, mh["max_dd_usd"])
                b_daily_list.append(rb.daily)
                h_daily_list.append(rh.daily)
                if not rb.trades.empty:
                    b_trades_list.append(rb.trades)
                if not rh.trades.empty:
                    h_trades_list.append(rh.trades)

                if scen_name == "bps_3" and win_name == "726D_ALL":
                    fold_rows.append({
                        "fold": fs.fold, "is_partial": fs.is_partial, "sessions": len(fs.score_sessions),
                        "b1_trades": mb["trades"], "b1_gross": round(mb["gross"], 2), "b1_fees": round(mb["fees"], 2), "b1_net": round(mb["net"], 2),
                        "h2_trades": mh["trades"], "h2_gross": round(mh["gross"], 2), "h2_fees": round(mh["fees"], 2), "h2_net": round(mh["net"], 2),
                        "net_diff": round(mh["net"] - mb["net"], 2),
                        "gross_diff": round(mh["gross"] - mb["gross"], 2),
                        "fee_diff": round(mh["fees"] - mb["fees"], 2),
                    })

            bd = pd.concat(b_daily_list, ignore_index=True).sort_values("session")
            hd = pd.concat(h_daily_list, ignore_index=True).sort_values("session")
            bt = pd.concat(b_trades_list, ignore_index=True) if b_trades_list else pd.DataFrame()
            ht = pd.concat(h_trades_list, ignore_index=True) if h_trades_list else pd.DataFrame()

            bn = bd.loc[~bd["invalid"], "net"].to_numpy(dtype=float)
            hn = hd.loc[~hd["invalid"], "net"].to_numpy(dtype=float)
            diff_d = hn - bn

            b_gr = float(bt["gross_pnl"].sum()) if not bt.empty else 0.0
            b_fe = float(bt["fees"].sum()) if not bt.empty else 0.0
            b_nt = float(bn.sum())
            h_gr = float(ht["gross_pnl"].sum()) if not ht.empty else 0.0
            h_fe = float(ht["fees"].sum()) if not ht.empty else 0.0
            h_nt = float(hn.sum())
            b_turn = float((bt["qty"] * (bt["entry_price"] + bt["exit_price"])).sum()) if not bt.empty else 0.0
            h_turn = float((ht["qty"] * (ht["entry_price"] + ht["exit_price"])).sum()) if not ht.empty else 0.0

            def _daily_dd(arr: np.ndarray) -> float:
                cum = np.cumsum(np.concatenate(([0.0], arr)))
                pk = np.maximum.accumulate(cum)[1:]
                return float(np.max(pk - cum[1:])) if len(arr) else 0.0

            sum_rows.append({
                "window": win_name, "scenario": scen_name, "sessions": int(len(hn)),
                "b1_trades": int(len(bt)), "h2_trades": int(len(ht)),
                "b1_tpd": round(len(bt) / len(bn), 3), "h2_tpd": round(len(ht) / len(hn), 3),
                "h2_empty_days": int((hd["trades"] == 0).sum()),
                "b1_gross": round(b_gr, 2), "b1_fees": round(b_fe, 2), "b1_net": round(b_nt, 2),
                "h2_gross": round(h_gr, 2), "h2_fees": round(h_fe, 2), "h2_net": round(h_nt, 2),
                "gross_diff": round(h_gr - b_gr, 2),
                "fee_diff": round(h_fe - b_fe, 2),
                "net_diff": round(h_nt - b_nt, 2),
                "h2_per_trade_net": round(h_nt / len(ht), 2) if len(ht) else 0.0,
                "b1_per_trade_net": round(b_nt / len(bt), 2) if len(bt) else 0.0,
                "b1_turnover": round(b_turn, 0), "h2_turnover": round(h_turn, 0),
                "h2_breach_2pct": int(ht["breach_2pct"].sum()) if not ht.empty else 0,
                "h2_ex_best_day": round(h_nt - float(np.max(hn)), 2),
                "b1_daily_dd": round(_daily_dd(bn), 2), "h2_daily_dd": round(_daily_dd(hn), 2),
                "b1_max_fold_1m_dd": round(b_mdd, 2), "h2_max_fold_1m_dd": round(h_mdd, 2),
                "h2_abs_lb_b5": round(moving_block_bootstrap_lower(hn, block_len=5, seed=SEED), 3),
                "diff_lb_b5": round(moving_block_bootstrap_lower(diff_d, block_len=5, seed=SEED), 3),
                "diff_lb_b3": round(moving_block_bootstrap_lower(diff_d, block_len=3, seed=SEED), 3),
                "diff_lb_b10": round(moving_block_bootstrap_lower(diff_d, block_len=10, seed=SEED), 3),
            })

    df_sum = pd.DataFrame(sum_rows)
    df_folds = pd.DataFrame(fold_rows)
    df_sum.to_csv(OUT_DIR / "h2_clock_summary.csv", index=False)
    df_folds.to_csv(OUT_DIR / "h2_clock_folds.csv", index=False)
    print("\n--- Route A R3-H2-clock Summary (11Q_PRIMARY) ---")
    print(df_sum.loc[df_sum["window"] == "11Q_PRIMARY", ["scenario", "b1_trades", "h2_trades", "b1_net", "h2_net", "gross_diff", "fee_diff", "net_diff", "h2_abs_lb_b5", "diff_lb_b5", "b1_daily_dd", "h2_daily_dd"]].to_string(index=False), flush=True)
    print(f"\nDONE Route A in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
