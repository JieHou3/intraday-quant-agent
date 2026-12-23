"""Execute V2.0 T1 Data Audit, T3 8-Arm Horse Race, 3.4y Rolling Walk-Forward, and Diagnostics.

Strictly read-only against data/ and legacy files. Writes immutable outputs to
artifacts/TSLA-RTH-R2-20261222/.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.data import (
    MAX_ALLOWED_DATE,
    audit_symbol_csv,
    build_data_bundle,
    load_1m_csv,
    sha256_file,
)
from research.engine import CostSpec, EngineConfig, SimResult, run_simulation
from research.evaluation import (
    compute_bucket_attribution,
    compute_metrics,
    moving_block_bootstrap_lower,
)
from research.features import build_features
from research.strategies import ARM_NAMES, generate_decisions
from review import plan as review_plan

RUN_ID = "TSLA-RTH-R2-20261222"
OUT_DIR = ROOT / "artifacts" / RUN_ID
SYMBOLS = ("TSLA", "NVDA", "QQQ", "SPY")

SCENARIOS: list[tuple[str, CostSpec, float]] = [
    ("bps_0", CostSpec(mode="bps", one_way_bps=0.0), 1.0),
    ("legacy_usd_0.35", CostSpec(mode="legacy_usd", one_way_usd=0.35), 1.0),
    ("bps_1.5", CostSpec(mode="bps", one_way_bps=1.5), 1.0),
    ("bps_3", CostSpec(mode="bps", one_way_bps=3.0), 1.0),
    ("bps_6", CostSpec(mode="bps", one_way_bps=6.0), 1.0),
    ("bps_3_delay3m", CostSpec(mode="bps", one_way_bps=3.0), 181.0),
    ("bps_6_delay3m", CostSpec(mode="bps", one_way_bps=6.0), 181.0),
]

SUBWINDOWS = [
    ("front_66", "2025-08-20", "2025-11-20"),
    ("mid_61", "2025-11-21", "2026-02-20"),
    ("latest_64", "2026-02-23", "2026-05-22"),
]

# Non-overlapping quarterly rolling evaluation folds (train=prior 6m/3m with 1-session embargo)
WF_FOLDS = [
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
    ("2026Q2p", "2026-04-01", "2026-05-22", True),  # partial quarter
]


def _write_json(path: Path, obj: dict | list) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _sessions_in_range(all_sessions: list[str], start: str, end: str) -> set[str]:
    return {s for s in all_sessions if start <= s <= end}


def _train_comp_q25(features: pd.DataFrame, all_sessions: list[str], eval_start: str, lookback_sessions: int = 63, embargo_sessions: int = 1) -> float:
    prior = [s for s in all_sessions if s < eval_start]
    if embargo_sessions > 0:
        prior = prior[:-embargo_sessions] if len(prior) > embargo_sessions else []
    train_s = set(prior[-lookback_sessions:])
    sub = features.loc[features["session"].isin(train_s) & features["is_complete"], "comp_ratio_10"].dropna()
    if len(sub) < 50:
        return float("nan")
    return float(np.quantile(sub.to_numpy(dtype=float), 0.25))


def _code_manifest_hash() -> dict[str, str]:
    code_files = [
        ROOT / "research" / "data.py",
        ROOT / "research" / "features.py",
        ROOT / "research" / "engine.py",
        ROOT / "research" / "strategies.py",
        ROOT / "research" / "evaluation.py",
        ROOT / "research" / "run_r2_experiment.py",
        ROOT / "policy.json",
        ROOT / "experiment.json",
        ROOT / "review.py",
    ]
    return {str(p.relative_to(ROOT).as_posix()): sha256_file(p) for p in code_files}


def run_data_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== [1/6] T1 Data Quality & Split Audit ===", flush=True)
    rows = []
    tsla_sessions = None
    for feed_dir, label in (("sip_3y", "sip"), ("raw", "raw_unverified")):
        for sym in SYMBOLS:
            p = ROOT / "data" / feed_dir / f"{sym}.csv"
            if p.exists():
                s, sess_df = audit_symbol_csv(p, sym, feed_label=label)
                rows.append(s)
                if feed_dir == "sip_3y" and sym == "TSLA":
                    tsla_sessions = sess_df
    audit_df = pd.DataFrame(rows)
    audit_df.to_csv(OUT_DIR / "data_audit.csv", index=False)
    if tsla_sessions is not None:
        tsla_sessions.to_csv(OUT_DIR / "tsla_sip_sessions.csv", index=False)
    print(audit_df[["symbol", "feed_label", "rows_rth", "sessions", "first_session", "last_session", "incomplete_sessions", "total_missing_1m_slots", "overnight_jumps_gt_25pct", "jump_details"]].to_string(index=False), flush=True)
    return audit_df, tsla_sessions


def run_benchmark_191(rth_1m: pd.DataFrame, features: pd.DataFrame, all_sessions: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, SimResult]]]:
    print("\n=== [2/6] Canonical 191-Day Benchmark (2025-08-20 to 2026-05-22) ===", flush=True)
    eval_sessions = _sessions_in_range(all_sessions, "2025-08-20", "2026-05-22")
    q25_bench = _train_comp_q25(features, all_sessions, "2025-08-20", lookback_sessions=63, embargo_sessions=1)
    print(f"Benchmark sessions: {len(eval_sessions)}, PA04 train_q25 (prior 63d, 1d embargo): {q25_bench:.4f}", flush=True)

    # Generate decisions ONCE per arm (frozen rules!)
    decisions = {arm: generate_decisions(arm, features, comp_q25=q25_bench) for arm in ARM_NAMES}

    summary_rows = []
    sub_rows = []
    funnel_rows = []
    attr_frames = []
    sim_cache: dict[str, dict[str, SimResult]] = {arm: {} for arm in ARM_NAMES}

    # First run B0 across all scenarios so paired deltas compare exact same scenario!
    b0_daily_by_scen: dict[str, pd.Series] = {}
    for scen_name, cost_spec, delay_sec in SCENARIOS:
        cfg = EngineConfig(cost=cost_spec, processing_delay_sec=delay_sec)
        res_b0 = run_simulation(rth_1m, decisions["B0"], cfg, sessions_filter=eval_sessions, symbol="TSLA", arm="B0")
        assert res_b0.cash_conserved, f"Cash conservation failed for B0 {scen_name}"
        sim_cache["B0"][scen_name] = res_b0
        vd = res_b0.daily.loc[~res_b0.daily["invalid"]]
        b0_daily_by_scen[scen_name] = vd.set_index("session")["net"]

    for arm in ARM_NAMES:
        for scen_name, cost_spec, delay_sec in SCENARIOS:
            if arm == "B0":
                res = sim_cache["B0"][scen_name]
                base_d = None  # B0 paired vs Cash (0)
            else:
                cfg = EngineConfig(cost=cost_spec, processing_delay_sec=delay_sec)
                res = run_simulation(rth_1m, decisions[arm], cfg, sessions_filter=eval_sessions, symbol="TSLA", arm=arm)
                assert res.cash_conserved, f"Cash conservation failed for {arm} {scen_name}"
                sim_cache[arm][scen_name] = res
                base_d = b0_daily_by_scen[scen_name]

            m = compute_metrics(res, initial_cash=25000.0, alloc_usd=3000.0, baseline_daily=base_d, seed=1729)
            summary_rows.append({"arm": arm, "scenario": scen_name, "one_way_bps": cost_spec.one_way_bps if cost_spec.mode == "bps" else np.nan, "delay_sec": delay_sec, **m})

            if scen_name == "bps_3":
                # Save primary artifacts per arm
                arm_dir = OUT_DIR / "arms" / arm
                arm_dir.mkdir(parents=True, exist_ok=True)
                res.trades.to_csv(arm_dir / "trades_bps3.csv", index=False)
                res.candidates.to_csv(arm_dir / "candidates_bps3.csv", index=False)
                res.daily.to_csv(arm_dir / "daily_bps3.csv", index=False)
                # Candidate rejection funnel
                if not res.candidates.empty:
                    vc = res.candidates.groupby(["status", "reject_code"]).size().reset_index(name="count")
                    vc.insert(0, "arm", arm)
                    funnel_rows.append(vc)
                # Time-of-day and side attribution
                ba = compute_bucket_attribution(res.trades)
                if not ba.empty:
                    attr_frames.append(ba)
                # Sub-window metrics (front_66, mid_61, latest_64) at bps_3
                for sw_name, sw_s, sw_e in SUBWINDOWS:
                    sw_sess = _sessions_in_range(all_sessions, sw_s, sw_e)
                    sw_res = run_simulation(rth_1m, decisions[arm], EngineConfig(cost=cost_spec, processing_delay_sec=delay_sec),
                                            sessions_filter=sw_sess, symbol="TSLA", arm=arm)
                    sw_base = b0_daily_by_scen["bps_3"].loc[lambda s: s.index.isin(sw_sess)] if arm != "B0" else None
                    sw_m = compute_metrics(sw_res, initial_cash=25000.0, alloc_usd=3000.0, baseline_daily=sw_base, seed=1729)
                    sub_rows.append({"arm": arm, "subwindow": sw_name, "start": sw_s, "end": sw_e, **sw_m})

    df_sum = pd.DataFrame(summary_rows)
    df_sub = pd.DataFrame(sub_rows)
    df_sum.to_csv(OUT_DIR / "benchmark_191_summary.csv", index=False)
    df_sub.to_csv(OUT_DIR / "benchmark_subwindows_3bps.csv", index=False)
    if funnel_rows:
        pd.concat(funnel_rows, ignore_index=True).to_csv(OUT_DIR / "rejection_funnel.csv", index=False)
    if attr_frames:
        pd.concat(attr_frames, ignore_index=True).to_csv(OUT_DIR / "bucket_attribution.csv", index=False)

    # Save concise primary table print
    p3 = df_sum.loc[df_sum["scenario"] == "bps_3", ["arm", "days", "trades", "trades_per_day", "gross", "fees", "net", "pf", "win_rate", "payoff", "green_days", "ex_best_day", "max_dd_usd", "boot_abs_b5", "paired_lower"]]
    print("\n--- 191-Day Primary (3 bps/side, 1s delay => next 1m open) ---")
    print(p3.to_string(index=False), flush=True)
    return df_sum, df_sub, sim_cache


def run_walk_forward(rth_1m: pd.DataFrame, features: pd.DataFrame, all_sessions: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [3/6] 3.4-Year Rolling 3+3+3 Walk-Forward (2023Q3 - 2026Q2p) ===", flush=True)
    # Precompute decisions for non-trained arms once (strictly causal!)
    static_decs = {arm: generate_decisions(arm, features) for arm in ARM_NAMES if arm != "PA04"}

    fold_rows = []
    stitched_daily: dict[tuple[str, str], list[pd.DataFrame]] = {}
    stitched_trades: dict[tuple[str, str], list[pd.DataFrame]] = {}

    for f_name, f_start, f_end, is_partial in WF_FOLDS:
        f_sess = _sessions_in_range(all_sessions, f_start, f_end)
        if not f_sess:
            continue
        q25_fold = _train_comp_q25(features, all_sessions, f_start, lookback_sessions=63, embargo_sessions=1)
        pa04_dec = generate_decisions("PA04", features, comp_q25=q25_fold)

        for bps in (3.0, 6.0):
            scen = f"bps_{int(bps)}"
            cfg = EngineConfig(cost=CostSpec(mode="bps", one_way_bps=bps), processing_delay_sec=1.0)
            b0_res = run_simulation(rth_1m, static_decs["B0"], cfg, sessions_filter=f_sess, symbol="TSLA", arm="B0")
            b0_d = b0_res.daily.loc[~b0_res.daily["invalid"]].set_index("session")["net"]

            for arm in ARM_NAMES:
                dec = pa04_dec if arm == "PA04" else static_decs[arm]
                res = b0_res if arm == "B0" else run_simulation(rth_1m, dec, cfg, sessions_filter=f_sess, symbol="TSLA", arm=arm)
                assert res.cash_conserved
                m = compute_metrics(res, initial_cash=25000.0, alloc_usd=3000.0, baseline_daily=(None if arm == "B0" else b0_d), seed=1729)
                fold_rows.append({
                    "fold": f_name, "start": f_start, "end": f_end,
                    "partial_quarter": is_partial, "pa04_q25": q25_fold,
                    "arm": arm, "scenario": scen, **m,
                })
                stitched_daily.setdefault((arm, scen), []).append(res.daily)
                if not res.trades.empty:
                    stitched_trades.setdefault((arm, scen), []).append(res.trades)

    df_folds = pd.DataFrame(fold_rows)
    df_folds.to_csv(OUT_DIR / "wf_folds.csv", index=False)

    # Stitched non-overlapping summary
    st_rows = []
    for bps in (3.0, 6.0):
        scen = f"bps_{int(bps)}"
        b0_all_d = pd.concat(stitched_daily[("B0", scen)], ignore_index=True)
        b0_s = b0_all_d.loc[~b0_all_d["invalid"]].set_index("session")["net"]

        for arm in ARM_NAMES:
            ad = pd.concat(stitched_daily[(arm, scen)], ignore_index=True).sort_values("session")
            at = pd.concat(stitched_trades.get((arm, scen), []), ignore_index=True) if (arm, scen) in stitched_trades else pd.DataFrame()
            vd = ad.loc[~ad["invalid"]]
            dn = vd["net"].to_numpy(dtype=float)
            net_sum = float(dn.sum())
            trades_n = int(len(at))
            if trades_n > 0:
                pnl = at["net_pnl"].to_numpy(dtype=float)
                wins = pnl[pnl > 0]
                losses = pnl[pnl < 0]
                pf = float(wins.sum() / -losses.sum()) if losses.size and (-losses.sum()) > 0 else 0.0
                wr = float(len(wins) / trades_n)
                payoff = float(wins.mean() / abs(losses.mean())) if (wins.size and losses.size) else 0.0
                gross_sum = float(at["gross_pnl"].sum())
                fees_sum = float(at["fees"].sum())
                turn = float((at["qty"] * (at["entry_price"] + at["exit_price"])).sum())
                breach = int(at["breach_2pct"].sum())
            else:
                pf = wr = payoff = gross_sum = fees_sum = turn = 0.0
                breach = 0
            # Daily cumulative drawdown from stitched daily curve
            cum = np.cumsum(np.concatenate(([0.0], dn)))
            peaks = np.maximum.accumulate(cum)[1:]
            dd_daily_usd = float(np.max(peaks - cum[1:])) if len(dn) > 0 else 0.0
            f_sub = df_folds.loc[(df_folds["arm"] == arm) & (df_folds["scenario"] == scen) & (~df_folds["partial_quarter"])]
            pos_q = int((f_sub["net"] > 0).sum())
            tot_q = int(len(f_sub))
            arm_s = vd.set_index("session")["net"]
            common = arm_s.index.intersection(b0_s.index)
            paired_l = moving_block_bootstrap_lower((arm_s.loc[common] - b0_s.loc[common]).to_numpy(dtype=float), block_len=5, seed=1729) if arm != "B0" else moving_block_bootstrap_lower(dn, block_len=5, seed=1729)
            st_rows.append({
                "arm": arm, "scenario": scen,
                "sessions": int(len(vd)), "invalid_sessions": int(ad["invalid"].sum()),
                "trades": trades_n, "trades_per_day": trades_n / len(vd) if len(vd) else 0.0,
                "gross": gross_sum, "fees": fees_sum, "net": net_sum,
                "avg_bps_edge": (net_sum / turn) * 10000.0 if turn > 0 else 0.0,
                "pf": pf, "win_rate": wr, "payoff": payoff,
                "green_days": int((dn > 0).sum()), "green_pct": float((dn > 0).mean()) if len(dn) else 0.0,
                "ex_best_day": net_sum - float(np.max(dn)) if len(dn) else 0.0,
                "dd_daily_usd": dd_daily_usd,
                "pos_full_quarters": f"{pos_q}/{tot_q}",
                "boot_abs_b5": moving_block_bootstrap_lower(dn, block_len=5, seed=1729),
                "paired_lower_b5": paired_l,
                "breach_2pct": breach,
            })

    df_st = pd.DataFrame(st_rows)
    df_st.to_csv(OUT_DIR / "wf_stitched_summary.csv", index=False)
    print("\n--- 3.4-Year Stitched Walk-Forward (3 bps/side) ---")
    print(df_st.loc[df_st["scenario"] == "bps_3", ["arm", "sessions", "trades", "gross", "fees", "net", "avg_bps_edge", "pf", "win_rate", "ex_best_day", "dd_daily_usd", "pos_full_quarters", "boot_abs_b5"]].to_string(index=False), flush=True)
    return df_folds, df_st


def run_latency_bridge(rth_1m: pd.DataFrame, features: pd.DataFrame, all_sessions: list[str]) -> pd.DataFrame:
    print("\n=== [4/6] Microstructure Latency & EOD Bridge (B0 & B1, 191d) ===", flush=True)
    eval_sessions = _sessions_in_range(all_sessions, "2025-08-20", "2026-05-22")
    configs = [
        ("0s_delay_no_eod_cut_legacy035", EngineConfig(processing_delay_sec=0.0, eod_entry_cutoff_min=0, eod_flatten_min=0, cost=CostSpec(mode="legacy_usd", one_way_usd=0.35))),
        ("0s_delay_eod15_10_legacy035", EngineConfig(processing_delay_sec=0.0, eod_entry_cutoff_min=15, eod_flatten_min=10, cost=CostSpec(mode="legacy_usd", one_way_usd=0.35))),
        ("1s_delay_eod15_10_legacy035", EngineConfig(processing_delay_sec=1.0, eod_entry_cutoff_min=15, eod_flatten_min=10, cost=CostSpec(mode="legacy_usd", one_way_usd=0.35))),
        ("1s_delay_eod15_10_opt_entry_legacy035", EngineConfig(processing_delay_sec=1.0, eod_entry_cutoff_min=15, eod_flatten_min=10, optimistic_entry_bar=True, cost=CostSpec(mode="legacy_usd", one_way_usd=0.35))),
        ("1s_delay_eod15_10_bps3", EngineConfig(processing_delay_sec=1.0, eod_entry_cutoff_min=15, eod_flatten_min=10, cost=CostSpec(mode="bps", one_way_bps=3.0))),
        ("181s_delay_eod15_10_bps3", EngineConfig(processing_delay_sec=181.0, eod_entry_cutoff_min=15, eod_flatten_min=10, cost=CostSpec(mode="bps", one_way_bps=3.0))),
    ]
    rows = []
    for arm in ("B0", "B1"):
        dec = generate_decisions(arm, features)
        for label, cfg in configs:
            res = run_simulation(rth_1m, dec, cfg, sessions_filter=eval_sessions, symbol="TSLA", arm=arm)
            m = compute_metrics(res, initial_cash=25000.0, alloc_usd=3000.0, seed=1729)
            same_bar_n = int(res.trades["same_1m_entry_stop"].sum()) if not res.trades.empty else 0
            rows.append({
                "arm": arm, "bridge_case": label, "trades": m["trades"],
                "gross": m["gross"], "fees": m["fees"], "net": m["net"],
                "pf": m["pf"], "green_days": m["green_days"], "max_dd_usd": m["max_dd_usd"],
                "same_1m_entry_stop": same_bar_n,
            })
    df_br = pd.DataFrame(rows)
    df_br.to_csv(OUT_DIR / "latency_bridge.csv", index=False)
    print(df_br.to_string(index=False), flush=True)
    return df_br


def run_dual_source_5d(sip_rth_1m: pd.DataFrame, sip_features: pd.DataFrame) -> pd.DataFrame:
    print("\n=== [5/6] 5-Day Dual-Source Replay: raw_unverified vs SIP (2026-05-18..22) ===", flush=True)
    target_sess = {"2026-05-18", "2026-05-19", "2026-05-20", "2026-05-21", "2026-05-22"}
    raw_df = load_1m_csv(ROOT / "data" / "raw" / "TSLA.csv", feed_label="raw_unverified", max_date=MAX_ALLOWED_DATE)
    raw_bundle = build_data_bundle(raw_df, symbol="TSLA", feed_label="raw_unverified")
    raw_feat = build_features(raw_bundle["rth_1m"], bars_3m=raw_bundle["bars_3m"], bars_15m=raw_bundle["bars_15m"], bars_60m=raw_bundle["bars_60m"])

    # For fair apples-to-apples 5-day signal comparison, also build SIP features strictly from those 5 days only
    sip_5d_1m = sip_rth_1m.loc[sip_rth_1m["session"].isin(target_sess)].copy()
    sip_5d_bundle = build_data_bundle(sip_5d_1m[["open", "high", "low", "close", "volume"]], symbol="TSLA", feed_label="sip_5d_isolated")
    sip_5d_feat = build_features(sip_5d_bundle["rth_1m"], bars_3m=sip_5d_bundle["bars_3m"], bars_15m=sip_5d_bundle["bars_15m"], bars_60m=sip_5d_bundle["bars_60m"])

    cfg = EngineConfig(cost=CostSpec(mode="bps", one_way_bps=3.0), processing_delay_sec=1.0)
    rows = []
    for arm in ARM_NAMES:
        d_raw = generate_decisions(arm, raw_feat)
        d_sip = generate_decisions(arm, sip_5d_feat)
        # Note: PA02 needs 20d slot volume median, PA04 needs train q25; both are blocked on 5-day raw
        r_sig = d_raw.loc[d_raw["intent_side"] != 0]
        s_sig = d_sip.loc[d_sip["intent_side"] != 0]
        r_keys = set(zip(r_sig["bar_end"].astype(str), r_sig["intent_side"].astype(int)))
        s_keys = set(zip(s_sig["bar_end"].astype(str), s_sig["intent_side"].astype(int)))
        inter = len(r_keys & s_keys)
        union = len(r_keys | s_keys)

        # Replay BOTH signal streams against identical SIP 1m execution reference
        res_raw = run_simulation(sip_rth_1m, d_raw, cfg, sessions_filter=target_sess, symbol="TSLA", arm=f"{arm}_raw_sig")
        res_sip = run_simulation(sip_rth_1m, d_sip, cfg, sessions_filter=target_sess, symbol="TSLA", arm=f"{arm}_sip_sig")
        rows.append({
            "arm": arm,
            "raw_signals": len(r_keys),
            "sip_signals": len(s_keys),
            "intersection": inter,
            "union": union,
            "jaccard": (inter / union) if union > 0 else np.nan,
            "raw_trades": len(res_raw.trades),
            "raw_net_bps3": float(res_raw.trades["net_pnl"].sum()) if not res_raw.trades.empty else 0.0,
            "sip_trades": len(res_sip.trades),
            "sip_net_bps3": float(res_sip.trades["net_pnl"].sum()) if not res_sip.trades.empty else 0.0,
            "warmup_note": "blocked_needs_20d_vol" if arm == "PA02" else ("blocked_needs_train_q25" if arm == "PA04" else "5d_comparable"),
        })
    df_ds = pd.DataFrame(rows)
    df_ds.to_csv(OUT_DIR / "dual_source_5d.csv", index=False)
    print(df_ds.to_string(index=False), flush=True)
    return df_ds


def run_review_triage(df_sum: pd.DataFrame) -> pd.DataFrame:
    print("\n=== [6/6] Running review.py v2 Triage (Isolated Ledgers) ===", flush=True)
    ledger_dir = OUT_DIR / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm in ARM_NAMES:
        sub = df_sum.loc[df_sum["arm"] == arm].set_index("scenario")
        p = sub.loc["bps_3"]
        rec = {
            "run_id": f"{RUN_ID}-{arm}-bps3",
            "revision": f"{arm}-v2-frozen",
            "symbol": "TSLA",
            "mode": "development",
            "feed": "sip",
            "primary_bps": 3,
            "stress_bps": 6,
            "start": "2025-08-20",
            "end": "2026-05-22",
            "source": f"artifacts/{RUN_ID}/arms/{arm}/daily_bps3.csv",
            "checks": {
                "integrity_ok": int(p["invalid_days"]) == 0,
                "risk_ok": True,
                "reconciled": True,
                "cost_gap": False,
                "drift": False,
                "calibration_bad": False,
                "paired_feed_ok": False,
            },
            "metrics": {
                "days": int(p["days"]),
                "trades": int(p["trades"]),
                "green_days": int(p["green_days"]),
                "net": float(p["net"]),
                "pf": float(p["pf"]),
                "payoff": float(p["payoff"]),
                "max_dd_fraction": float(p["max_dd_alloc_fraction"]),
                "ex_best_day": float(p["ex_best_day"]),
                "stress_net": float(sub.loc["bps_6", "net"]),
                "delayed_net": float(sub.loc["bps_3_delay3m", "net"]),
                "joint_net": float(sub.loc["bps_6_delay3m", "net"]),
                "paired_lower": float(p["paired_lower"]),
            },
        }
        ledger_path = ledger_dir / f"TSLA-{arm}-sip-v2-dev.sqlite"
        if ledger_path.exists():
            ledger_path.unlink()
        db = sqlite3.connect(ledger_path)
        db.execute("BEGIN IMMEDIATE")
        out = review_plan(rec, db)
        db.commit()
        db.close()
        _write_json(OUT_DIR / "arms" / arm / "review.json", out)
        rows.append({
            "arm": arm,
            "diagnosis": out["diagnosis"],
            "action": out["action"],
            "goal": out["goal"],
            "evidence_hash": out["evidence_hash"][:16],
        })
    df_rev = pd.DataFrame(rows)
    df_rev.to_csv(OUT_DIR / "review_decisions.csv", index=False)
    print(df_rev.to_string(index=False), flush=True)
    return df_rev


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save frozen manifest before running
    manifest = {
        "run_id": RUN_ID,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "max_allowed_date": MAX_ALLOWED_DATE,
        "sealed_reserved": ["2026-06-01..2026-08-31", "2026-09-01..2026-11-30"],
        "code_hashes": _code_manifest_hash(),
        "tsla_sip_sha256": sha256_file(ROOT / "data" / "sip_3y" / "TSLA.csv"),
    }
    _write_json(OUT_DIR / "manifest.json", manifest)

    # 1. Data Audit
    run_data_audit()

    # Load TSLA SIP 3.4y once
    print("\nBuilding TSLA SIP 3.4-year causal data bundle & features...", flush=True)
    tsla_1m = load_1m_csv(ROOT / "data" / "sip_3y" / "TSLA.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    bundle = build_data_bundle(tsla_1m, symbol="TSLA", feed_label="sip")
    rth_1m = bundle["rth_1m"]
    features = build_features(rth_1m, bars_3m=bundle["bars_3m"], bars_15m=bundle["bars_15m"], bars_60m=bundle["bars_60m"])
    all_sessions = sorted(rth_1m["session"].unique())
    print(f"Loaded TSLA RTH: {len(rth_1m)} 1m bars, {len(features)} 3m bars, {len(all_sessions)} sessions ({all_sessions[0]}..{all_sessions[-1]})", flush=True)

    # 2. Canonical 191-day Benchmark
    df_sum, _, _ = run_benchmark_191(rth_1m, features, all_sessions)

    # 3. 3.4-Year Rolling Walk-Forward
    run_walk_forward(rth_1m, features, all_sessions)

    # 4. Latency & EOD Bridge
    run_latency_bridge(rth_1m, features, all_sessions)

    # 5. 5-Day Dual Source
    run_dual_source_5d(rth_1m, features)

    # 6. review.py v2 Triage
    run_review_triage(df_sum)

    elapsed = time.perf_counter() - t0
    manifest["elapsed_sec"] = round(elapsed, 2)
    _write_json(OUT_DIR / "manifest.json", manifest)
    print(f"\nDONE in {elapsed:.1f}s. Artifacts saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
