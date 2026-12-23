"""R4 Q0: Audit 002 recomputations, record raw+canonical hashes, and freeze R4 prereg.json.

Strictly read-only against R2 and R3-P0 artifacts and data/sip_3y/.
Writes immutable outputs into artifacts/TSLA-R4-20261223/.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.data import MAX_ALLOWED_DATE, build_data_bundle, load_1m_csv, sha256_file
from research.event_study import (
    FOLD_DEFS,
    HORIZONS,
    PRIMARY_ARMS,
    build_base_bar_context,
    build_fold_specs,
    build_opportunity_table,
)
from research.matching import (
    compute_matches_hash,
    fit_fold_standardizers,
    match_events_for_arm_horizon,
)

RUN_ID = "TSLA-R4-20261223"
PARENT_R3_ID = "TSLA-R3-P0-20261222"
OUT_DIR = ROOT / "artifacts" / RUN_ID
R3_DIR = ROOT / "artifacts" / PARENT_R3_ID


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _verify_inputs_and_exposure() -> dict[str, Any]:
    inp_df = pd.read_csv(ROOT / "audit" / "research_v2" / "inputs.csv")
    verified: dict[str, str] = {}
    mismatches: list[str] = []
    for row in inp_df.itertuples(index=False):
        p = ROOT / str(row.path)
        if not p.exists():
            mismatches.append(f"MISSING:{row.path}")
            continue
        actual = sha256_file(p)
        verified[str(row.path)] = actual
        if actual != str(row.sha256):
            mismatches.append(f"HASH_MISMATCH:{row.path}")
    if mismatches:
        raise RuntimeError(f"Input verification failed: {mismatches}")

    # Confirm 0 RTH rows after MAX_ALLOWED_DATE for TSLA, QQQ, SPY, NVDA in data/sip_3y
    after_cutoff: dict[str, int] = {}
    for sym in ("TSLA", "QQQ", "SPY", "NVDA"):
        df_all = load_1m_csv(ROOT / "data" / "sip_3y" / f"{sym}.csv", feed_label="sip", max_date=None)
        et_dates = df_all.index.tz_convert("America/New_York").strftime("%Y-%m-%d")
        n_after = int((et_dates > MAX_ALLOWED_DATE).sum())
        after_cutoff[sym] = n_after
        if n_after > 0:
            raise RuntimeError(f"Exposed file {sym}.csv contains {n_after} rows after {MAX_ALLOWED_DATE}")

    return {
        "inputs_csv_verified_count": len(verified),
        "sip_3y_hashes": {k: v for k, v in verified.items() if k.startswith("data/sip_3y/")},
        "rows_after_cutoff": after_cutoff,
        "max_allowed_date": MAX_ALLOWED_DATE,
    }


def _recompute_r3_p0_checks() -> dict[str, Any]:
    """Execute all 5 read-only recomputations specified in discussion/002_CHATGPT_TO_GEMINI.md."""
    prereg_path = R3_DIR / "prereg.json"
    matches_path = R3_DIR / "matches.csv"
    prereg_obj = json.loads(prereg_path.read_text(encoding="utf-8"))
    matches_df = pd.read_csv(matches_path)
    labels_df = pd.read_csv(R3_DIR / "labels.csv")
    events_df = pd.read_csv(R3_DIR / "events.csv")
    early_df = pd.read_csv(R3_DIR / "early_exit_diagnostics.csv")

    hashes = {
        "r3_prereg_raw_byte_sha256": sha256_file(prereg_path),
        "r3_prereg_canonical_sha256": _canonical_json_sha256(prereg_obj),
        "r3_matches_raw_byte_sha256": sha256_file(matches_path),
        "r3_matches_canonical_sha256": compute_matches_hash(matches_df),
    }

    # Load TSLA & QQQ raw 1m RTH
    tsla_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "TSLA.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    qqq_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "QQQ.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    tsla_rth = build_data_bundle(tsla_raw, symbol="TSLA", feed_label="sip")["rth_1m"]
    qqq_rth = build_data_bundle(qqq_raw, symbol="QQQ", feed_label="sip")["rth_1m"]

    # Fast price lookup: (session, slot_1m) -> (open, close)
    px_lookup: dict[tuple[str, int], tuple[float, float]] = {}
    for s_val, sl1, o_v, c_v in zip(tsla_rth["session"], tsla_rth["slot_1m"], tsla_rth["open"], tsla_rth["close"]):
        px_lookup[(str(s_val), int(sl1))] = (float(o_v), float(c_v))

    def _raw_ret60_bps(sess: str, slot3m: int, direction: int) -> float:
        # 09:34 ET is slot_1m = 4; + 3*slot3m
        m0 = 4 + 3 * int(slot3m)
        m1 = m0 + 59
        p0 = px_lookup[(sess, m0)][0]
        c1 = px_lookup[(sess, m1)][1]
        return 10000.0 * float(direction) * (c1 / p0 - 1.0)

    # Recomp 1a: max abs diff vs labels.csv y_60
    fq_lab = labels_df.loc[(~labels_df["is_partial_fold"]) & (labels_df["label_status_60"] == "complete")].copy()
    raw_y = np.array([_raw_ret60_bps(str(s), int(k), int(d)) for s, k, d in zip(fq_lab["session"], fq_lab["slot_idx"], fq_lab["intent_side"])], dtype=float)
    max_abs_y60_diff_bps = float(np.max(np.abs(raw_y - fq_lab["y_60"].to_numpy(dtype=float))))

    # Recomp 1b: C2 vs C2_U fixed event_id intersection
    m60 = matches_df.loc[(matches_df["h"] == 60) & (~matches_df["is_partial_fold"]) & (matches_df["matched"])].copy()
    inter_results: dict[str, Any] = {}
    pa02_extra_events: list[dict[str, Any]] = []
    for arm in PRIMARY_ARMS:
        sub_c2 = m60.loc[(m60["arm"] == arm) & (m60["control_group"] == "C2")].copy()
        sub_c2u = m60.loc[(m60["arm"] == arm) & (m60["control_group"] == "C2_U")].copy()

        # Verify 3 distinct dates & weight 1/3 each
        for grp_name, gdf in (("C2", sub_c2), ("C2_U", sub_c2u)):
            grp_chk = gdf.groupby("event_id").agg(
                n_rows=("ctrl_session", "count"),
                n_uniq_days=("ctrl_session", "nunique"),
                w_sum=("ctrl_weight", "sum"),
            )
            assert (grp_chk["n_rows"] == 3).all(), f"{arm} {grp_name}: not all 3 controls"
            assert (grp_chk["n_uniq_days"] == 3).all(), f"{arm} {grp_name}: duplicate control dates"
            assert np.allclose(grp_chk["w_sum"], 1.0, atol=1e-9), f"{arm} {grp_name}: weight sum != 1"

        def _pair_df(gdf: pd.DataFrame) -> pd.DataFrame:
            ev_y = np.array([_raw_ret60_bps(str(s), int(k), int(d)) for s, k, d in zip(gdf["session"], gdf["slot_idx"], gdf["direction"])], dtype=float)
            ct_y = np.array([_raw_ret60_bps(str(s), int(k), int(d)) for s, k, d in zip(gdf["ctrl_session"], gdf["ctrl_slot_idx"], gdf["direction"])], dtype=float)
            tmp = gdf[["event_id", "session", "direction"]].copy()
            tmp["ev_y"] = ev_y
            tmp["w_ct_y"] = gdf["ctrl_weight"].to_numpy(dtype=float) * ct_y
            agg = tmp.groupby("event_id", as_index=False).agg(session=("session", "first"), direction=("direction", "first"), ev_y=("ev_y", "first"), ct_y=("w_ct_y", "sum"))
            agg["d_y"] = agg["ev_y"] - agg["ct_y"]
            return agg

        p_c2 = _pair_df(sub_c2)
        p_c2u = _pair_df(sub_c2u)
        common_ids = sorted(set(p_c2["event_id"]) & set(p_c2u["event_id"]))
        pc2_i = p_c2.loc[p_c2["event_id"].isin(common_ids)]
        pc2u_i = p_c2u.loc[p_c2u["event_id"].isin(common_ids)]

        c2_full_d = float(p_c2.groupby("session")["d_y"].mean().mean())
        c2u_full_d = float(p_c2u.groupby("session")["d_y"].mean().mean())
        c2_int_d = float(pc2_i.groupby("session")["d_y"].mean().mean())
        c2u_int_d = float(pc2u_i.groupby("session")["d_y"].mean().mean())
        inter_results[arm] = {
            "n_c2": int(len(p_c2)),
            "n_c2u": int(len(p_c2u)),
            "n_common": int(len(common_ids)),
            "c2_full_delta": round(c2_full_d, 4),
            "c2u_full_delta": round(c2u_full_d, 4),
            "c2_inter_delta": round(c2_int_d, 4),
            "c2u_inter_delta": round(c2u_int_d, 4),
            "shift_control_def": round(c2u_int_d - c2_int_d, 4),
            "shift_sample_expansion": round(c2u_full_d - c2u_int_d, 4),
        }
        if arm == "PA02":
            extra_ids = sorted(set(p_c2u["event_id"]) - set(p_c2["event_id"]))
            for eid in extra_ids:
                rr = p_c2u.loc[p_c2u["event_id"] == eid].iloc[0]
                n_ev_day = int((p_c2u["session"] == rr["session"]).sum())
                pa02_extra_events.append({
                    "event_id": str(eid),
                    "session": str(rr["session"]),
                    "direction": int(rr["direction"]),
                    "ev_y60": round(float(rr["ev_y"]), 4),
                    "ct_y60": round(float(rr["ct_y"]), 4),
                    "d_y": round(float(rr["d_y"]), 4),
                    "n_events_on_day_in_c2u": n_ev_day,
                    "day_weight_note": f"1/{p_c2u['session'].nunique()} (only {n_ev_day} event(s) on day)" if n_ev_day == 1 else f"shared across {n_ev_day} events on day",
                })

    # Recomp 2: B1 120m subsets (keep_60m_h120 & keep_120m_h120) + 347 MISSING_EVENT_CONTEXT breakdown
    b1_lab = labels_df.loc[(labels_df["arm"] == "B1") & (~labels_df["is_partial_fold"])].copy()
    m120_b1_ids = set(matches_df.loc[(matches_df["arm"] == "B1") & (matches_df["h"] == 120) & (matches_df["control_group"] == "C2") & (~matches_df["is_partial_fold"]) & (matches_df["matched"]), "event_id"].unique())
    b1_k60_h120 = b1_lab.loc[b1_lab["keep_60m_h120"] & (b1_lab["label_status_120"] == "complete")].copy()
    b1_k120_h120 = b1_lab.loc[b1_lab["keep_120m_h120"] & (b1_lab["label_status_120"] == "complete")].copy()

    def _subset_120_stats(df_in: pd.DataFrame) -> dict[str, Any]:
        g = df_in.groupby("session")[["y_120", "y_net_120_bps3p0", "y_net_120_bps6p0"]].mean()
        return {
            "n_events": int(len(df_in)),
            "n_days": int(len(g)),
            "gross_bps": round(float(g["y_120"].mean()), 4),
            "net3_bps": round(float(g["y_net_120_bps3p0"].mean()), 4),
            "net6_bps": round(float(g["y_net_120_bps6p0"].mean()), 4),
        }

    b1_120_recomp = {
        "k60_h120_c2_matched": _subset_120_stats(b1_k60_h120.loc[b1_k60_h120["event_id"].isin(m120_b1_ids)]),
        "k60_h120_unmatched": _subset_120_stats(b1_k60_h120.loc[~b1_k60_h120["event_id"].isin(m120_b1_ids)]),
        "k60_h120_all": _subset_120_stats(b1_k60_h120),
        "k120_h120_all": _subset_120_stats(b1_k120_h120),
    }

    # Inspect B1 347 MISSING_EVENT_CONTEXT breakdown
    b1_ev_fq = events_df.loc[(events_df["arm"] == "B1") & (~events_df["is_partial_fold"]) & (events_df["keep_60m"])].copy()
    miss_ctx = b1_ev_fq.loc[~b1_ev_fq["context_ready"]].copy()
    missing_ctx_breakdown = {
        "total": int(len(miss_ctx)),
        "slot_lt_29": int((miss_ctx["slot_idx"] < 29).sum()),
        "slot_ge_29": int((miss_ctx["slot_idx"] >= 29).sum()),
        "slot_eq_0": int((miss_ctx["slot_idx"] == 0).sum()),
        "nan_raw_tsla_ret15": int(miss_ctx["raw_tsla_ret15"].isna().sum()),
        "nan_prev_atr_pct": int(miss_ctx["prev_atr_pct"].isna().sum()),
        "nan_raw_qqq_ret15": int(miss_ctx["raw_qqq_ret15"].isna().sum()),
        "nan_prev_rel_vol": int(miss_ctx["prev_rel_vol"].isna().sum()),
        "src_mismatch": int((miss_ctx["tsla_ret_source"].astype(str) != miss_ctx["qqq_ret_source"].astype(str)).sum()),
        "top_slots": {int(k): int(v) for k, v in miss_ctx["slot_idx"].value_counts().head(8).items()},
        "tsla_ret_sources": {str(k): int(v) for k, v in miss_ctx["tsla_ret_source"].value_counts().items()},
    }

    # Recomp 4: early_exit_diagnostics.csv dual denominators
    early_recomp: dict[str, Any] = {}
    for arm in PRIMARY_ARMS:
        ee = early_df.loc[early_df["arm"] == arm]
        comp_stop = int((ee["path_category"] == "STOPPED_BEFORE_60M").sum())
        cens = ee.loc[ee["path_category"] == "CENSORED_OR_LATE_60M"]
        cens_stop = int(((cens["exit_reason"] == "STOP") & (cens["duration_min"] < 60)).sum())
        actual_stop_lt60 = int(((ee["exit_reason"] == "STOP") & (ee["duration_min"] < 60)).sum())
        early_recomp[arm] = {
            "total_trades": int(len(ee)),
            "complete_path_early_stop": comp_stop,
            "total_censored_or_late": int(len(cens)),
            "censored_early_stop": cens_stop,
            "actual_early_stop_lt60": actual_stop_lt60,
        }

    # Recomp 5: Explicit assertion that rebuilt C2 and C2_U matches match frozen matches.csv EXACTLY
    all_sessions = sorted(tsla_rth["session"].unique())
    fold_specs = build_fold_specs(all_sessions, embargo_sessions=1, fold_defs=FOLD_DEFS)
    tsla_features, bar_ctx = build_base_bar_context(tsla_rth, qqq_rth)
    opp_all, _ = build_opportunity_table(
        tsla_rth, qqq_rth, fold_specs=fold_specs, arms=PRIMARY_ARMS,
        tsla_features=tsla_features, bar_context=bar_ctx,
    )
    opp_score = opp_all.loc[opp_all["fold"] != ""].copy().reset_index(drop=True)
    std_map, _ = fit_fold_standardizers(opp_all, fold_specs, arms=PRIMARY_ARMS)

    rebuild_mismatches = 0
    rebuild_checked_rows = 0
    for arm in PRIMARY_ARMS:
        oa = opp_score.loc[opp_score["arm"] == arm].copy().reset_index(drop=True)
        ev_mask = oa["keep_60m"].to_numpy(dtype=bool)
        for grp in ("C2", "C2_U"):
            rebuilt, _ = match_events_for_arm_horizon(
                oa, std_map, arm=arm, h=60, control_group=grp,
                event_mask=ev_mask, seed=1729, caliper=1.0,
            )
            frozen = matches_df.loc[
                (matches_df["arm"] == arm)
                & (matches_df["h"] == 60)
                & (matches_df["control_group"] == grp)
            ].copy()
            r_cmp = rebuilt.loc[rebuilt["matched"], ["event_id", "ctrl_rank", "ctrl_opp_id", "ctrl_session", "ctrl_dist"]].sort_values(["event_id", "ctrl_rank"]).reset_index(drop=True)
            f_cmp = frozen.loc[frozen["matched"], ["event_id", "ctrl_rank", "ctrl_opp_id", "ctrl_session", "ctrl_dist"]].sort_values(["event_id", "ctrl_rank"]).reset_index(drop=True)
            assert len(r_cmp) == len(f_cmp), f"Rebuild row count mismatch {arm} {grp}: {len(r_cmp)} vs {len(f_cmp)}"
            id_ok = (r_cmp["event_id"].astype(str) == f_cmp["event_id"].astype(str)).all()
            opp_ok = (r_cmp["ctrl_opp_id"].astype(str) == f_cmp["ctrl_opp_id"].astype(str)).all()
            sess_ok = (r_cmp["ctrl_session"].astype(str) == f_cmp["ctrl_session"].astype(str)).all()
            dist_ok = np.allclose(r_cmp["ctrl_dist"].to_numpy(dtype=float), f_cmp["ctrl_dist"].to_numpy(dtype=float), atol=1e-12)
            if not (id_ok and opp_ok and sess_ok and dist_ok):
                rebuild_mismatches += 1
            rebuild_checked_rows += len(r_cmp)

    if rebuild_mismatches > 0:
        raise AssertionError(f"Bootstrap rebuild mismatch count: {rebuild_mismatches}")

    return {
        "hashes": hashes,
        "max_abs_y60_diff_bps": max_abs_y60_diff_bps,
        "c2_vs_c2u_intersection": inter_results,
        "pa02_extra_2_events": pa02_extra_events,
        "b1_120m_recomp": b1_120_recomp,
        "b1_missing_context_breakdown": missing_ctx_breakdown,
        "early_exit_dual_denominators": early_recomp,
        "bootstrap_rebuild_assertion": {
            "passed": True,
            "checked_matched_rows": rebuild_checked_rows,
            "mismatches": rebuild_mismatches,
        },
    }


def _code_hashes() -> dict[str, str]:
    files = [
        ROOT / "09_DISCOVERY_PLAN.md",
        ROOT / "discussion" / "002_CHATGPT_TO_GEMINI.md",
        ROOT / "discussion" / "TRAVEL_RUNBOOK.md",
        ROOT / "exposure.csv",
        ROOT / "research" / "data.py",
        ROOT / "research" / "features.py",
        ROOT / "research" / "engine.py",
        ROOT / "research" / "strategies.py",
        ROOT / "research" / "evaluation.py",
        ROOT / "research" / "event_study.py",
        ROOT / "research" / "matching.py",
        ROOT / "research" / "prediction_scorecard.py",
        ROOT / "research" / "travel_state.py",
        ROOT / "research" / "gpu_monitor.py",
        ROOT / "research" / "r4_q0_audit.py",
    ]
    return {str(p.relative_to(ROOT).as_posix()): sha256_file(p) for p in files if p.exists()}


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== R4 Q0 Audit & Freeze: {RUN_ID} ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "scorecards").mkdir(parents=True, exist_ok=True)

    inp_info = _verify_inputs_and_exposure()
    print(f"Verified {inp_info['inputs_csv_verified_count']} inputs & 0 rows after {MAX_ALLOWED_DATE}.", flush=True)

    recomp = _recompute_r3_p0_checks()
    _write_json(OUT_DIR / "q0_reconciliation.json", recomp)
    print(f"Q0 max_abs_y60_diff_bps = {recomp['max_abs_y60_diff_bps']:.3e}", flush=True)
    print("Q0 C2 vs C2_U intersection:", json.dumps(recomp["c2_vs_c2u_intersection"], indent=2), flush=True)
    print("Q0 PA02 extra 2 events:", json.dumps(recomp["pa02_extra_2_events"], indent=2), flush=True)
    print("Q0 B1 120m subsets:", json.dumps(recomp["b1_120m_recomp"], indent=2), flush=True)
    print("Q0 B1 347 missing ctx:", json.dumps(recomp["b1_missing_context_breakdown"], indent=2), flush=True)
    print("Q0 Early exit dual denoms:", json.dumps(recomp["early_exit_dual_denominators"], indent=2), flush=True)
    print("Q0 Rebuild assertion:", json.dumps(recomp["bootstrap_rebuild_assertion"]), flush=True)

    prereg = {
        "run_id": RUN_ID,
        "parent_run_id": PARENT_R3_ID,
        "protocol_version": "09_DISCOVERY_PLAN_R4_v1",
        "date": "2026-12-23",
        "author": "Gemini",
        "stage": "development_only",
        "deadline_utc": "2026-12-28T09:35:27Z",
        "max_duration_hours": 120,
        "cutoff_date_et": MAX_ALLOWED_DATE,
        "sealed_windows_untouched": ["2026-06-01..2026-08-31", "2026-09-01..2026-11-30"],
        "primary_folds": [f[0] for f in FOLD_DEFS if not f[3]],
        "partial_supplement_folds": [f[0] for f in FOLD_DEFS if f[3]],
        "seed": 1729,
        "route_b": {
            "primary_symbol": "TSLA",
            "context_symbols": ["QQQ", "SPY"],
            "decision_interval_min": 3,
            "processing_delay_sec": 1.0,
            "eod_flatten_min": 10,
            "n_numeric_features": 32,
            "feature_groups": ["time_pos", "trend", "volatility", "price_action", "volume", "market"],
            "primary_label": "y60 = 10000 * (C60/P - 1) bps",
            "secondary_diagnostic_labels": ["y30", "y120", "mfe_60", "mae_60", "rv60_bps", "atr_hit_60"],
            "models": {
                "M0_flat": "equal-day train mean y60",
                "M0": "equal-day train mean y60 by ET 30m bucket (fallback M0_flat if <20 train days)",
                "M1": "Ridge(alpha=10.0, fit_intercept=True) on train-standardized (32 + active_isna) with equal-day weights normalized to N_train; diagnostic LogisticRegression(C=1.0)",
                "M2": "CatBoostRegressor(loss_function=RMSE, depth=4, iterations=200, learning_rate=0.05, l2_leaf_reg=5.0, random_seed=1729) with equal-day weights",
            },
            "primary_metric": "daily_equal Spearman IC delta: d_day = IC(M2) - IC(M0)",
            "bonferroni_one_sided_alpha": 0.05 / 3.0,
            "bootstrap": {"method": "within_fold_moving_block", "block_len_primary": 5, "sensitivity": [3, 10], "n_boot": 10000},
            "negative_controls": {"real_data_whole_day_slot_perms": 100},
            "tail_rule": "LONG: pred > val_q90 and pred > 0; SHORT: pred < val_q10 and pred < 0 (strict inequality, no ties)",
            "cost_bps_per_side": [0.0, 1.5, 3.0, 6.0],
        },
        "route_a": {
            "id": "R3-H2-clock",
            "baseline": "R2 B1 3m decisions",
            "challenger": "New position entries ONLY at ET 15m boundaries (09:45, 10:00, ... => (slot_idx+1)%5==0); opposite exits and trailing stops remain on all 3m bars",
            "cost_bps_per_side": [0.0, 1.5, 3.0, 6.0],
            "legacy_usd_per_side": 0.35,
            "delay_sec_scenarios": [1.0, 181.0],
        },
        "input_verification": inp_info,
        "r3_p0_hashes": recomp["hashes"],
        "code_sha256": _code_hashes(),
    }
    prereg_path = OUT_DIR / "prereg.json"
    _write_json(prereg_path, prereg)

    manifest = {
        "run_id": RUN_ID,
        "parent_run_id": PARENT_R3_ID,
        "python": sys.version,
        "platform": platform.platform(),
        "prereg_raw_byte_sha256": sha256_file(prereg_path),
        "prereg_canonical_sha256": _canonical_json_sha256(prereg),
        "q0_reconciliation_raw_byte_sha256": sha256_file(OUT_DIR / "q0_reconciliation.json"),
        "q0_elapsed_sec": round(time.perf_counter() - t0, 2),
        "q0_status": "PASSED",
    }
    _write_json(OUT_DIR / "manifest.json", manifest)
    print(f"\nQ0 DONE in {manifest['q0_elapsed_sec']}s -> prereg raw={manifest['prereg_raw_byte_sha256'][:12]} canon={manifest['prereg_canonical_sha256'][:12]}", flush=True)


if __name__ == "__main__":
    main()
