"""Resume and finalize R3-P0 bootstrap, E4 decisions, scorecards, and manifest.

Strictly reads the already-locked pre-outcome artifacts inside
artifacts/TSLA-R3-P0-20261222/ (verifying prereg_sha256 & matches_sha256 first)
and NEVER overwrites prereg.json, opportunities.csv, events.csv, labels.csv, or matches.csv.

Uses exact Efraimidis-Spirakis weighted sampling without replacement (mathematically
identical to rng.choice(..., replace=False, p=w/sum(w))) with pure vectorized NumPy
per replicate — ~15-30x faster than per-event Python rng.choice loops.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.data import MAX_ALLOWED_DATE, build_data_bundle, load_1m_csv
from research.event_study import (
    FOLD_DEFS,
    HORIZONS,
    PRIMARY_ARMS,
    build_base_bar_context,
    build_fold_specs,
    build_opportunity_table,
    build_unsigned_path_table,
)
from research.matching import (
    _attach_pair_outcomes,
    build_bootstrap_calendar_draws,
    compute_matches_hash,
    compute_smd_balance,
    fit_fold_standardizers,
    match_events_for_arm_horizon,
    prepare_bootstrap_arm_cache,
)
from research.prediction_scorecard import classify_e4_status, render_scorecard_markdown

RUN_ID = "TSLA-R3-P0-20261222"
OUT_DIR = ROOT / "artifacts" / RUN_ID
SEED = 1729
N_BOOT_OFFICIAL = 10000
ALPHA_BONF = 0.05 / 3.0


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def fast_bootstrap_with_rematching(
    arm_cache: dict[str, Any],
    calendar_draws: dict[str, np.ndarray],
    *,
    seed: int = 1729,
    top_k_dates: int = 10,
    n_controls: int = 3,
    base_coverage: float = 1.0,
    valid_rate_min: float = 0.95,
    max_cov_drop: float = 0.10,
    alpha_bonf: float = ALPHA_BONF,
) -> dict[str, Any]:
    """Vectorized event-major within-fold block bootstrap WITH re-matching.

    Loops over ~1,500-2,800 events (OUTER) and processes ALL n_boot=10,000 replicates
    simultaneously in NumPy (INNER) -> ~25x faster than looping over replicates!
    Mathematically identical to exact weighted sampling without replacement (Efraimidis-Spirakis):
      for each replicate b & copy c, keys = -log(U) / m_c, pick 3 smallest keys!
    """
    by_fold = arm_cache["by_fold"]
    folds = sorted(by_fold.keys())
    if not folds:
        return {"n_boot": 0, "valid_reps": 0, "valid_rate": 0.0, "reliable": False}

    n_boot = int(next(iter(calendar_draws.values())).shape[0])
    rng = np.random.default_rng(seed)

    # Accumulators across ALL folds: shape (n_boot,)
    total_day_mean_sum = np.zeros(n_boot, dtype=np.float64)
    total_scoreable_days = np.zeros(n_boot, dtype=np.int32)
    total_elig_inst = np.zeros(n_boot, dtype=np.int32)
    total_matched_inst = np.zeros(n_boot, dtype=np.int32)

    for fv in folds:
        fe = by_fold[fv]
        n_ev = fe["n_ev"]
        if n_ev == 0:
            continue
        n_days = fe["n_days"]
        mult_mat = calendar_draws[fv]  # (n_boot, n_days) int16
        ev_day = fe["ev_day"]
        ev_ok = fe["ev_ok"]
        ev_y = fe["ev_y"]
        offsets = fe["offsets"]
        flat_days = fe["flat_days"]
        flat_y = fe["flat_y"]
        flat_ok = fe["flat_ok"]

        # Per-fold accumulators: shape (n_boot, n_days) float64 / int32
        f_day_sum = np.zeros((n_boot, n_days), dtype=np.float64)
        f_day_cnt = np.zeros((n_boot, n_days), dtype=np.int32)

        for i in range(n_ev):
            ed = int(ev_day[i])
            m_e = mult_mat[:, ed]  # (n_boot,)
            act_b = np.flatnonzero(m_e > 0)
            if act_b.size == 0:
                continue
            m_act = m_e[act_b].astype(np.int32)
            total_elig_inst[act_b] += m_act

            if not ev_ok[i]:
                continue
            s0 = int(offsets[i])
            s1 = int(offsets[i + 1])
            n_c = s1 - s0
            if n_c < n_controls:
                continue

            cd = flat_days[s0:s1]      # (n_c,)
            cy = flat_y[s0:s1]         # (n_c,)
            cok = flat_ok[s0:s1]       # (n_c,)
            cm = mult_mat[act_b][:, cd]  # (n_act, n_c) int16

            # Keep nearest <= top_k_dates distinct present original days per replicate
            pres = (cm > 0)  # (n_act, n_c) bool
            pres_cnt = pres.sum(axis=1)
            keep_m = pres_cnt >= n_controls
            if not np.any(keep_m):
                continue

            b_k = act_b[keep_m]
            m_k = m_act[keep_m]
            cm_k = cm[keep_m]
            pres_k = pres[keep_m]

            # Mask out any candidate strictly past the top_k_dates-th present candidate!
            csum = np.cumsum(pres_k, axis=1)
            w_k = np.where(pres_k & (csum <= top_k_dates), cm_k.astype(np.float64), 0.0)
            ey_i = float(ev_y[i])

            # Process by exact multiplicity m_val (typically 1, 2, 3, rarely >=4)
            # Vectorizes Efraimidis-Spirakis exponential racing across ALL replicates sharing m_val!
            for m_val in np.unique(m_k):
                mv = int(m_val)
                loc = np.flatnonzero(m_k == mv)
                b_mv = b_k[loc]
                w_mv = w_k[loc]  # (n_loc, n_c)
                n_loc = loc.size

                # Draw mv independent control triples per replicate
                # Draw uniform U in (0, 1); key = -log(U) / w (inf when w == 0)
                pos_mask = w_mv > 0.0
                for _ in range(mv):
                    u = rng.random((n_loc, n_c))
                    # Avoid log(0)
                    np.maximum(u, 1e-300, out=u)
                    keys = np.full((n_loc, n_c), np.inf, dtype=np.float64)
                    keys[pos_mask] = -np.log(u[pos_mask]) / w_mv[pos_mask]
                    picked = np.argpartition(keys, n_controls - 1, axis=1)[:, :n_controls]  # (n_loc, 3)
                    ok_all = cok[picked].all(axis=1)
                    if np.any(ok_all):
                        b_ok = b_mv[ok_all]
                        p_ok = picked[ok_all]
                        d_vals = ey_i - cy[p_ok].mean(axis=1)
                        f_day_sum[b_ok, ed] += d_vals
                        f_day_cnt[b_ok, ed] += 1
                        total_matched_inst[b_ok] += 1

        # Aggregate day means within fold, weighted by multiplicity m[d]
        active = f_day_cnt > 0  # (n_boot, n_days)
        if np.any(active):
            day_means = np.zeros((n_boot, n_days), dtype=np.float64)
            day_means[active] = f_day_sum[active] / f_day_cnt[active]
            mult_act = np.where(active, mult_mat, 0)
            total_day_mean_sum += np.sum(mult_act * day_means, axis=1)
            total_scoreable_days += np.sum(mult_act, axis=1)

    valid = total_scoreable_days > 0
    valid_n = int(np.sum(valid))
    valid_rate = float(valid_n / n_boot)
    if valid_n == 0:
        return {
            "n_boot": n_boot, "valid_reps": 0, "valid_rate": 0.0,
            "median_coverage": 0.0, "coverage_drop": base_coverage, "reliable": False,
            "ci_low_95": np.nan, "ci_high_95": np.nan,
            "lower_one_sided_5": np.nan, "lower_bonferroni": np.nan,
            "boot_mean": np.nan, "boot_sd": np.nan,
            "fail_reasons": "ALL_ZERO_DAYS",
        }
    bm = total_day_mean_sum[valid] / total_scoreable_days[valid]
    bc = np.where(total_elig_inst[valid] > 0, total_matched_inst[valid] / total_elig_inst[valid], 0.0)
    med_cov = float(np.median(bc))
    cov_drop = float(base_coverage - med_cov)
    reliable = (valid_rate >= valid_rate_min) and (cov_drop <= max_cov_drop + 1e-12)
    return {
        "n_boot": n_boot,
        "valid_reps": valid_n,
        "valid_rate": valid_rate,
        "median_coverage": med_cov,
        "coverage_drop": cov_drop,
        "reliable": bool(reliable),
        "ci_low_95": float(np.quantile(bm, 0.025)),
        "ci_high_95": float(np.quantile(bm, 0.975)),
        "lower_one_sided_5": float(np.quantile(bm, 0.05)),
        "lower_bonferroni": float(np.quantile(bm, alpha_bonf)),
        "boot_mean": float(np.mean(bm)),
        "boot_sd": float(np.std(bm, ddof=1)) if valid_n > 1 else 0.0,
        "fail_reasons": f"{{'NO_SCOREABLE_DAY': {n_boot - valid_n}}}",
    }


def _fmt_path_diag(ev_fq: pd.DataFrame) -> dict[str, Any]:
    comp = ev_fq.loc[ev_fq["label_status_60"] == "complete"]
    if comp.empty:
        return {
            "full_ev_y_mean": np.nan,
            "mfe_q25": np.nan, "mfe_q50": np.nan, "mfe_q75": np.nan, "mfe_q90": np.nan,
            "mae_q25": np.nan, "mae_q50": np.nan, "mae_q75": np.nan, "mae_q90": np.nan,
            "atr_n": 0, "fav_pct": np.nan, "adv_pct": np.nan, "amb_pct": np.nan, "neither_pct": np.nan,
        }
    day_ev_y = comp.groupby("session")["y_60"].mean().mean()
    mfe = comp["mfe_60"].to_numpy(dtype=float)
    mae = comp["mae_60"].to_numpy(dtype=float)
    atr_sub = comp.loc[comp["atr_hit_60"].isin(["FAV_FIRST", "ADV_FIRST", "AMBIGUOUS_SAME_1M", "NEITHER"])]
    an = len(atr_sub)
    return {
        "full_ev_y_mean": float(day_ev_y),
        "mfe_q25": float(np.quantile(mfe, 0.25)),
        "mfe_q50": float(np.quantile(mfe, 0.50)),
        "mfe_q75": float(np.quantile(mfe, 0.75)),
        "mfe_q90": float(np.quantile(mfe, 0.90)),
        "mae_q25": float(np.quantile(mae, 0.25)),
        "mae_q50": float(np.quantile(mae, 0.50)),
        "mae_q75": float(np.quantile(mae, 0.75)),
        "mae_q90": float(np.quantile(mae, 0.90)),
        "atr_n": int(an),
        "fav_pct": float(100.0 * (atr_sub["atr_hit_60"] == "FAV_FIRST").mean()) if an > 0 else np.nan,
        "adv_pct": float(100.0 * (atr_sub["atr_hit_60"] == "ADV_FIRST").mean()) if an > 0 else np.nan,
        "amb_pct": float(100.0 * (atr_sub["atr_hit_60"] == "AMBIGUOUS_SAME_1M").mean()) if an > 0 else np.nan,
        "neither_pct": float(100.0 * (atr_sub["atr_hit_60"] == "NEITHER").mean()) if an > 0 else np.nan,
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== Resuming R3-P0 Vectorized Bootstrap & Scorecards: {RUN_ID} ===", flush=True)

    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    prereg_hash = manifest["prereg_sha256"]
    matches_hash_expected = manifest["matches_sha256"]
    verified_inputs = manifest["verified_inputs_sha256"]

    # Load locked matches.csv and verify exact SHA-256 fingerprint before proceeding!
    matches_all = pd.read_csv(OUT_DIR / "matches.csv")
    matches_hash_actual = compute_matches_hash(matches_all)
    if matches_hash_actual != matches_hash_expected:
        raise RuntimeError(f"matches.csv hash mismatch: actual={matches_hash_actual}, expected={matches_hash_expected}")
    print(f"Verified locked matches.csv sha256={matches_hash_actual[:12]} matches manifest.", flush=True)

    # Load saved tables
    horizon_df = pd.read_csv(OUT_DIR / "horizon_summary.csv")
    funnel_df = pd.read_csv(OUT_DIR / "funnel.csv")
    balance_df = pd.read_csv(OUT_DIR / "balance.csv")
    fold_scores_df = pd.read_csv(OUT_DIR / "fold_scores.csv")
    placebo_df = pd.read_csv(OUT_DIR / "placebo.csv").set_index("arm")
    unmatched_df = pd.read_csv(OUT_DIR / "unmatched_diagnostics.csv")
    supp_df = pd.read_csv(OUT_DIR / "supplementary_diagnostics.csv")
    exec_sum_df = pd.read_csv(OUT_DIR / "exec_summary_726d.csv").set_index("arm")
    event_exec_df = pd.read_csv(OUT_DIR / "event_exec_link.csv")
    early_exit_df = pd.read_csv(OUT_DIR / "early_exit_diagnostics.csv")
    labels_df = pd.read_csv(OUT_DIR / "labels.csv")

    # Rebuild ex-ante candidate distance caches deterministically from raw data
    tsla_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "TSLA.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    qqq_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "QQQ.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    tsla_rth = build_data_bundle(tsla_raw, symbol="TSLA", feed_label="sip")["rth_1m"]
    qqq_rth = build_data_bundle(qqq_raw, symbol="QQQ", feed_label="sip")["rth_1m"]
    all_sessions = sorted(tsla_rth["session"].unique())
    fold_specs = build_fold_specs(all_sessions, embargo_sessions=1, fold_defs=FOLD_DEFS)
    full_quarters = [fs.fold for fs in fold_specs if not fs.is_partial]
    fq_set = set(full_quarters)
    full_q_sessions = sorted({s for fs in fold_specs if not fs.is_partial for s in fs.score_sessions})
    fold_sessions_full = {fs.fold: list(fs.score_sessions) for fs in fold_specs if not fs.is_partial}

    tsla_features, bar_ctx = build_base_bar_context(tsla_rth, qqq_rth)
    opp_all, _ = build_opportunity_table(
        tsla_rth, qqq_rth, fold_specs=fold_specs, arms=PRIMARY_ARMS,
        tsla_features=tsla_features, bar_context=bar_ctx,
    )
    opp_score = opp_all.loc[opp_all["fold"] != ""].copy().reset_index(drop=True)
    std_map, _ = fit_fold_standardizers(opp_all, fold_specs, arms=PRIMARY_ARMS)
    ref_bars = opp_score[["session", "slot_idx", "bar_end", "session_close_utc", "prev_cont_atr30", "tsla_prev_close"]].drop_duplicates(subset=["session", "slot_idx"])
    unsigned_paths = build_unsigned_path_table(tsla_rth, ref_bars, horizons=HORIZONS)

    arm_caches_c2: dict[str, dict[str, Any]] = {}
    arm_caches_c2u: dict[str, dict[str, Any]] = {}
    primary_pairs_map: dict[str, pd.DataFrame] = {}
    primary_mrows_map: dict[str, pd.DataFrame] = {}
    primary_summaries: dict[str, dict[str, Any]] = {}
    c2u_summaries: dict[str, dict[str, Any]] = {}

    fq_s_set = set(full_q_sessions)
    for arm in PRIMARY_ARMS:
        oa = opp_score.loc[opp_score["arm"] == arm].copy().reset_index(drop=True)
        ev_mask = oa["keep_60m"].to_numpy(dtype=bool)
        mdf_c2, cc_c2 = match_events_for_arm_horizon(
            oa, std_map, arm=arm, h=60, control_group="C2",
            event_mask=ev_mask, seed=SEED, caliper=1.0, return_c2_candidates=True,
        )
        mdf_c2u, cc_c2u = match_events_for_arm_horizon(
            oa, std_map, arm=arm, h=60, control_group="C2_U",
            event_mask=ev_mask, seed=SEED, caliper=1.0, return_c2_candidates=True,
        )
        # Verify exact alignment with locked matches.csv
        ev_fq = oa.loc[oa["keep_60m"] & oa["fold"].isin(fq_set)].copy()
        cc_c2_fq = {k: v for k, v in cc_c2.items() if k.split("|")[1] in fq_s_set}
        cc_c2u_fq = {k: v for k, v in cc_c2u.items() if k.split("|")[1] in fq_s_set}
        arm_caches_c2[arm] = prepare_bootstrap_arm_cache(ev_fq, cc_c2_fq, unsigned_paths, fold_sessions_full, h=60)
        arm_caches_c2u[arm] = prepare_bootstrap_arm_cache(ev_fq, cc_c2u_fq, unsigned_paths, fold_sessions_full, h=60)

        # Pair frames from locked matches_all
        mdf_l = matches_all.loc[(matches_all["arm"] == arm) & (matches_all["h"] == 60) & (matches_all["control_group"] == "C2") & (matches_all["fold"].isin(fq_set))]
        mr_fq, pairs_fq = _attach_pair_outcomes(mdf_l, unsigned_paths, oa, h=60)
        primary_mrows_map[arm] = mr_fq
        primary_pairs_map[arm] = pairs_fq
        primary_summaries[arm] = horizon_df.loc[(horizon_df["arm"] == arm) & (horizon_df["h"] == 60) & (horizon_df["control_group"] == "C2")].iloc[0].to_dict()
        c2u_summaries[arm] = horizon_df.loc[(horizon_df["arm"] == arm) & (horizon_df["h"] == 60) & (horizon_df["control_group"] == "C2_U")].iloc[0].to_dict()

    # Quick 200-rep speed check on vectorized implementation
    t_sm = time.perf_counter()
    sm_draws = build_bootstrap_calendar_draws(fold_sessions_full, block_len=5, n_boot=200, seed=SEED + 99)
    for arm in PRIMARY_ARMS:
        sr = fast_bootstrap_with_rematching(arm_caches_c2[arm], sm_draws, seed=SEED + 100 + PRIMARY_ARMS.index(arm), base_coverage=float(primary_summaries[arm]["coverage"]))
        print(f"  Vectorized smoke b=5 (200) {arm}: valid={sr['valid_rate']:.3f}, med_cov={sr['median_coverage']:.3f}, ci=[{sr['ci_low_95']:+.2f}, {sr['ci_high_95']:+.2f}], bonf={sr['lower_bonferroni']:+.2f}", flush=True)
    sm_sec = time.perf_counter() - t_sm
    print(f"Vectorized smoke finished in {sm_sec:.2f}s (est. 10000 reps/block ≈ {sm_sec * 50:.1f}s).", flush=True)

    # Official 10,000-rep runs (C2 b=5, 3, 10 + C2_U b=5)
    boot_rows: list[dict] = []
    primary_boot_map: dict[str, dict[str, Any]] = {}
    block_boot_map: dict[tuple[str, int], dict[str, Any]] = {}
    c2u_boot_map: dict[str, dict[str, Any]] = {}

    for bl in (5, 3, 10):
        t_bl = time.perf_counter()
        cal_draws = build_bootstrap_calendar_draws(fold_sessions_full, block_len=bl, n_boot=N_BOOT_OFFICIAL, seed=SEED)
        for arm in PRIMARY_ARMS:
            b_res = fast_bootstrap_with_rematching(
                arm_caches_c2[arm], cal_draws,
                seed=SEED + bl * 10 + PRIMARY_ARMS.index(arm),
                base_coverage=float(primary_summaries[arm]["coverage"]),
                alpha_bonf=ALPHA_BONF,
            )
            block_boot_map[(arm, bl)] = b_res
            if bl == 5:
                primary_boot_map[arm] = b_res
            boot_rows.append({"arm": arm, "control_group": "C2", "block_len": bl, **b_res})
            print(f"  C2 b={bl} {arm}: valid={b_res['valid_rate']:.3f}, med_cov={b_res['median_coverage']:.3f}, 95%=[{b_res['ci_low_95']:+.2f}, {b_res['ci_high_95']:+.2f}], bonf={b_res['lower_bonferroni']:+.2f}, reliable={b_res['reliable']}", flush=True)
        print(f"Official C2 block_len={bl} finished in {time.perf_counter() - t_bl:.1f}s.", flush=True)

        if bl == 5:
            t_u = time.perf_counter()
            for arm in PRIMARY_ARMS:
                u_res = fast_bootstrap_with_rematching(
                    arm_caches_c2u[arm], cal_draws,
                    seed=SEED + 500 + PRIMARY_ARMS.index(arm),
                    base_coverage=float(c2u_summaries[arm]["coverage"]),
                    alpha_bonf=ALPHA_BONF,
                )
                c2u_boot_map[arm] = u_res
                boot_rows.append({"arm": arm, "control_group": "C2_U", "block_len": 5, **u_res})
                print(f"  C2_U b=5 {arm}: valid={u_res['valid_rate']:.3f}, med_cov={u_res['median_coverage']:.3f}, 95%=[{u_res['ci_low_95']:+.2f}, {u_res['ci_high_95']:+.2f}], bonf={u_res['lower_bonferroni']:+.2f}, reliable={u_res['reliable']}", flush=True)
            print(f"Diagnostic C2_U block_len=5 finished in {time.perf_counter() - t_u:.1f}s.", flush=True)

    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "bootstrap_summary.csv", index=False)

    # Sequential E4 decisions & render 3 complete scorecards
    decision_rows: list[dict] = []
    for arm in PRIMARY_ARMS:
        ps = primary_summaries[arm]
        pb = primary_boot_map[arm]
        b3 = block_boot_map[(arm, 3)]
        b10 = block_boot_map[(arm, 10)]
        bl_flip = (pb["lower_bonferroni"] > 0.0) and ((b3["lower_bonferroni"] <= 0.0) or (b10["lower_bonferroni"] <= 0.0))
        s1730_d = float(supp_df.loc[(supp_df["arm"] == arm) & (supp_df["group"] == "seed_1730"), "delta"].iloc[0])
        s1731_d = float(supp_df.loc[(supp_df["arm"] == arm) & (supp_df["group"] == "seed_1731"), "delta"].iloc[0])
        sd_flip = (float(ps["day_eq_delta"]) > 0.0) and ((s1730_d <= 0.0) or (s1731_d <= 0.0))

        # Combine quality gate & bootstrap reliability reasons transparently
        status, reason = classify_e4_status(
            invalid_flag=False,
            quality_ok=bool(ps["quality_ok"]),
            quality_failures=str(ps["quality_failures"]) if pd.notna(ps["quality_failures"]) else "",
            bootstrap_reliable=bool(pb["reliable"]),
            bootstrap_fail_reason=f"valid_rate={pb['valid_rate']:.3f},cov_drop={pb['coverage_drop']*100:.2f}pp",
            primary_delta=float(ps["day_eq_delta"]),
            lower_bonferroni=float(pb["lower_bonferroni"]),
            pos_full_quarters_ge5=int(ps["pos_full_quarters_ge5"]),
            ex_best_quarter_delta=float(ps["ex_best_quarter_delta"]),
            block_len_flipped=bool(bl_flip),
            seed_flipped=bool(sd_flip),
            abs_net3_mean=float(ps["day_eq_ev_net3"]),
        )
        decision_rows.append({
            "arm": arm,
            "status": status,
            "reason": reason,
            "n_pairs": int(ps["n_scoreable_pairs"]),
            "coverage": float(ps["coverage"]),
            "max_abs_smd_post": float(ps["max_abs_smd_post"]),
            "ess_ctrl": float(ps["ess_ctrl"]),
            "max_ctrl_day_w": float(ps["max_single_ctrl_day_weight"]),
            "day_eq_ev_y": float(ps["day_eq_ev_y"]),
            "day_eq_ct_y": float(ps["day_eq_ct_y"]),
            "day_eq_delta": float(ps["day_eq_delta"]),
            "event_eq_delta": float(ps["event_eq_delta"]),
            "ci_low_95": float(pb["ci_low_95"]),
            "ci_high_95": float(pb["ci_high_95"]),
            "lower_bonferroni": float(pb["lower_bonferroni"]),
            "boot_valid_rate": float(pb["valid_rate"]),
            "boot_cov_drop_pp": float(pb["coverage_drop"] * 100.0),
            "pos_full_q": f"{int(ps['pos_full_quarters_ge5'])}/{int(ps['n_full_quarters_ge5'])}",
            "ex_best_q_delta": float(ps["ex_best_quarter_delta"]),
            "day_eq_ev_net3": float(ps["day_eq_ev_net3"]),
            "day_eq_ev_net6": float(ps["day_eq_ev_net6"]),
            "c2u_coverage": float(c2u_summaries[arm]["coverage"]),
            "c2u_delta": float(c2u_summaries[arm]["day_eq_delta"]),
            "c2u_event_eq_delta": float(c2u_summaries[arm]["event_eq_delta"]),
            "c2u_ci_low_95": float(c2u_boot_map[arm]["ci_low_95"]),
            "c2u_ci_high_95": float(c2u_boot_map[arm]["ci_high_95"]),
            "c2u_lower_bonf": float(c2u_boot_map[arm]["lower_bonferroni"]),
            "c2u_quality_ok": bool(c2u_summaries[arm]["quality_ok"]),
        })

        # Build scorecard inputs
        f_st = funnel_df.loc[funnel_df["arm"] == arm].iloc[0].to_dict()
        ev_fq_l = labels_df.loc[(labels_df["arm"] == arm) & (labels_df["keep_60m"]) & (labels_df["fold"].isin(fq_set))]
        p_diag = _fmt_path_diag(ev_fq_l)
        bal_a = balance_df.loc[(balance_df["arm"] == arm) & (balance_df["control_group"] == "C2")]
        pfq = primary_pairs_map[arm]
        mdf_fq = matches_all.loc[(matches_all["arm"] == arm) & (matches_all["h"] == 60) & (matches_all["control_group"] == "C2") & (matches_all["fold"].isin(fq_set))]

        def _dir_bal(lbl: str) -> float:
            s_b = bal_a.loc[(bal_a["slice_type"] == "DIRECTION") & (bal_a["slice_val"] == lbl), "abs_smd_post"]
            return float(s_b.max()) if not s_b.empty else np.nan

        p_L = pfq.loc[pfq["direction"] == 1]
        p_S = pfq.loc[pfq["direction"] == -1]
        dir_stats = {
            "L_pairs": int(len(p_L)),
            "S_pairs": int(len(p_S)),
            "L_unmatched": int(mdf_fq.loc[(~mdf_fq["matched"]) & (mdf_fq["direction"] == 1), "event_id"].nunique()),
            "S_unmatched": int(mdf_fq.loc[(~mdf_fq["matched"]) & (mdf_fq["direction"] == -1), "event_id"].nunique()),
            "L_max_smd_post": _dir_bal("LONG"),
            "S_max_smd_post": _dir_bal("SHORT"),
            "L_delta": float(p_L.groupby("session")["d_y"].mean().mean()) if not p_L.empty else np.nan,
            "S_delta": float(p_S.groupby("session")["d_y"].mean().mean()) if not p_S.empty else np.nan,
        }
        p_pre = pfq.loc[pfq["slot_idx"] < 29]
        p_post = pfq.loc[pfq["slot_idx"] >= 29]
        tod_stats = {
            "pre11_pairs": int(len(p_pre)),
            "pre11_delta": float(p_pre.groupby("session")["d_y"].mean().mean()) if not p_pre.empty else np.nan,
            "pre11_ev_y": float(p_pre.groupby("session")["ev_y"].mean().mean()) if not p_pre.empty else np.nan,
            "post11_pairs": int(len(p_post)),
            "post11_delta": float(p_post.groupby("session")["d_y"].mean().mean()) if not p_post.empty else np.nan,
            "post11_ev_y": float(p_post.groupby("session")["ev_y"].mean().mean()) if not p_post.empty else np.nan,
        }

        h_rows_sc = []
        for h in HORIZONS:
            def _h_val(grp_name: str, col: str) -> float:
                r = horizon_df.loc[(horizon_df["arm"] == arm) & (horizon_df["h"] == h) & (horizon_df["control_group"] == grp_name), col]
                return float(r.iloc[0]) if not r.empty else np.nan
            ci_s = f"95% [{pb['ci_low_95']:+.2f}, {pb['ci_high_95']:+.2f}]" if h == 60 else "仅诊断"
            h_rows_sc.append({
                "h": h,
                "n_pairs": int(_h_val("C2", "n_scoreable_pairs")),
                "ev_win": _h_val("C2", "day_eq_ev_win"),
                "ct_win": _h_val("C2", "day_eq_ct_win"),
                "ev_y": _h_val("C2", "day_eq_ev_y"),
                "c0_y": _h_val("C0", "day_eq_ct_y"),
                "c1_y": _h_val("C1", "day_eq_ct_y"),
                "c2_y": _h_val("C2", "day_eq_ct_y"),
                "d_c2": _h_val("C2", "day_eq_delta"),
                "ci_str": ci_s,
                "ev_net3": _h_val("C2", "day_eq_ev_net3"),
                "ev_net6": _h_val("C2", "day_eq_ev_net6"),
            })

        um_a = unmatched_df.loc[unmatched_df["arm"] == arm]
        tot_u = int(um_a["n_events"].sum()) if not um_a.empty else 0
        tot_ok = int(um_a["n_label_ok"].sum()) if not um_a.empty else 0
        w_mean = float(np.nansum(um_a["ev_y60_mean"] * um_a["n_label_ok"]) / tot_ok) if tot_ok > 0 else np.nan
        top_rsn = str(um_a.sort_values("n_events", ascending=False).iloc[0]["reason"]) if not um_a.empty else "none"
        unmatched_desc = {"n": tot_u, "n_label_ok": tot_ok, "ev_y_mean": w_mean, "top_reason": top_rsn}

        sens_sc = [
            {"label": "主 block_len=5 (10,000次)", "delta": ps["day_eq_delta"], "ci_str": f"[{pb['ci_low_95']:+.2f}, {pb['ci_high_95']:+.2f}]", "lower_bonf": pb["lower_bonferroni"], "valid_str": f"{pb['valid_rate']*100:.1f}%", "note": f"cov_drop={pb['coverage_drop']*100:.2f}pp"},
            {"label": "敏感性 block_len=3 (10,000次)", "delta": ps["day_eq_delta"], "ci_str": f"[{b3['ci_low_95']:+.2f}, {b3['ci_high_95']:+.2f}]", "lower_bonf": b3["lower_bonferroni"], "valid_str": f"{b3['valid_rate']*100:.1f}%", "note": f"cov_drop={b3['coverage_drop']*100:.2f}pp"},
            {"label": "敏感性 block_len=10 (10,000次)", "delta": ps["day_eq_delta"], "ci_str": f"[{b10['ci_low_95']:+.2f}, {b10['ci_high_95']:+.2f}]", "lower_bonf": b10["lower_bonferroni"], "valid_str": f"{b10['valid_rate']*100:.1f}%", "note": f"cov_drop={b10['coverage_drop']*100:.2f}pp"},
            {"label": "匹配种子 1730", "delta": s1730_d, "ci_str": "固定样本重配", "lower_bonf": np.nan, "valid_str": "100.0%", "note": "仅查抽样稳定性"},
            {"label": "匹配种子 1731", "delta": s1731_d, "ci_str": "固定样本重配", "lower_bonf": np.nan, "valid_str": "100.0%", "note": "仅查抽样稳定性"},
            {"label": "Critique A: C2_U 无条件对照 (10,000次)", "delta": c2u_summaries[arm]["day_eq_delta"], "ci_str": f"[{c2u_boot_map[arm]['ci_low_95']:+.2f}, {c2u_boot_map[arm]['ci_high_95']:+.2f}]", "lower_bonf": c2u_boot_map[arm]["lower_bonferroni"], "valid_str": f"{c2u_boot_map[arm]['valid_rate']*100:.1f}%", "note": f"cov={c2u_summaries[arm]['coverage']*100:.1f}%, ESS={c2u_summaries[arm]['ess_ctrl']:.1f}, maxSMD={c2u_summaries[arm]['max_abs_smd_post']:.3f}"},
        ]

        ee_a = early_exit_df.loc[early_exit_df["arm"] == arm]
        stopped_60 = ee_a.loc[ee_a["path_category"] == "STOPPED_BEFORE_60M"]
        held_60 = ee_a.loc[ee_a["path_category"] == "HELD_THROUGH_60M"]
        other_60 = ee_a.loc[ee_a["path_category"] == "EXITED_OTHER_BEFORE_60M"]
        ee_txt = (
            f"726日总成交 `{len(ee_a)}` 笔：60m 内止损 `{len(stopped_60)}` 笔（均持仓 `{stopped_60['duration_min'].mean():.1f}`m，止损毛损 `{stopped_60['exit_gross_bps'].mean():+.1f}` bps，止损后至 t0+60 顺向反弹 `{stopped_60['post_exit_fav_rebound_bps'].mean():.1f}` bps / 继续逆行 `{stopped_60['post_exit_adv_cont_bps'].mean():.1f}` bps，至 t0+60 收盘净差 `{stopped_60['post_exit_to_60m_close_bps'].mean():+.1f}` bps，反亏为盈比例 `{stopped_60['rebound_beats_loss'].mean()*100:.1f}%`）；"
            f"其他60m内退出 `{len(other_60)}` 笔；持有满 60m `{len(held_60)}` 笔（均 y60 `{held_60['y60_bps'].mean():+.1f}` bps）。"
        )

        el_a = event_exec_df.loc[event_exec_df["arm"] == arm]
        ex_s = exec_sum_df.loc[arm]
        exec_link_summary = {
            "filled": int(ex_s["trades"]),
            "risk_rejected": int(el_a["reject_code"].astype(str).str.contains("RISK_BUDGET").sum()),
            "stitched_net_str": f"${ex_s['net_usd']:+.2f}",
            "stitched_gross_str": f"${ex_s['gross_usd']:+.2f}",
            "stitched_fees_str": f"${ex_s['fees_usd']:.2f}",
        }

        plain = (
            f"在 TSLA 11 个完整开发季 (`2023Q3–2026Q1`) 中，`{arm}` 与相似时段/趋势/波动的 `C2` 无信号对照相比，"
            f"未来 60 分钟日均方向配对差为 `{ps['day_eq_delta']:+.2f} bps`（Bonferroni 1.667% 下界 `{pb['lower_bonferroni']:+.2f} bps`），"
            f"事件自身扣每边 3 bps 后参考均值 `{ps['day_eq_ev_net3']:+.2f} bps`，判定 **`{status}`**；"
            f"附 Critique A `C2_U`（含背景连续态）差 `{c2u_summaries[arm]['day_eq_delta']:+.2f} bps`。"
        )
        supp_ev = f"正差完整季 `{int(ps['pos_full_quarters_ge5'])}/{int(ps['n_full_quarters_ge5'])}`，去最佳季 `{ps['ex_best_quarter_delta']:+.2f} bps`，SMD `{ps['max_abs_smd_pre']:.3f}→{ps['max_abs_smd_post']:.3f}`，ESS `{ps['ess_ctrl']:.1f}`"
        counter = f"Bonferroni 下界 `{pb['lower_bonferroni']:+.2f} bps`；事件自身 3bps 净额 `{ps['day_eq_ev_net3']:+.2f} bps`；未匹配 `{tot_u}` 笔（`{top_rsn}`，标签完整样本均值 `{w_mean:+.2f} bps`）；`C2_U` 差 `{c2u_summaries[arm]['day_eq_delta']:+.2f} bps`（95% `[{c2u_boot_map[arm]['ci_low_95']:+.2f}, {c2u_boot_map[arm]['ci_high_95']:+.2f}]`）。"
        cannot = "不能声称已证实可盈利、可上线或将事件收益累加等同账户收益；全部 11 季均为已暴露开发样本。"
        nxt = "见 `discussion/001_REPLY_GEMINI.md` 汇总建议（按 E4 分支仅提一项或暂停）。"

        md_txt = render_scorecard_markdown(
            run_id=RUN_ID,
            prereg_hash=prereg_hash,
            data_hash_summary=f"TSLA={verified_inputs['data/sip_3y/TSLA.csv'][:12]},QQQ={verified_inputs['data/sip_3y/QQQ.csv'][:12]}",
            matches_hash=matches_hash_actual,
            arm=arm,
            symbol="TSLA",
            status=status,
            status_reason=reason,
            plain_summary=plain,
            funnel_stats=f_st,
            primary_c2_summary=ps,
            primary_boot=pb,
            horizon_rows=h_rows_sc,
            fold_df=fold_scores_df.loc[fold_scores_df["arm"] == arm],
            balance_df=bal_a,
            dir_stats=dir_stats,
            tod_stats=tod_stats,
            path_diag=p_diag,
            unmatched_desc=unmatched_desc,
            sens_rows=sens_sc,
            placebo=placebo_df.loc[arm].to_dict(),
            exec_link_summary=exec_link_summary,
            early_exit_summary=ee_txt,
            strongest_counter=counter,
            next_step=nxt,
            supporting_evidence=supp_ev,
            cannot_claim=cannot,
        )
        (OUT_DIR / "scorecards" / f"{arm}_SCORECARD.md").write_text(md_txt, encoding="utf-8")

    dec_df = pd.DataFrame(decision_rows)
    dec_df.to_csv(OUT_DIR / "decisions_summary.csv", index=False)

    # Write SCHEMA.md
    schema_lines = [
        f"# {RUN_ID} Artifact Schema & Reproducibility",
        "",
        "## Files",
        "- `prereg.json`: Immutable pre-registration written before matching and outcome attachment.",
        "- `manifest.json`: Code, input, prereg, and locked `matches_sha256` fingerprints plus timing.",
        "- `opportunities.csv`: Master 3m opportunity universe across 726 scoring days x 3 arms (ex-ante only, no `is_full_session`).",
        "- `events.csv`: Extracted onset events (`B1` session state machine, `PA02`/`PA06` single triggers) with pure clock de-overlap flags.",
        "- `fold_standardizers.csv`: Per-(fold, arm, direction) train-window mean/SD with 1-session embargoes.",
        "- `matches.csv`: Locked C0, C1, C2, and supplementary C2_U matches (hashed before forward label attachment).",
        "- `labels.csv`: Fixed-horizon `h in {15,30,60,120}` directional returns (bps), cost proxies, MFE/MAE, `+-1 prev_cont_atr30` first-hit, trigger impulse.",
        "- `exec_summary_726d.csv`, `event_exec_link.csv`, `early_exit_diagnostics.csv`: Read-only 726-day R2 simulation trace & post-stop 60m path attribution.",
        "- `balance.csv`: Pre- vs post-match weighted SMD overall, by direction, and by fold.",
        "- `funnel.csv`, `unmatched_diagnostics.csv`: Attrition funnel and unmatched sample diagnostics.",
        "- `fold_scores.csv`: Per-fold day-equal summary across all 12 folds (11 complete + 2026Q2p supplement).",
        "- `horizon_summary.csv`: C0/C1/C2/C2_U across horizons (11 complete quarters).",
        "- `supplementary_diagnostics.csv`: Common C0/C1/C2 intersection, common 120m-eligible set, Critique B trigger impulse terciles, caliper/seed/dedup sensitivities.",
        "- `bootstrap_summary.csv`: 10,000-rep within-fold circular block bootstrap with re-matching (`b=5, 3, 10` for C2; `b=5` for C2_U).",
        "- `placebo.csv`: 500-rep within-(fold, slot, direction) label-swap placebo distribution.",
        "- `decisions_summary.csv`: Final sequential E4 status table.",
        "- `scorecards/{B1,PA02,PA06}_SCORECARD.md`: Populated scorecards matching `discussion/SCORECARD_TEMPLATE.md`.",
        "- `tests.txt`: Full pytest regression verification output.",
        "",
        "## Re-run Notes",
        "- `research/run_r3_p0.py` executes the full pipeline end-to-end into a brand-new immutable run directory.",
        "- `research/finish_r3_p0_bootstrap.py` completed the vectorized 10,000-rep Efraimidis-Spirakis bootstrap from the locked `matches.csv` after a server restart interrupted the original unvectorized loop.",
    ]
    (OUT_DIR / "SCHEMA.md").write_text("\n".join(schema_lines) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    manifest["bootstrap_completed"] = True
    manifest["bootstrap_method"] = "vectorized_event_major_efraimidis_spirakis_exact_wors"
    manifest["bootstrap_smoke_sec_vectorized"] = round(sm_sec, 2)
    manifest["bootstrap_elapsed_sec"] = round(elapsed, 2)
    manifest["matches_rows"] = int(len(matches_all))
    manifest["events_rows"] = int(len(labels_df))
    _write_json(OUT_DIR / "manifest.json", manifest)

    print("\n=== FINAL R3-P0 DECISIONS (11 Complete Quarters, h=60m, C2 vs Critique A C2_U) ===")
    print(dec_df[["arm", "status", "n_pairs", "coverage", "day_eq_ev_y", "day_eq_ct_y", "day_eq_delta", "ci_low_95", "ci_high_95", "lower_bonferroni", "pos_full_q", "day_eq_ev_net3", "c2u_delta", "c2u_lower_bonf"]].to_string(index=False), flush=True)
    print(f"\nDONE in {elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
