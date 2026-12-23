"""Execute frozen R3-P0 Prediction Study & Methodological Audit (07_PREDICTION_STUDY.md).

Writes immutable outputs strictly to artifacts/TSLA-R3-P0-20261222/.
Never touches legacy files, R2 outputs, sealed windows (>= 2026-06-01), or Alpaca_API_Keys.txt.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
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
    R2_191D_END,
    R2_191D_START,
    build_base_bar_context,
    build_fold_specs,
    build_opportunity_table,
    build_unsigned_path_table,
    compute_directional_labels,
    compute_execution_side_table,
)
from research.matching import (
    COVARIATE_NAMES,
    QUALITY_GATES,
    _attach_pair_outcomes,
    bootstrap_with_rematching,
    build_bootstrap_calendar_draws,
    compute_matches_hash,
    compute_smd_balance,
    fit_fold_standardizers,
    match_events_for_arm_horizon,
    prepare_bootstrap_arm_cache,
    run_placebo_label_swap,
    summarize_pairs,
)
from research.prediction_scorecard import classify_e4_status, render_scorecard_markdown

RUN_ID = "TSLA-R3-P0-20261222"
PARENT_RUN_ID = "TSLA-RTH-R2-20261222"
OUT_DIR = ROOT / "artifacts" / RUN_ID
SEED = 1729
MATCH_SEEDS = (1730, 1731)
N_BOOT_SMOKE = 200
N_BOOT_OFFICIAL = 10000
N_PLACEBO = 500
CALIPER_PRIMARY = 1.0
CALIPERS_DIAG = (0.75, 1.50)
ALPHA_BONF = 0.05 / 3.0


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _code_hashes() -> dict[str, str]:
    files = [
        ROOT / "research" / "data.py",
        ROOT / "research" / "features.py",
        ROOT / "research" / "engine.py",
        ROOT / "research" / "strategies.py",
        ROOT / "research" / "evaluation.py",
        ROOT / "research" / "event_study.py",
        ROOT / "research" / "matching.py",
        ROOT / "research" / "prediction_scorecard.py",
        ROOT / "research" / "run_r3_p0.py",
        ROOT / "tests_v2" / "test_prediction_study.py",
        ROOT / "07_PREDICTION_STUDY.md",
        ROOT / "exposure.csv",
    ]
    return {str(p.relative_to(ROOT).as_posix()): sha256_file(p) for p in files if p.exists()}


def _verify_input_hashes() -> dict[str, str]:
    inp_csv = ROOT / "audit" / "research_v2" / "inputs.csv"
    expected = pd.read_csv(inp_csv).set_index("path")["sha256"].to_dict()
    verified: dict[str, str] = {}
    for rel in ("data/sip_3y/TSLA.csv", "data/sip_3y/QQQ.csv"):
        actual = sha256_file(ROOT / rel)
        exp = expected.get(rel)
        if exp is None or actual != exp:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: actual={actual}, expected={exp}")
        verified[rel] = actual
    return verified


def _build_funnel_stats(
    opp_arm: pd.DataFrame,
    ev_arm_full: pd.DataFrame,
    matches_c2_primary: pd.DataFrame,
    pairs_c2_primary: pd.DataFrame,
    full_quarters: list[str],
) -> dict[str, Any]:
    fq_opp = opp_arm.loc[opp_arm["fold"].isin(full_quarters)]
    fq_ev = ev_arm_full.loc[ev_arm_full["fold"].isin(full_quarters)]
    onsets = fq_ev.loc[fq_ev["is_onset"]]
    dedup = fq_ev.loc[fq_ev["keep_60m"]]

    def _cnt_dir(df: pd.DataFrame, mask: pd.Series | None = None) -> tuple[int, int, int]:
        sub = df if mask is None else df.loc[mask]
        return (
            int(len(sub)),
            int((sub["intent_side"] == 1).sum()),
            int((sub["intent_side"] == -1).sum()),
        )

    raw_a, raw_l, raw_s = _cnt_dir(onsets)
    d60_a, d60_l, d60_s = _cnt_dir(dedup)
    ce60_a, _, _ = _cnt_dir(dedup, dedup["clock_eligible_60"])
    lc60_a, lc60_l, lc60_s = _cnt_dir(dedup, dedup["label_status_60"] == "complete")

    m_fq = matches_c2_primary.loc[matches_c2_primary["fold"].isin(full_quarters)]
    unmatched_ev = m_fq.loc[~m_fq["matched"], "event_id"].nunique()
    # Also count matched pairs dropped due to missing/censored label on event or control
    matched_ev = m_fq.loc[m_fq["matched"], "event_id"].nunique()
    scoreable_ev = int(len(pairs_c2_primary))

    return {
        "cal_days": int(fq_opp["session"].nunique()),
        "event_days_all": int(dedup["session"].nunique()),
        "event_days_L": int(dedup.loc[dedup["intent_side"] == 1, "session"].nunique()),
        "event_days_S": int(dedup.loc[dedup["intent_side"] == -1, "session"].nunique()),
        "scoreable_days_all": int(pairs_c2_primary["session"].nunique()) if not pairs_c2_primary.empty else 0,
        "scoreable_days_L": int(pairs_c2_primary.loc[pairs_c2_primary["direction"] == 1, "session"].nunique()) if not pairs_c2_primary.empty else 0,
        "scoreable_days_S": int(pairs_c2_primary.loc[pairs_c2_primary["direction"] == -1, "session"].nunique()) if not pairs_c2_primary.empty else 0,
        "raw_onsets": raw_a,
        "raw_L": raw_l,
        "raw_S": raw_s,
        "dedup60_all": d60_a,
        "dedup60_L": d60_l,
        "dedup60_S": d60_s,
        "clock_elig_60": ce60_a,
        "label_complete_60": lc60_a,
        "label_complete_60_L": lc60_l,
        "label_complete_60_S": lc60_s,
        "matched_pre_label": int(matched_ev),
        "unmatched_c2": int(unmatched_ev),
        "dropped_pair_label_c2": int(matched_ev - scoreable_ev),
        "censored_60": int((dedup["label_status_60"] == "censored").sum()),
        "missing_entry_60": int((dedup["label_status_60"] == "missing_entry").sum()),
        "conflicts": int(fq_opp["conflict"].sum()),
        "duplicates": int((fq_opp["raw_state"] == "DUPLICATE_TRIGGER").sum()),
    }


def _compute_path_diagnostics(dedup_fq: pd.DataFrame) -> dict[str, Any]:
    comp = dedup_fq.loc[dedup_fq["label_status_60"] == "complete"]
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
    t_start = time.perf_counter()
    print(f"=== R3-P0 Prediction Study: {RUN_ID} ===", flush=True)

    # 1. Fail-if-exists immutable output directory
    if OUT_DIR.exists():
        raise FileExistsError(f"Output directory already exists (immutable rule): {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    (OUT_DIR / "scorecards").mkdir(parents=True, exist_ok=False)

    # 2. Verify input SHA-256 hashes against audit/research_v2/inputs.csv
    verified_inputs = _verify_input_hashes()
    code_hashes = _code_hashes()
    print("Verified SHA-256 hashes for TSLA.csv and QQQ.csv against inputs.csv.", flush=True)

    # 3. Load strictly <= 2026-05-22 RTH data and build fold specs
    tsla_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "TSLA.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    qqq_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "QQQ.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    tsla_bundle = build_data_bundle(tsla_raw, symbol="TSLA", feed_label="sip")
    qqq_bundle = build_data_bundle(qqq_raw, symbol="QQQ", feed_label="sip")
    tsla_rth = tsla_bundle["rth_1m"]
    qqq_rth = qqq_bundle["rth_1m"]
    all_sessions = sorted(tsla_rth["session"].unique())
    qqq_sessions = sorted(qqq_rth["session"].unique())
    if all_sessions != qqq_sessions:
        diff_t = sorted(set(all_sessions) - set(qqq_sessions))
        diff_q = sorted(set(qqq_sessions) - set(all_sessions))
        raise RuntimeError(f"TSLA/QQQ session mismatch: only_tsla={diff_t[:10]}, only_qqq={diff_q[:10]}")

    fold_specs = build_fold_specs(all_sessions, embargo_sessions=1, fold_defs=FOLD_DEFS)
    full_quarters = [fs.fold for fs in fold_specs if not fs.is_partial]
    all_folds = [fs.fold for fs in fold_specs]
    scoring_sessions = sorted({s for fs in fold_specs for s in fs.score_sessions})
    full_q_sessions = sorted({s for fs in fold_specs if not fs.is_partial for s in fs.score_sessions})
    fold_sessions_full = {fs.fold: list(fs.score_sessions) for fs in fold_specs if not fs.is_partial}

    print(
        f"Loaded TSLA & QQQ aligned: {len(all_sessions)} total sessions "
        f"({all_sessions[0]}..{all_sessions[-1]}), {len(scoring_sessions)} scoring sessions "
        f"({len(full_quarters)} complete quarters = {len(full_q_sessions)} sessions + 2026Q2p = {len(scoring_sessions) - len(full_q_sessions)} sessions).",
        flush=True,
    )
    assert len(scoring_sessions) == 726, f"Expected 726 scoring sessions matching R2, got {len(scoring_sessions)}"

    # 4. Write prereg.json BEFORE running matching or loading outcomes
    prereg = {
        "run_id": RUN_ID,
        "parent_run_id": PARENT_RUN_ID,
        "protocol_version": "07_PREDICTION_STUDY_R3_P0_v1",
        "date": "2026-12-22",
        "author": "Gemini",
        "stage": "development_only",
        "cutoff_date_et": MAX_ALLOWED_DATE,
        "sealed_windows_untouched": ["2026-06-01..2026-08-31", "2026-09-01..2026-11-30"],
        "arms": list(PRIMARY_ARMS),
        "primary_family_tests": 3,
        "bonferroni_one_sided_alpha": ALPHA_BONF,
        "primary_horizon_min": 60,
        "diagnostic_horizons_min": list(HORIZONS),
        "primary_control": "C2",
        "supplementary_diagnostics": [
            "Critique A: C2_U unconditional non-same-side-onset state control (E2.2.5 neutral-pool regime conditioning)",
            "Critique B: trigger_impulse_bps & trigger_impulse_atr tercile decomposition (cutoff-to-entry chasing penalty)",
            "Critique C: caliper 0.75/1.50 diagnostic sensitivity, unmatched bias check, day-equal vs event-equal gap",
        ],
        "covariates": list(COVARIATE_NAMES),
        "caliper_primary_sd": CALIPER_PRIMARY,
        "top_k_dates": 10,
        "n_controls": 3,
        "seed": SEED,
        "match_sensitivity_seeds": list(MATCH_SEEDS),
        "bootstrap": {
            "method": "within_fold_circular_moving_block_with_rematching",
            "block_len_primary": 5,
            "block_len_sensitivity": [3, 10],
            "n_boot_smoke": N_BOOT_SMOKE,
            "n_boot_official": N_BOOT_OFFICIAL,
            "valid_rate_min": 0.95,
            "max_coverage_drop": 0.10,
        },
        "placebo": {"method": "within_fold_slot_direction_label_swap", "n_perm": N_PLACEBO},
        "quality_gates": QUALITY_GATES,
        "cost_bps_per_side": [0.0, 1.5, 3.0, 6.0],
        "legacy_usd_per_side": 0.35,
        "primary_folds": full_quarters,
        "partial_supplement_folds": [fs.fold for fs in fold_specs if fs.is_partial],
        "fold_specs": [
            {
                "fold": fs.fold,
                "is_partial": fs.is_partial,
                "train_range": [fs.train_sessions[0], fs.train_sessions[-1]] if fs.train_sessions else [],
                "embargo_train_val": list(fs.embargo_train_val),
                "val_range": [fs.val_sessions[0], fs.val_sessions[-1]] if fs.val_sessions else [],
                "embargo_val_score": list(fs.embargo_val_score),
                "score_range": [fs.score_sessions[0], fs.score_sessions[-1]],
                "n_score": len(fs.score_sessions),
            }
            for fs in fold_specs
        ],
        "verified_inputs_sha256": verified_inputs,
        "code_sha256": code_hashes,
    }
    _write_json(OUT_DIR / "prereg.json", prereg)
    prereg_hash = sha256_file(OUT_DIR / "prereg.json")
    print(f"Wrote prereg.json (sha256={prereg_hash[:12]}).", flush=True)

    # 5. Build causal features, pre-trigger covariates, master opportunity table (NO outcomes yet!)
    print("Building causal features, QQQ-aligned pre-trigger covariates, and master opportunity table...", flush=True)
    tsla_features, bar_ctx = build_base_bar_context(tsla_rth, qqq_rth)
    opp_all, dup_counts = build_opportunity_table(
        tsla_rth, qqq_rth,
        fold_specs=fold_specs,
        arms=PRIMARY_ARMS,
        tsla_features=tsla_features,
        bar_context=bar_ctx,
    )
    print(f"Master opportunity table: {len(opp_all)} rows across {PRIMARY_ARMS}, dup_counts={dup_counts}", flush=True)

    # Save scoring-window opportunity table & events table (purely ex-ante!)
    opp_score = opp_all.loc[opp_all["fold"] != ""].copy().reset_index(drop=True)
    # Write compact CSV for auditability (keep all columns defined in SCHEMA.md)
    opp_score_cols = [
        "opp_id", "event_id", "symbol", "arm", "fold", "is_partial_fold", "in_r2_191d",
        "session", "slot_idx", "bar_end", "available_at", "t0_utc", "is_early_close",
        "is_complete", "feature_ready", "context_ready", "intent_side", "conflict",
        "reason", "init_stop", "raw_state", "is_onset", "onset_type",
        "clock_eligible_60", "keep_60m", "overlap_60m", "keep_60m_h120", "keep_120m_h120",
        "raw_tsla_ret15", "prev_atr_pct", "raw_qqq_ret15", "prev_rel_vol",
        "tsla_ret_source", "qqq_ret_source",
    ]
    opp_score[opp_score_cols].to_csv(OUT_DIR / "opportunities.csv", index=False)

    # 6. Fit per-fold training standardizers (embargoed train quarters only!)
    std_map, std_df = fit_fold_standardizers(opp_all, fold_specs, arms=PRIMARY_ARMS)
    std_df.to_csv(OUT_DIR / "fold_standardizers.csv", index=False)
    print(f"Fitted {len(std_df)} fold standardizers (zero dropped cols: {int((std_df['dropped_cols'] == '').sum())}/{len(std_df)}).", flush=True)

    # 7. Run & LOCK all matches BEFORE loading forward outcomes!
    print("Locking C0, C1, C2, and supplementary C2_U matches (pre-outcome)...", flush=True)
    all_matches_parts: list[pd.DataFrame] = []
    primary_matches_c2: dict[str, pd.DataFrame] = {}
    primary_cand_cache_c2: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    cand_cache_c2u: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    matches_h_group: dict[tuple[str, int, str], pd.DataFrame] = {}
    matches_sens: dict[tuple[str, str], pd.DataFrame] = {}

    for arm in PRIMARY_ARMS:
        oa = opp_score.loc[opp_score["arm"] == arm].copy().reset_index(drop=True)
        for h in HORIZONS:
            ev_mask = oa[f"keep_60m_h{h}"].to_numpy(dtype=bool)
            for grp in ("C0", "C1", "C2", "C2_U"):
                if grp == "C2_U" and h != 60:
                    continue
                need_cache = (h == 60) and (grp in ("C2", "C2_U"))
                mdf, ccache = match_events_for_arm_horizon(
                    oa, std_map, arm=arm, h=h, control_group=grp,
                    event_mask=ev_mask, seed=SEED, caliper=CALIPER_PRIMARY,
                    return_c2_candidates=need_cache,
                )
                all_matches_parts.append(mdf)
                matches_h_group[(arm, h, grp)] = mdf
                if h == 60 and grp == "C2":
                    primary_matches_c2[arm] = mdf
                    # Filter cand_cache to full quarters for primary bootstrap
                    primary_cand_cache_c2[arm] = {
                        k: v for k, v in ccache.items()
                        if k.split("|")[1] in set(full_q_sessions)
                    }
                if h == 60 and grp == "C2_U":
                    cand_cache_c2u[arm] = {
                        k: v for k, v in ccache.items()
                        if k.split("|")[1] in set(full_q_sessions)
                    }

        # Matching-seed sensitivity (1730, 1731) on primary h=60 C2
        ev_mask_60 = oa["keep_60m"].to_numpy(dtype=bool)
        for ms in MATCH_SEEDS:
            mdf_s, _ = match_events_for_arm_horizon(
                oa, std_map, arm=arm, h=60, control_group="C2",
                event_mask=ev_mask_60, seed=ms, caliper=CALIPER_PRIMARY,
                folds_filter=set(full_quarters),
            )
            matches_sens[(arm, f"seed_{ms}")] = mdf_s

        # Caliper sensitivity (0.75, 1.50 SD) — diagnostic only (Critique C)
        for cal in CALIPERS_DIAG:
            mdf_c, _ = match_events_for_arm_horizon(
                oa, std_map, arm=arm, h=60, control_group="C2",
                event_mask=ev_mask_60, seed=SEED, caliper=cal,
                folds_filter=set(full_quarters),
            )
            matches_sens[(arm, f"caliper_{cal:.2f}")] = mdf_c

        # 120m de-overlapped & all-raw-onsets sensitivity at h=60 C2
        ev_mask_120d = oa["keep_120m_h120"].to_numpy(dtype=bool)
        ev_mask_all = (oa["is_onset"] & oa["clock_eligible_60"]).to_numpy(dtype=bool)
        mdf_120d, _ = match_events_for_arm_horizon(
            oa, std_map, arm=arm, h=120, control_group="C2",
            event_mask=ev_mask_120d, seed=SEED, caliper=CALIPER_PRIMARY,
            folds_filter=set(full_quarters),
        )
        mdf_all, _ = match_events_for_arm_horizon(
            oa, std_map, arm=arm, h=60, control_group="C2",
            event_mask=ev_mask_all, seed=SEED, caliper=CALIPER_PRIMARY,
            folds_filter=set(full_quarters),
        )
        matches_sens[(arm, "dedup120_h120")] = mdf_120d
        matches_sens[(arm, "all_onsets_h60")] = mdf_all

    matches_all = pd.concat(all_matches_parts, ignore_index=True)
    matches_all.to_csv(OUT_DIR / "matches.csv", index=False)
    matches_sha256 = compute_matches_hash(matches_all)
    # Record locked pre-outcome matches hash in manifest.json BEFORE attaching forward labels!
    manifest: dict[str, Any] = {
        "run_id": RUN_ID,
        "parent_run_id": PARENT_RUN_ID,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "prereg_sha256": prereg_hash,
        "matches_sha256": matches_sha256,
        "matches_locked_before_labels": True,
        "verified_inputs_sha256": verified_inputs,
        "n_scoring_sessions": len(scoring_sessions),
        "n_full_quarter_sessions": len(full_q_sessions),
        "dup_counts": dup_counts,
    }
    _write_json(OUT_DIR / "manifest.json", manifest)
    print(f"LOCKED matches.csv ({len(matches_all)} rows, sha256={matches_sha256[:12]}) BEFORE outcome attachment.", flush=True)

    # 8. NOW compute unsigned forward paths & attach directional labels
    print("Computing unsigned 1m forward paths & attaching directional event labels...", flush=True)
    ref_bars = opp_score[["session", "slot_idx", "bar_end", "session_close_utc", "prev_cont_atr30", "tsla_prev_close"]].drop_duplicates(subset=["session", "slot_idx"])
    unsigned_paths = build_unsigned_path_table(tsla_rth, ref_bars, horizons=HORIZONS)

    events_only = opp_score.loc[opp_score["is_onset"]].copy().reset_index(drop=True)
    events_labeled = compute_directional_labels(events_only, unsigned_paths, horizons=HORIZONS)
    events_only_cols = [
        "event_id", "opp_id", "arm", "fold", "is_partial_fold", "in_r2_191d",
        "session", "slot_idx", "bar_end", "available_at", "t0_utc", "is_early_close",
        "intent_side", "onset_type", "init_stop", "reason",
        "clock_eligible_15", "clock_eligible_30", "clock_eligible_60", "clock_eligible_120",
        "keep_60m", "overlap_60m", "keep_60m_h15", "keep_60m_h30", "keep_60m_h120", "keep_120m_h120",
        "context_ready", "raw_tsla_ret15", "prev_atr_pct", "raw_qqq_ret15", "prev_rel_vol",
        "tsla_ret_source", "qqq_ret_source",
    ]
    events_only[events_only_cols].to_csv(OUT_DIR / "events.csv", index=False)

    label_cols = [
        "event_id", "arm", "fold", "is_partial_fold", "session", "slot_idx", "intent_side",
        "keep_60m", "keep_60m_h120", "keep_120m_h120", "P", "prev_bar_close", "prev_cont_atr30",
        "trigger_impulse_bps", "trigger_impulse_atr", "legacy_roundtrip_bps",
    ]
    for h in HORIZONS:
        label_cols.extend([
            f"label_status_{h}", f"y_{h}", f"win_{h}", f"zero_{h}",
            f"y_net_{h}_bps0p0", f"y_net_{h}_bps1p5", f"y_net_{h}_bps3p0", f"y_net_{h}_bps6p0",
            f"y_net_{h}_legacy035", f"mfe_{h}", f"mae_{h}", f"mfe_min_{h}", f"mae_min_{h}", f"atr_hit_{h}",
        ])
    events_labeled[label_cols].to_csv(OUT_DIR / "labels.csv", index=False)

    # 9. Read-only 726-day R2 simulation trace for execution attribution & post-stop 60m paths
    print("Running read-only 726-day R2 simulation trace for attribution & early-exit diagnostics...", flush=True)
    exec_summary, event_exec_link, early_exit_diag = compute_execution_side_table(
        tsla_rth, tsla_features, events_labeled, fold_specs, arms=PRIMARY_ARMS,
    )
    exec_summary.to_csv(OUT_DIR / "exec_summary_726d.csv", index=False)
    early_exit_diag.to_csv(OUT_DIR / "early_exit_diagnostics.csv", index=False)
    # Save compact event execution status link
    exec_link_cols = ["event_id", "arm", "fold", "session", "slot_idx", "intent_side", "keep_60m", "exec_status", "reject_code", "qty", "entry_price", "y_60", "label_status_60"]
    event_exec_link[exec_link_cols].to_csv(OUT_DIR / "event_exec_link.csv", index=False)
    print(exec_summary.to_string(index=False), flush=True)

    # 10. Attach outcomes to locked matches, compute balance, funnel, folds, horizon & supplementary diagnostics
    print("Evaluating matched comparisons, balance, funnels, and supplementary diagnostics...", flush=True)
    fq_set = set(full_quarters)
    balance_frames: list[pd.DataFrame] = []
    fold_score_frames: list[pd.DataFrame] = []
    horizon_summary_rows: list[dict] = []
    funnel_rows: list[dict] = []
    unmatched_rows: list[dict] = []
    supp_rows: list[dict] = []
    placebo_rows: list[dict] = []

    primary_summaries: dict[str, dict[str, Any]] = {}
    primary_pairs_map: dict[str, pd.DataFrame] = {}
    primary_mrows_map: dict[str, pd.DataFrame] = {}
    primary_fold_all_map: dict[str, pd.DataFrame] = {}
    primary_bal_map: dict[str, pd.DataFrame] = {}
    c2u_pairs_map: dict[str, pd.DataFrame] = {}
    c2u_summary_map: dict[str, dict[str, Any]] = {}

    for arm in PRIMARY_ARMS:
        oa = opp_score.loc[opp_score["arm"] == arm].copy().reset_index(drop=True)
        ev_arm_l = events_labeled.loc[events_labeled["arm"] == arm].copy()

        # Multi-horizon C0 / C1 / C2 / C2_U evaluation (11 complete quarters primary)
        for h in HORIZONS:
            dedup_fq_h = ev_arm_l.loc[ev_arm_l[f"keep_60m_h{h}"] & ev_arm_l["fold"].isin(fq_set)]
            n_elig_h = int(len(dedup_fq_h))
            for grp in ("C0", "C1", "C2", "C2_U"):
                if grp == "C2_U" and h != 60:
                    continue
                mdf = matches_h_group[(arm, h, grp)]
                mdf_fq = mdf.loc[mdf["fold"].isin(fq_set)]
                mr_fq, pairs_fq = _attach_pair_outcomes(mdf_fq, unsigned_paths, oa, h=h)
                bal_fq = compute_smd_balance(mr_fq, pairs_fq, oa, std_map, arm=arm, h=h, control_group=grp, folds_filter=fq_set)
                summ, fdf_fq = summarize_pairs(
                    pairs_fq, matched_rows=mr_fq, n_deoverlapped_clock_eligible=n_elig_h,
                    balance_df=bal_fq, full_quarters=full_quarters, check_gates=(h == 60 and grp in ("C2", "C2_U")),
                )
                horizon_summary_rows.append({"arm": arm, "h": h, "control_group": grp, **summ})
                if h == 60 and grp == "C2":
                    primary_summaries[arm] = summ
                    primary_pairs_map[arm] = pairs_fq
                    primary_mrows_map[arm] = mr_fq
                    primary_bal_map[arm] = bal_fq
                    if not bal_fq.empty:
                        balance_frames.append(bal_fq)
                    # Also evaluate ALL 12 folds (including 2026Q2p supplement) for fold_scores table
                    mr_all, pairs_all = _attach_pair_outcomes(mdf, unsigned_paths, oa, h=60)
                    _, fdf_all = summarize_pairs(
                        pairs_all, matched_rows=mr_all, n_deoverlapped_clock_eligible=int(len(ev_arm_l.loc[ev_arm_l["keep_60m"]])),
                        balance_df=bal_fq, full_quarters=full_quarters, check_gates=False,
                    )
                    primary_fold_all_map[arm] = fdf_all
                    if not fdf_all.empty:
                        fold_score_frames.append(fdf_all)
                    # Funnel & unmatched diagnostics
                    f_st = _build_funnel_stats(oa, ev_arm_l, mdf, pairs_fq, full_quarters)
                    funnel_rows.append({"arm": arm, **f_st})
                    um_df = mdf_fq.loc[~mdf_fq["matched"]].merge(
                        ev_arm_l[["event_id", "y_60", "label_status_60", "raw_tsla_ret15", "prev_atr_pct", "prev_rel_vol"]],
                        on="event_id", how="left",
                    )
                    if not um_df.empty:
                        for rsn, gr in um_df.groupby("unmatched_reason"):
                            comp_u = gr.loc[gr["label_status_60"] == "complete"]
                            unmatched_rows.append({
                                "arm": arm, "reason": str(rsn), "n_events": int(len(gr)),
                                "n_label_ok": int(len(comp_u)),
                                "ev_y60_mean": float(comp_u["y_60"].mean()) if not comp_u.empty else np.nan,
                                "mean_abs_ret15": float(gr["raw_tsla_ret15"].abs().mean()),
                                "mean_atr_pct": float(gr["prev_atr_pct"].mean()),
                                "mean_rel_vol": float(gr["prev_rel_vol"].mean()),
                            })
                    # Placebo label-swap (500 perms)
                    pl = run_placebo_label_swap(pairs_fq, n_perm=N_PLACEBO, seed=SEED)
                    placebo_rows.append({"arm": arm, **pl})

                if h == 60 and grp == "C2_U":
                    c2u_pairs_map[arm] = pairs_fq
                    c2u_summary_map[arm] = summ
                    if not bal_fq.empty:
                        balance_frames.append(bal_fq)

        # Common C0/C1/C2 intersection check at h=60 (11 complete quarters)
        c0_ids = set(_attach_pair_outcomes(matches_h_group[(arm, 60, "C0")].loc[lambda d: d["fold"].isin(fq_set)], unsigned_paths, oa, h=60)[1]["event_id"]) if not matches_h_group[(arm, 60, "C0")].empty else set()
        c1_ids = set(_attach_pair_outcomes(matches_h_group[(arm, 60, "C1")].loc[lambda d: d["fold"].isin(fq_set)], unsigned_paths, oa, h=60)[1]["event_id"]) if not matches_h_group[(arm, 60, "C1")].empty else set()
        c2_ids = set(primary_pairs_map[arm]["event_id"]) if not primary_pairs_map[arm].empty else set()
        common_ids = c0_ids & c1_ids & c2_ids
        if common_ids:
            for grp in ("C0", "C1", "C2"):
                mdf_fq = matches_h_group[(arm, 60, grp)].loc[lambda d: d["fold"].isin(fq_set)]
                _, pfq = _attach_pair_outcomes(mdf_fq, unsigned_paths, oa, h=60)
                sub_c = pfq.loc[pfq["event_id"].isin(common_ids)]
                gd = sub_c.groupby("session")[["ev_y", "ct_y", "d_y"]].mean()
                supp_rows.append({
                    "arm": arm, "diag_type": "COMMON_C0_C1_C2_INTERSECTION", "group": grp,
                    "n_pairs": int(len(sub_c)), "n_days": int(len(gd)),
                    "ev_y": float(gd["ev_y"].mean()), "ct_y": float(gd["ct_y"].mean()), "delta": float(gd["d_y"].mean()),
                    "note": "Exact same event subset across C0/C1/C2",
                })

        # Common 120m-eligible subset across h=15,30,60,120 (using keep_60m_h120)
        ids_120 = set(ev_arm_l.loc[ev_arm_l["keep_60m_h120"] & ev_arm_l["fold"].isin(fq_set) & (ev_arm_l["label_status_120"] == "complete"), "event_id"])
        for h in HORIZONS:
            mdf_fq = matches_h_group[(arm, h, "C2")].loc[lambda d: d["fold"].isin(fq_set)]
            _, pfq = _attach_pair_outcomes(mdf_fq, unsigned_paths, oa, h=h)
            if not pfq.empty:
                sc = pfq.loc[pfq["event_id"].isin(ids_120)]
                if not sc.empty:
                    gd = sc.groupby("session")[["ev_y", "ct_y", "d_y"]].mean()
                    supp_rows.append({
                        "arm": arm, "diag_type": "COMMON_120M_ELIGIBLE_C2", "group": f"h={h}",
                        "n_pairs": int(len(sc)), "n_days": int(len(gd)),
                        "ev_y": float(gd["ev_y"].mean()), "ct_y": float(gd["ct_y"].mean()), "delta": float(gd["d_y"].mean()),
                        "note": "Same 120m-eligible complete events",
                    })

        # Critique B: Trigger-bar impulse tercile decomposition (primary 60m C2 pairs)
        pfq_p = primary_pairs_map[arm]
        if not pfq_p.empty and pfq_p["ev_trigger_impulse_bps"].notna().sum() >= 30:
            tmp_i = pfq_p.loc[pfq_p["ev_trigger_impulse_bps"].notna()].copy()
            tmp_i["imp_tercile"] = pd.qcut(tmp_i["ev_trigger_impulse_bps"], q=3, labels=["T1_LOW", "T2_MID", "T3_HIGH"], duplicates="drop")
            for t_lbl, gt in tmp_i.groupby("imp_tercile", observed=False):
                gd = gt.groupby("session")[["ev_y", "ct_y", "d_y"]].mean()
                supp_rows.append({
                    "arm": arm, "diag_type": "CRITIQUE_B_TRIGGER_IMPULSE", "group": str(t_lbl),
                    "n_pairs": int(len(gt)), "n_days": int(len(gd)),
                    "ev_y": float(gd["ev_y"].mean()), "ct_y": float(gd["ct_y"].mean()), "delta": float(gd["d_y"].mean()),
                    "note": f"mean_ev_imp={gt['ev_trigger_impulse_bps'].mean():+.1f}bps, mean_ct_imp={gt['ct_trigger_impulse_bps'].mean():+.1f}bps",
                })

        # Sensitivity runs: matching seeds (1730, 1731), calipers (0.75, 1.50), dedup120_h120, all_onsets_h60
        for s_key in ("seed_1730", "seed_1731", "caliper_0.75", "caliper_1.50", "dedup120_h120", "all_onsets_h60"):
            h_s = 120 if s_key == "dedup120_h120" else 60
            mdf_s = matches_sens[(arm, s_key)]
            mr_s, p_s = _attach_pair_outcomes(mdf_s, unsigned_paths, oa, h=h_s)
            if not p_s.empty:
                gd = p_s.groupby("session")[["ev_y", "ct_y", "d_y"]].mean()
                n_el_s = int(len(ev_arm_l.loc[ev_arm_l["keep_120m_h120"] & ev_arm_l["fold"].isin(fq_set)])) if s_key == "dedup120_h120" else (
                    int(len(ev_arm_l.loc[ev_arm_l["is_onset"] & ev_arm_l["clock_eligible_60"] & ev_arm_l["fold"].isin(fq_set)])) if s_key == "all_onsets_h60" else int(len(ev_arm_l.loc[ev_arm_l["keep_60m"] & ev_arm_l["fold"].isin(fq_set)]))
                )
                bal_s = compute_smd_balance(mr_s, p_s, oa, std_map, arm=arm, h=h_s, control_group="C2", folds_filter=fq_set)
                sum_s, _ = summarize_pairs(p_s, matched_rows=mr_s, n_deoverlapped_clock_eligible=n_el_s, balance_df=bal_s, full_quarters=full_quarters, check_gates=False)
                supp_rows.append({
                    "arm": arm, "diag_type": "SENSITIVITY", "group": s_key,
                    "n_pairs": int(len(p_s)), "n_days": int(len(gd)),
                    "ev_y": float(gd["ev_y"].mean()), "ct_y": float(gd["ct_y"].mean()), "delta": float(gd["d_y"].mean()),
                    "note": f"cov={sum_s['coverage']:.3f}, max_smd={sum_s['max_abs_smd_post']:.3f}, ess={sum_s['ess_ctrl']:.1f}",
                })

    pd.concat(balance_frames, ignore_index=True).to_csv(OUT_DIR / "balance.csv", index=False)
    pd.concat(fold_score_frames, ignore_index=True).to_csv(OUT_DIR / "fold_scores.csv", index=False)
    pd.DataFrame(horizon_summary_rows).to_csv(OUT_DIR / "horizon_summary.csv", index=False)
    pd.DataFrame(funnel_rows).to_csv(OUT_DIR / "funnel.csv", index=False)
    pd.DataFrame(unmatched_rows).to_csv(OUT_DIR / "unmatched_diagnostics.csv", index=False)
    pd.DataFrame(supp_rows).to_csv(OUT_DIR / "supplementary_diagnostics.csv", index=False)
    pd.DataFrame(placebo_rows).to_csv(OUT_DIR / "placebo.csv", index=False)

    # 11. Bootstrap with re-matching: 200-rep smoke test -> 10,000-rep official (b=5) + b=3, 10 + C2_U
    print("\nPreparing fast NumPy bootstrap caches (11 complete quarters)...", flush=True)
    arm_caches_c2: dict[str, dict[str, Any]] = {}
    arm_caches_c2u: dict[str, dict[str, Any]] = {}
    for arm in PRIMARY_ARMS:
        ev_fq = opp_score.loc[(opp_score["arm"] == arm) & opp_score["keep_60m"] & opp_score["fold"].isin(fq_set)].copy()
        arm_caches_c2[arm] = prepare_bootstrap_arm_cache(ev_fq, primary_cand_cache_c2[arm], unsigned_paths, fold_sessions_full, h=60)
        arm_caches_c2u[arm] = prepare_bootstrap_arm_cache(ev_fq, cand_cache_c2u[arm], unsigned_paths, fold_sessions_full, h=60)

    # 200-rep smoke test to verify runtime & stability
    t_smoke = time.perf_counter()
    smoke_draws = build_bootstrap_calendar_draws(fold_sessions_full, block_len=5, n_boot=N_BOOT_SMOKE, seed=SEED + 99)
    for arm in PRIMARY_ARMS:
        sb, _ = bootstrap_with_rematching(
            arm_caches_c2[arm], smoke_draws, seed=SEED + 100 + PRIMARY_ARMS.index(arm),
            base_coverage=primary_summaries[arm]["coverage"], alpha_bonf=ALPHA_BONF,
        )
        print(f"  Smoke b=5 ({N_BOOT_SMOKE} reps) {arm}: valid={sb['valid_rate']:.3f}, med_cov={sb['median_coverage']:.3f}, ci=[{sb['ci_low_95']:+.2f}, {sb['ci_high_95']:+.2f}]", flush=True)
    smoke_sec = time.perf_counter() - t_smoke
    print(f"Smoke test finished in {smoke_sec:.2f}s (est. {N_BOOT_OFFICIAL} reps/block ≈ {smoke_sec * (N_BOOT_OFFICIAL / N_BOOT_SMOKE):.1f}s).", flush=True)

    # Official 10,000-rep within-fold block bootstrap with re-matching (block lengths 5, 3, 10)
    boot_rows: list[dict] = []
    primary_boot_map: dict[str, dict[str, Any]] = {}
    block_boot_map: dict[tuple[str, int], dict[str, Any]] = {}
    c2u_boot_map: dict[str, dict[str, Any]] = {}

    for bl in (5, 3, 10):
        t_bl = time.perf_counter()
        cal_draws = build_bootstrap_calendar_draws(fold_sessions_full, block_len=bl, n_boot=N_BOOT_OFFICIAL, seed=SEED)
        for arm in PRIMARY_ARMS:
            b_res, _ = bootstrap_with_rematching(
                arm_caches_c2[arm], cal_draws,
                seed=SEED + bl * 10 + PRIMARY_ARMS.index(arm),
                base_coverage=primary_summaries[arm]["coverage"],
                alpha_bonf=ALPHA_BONF,
            )
            block_boot_map[(arm, bl)] = b_res
            if bl == 5:
                primary_boot_map[arm] = b_res
            boot_rows.append({"arm": arm, "control_group": "C2", "block_len": bl, **b_res})
        print(f"Official C2 block_len={bl} ({N_BOOT_OFFICIAL} reps x 3 arms) finished in {time.perf_counter() - t_bl:.1f}s.", flush=True)

        # For Critique A (C2_U), run 10,000 reps at primary block_len=5 only
        if bl == 5:
            t_u = time.perf_counter()
            for arm in PRIMARY_ARMS:
                u_res, _ = bootstrap_with_rematching(
                    arm_caches_c2u[arm], cal_draws,
                    seed=SEED + 500 + PRIMARY_ARMS.index(arm),
                    base_coverage=c2u_summary_map[arm]["coverage"],
                    alpha_bonf=ALPHA_BONF,
                )
                c2u_boot_map[arm] = u_res
                boot_rows.append({"arm": arm, "control_group": "C2_U", "block_len": 5, **u_res})
            print(f"Diagnostic C2_U block_len=5 ({N_BOOT_OFFICIAL} reps x 3 arms) finished in {time.perf_counter() - t_u:.1f}s.", flush=True)

    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "bootstrap_summary.csv", index=False)

    # 12. E4 Sequential Decisions & Render 3 Complete Scorecards
    decision_rows: list[dict] = []
    horizon_df = pd.DataFrame(horizon_summary_rows)
    supp_df = pd.DataFrame(supp_rows)
    placebo_df = pd.DataFrame(placebo_rows).set_index("arm")
    exec_sum_idx = exec_summary.set_index("arm")

    for arm in PRIMARY_ARMS:
        ps = primary_summaries[arm]
        pb = primary_boot_map[arm]
        b3 = block_boot_map[(arm, 3)]
        b10 = block_boot_map[(arm, 10)]
        # Check if block_len 3 or 10 Bonferroni lower bound flips sign vs primary positive
        bl_flip = (pb["lower_bonferroni"] > 0.0) and ((b3["lower_bonferroni"] <= 0.0) or (b10["lower_bonferroni"] <= 0.0))
        # Check if match seeds 1730 or 1731 flip sign of point delta
        s1730_d = float(supp_df.loc[(supp_df["arm"] == arm) & (supp_df["group"] == "seed_1730"), "delta"].iloc[0]) if not supp_df.loc[(supp_df["arm"] == arm) & (supp_df["group"] == "seed_1730")].empty else np.nan
        s1731_d = float(supp_df.loc[(supp_df["arm"] == arm) & (supp_df["group"] == "seed_1731"), "delta"].iloc[0]) if not supp_df.loc[(supp_df["arm"] == arm) & (supp_df["group"] == "seed_1731")].empty else np.nan
        sd_flip = (ps["day_eq_delta"] > 0.0) and ((np.isfinite(s1730_d) and s1730_d <= 0.0) or (np.isfinite(s1731_d) and s1731_d <= 0.0))

        status, reason = classify_e4_status(
            invalid_flag=False,
            quality_ok=bool(ps["quality_ok"]),
            quality_failures=str(ps["quality_failures"]),
            bootstrap_reliable=bool(pb["reliable"]),
            bootstrap_fail_reason=f"valid_rate={pb['valid_rate']:.3f},cov_drop={pb['coverage_drop']:.3f}",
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
            "n_pairs": ps["n_scoreable_pairs"],
            "coverage": ps["coverage"],
            "max_abs_smd_post": ps["max_abs_smd_post"],
            "ess_ctrl": ps["ess_ctrl"],
            "max_ctrl_day_w": ps["max_single_ctrl_day_weight"],
            "day_eq_ev_y": ps["day_eq_ev_y"],
            "day_eq_ct_y": ps["day_eq_ct_y"],
            "day_eq_delta": ps["day_eq_delta"],
            "ci_low_95": pb["ci_low_95"],
            "ci_high_95": pb["ci_high_95"],
            "lower_bonferroni": pb["lower_bonferroni"],
            "pos_full_q": f"{ps['pos_full_quarters_ge5']}/{ps['n_full_quarters_ge5']}",
            "ex_best_q_delta": ps["ex_best_quarter_delta"],
            "day_eq_ev_net3": ps["day_eq_ev_net3"],
            "day_eq_ev_net6": ps["day_eq_ev_net6"],
            "c2u_delta": c2u_summary_map[arm]["day_eq_delta"],
            "c2u_lower_bonf": c2u_boot_map[arm]["lower_bonferroni"],
        })

        # Build scorecard inputs
        f_st = next(r for r in funnel_rows if r["arm"] == arm)
        ev_fq = events_labeled.loc[(events_labeled["arm"] == arm) & events_labeled["keep_60m"] & events_labeled["fold"].isin(fq_set)]
        p_diag = _compute_path_diagnostics(ev_fq)
        bal_df = primary_bal_map[arm]
        pfq = primary_pairs_map[arm]
        mdf_fq = primary_matches_c2[arm].loc[primary_matches_c2[arm]["fold"].isin(fq_set)]

        def _dir_bal(lbl: str) -> float:
            if bal_df.empty:
                return np.nan
            s_b = bal_df.loc[(bal_df["slice_type"] == "DIRECTION") & (bal_df["slice_val"] == lbl), "abs_smd_post"]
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
        # Time-of-day split (<11:00 ET => slot_idx < 30; 09:30 + 30*3m = 11:00)
        p_pre = pfq.loc[pfq["slot_idx"] < 29]  # bar_end <= 10:57 -> t0 <= 10:58 < 11:00
        p_post = pfq.loc[pfq["slot_idx"] >= 29]
        tod_stats = {
            "pre11_pairs": int(len(p_pre)),
            "pre11_delta": float(p_pre.groupby("session")["d_y"].mean().mean()) if not p_pre.empty else np.nan,
            "pre11_ev_y": float(p_pre.groupby("session")["ev_y"].mean().mean()) if not p_pre.empty else np.nan,
            "post11_pairs": int(len(p_post)),
            "post11_delta": float(p_post.groupby("session")["d_y"].mean().mean()) if not p_post.empty else np.nan,
            "post11_ev_y": float(p_post.groupby("session")["ev_y"].mean().mean()) if not p_post.empty else np.nan,
        }

        # Horizon table rows
        h_rows_sc = []
        for h in HORIZONS:
            def _h_val(grp_name: str, col: str) -> float:
                r = horizon_df.loc[(horizon_df["arm"] == arm) & (horizon_df["h"] == h) & (horizon_df["control_group"] == grp_name), col]
                return float(r.iloc[0]) if not r.empty else np.nan
            ci_s = f"95% [{pb['ci_low_95']:+.2f}, {pb['ci_high_95']:+.2f}]" if h == 60 else "仅诊断"
            h_rows_sc.append({
                "h": h,
                "n_pairs": int(_h_val("C2", "n_scoreable_pairs")) if np.isfinite(_h_val("C2", "n_scoreable_pairs")) else 0,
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

        # Unmatched summary
        um_sub = pd.DataFrame(unmatched_rows)
        um_a = um_sub.loc[um_sub["arm"] == arm] if not um_sub.empty else pd.DataFrame()
        if not um_a.empty:
            tot_u = int(um_a["n_events"].sum())
            tot_ok = int(um_a["n_label_ok"].sum())
            w_mean = float(np.nansum(um_a["ev_y60_mean"] * um_a["n_label_ok"]) / tot_ok) if tot_ok > 0 else np.nan
            top_rsn = str(um_a.sort_values("n_events", ascending=False).iloc[0]["reason"])
        else:
            tot_u, tot_ok, w_mean, top_rsn = 0, 0, np.nan, "none"
        unmatched_desc = {"n": tot_u, "n_label_ok": tot_ok, "ev_y_mean": w_mean, "top_reason": top_rsn}

        # Sensitivity table rows
        sens_sc = [
            {"label": "主 block_len=5 (10,000次)", "delta": ps["day_eq_delta"], "ci_str": f"[{pb['ci_low_95']:+.2f}, {pb['ci_high_95']:+.2f}]", "lower_bonf": pb["lower_bonferroni"], "valid_str": f"{pb['valid_rate']*100:.1f}%", "note": f"cov_drop={pb['coverage_drop']*100:.2f}pp"},
            {"label": "敏感性 block_len=3 (10,000次)", "delta": ps["day_eq_delta"], "ci_str": f"[{b3['ci_low_95']:+.2f}, {b3['ci_high_95']:+.2f}]", "lower_bonf": b3["lower_bonferroni"], "valid_str": f"{b3['valid_rate']*100:.1f}%", "note": f"cov_drop={b3['coverage_drop']*100:.2f}pp"},
            {"label": "敏感性 block_len=10 (10,000次)", "delta": ps["day_eq_delta"], "ci_str": f"[{b10['ci_low_95']:+.2f}, {b10['ci_high_95']:+.2f}]", "lower_bonf": b10["lower_bonferroni"], "valid_str": f"{b10['valid_rate']*100:.1f}%", "note": f"cov_drop={b10['coverage_drop']*100:.2f}pp"},
            {"label": "匹配种子 1730", "delta": s1730_d, "ci_str": "固定样本重配", "lower_bonf": np.nan, "valid_str": "100.0%", "note": "仅查抽样稳定性"},
            {"label": "匹配种子 1731", "delta": s1731_d, "ci_str": "固定样本重配", "lower_bonf": np.nan, "valid_str": "100.0%", "note": "仅查抽样稳定性"},
            {"label": "Critique A: C2_U 无条件对照", "delta": c2u_summary_map[arm]["day_eq_delta"], "ci_str": f"[{c2u_boot_map[arm]['ci_low_95']:+.2f}, {c2u_boot_map[arm]['ci_high_95']:+.2f}]", "lower_bonf": c2u_boot_map[arm]["lower_bonferroni"], "valid_str": f"{c2u_boot_map[arm]['valid_rate']*100:.1f}%", "note": f"cov={c2u_summary_map[arm]['coverage']*100:.1f}%, ESS={c2u_summary_map[arm]['ess_ctrl']:.1f}"},
        ]

        # Early-exit 726d summary
        ee_a = early_exit_diag.loc[early_exit_diag["arm"] == arm]
        stopped_60 = ee_a.loc[ee_a["path_category"] == "STOPPED_BEFORE_60M"]
        held_60 = ee_a.loc[ee_a["path_category"] == "HELD_THROUGH_60M"]
        other_60 = ee_a.loc[ee_a["path_category"] == "EXITED_OTHER_BEFORE_60M"]
        if not ee_a.empty:
            ee_txt = (
                f"726日总成交 `{len(ee_a)}` 笔：60m 内止损 `{len(stopped_60)}` 笔（均持仓 `{stopped_60['duration_min'].mean():.1f}`m，止损毛损 `{stopped_60['exit_gross_bps'].mean():+.1f}` bps，止损后至 t0+60 顺向反弹 `{stopped_60['post_exit_fav_rebound_bps'].mean():.1f}` bps / 继续逆行 `{stopped_60['post_exit_adv_cont_bps'].mean():.1f}` bps，至 t0+60 收盘净差 `{stopped_60['post_exit_to_60m_close_bps'].mean():+.1f}` bps，反亏为盈比例 `{stopped_60['rebound_beats_loss'].mean()*100:.1f}%`）；"
                f"其他60m内退出 `{len(other_60)}` 笔；持有满 60m `{len(held_60)}` 笔（均 y60 `{held_60['y60_bps'].mean():+.1f}` bps）。"
            )
        else:
            ee_txt = "NA"

        el_a = event_exec_link.loc[event_exec_link["arm"] == arm]
        ex_s = exec_sum_idx.loc[arm]
        exec_link_summary = {
            "filled": int(ex_s["trades"]),
            "risk_rejected": int(el_a["reject_code"].astype(str).str.contains("RISK_BUDGET").sum()),
            "stitched_net_str": f"${ex_s['net_usd']:+.2f}",
            "stitched_gross_str": f"${ex_s['gross_usd']:+.2f}",
            "stitched_fees_str": f"${ex_s['fees_usd']:.2f}",
        }

        plain = (
            f"在 TSLA 11 个完整开发季 (`2023Q3–2026Q1`) 中，`{arm}` 与相似时段/趋势/波动的 `C2` 无信号对照相比，"
            f"未来 60 分钟日均方向配对差为 `{ps['day_eq_delta']:+.2f} bps`（Bonferroni 下界 `{pb['lower_bonferroni']:+.2f} bps`），"
            f"信号自身扣每边 3 bps 后参考均值 `{ps['day_eq_ev_net3']:+.2f} bps`，判定 **`{status}`**；"
            f"附诊断 `C2_U`（含背景连续态）差 `{c2u_summary_map[arm]['day_eq_delta']:+.2f} bps`。"
        )
        supp_ev = f"正差完整季 `{ps['pos_full_quarters_ge5']}/{ps['n_full_quarters_ge5']}`，去最佳季 `{ps['ex_best_quarter_delta']:+.2f} bps`，SMD `{ps['max_abs_smd_pre']:.3f}→{ps['max_abs_smd_post']:.3f}`，ESS `{ps['ess_ctrl']:.1f}`"
        counter = f"Bonferroni 下界 `{pb['lower_bonferroni']:+.2f} bps`；事件自身 3bps 净额 `{ps['day_eq_ev_net3']:+.2f} bps`；未匹配 `{tot_u}` 笔（`{top_rsn}`）；`C2_U` 差 `{c2u_summary_map[arm]['day_eq_delta']:+.2f} bps`；全部数据均为已暴露开发样本。"
        cannot = "不能声称已证实可盈利、可上线或将事件收益累加等同账户收益。"
        nxt = "见 `discussion/001_REPLY_GEMINI.md` 汇总建议（按 E4 分支仅提一项或暂停）。"

        md_txt = render_scorecard_markdown(
            run_id=RUN_ID,
            prereg_hash=prereg_hash,
            data_hash_summary=f"TSLA={verified_inputs['data/sip_3y/TSLA.csv'][:12]},QQQ={verified_inputs['data/sip_3y/QQQ.csv'][:12]}",
            matches_hash=matches_sha256,
            arm=arm,
            symbol="TSLA",
            status=status,
            status_reason=reason,
            plain_summary=plain,
            funnel_stats=f_st,
            primary_c2_summary=ps,
            primary_boot=pb,
            horizon_rows=h_rows_sc,
            fold_df=primary_fold_all_map[arm],
            balance_df=bal_df,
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

    print("\n=== PRIMARY R3-P0 RESULTS (11 Complete Quarters, h=60m, C2) ===")
    print(dec_df[["arm", "status", "n_pairs", "coverage", "max_abs_smd_post", "ess_ctrl", "day_eq_ev_y", "day_eq_ct_y", "day_eq_delta", "lower_bonferroni", "pos_full_q", "day_eq_ev_net3", "c2u_delta"]].to_string(index=False), flush=True)

    # 13. Write SCHEMA.md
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
        "## Re-run Command (writes to a fresh run ID if modified)",
        "```powershell",
        "python -B research/run_r3_p0.py",
        "```",
    ]
    (OUT_DIR / "SCHEMA.md").write_text("\n".join(schema_lines) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t_start
    manifest["elapsed_sec"] = round(elapsed, 2)
    manifest["matches_rows"] = int(len(matches_all))
    manifest["events_rows"] = int(len(events_only))
    manifest["opportunities_rows"] = int(len(opp_score))
    manifest["bootstrap_smoke_sec"] = round(smoke_sec, 2)
    _write_json(OUT_DIR / "manifest.json", manifest)
    print(f"\nDONE R3-P0 in {elapsed:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
