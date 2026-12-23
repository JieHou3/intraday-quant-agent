"""R3-P0 Matched Random Controls, Covariate Balance, Re-Matched Block Bootstrap, and Placebo.

Implements E2 of 07_PREDICTION_STUDY.md plus pre-registered Critique A supplementary control C2_U:
- C0: random distinct dates & random eligible non-event slot (intent_side == 0, ~conflict)
- C1: same exact slot_idx on distinct dates (intent_side == 0, ~conflict)
- C2 (primary): C1 + 4 pre-trigger covariates balanced via train-SD caliper <= 1.0, top-10 nearest
  distinct dates, uniform draw of 3 distinct dates without replacement (w = 1/3 each)
- C2_U (Critique A diagnostic): same as C2, replacing intent_side == 0 with non-same-side-onset
  (~(is_onset & intent_side == event.side)) to diagnose B1 neutral-pool regime conditioning.

Deterministic SHA-256 sub-seeding is used everywhere (never Python built-in hash()).
Matching locks strictly BEFORE forward labels are joined.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from research.event_study import FoldSpec

COVARIATE_NAMES: tuple[str, ...] = (
    "dir_tsla_ret15",
    "prev_atr_pct",
    "dir_qqq_ret15",
    "prev_rel_vol",
)

QUALITY_GATES: dict[str, float] = {
    "min_coverage": 0.70,
    "min_pairs": 100.0,
    "min_event_days": 60.0,
    "min_full_quarters_ge5": 8.0,
    "max_abs_smd": 0.10,
    "min_ess": 60.0,
    "max_single_ctrl_day_weight": 0.10,
}


def derive_subseed(*parts: object) -> int:
    """Deterministic uint64 seed derived via SHA-256 (independent of PYTHONHASHSEED)."""
    msg = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def _compute_cov_matrix(df: pd.DataFrame, direction: np.ndarray | int) -> np.ndarray:
    """Build (N, 4) directional pre-trigger covariate matrix."""
    s = np.asarray(direction, dtype=float)
    r_tsla = df["raw_tsla_ret15"].to_numpy(dtype=float)
    atr_p = df["prev_atr_pct"].to_numpy(dtype=float)
    r_qqq = df["raw_qqq_ret15"].to_numpy(dtype=float)
    rvol = df["prev_rel_vol"].to_numpy(dtype=float)
    return np.column_stack([s * r_tsla, atr_p, s * r_qqq, rvol])


@dataclass(frozen=True)
class FoldStandardizer:
    fold: str
    arm: str
    direction: int
    n_train: int
    mu: np.ndarray
    sd: np.ndarray
    active_mask: np.ndarray
    dropped_cols: tuple[str, ...]
    train_sources: tuple[str, ...]


def fit_fold_standardizers(
    opp: pd.DataFrame,
    fold_specs: list[FoldSpec],
    *,
    arms: tuple[str, ...],
) -> tuple[dict[tuple[str, str, int], FoldStandardizer], pd.DataFrame]:
    """Fit per-(fold, arm, direction) mean and SD strictly on embargoed train_sessions."""
    std_map: dict[tuple[str, str, int], FoldStandardizer] = {}
    rows: list[dict] = []

    for fs in fold_specs:
        tr_set = set(fs.train_sessions)
        for arm in arms:
            sub = opp.loc[
                (opp["arm"] == arm)
                & (opp["session"].isin(tr_set))
                & opp["feature_ready"]
                & opp["context_ready"]
            ]
            # Verify strict no boundary crossing (train_sessions already exclude embargo)
            n_tr = len(sub)
            sources = tuple(sorted(sub["tsla_ret_source"].astype(str).unique().tolist()))
            for s in (1, -1):
                if n_tr < 2:
                    mu = np.zeros(4, dtype=float)
                    sd = np.full(4, np.nan, dtype=float)
                    active = np.zeros(4, dtype=bool)
                    dropped = COVARIATE_NAMES
                else:
                    X = _compute_cov_matrix(sub, s)
                    mu = np.nanmean(X, axis=0)
                    sd = np.nanstd(X, axis=0, ddof=1)
                    active = np.isfinite(sd) & (sd > 1e-12)
                    dropped = tuple(COVARIATE_NAMES[k] for k in range(4) if not active[k])
                std_obj = FoldStandardizer(
                    fold=fs.fold,
                    arm=arm,
                    direction=s,
                    n_train=n_tr,
                    mu=mu,
                    sd=sd,
                    active_mask=active,
                    dropped_cols=dropped,
                    train_sources=sources,
                )
                std_map[(fs.fold, arm, s)] = std_obj
                rec: dict[str, Any] = {
                    "fold": fs.fold,
                    "arm": arm,
                    "direction": s,
                    "n_train": n_tr,
                    "dropped_cols": ";".join(dropped),
                    "train_sources": ";".join(sources),
                }
                for k, cname in enumerate(COVARIATE_NAMES):
                    rec[f"mu_{cname}"] = float(mu[k])
                    rec[f"sd_{cname}"] = float(sd[k]) if np.isfinite(sd[k]) else np.nan
                    rec[f"active_{cname}"] = bool(active[k])
                rows.append(rec)

    return std_map, pd.DataFrame(rows)


def _standardize_rows(X: np.ndarray, std: FoldStandardizer) -> np.ndarray:
    Z = np.full_like(X, np.nan, dtype=float)
    for k in range(X.shape[1]):
        if std.active_mask[k]:
            Z[:, k] = (X[:, k] - std.mu[k]) / std.sd[k]
        else:
            Z[:, k] = 0.0
    return Z


@dataclass
class BootstrapCacheEntry:
    event_id: str
    fold: str
    session: str
    day_idx: int
    direction: int
    slot_idx: int
    event_label_ok: bool
    event_y: float
    # Sorted by distance ascending, distinct original days excluded event's own day
    cand_day_idx: np.ndarray
    cand_label_ok: np.ndarray
    cand_y: np.ndarray


def match_events_for_arm_horizon(
    opp_arm: pd.DataFrame,
    std_map: dict[tuple[str, str, int], FoldStandardizer],
    *,
    arm: str,
    h: int,
    control_group: str,
    event_mask: np.ndarray,
    seed: int = 1729,
    caliper: float = 1.0,
    top_k_dates: int = 10,
    n_controls: int = 3,
    folds_filter: set[str] | None = None,
    return_c2_candidates: bool = False,
) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Perform locked pre-outcome matching for one (arm, h, control_group).

    control_group in {"C0", "C1", "C2", "C2_U"}.
    NEVER reads any forward outcome columns.
    Returns (matches_df, optional cand_cache_by_event_id).
    """
    if control_group not in ("C0", "C1", "C2", "C2_U"):
        raise ValueError(f"Unknown control_group: {control_group}")

    ev_df = opp_arm.loc[event_mask].copy()
    if folds_filter is not None:
        ev_df = ev_df.loc[ev_df["fold"].isin(folds_filter)]
    ev_df = ev_df.sort_values(["fold", "session", "slot_idx", "intent_side"]).reset_index(drop=True)

    # Pre-index eligible control pools by fold (purely ex-ante!)
    clock_col = f"clock_eligible_{h}"
    base_pool_mask = (
        opp_arm["feature_ready"].to_numpy(dtype=bool)
        & (~opp_arm["conflict"].to_numpy(dtype=bool))
        & opp_arm[clock_col].to_numpy(dtype=bool)
    )
    if control_group in ("C0", "C1", "C2"):
        pool_mask = base_pool_mask & (opp_arm["intent_side"].to_numpy(dtype=np.int8) == 0)
    else:
        # C2_U: unconditional non-same-side-onset (filtered per event direction below)
        pool_mask = base_pool_mask

    pool_df = opp_arm.loc[pool_mask].copy().sort_values(["fold", "session", "slot_idx"]).reset_index(drop=True)
    if folds_filter is not None:
        pool_df = pool_df.loc[pool_df["fold"].isin(folds_filter)].reset_index(drop=True)

    # Group pool indices by (fold, is_early_close) and (fold, is_early_close, slot_idx)
    pool_by_fe: dict[tuple[str, bool], pd.DataFrame] = {}
    pool_by_fes: dict[tuple[str, bool, int], pd.DataFrame] = {}
    pool_by_fes_src: dict[tuple[str, bool, int, str], pd.DataFrame] = {}
    if not pool_df.empty:
        for (f_val, e_val), g in pool_df.groupby(["fold", "is_early_close"], sort=False):
            pool_by_fe[(str(f_val), bool(e_val))] = g.reset_index(drop=True)
            if control_group in ("C1", "C2", "C2_U"):
                for sl_val, gs in g.groupby("slot_idx", sort=False):
                    gs_r = gs.reset_index(drop=True)
                    pool_by_fes[(str(f_val), bool(e_val), int(sl_val))] = gs_r
                    if control_group in ("C2", "C2_U"):
                        gc = gs_r.loc[gs_r["context_ready"]].reset_index(drop=True)
                        if not gc.empty:
                            for src_val, gsrc in gc.groupby("tsla_ret_source", sort=False):
                                pool_by_fes_src[(str(f_val), bool(e_val), int(sl_val), str(src_val))] = gsrc.reset_index(drop=True)

    match_rows: list[dict] = []
    cand_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # Pre-cache standardized candidate matrices keyed by (fold, is_early, slot, src, direction)
    std_pool_cache: dict[tuple[str, bool, int, str, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_std_pool(f_val: str, e_val: bool, sl_val: int, src_val: str, s_dir: int):
        key = (f_val, e_val, sl_val, src_val, s_dir)
        if key in std_pool_cache:
            return std_pool_cache[key]
        gsrc = pool_by_fes_src.get((f_val, e_val, sl_val, src_val))
        std = std_map.get((f_val, arm, s_dir))
        if gsrc is None or gsrc.empty or std is None or not np.any(std.active_mask):
            val = (np.empty((0, 4)), np.empty(0, dtype=object), np.empty(0, dtype=object), np.empty(0, dtype=bool), np.empty(0, dtype=np.int8))
            std_pool_cache[key] = val
            return val
        X_c = _compute_cov_matrix(gsrc, s_dir)
        Z_c = _standardize_rows(X_c, std)
        val = (
            Z_c,
            gsrc["session"].to_numpy(),
            gsrc["opp_id"].to_numpy(),
            gsrc["is_onset"].to_numpy(dtype=bool),
            gsrc["intent_side"].to_numpy(dtype=np.int8),
        )
        std_pool_cache[key] = val
        return val

    for row in ev_df.itertuples(index=False):
        eid = str(row.event_id)
        f_val = str(row.fold)
        s_val = str(row.session)
        e_val = bool(row.is_early_close)
        sl_val = int(row.slot_idx)
        s_dir = int(row.intent_side)
        src_val = str(row.tsla_ret_source)
        ctx_ok = bool(row.context_ready)
        base_rec = {
            "arm": arm,
            "h": int(h),
            "control_group": control_group,
            "event_id": eid,
            "event_opp_id": str(row.opp_id),
            "fold": f_val,
            "is_partial_fold": bool(row.is_partial_fold),
            "session": s_val,
            "slot_idx": sl_val,
            "is_early_close": e_val,
            "direction": s_dir,
            "tsla_ret_source": src_val,
            "context_ready": ctx_ok,
        }

        if control_group == "C0":
            g = pool_by_fe.get((f_val, e_val))
            if g is None or g.empty:
                match_rows.append({**base_rec, "matched": False, "unmatched_reason": "EMPTY_POOL", "n_avail_dates": 0, "n_caliper_dates": 0})
                continue
            cand_sess = g["session"].to_numpy()
            other_mask = cand_sess != s_val
            u_dates = np.sort(np.unique(cand_sess[other_mask]))
            if len(u_dates) < n_controls:
                match_rows.append({**base_rec, "matched": False, "unmatched_reason": "LT3_CONTROL_DATES", "n_avail_dates": int(len(u_dates)), "n_caliper_dates": int(len(u_dates))})
                continue
            rng = np.random.default_rng(derive_subseed(seed, eid, h, control_group, 0))
            picked_dates = rng.choice(u_dates, size=n_controls, replace=False)
            g_other = g.loc[other_mask]
            for j, pd_str in enumerate(picked_dates):
                d_sub = g_other.loc[g_other["session"] == pd_str]
                pick_idx = int(rng.integers(0, len(d_sub)))
                c_row = d_sub.iloc[pick_idx]
                match_rows.append({
                    **base_rec,
                    "matched": True,
                    "unmatched_reason": "",
                    "n_avail_dates": int(len(u_dates)),
                    "n_caliper_dates": int(len(u_dates)),
                    "ctrl_rank": j + 1,
                    "ctrl_opp_id": str(c_row["opp_id"]),
                    "ctrl_session": str(c_row["session"]),
                    "ctrl_slot_idx": int(c_row["slot_idx"]),
                    "ctrl_weight": 1.0 / n_controls,
                    "ctrl_dist": np.nan,
                    "out_of_train_support": False,
                })
        elif control_group == "C1":
            g = pool_by_fes.get((f_val, e_val, sl_val))
            if g is None or g.empty:
                match_rows.append({**base_rec, "matched": False, "unmatched_reason": "EMPTY_SLOT_POOL", "n_avail_dates": 0, "n_caliper_dates": 0})
                continue
            cand_sess = g["session"].to_numpy()
            other_mask = cand_sess != s_val
            if not np.any(other_mask):
                match_rows.append({**base_rec, "matched": False, "unmatched_reason": "LT3_CONTROL_DATES", "n_avail_dates": 0, "n_caliper_dates": 0})
                continue
            sub_s = cand_sess[other_mask]
            sub_o = g["opp_id"].to_numpy()[other_mask]
            # One row per distinct date (exact same slot_idx)
            order = np.argsort(sub_s, kind="mergesort")
            sub_s = sub_s[order]
            sub_o = sub_o[order]
            if len(sub_s) < n_controls:
                match_rows.append({**base_rec, "matched": False, "unmatched_reason": "LT3_CONTROL_DATES", "n_avail_dates": int(len(sub_s)), "n_caliper_dates": int(len(sub_s))})
                continue
            rng = np.random.default_rng(derive_subseed(seed, eid, h, control_group, 0))
            picked_idx = rng.choice(len(sub_s), size=n_controls, replace=False)
            for j, pi in enumerate(picked_idx):
                match_rows.append({
                    **base_rec,
                    "matched": True,
                    "unmatched_reason": "",
                    "n_avail_dates": int(len(sub_s)),
                    "n_caliper_dates": int(len(sub_s)),
                    "ctrl_rank": j + 1,
                    "ctrl_opp_id": str(sub_o[pi]),
                    "ctrl_session": str(sub_s[pi]),
                    "ctrl_slot_idx": sl_val,
                    "ctrl_weight": 1.0 / n_controls,
                    "ctrl_dist": np.nan,
                    "out_of_train_support": False,
                })
        else:
            # C2 or C2_U
            if not ctx_ok:
                match_rows.append({**base_rec, "matched": False, "unmatched_reason": "MISSING_EVENT_CONTEXT", "n_avail_dates": 0, "n_caliper_dates": 0})
                continue
            std = std_map.get((f_val, arm, s_dir))
            if std is None or not np.any(std.active_mask):
                match_rows.append({**base_rec, "matched": False, "unmatched_reason": "NO_TRAIN_STD", "n_avail_dates": 0, "n_caliper_dates": 0})
                continue
            out_sup = src_val not in std.train_sources

            Z_c, c_sess, c_opp, c_onset, c_side = _get_std_pool(f_val, e_val, sl_val, src_val, s_dir)
            if len(c_sess) == 0:
                match_rows.append({**base_rec, "matched": False, "unmatched_reason": "EMPTY_CTX_SLOT_POOL", "n_avail_dates": 0, "n_caliper_dates": 0, "out_of_train_support": out_sup})
                continue

            mask_c = c_sess != s_val
            if control_group == "C2_U":
                mask_c = mask_c & (~(c_onset & (c_side == s_dir)))
            n_avail = int(np.sum(mask_c))
            if n_avail < n_controls:
                match_rows.append({**base_rec, "matched": False, "unmatched_reason": "LT3_AVAIL_DATES", "n_avail_dates": n_avail, "n_caliper_dates": 0, "out_of_train_support": out_sup})
                continue

            x_e = np.array([[
                s_dir * float(row.raw_tsla_ret15),
                float(row.prev_atr_pct),
                s_dir * float(row.raw_qqq_ret15),
                float(row.prev_rel_vol),
            ]], dtype=float)
            z_e = _standardize_rows(x_e, std)[0]
            active_idx = np.flatnonzero(std.active_mask)

            Z_sub = Z_c[mask_c][:, active_idx]
            diff = np.abs(Z_sub - z_e[active_idx])
            pass_cal = np.all(diff <= caliper + 1e-12, axis=1)
            n_pass = int(np.sum(pass_cal))
            if n_pass < n_controls:
                match_rows.append({**base_rec, "matched": False, "unmatched_reason": "LT3_CALIPER_DATES", "n_avail_dates": n_avail, "n_caliper_dates": n_pass, "out_of_train_support": out_sup})
                continue

            s_pass = c_sess[mask_c][pass_cal]
            o_pass = c_opp[mask_c][pass_cal]
            d_pass = np.sqrt(np.sum(diff[pass_cal] ** 2, axis=1))
            # Stable tie-break: rounded Euclidean distance, then session date ascending
            d_round = np.round(d_pass, 12)
            order = np.lexsort((s_pass, d_round))
            s_sorted = s_pass[order]
            o_sorted = o_pass[order]
            d_sorted = d_pass[order]

            if return_c2_candidates:
                cand_cache[eid] = (s_sorted, o_sorted, d_sorted)

            top_n = min(top_k_dates, n_pass)
            rng = np.random.default_rng(derive_subseed(seed, eid, h, control_group, 0))
            picked_pos = rng.choice(top_n, size=n_controls, replace=False)
            for j, pp in enumerate(picked_pos):
                match_rows.append({
                    **base_rec,
                    "matched": True,
                    "unmatched_reason": "",
                    "n_avail_dates": n_avail,
                    "n_caliper_dates": n_pass,
                    "ctrl_rank": j + 1,
                    "ctrl_opp_id": str(o_sorted[pp]),
                    "ctrl_session": str(s_sorted[pp]),
                    "ctrl_slot_idx": sl_val,
                    "ctrl_weight": 1.0 / n_controls,
                    "ctrl_dist": float(d_sorted[pp]),
                    "out_of_train_support": out_sup,
                })

    return pd.DataFrame(match_rows), cand_cache


def compute_matches_hash(matches_df: pd.DataFrame) -> str:
    """Order-stable SHA-256 hash of locked matches table (purely pre-outcome columns)."""
    cols = [
        "arm", "h", "control_group", "event_id", "fold", "session", "slot_idx", "direction",
        "matched", "unmatched_reason", "ctrl_rank", "ctrl_opp_id", "ctrl_session", "ctrl_weight",
    ]
    present = [c for c in cols if c in matches_df.columns]
    tmp = matches_df[present].copy()
    if "ctrl_rank" in tmp.columns:
        tmp["ctrl_rank"] = tmp["ctrl_rank"].fillna(0).astype(int)
    if "ctrl_opp_id" in tmp.columns:
        tmp["ctrl_opp_id"] = tmp["ctrl_opp_id"].fillna("").astype(str)
    if "ctrl_session" in tmp.columns:
        tmp["ctrl_session"] = tmp["ctrl_session"].fillna("").astype(str)
    if "ctrl_weight" in tmp.columns:
        tmp["ctrl_weight"] = tmp["ctrl_weight"].fillna(0.0).round(12)
    sort_cols = [c for c in ("arm", "h", "control_group", "event_id", "ctrl_rank") if c in tmp.columns]
    tmp = tmp.sort_values(sort_cols, kind="mergesort")
    payload = tmp.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _attach_pair_outcomes(
    matches_df: pd.DataFrame,
    unsigned_paths: pd.DataFrame,
    opp_meta: pd.DataFrame,
    *,
    h: int,
    notional_usd: float = 3000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join forward outcomes AFTER matches are locked; never substitutes missing labels."""
    if matches_df.empty:
        return matches_df.copy(), pd.DataFrame()

    m = matches_df.loc[matches_df["matched"]].copy()
    if m.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Map opp_id -> (session, slot_idx, raw_tsla_ret15, prev_atr_pct, raw_qqq_ret15, prev_rel_vol, prev_bar_close)
    meta_cols = [
        "opp_id", "session", "slot_idx",
        "raw_tsla_ret15", "prev_atr_pct", "raw_qqq_ret15", "prev_rel_vol",
    ]
    om = opp_meta[meta_cols].drop_duplicates(subset=["opp_id"])

    # Unsigned path lookup by (session, slot_idx)
    up = unsigned_paths[[
        "session", "slot_idx", "P", "prev_bar_close", f"status_{h}", f"C_{h}",
    ]].drop_duplicates(subset=["session", "slot_idx"])

    # Join event meta & path
    m = m.merge(
        om.rename(columns={
            "opp_id": "event_opp_id",
            "session": "_es", "slot_idx": "_ek",
            "raw_tsla_ret15": "ev_raw_tsla_ret15",
            "prev_atr_pct": "ev_prev_atr_pct",
            "raw_qqq_ret15": "ev_raw_qqq_ret15",
            "prev_rel_vol": "ev_prev_rel_vol",
        }),
        on="event_opp_id",
        how="left",
    ).merge(
        up.rename(columns={
            "session": "_es", "slot_idx": "_ek",
            "P": "ev_P", "prev_bar_close": "ev_prev_close",
            f"status_{h}": "ev_label_status", f"C_{h}": "ev_C_h",
        }),
        on=["_es", "_ek"],
        how="left",
    ).merge(
        om.rename(columns={
            "opp_id": "ctrl_opp_id",
            "session": "_cs", "slot_idx": "_ck",
            "raw_tsla_ret15": "ct_raw_tsla_ret15",
            "prev_atr_pct": "ct_prev_atr_pct",
            "raw_qqq_ret15": "ct_raw_qqq_ret15",
            "prev_rel_vol": "ct_prev_rel_vol",
        }),
        on="ctrl_opp_id",
        how="left",
    ).merge(
        up.rename(columns={
            "session": "_cs", "slot_idx": "_ck",
            "P": "ct_P", "prev_bar_close": "ct_prev_close",
            f"status_{h}": "ct_label_status", f"C_{h}": "ct_C_h",
        }),
        on=["_cs", "_ck"],
        how="left",
    )

    s = m["direction"].to_numpy(dtype=float)
    ev_ok = (m["ev_label_status"].to_numpy() == "complete")
    ct_ok = (m["ct_label_status"].to_numpy() == "complete")
    ev_ratio = np.where(ev_ok, m["ev_C_h"].to_numpy(dtype=float) / m["ev_P"].to_numpy(dtype=float), np.nan)
    ct_ratio = np.where(ct_ok, m["ct_C_h"].to_numpy(dtype=float) / m["ct_P"].to_numpy(dtype=float), np.nan)
    m["ev_y"] = np.where(ev_ok, 10000.0 * s * (ev_ratio - 1.0), np.nan)
    m["ct_y"] = np.where(ct_ok, 10000.0 * s * (ct_ratio - 1.0), np.nan)
    m["ev_win"] = np.where(ev_ok, m["ev_y"] > 0.0, False)
    m["ct_win"] = np.where(ct_ok, m["ct_y"] > 0.0, False)
    for b in (3.0, 6.0):
        tag = str(int(b))
        m[f"ev_y_net_{tag}"] = np.where(ev_ok, m["ev_y"] - b * (1.0 + ev_ratio), np.nan)
        m[f"ct_y_net_{tag}"] = np.where(ct_ok, m["ct_y"] - b * (1.0 + ct_ratio), np.nan)
    ev_q = np.where(ev_ok, np.floor(notional_usd / m["ev_P"].to_numpy(dtype=float)), 0.0)
    m["ev_y_net_legacy035"] = np.where(ev_ok & (ev_q > 0), m["ev_y"] - 10000.0 * 0.70 / (ev_q * m["ev_P"].to_numpy(dtype=float)), np.nan)
    m["ev_trigger_impulse_bps"] = np.where(
        np.isfinite(m["ev_P"]) & np.isfinite(m["ev_prev_close"]) & (m["ev_prev_close"] > 0),
        10000.0 * s * (m["ev_P"] / m["ev_prev_close"] - 1.0),
        np.nan,
    )
    m["ct_trigger_impulse_bps"] = np.where(
        np.isfinite(m["ct_P"]) & np.isfinite(m["ct_prev_close"]) & (m["ct_prev_close"] > 0),
        10000.0 * s * (m["ct_P"] / m["ct_prev_close"] - 1.0),
        np.nan,
    )

    m["pair_row_ok"] = ev_ok & ct_ok
    # Entire event pair is scoreable ONLY if event AND ALL matched controls have complete labels
    all_ok_by_ev = m.groupby("event_id")["pair_row_ok"].transform("all")
    m["pair_scoreable"] = all_ok_by_ev

    # Aggregate per-event paired record
    scoreable_rows = m.loc[m["pair_scoreable"]].copy()
    if scoreable_rows.empty:
        return m, pd.DataFrame()

    # Weighted control mean per event (w = 1/3 each)
    scoreable_rows["w_ct_y"] = scoreable_rows["ctrl_weight"] * scoreable_rows["ct_y"]
    scoreable_rows["w_ct_win"] = scoreable_rows["ctrl_weight"] * scoreable_rows["ct_win"].astype(float)
    scoreable_rows["w_ct_net3"] = scoreable_rows["ctrl_weight"] * scoreable_rows["ct_y_net_3"]
    scoreable_rows["w_ct_net6"] = scoreable_rows["ctrl_weight"] * scoreable_rows["ct_y_net_6"]
    scoreable_rows["w_ct_imp"] = scoreable_rows["ctrl_weight"] * scoreable_rows["ct_trigger_impulse_bps"]

    pairs = scoreable_rows.groupby("event_id", as_index=False).agg(
        arm=("arm", "first"),
        h=("h", "first"),
        control_group=("control_group", "first"),
        fold=("fold", "first"),
        is_partial_fold=("is_partial_fold", "first"),
        session=("session", "first"),
        slot_idx=("slot_idx", "first"),
        is_early_close=("is_early_close", "first"),
        direction=("direction", "first"),
        ev_y=("ev_y", "first"),
        ev_win=("ev_win", "first"),
        ev_y_net_3=("ev_y_net_3", "first"),
        ev_y_net_6=("ev_y_net_6", "first"),
        ev_y_net_legacy035=("ev_y_net_legacy035", "first"),
        ev_trigger_impulse_bps=("ev_trigger_impulse_bps", "first"),
        ct_y=("w_ct_y", "sum"),
        ct_win=("w_ct_win", "sum"),
        ct_y_net_3=("w_ct_net3", "sum"),
        ct_y_net_6=("w_ct_net6", "sum"),
        ct_trigger_impulse_bps=("w_ct_imp", "sum"),
        ev_raw_tsla_ret15=("ev_raw_tsla_ret15", "first"),
        ev_prev_atr_pct=("ev_prev_atr_pct", "first"),
        ev_raw_qqq_ret15=("ev_raw_qqq_ret15", "first"),
        ev_prev_rel_vol=("ev_prev_rel_vol", "first"),
        n_ctrls=("ctrl_rank", "count"),
        mean_dist=("ctrl_dist", "mean"),
    )
    pairs["d_y"] = pairs["ev_y"] - pairs["ct_y"]
    pairs["d_net3"] = pairs["ev_y_net_3"] - pairs["ct_y_net_3"]
    pairs["d_net6"] = pairs["ev_y_net_6"] - pairs["ct_y_net_6"]
    return m, pairs


def compute_day_equal_weights(pairs: pd.DataFrame) -> np.ndarray:
    """Compute alpha_i = 1 / (D_score * m_{d(i)}) summing to 1.0."""
    if pairs.empty:
        return np.array([], dtype=float)
    counts = pairs.groupby("session")["event_id"].transform("count").to_numpy(dtype=float)
    n_days = float(pairs["session"].nunique())
    return 1.0 / (n_days * counts)


def compute_reuse_stats(matched_rows: pd.DataFrame, pairs: pd.DataFrame) -> dict[str, float]:
    """Compute unique control ESS, max reuse count, max single control day weight, top-5 day weight."""
    if matched_rows.empty or pairs.empty:
        return {
            "n_unique_ctrl": 0,
            "max_reuse_count": 0,
            "ess_ctrl": 0.0,
            "max_single_ctrl_day_weight": 1.0,
            "top5_ctrl_days_weight": 1.0,
        }
    alpha = compute_day_equal_weights(pairs)
    alpha_map = dict(zip(pairs["event_id"], alpha))
    sub = matched_rows.loc[matched_rows["pair_scoreable"]].copy()
    sub["alpha"] = sub["event_id"].map(alpha_map).to_numpy(dtype=float)
    sub["w_induced"] = sub["alpha"] * sub["ctrl_weight"].to_numpy(dtype=float)

    by_ctrl = sub.groupby("ctrl_opp_id")["w_induced"].sum()
    by_ctrl_n = sub.groupby("ctrl_opp_id")["event_id"].count()
    w_arr = by_ctrl.to_numpy(dtype=float)
    w_sum = float(np.sum(w_arr))
    w_sq = float(np.sum(w_arr * w_arr))
    ess = (w_sum * w_sum / w_sq) if w_sq > 0 else 0.0

    by_day = sub.groupby("ctrl_session")["w_induced"].sum().sort_values(ascending=False)
    day_tot = float(by_day.sum())
    max_day_w = float(by_day.iloc[0] / day_tot) if day_tot > 0 else 1.0
    top5_w = float(by_day.iloc[:5].sum() / day_tot) if day_tot > 0 else 1.0

    return {
        "n_unique_ctrl": int(len(by_ctrl)),
        "max_reuse_count": int(by_ctrl_n.max()),
        "ess_ctrl": ess,
        "max_single_ctrl_day_weight": max_day_w,
        "top5_ctrl_days_weight": top5_w,
    }


def compute_smd_balance(
    matched_rows: pd.DataFrame,
    pairs: pd.DataFrame,
    pre_pool_opp: pd.DataFrame,
    std_map: dict[tuple[str, str, int], FoldStandardizer],
    *,
    arm: str,
    h: int,
    control_group: str,
    folds_filter: set[str] | None = None,
) -> pd.DataFrame:
    """Compute pre-match (C1-eligible pool vs events) and post-match (weighted controls vs events) SMD."""
    if pairs.empty:
        return pd.DataFrame()
    sub = matched_rows.loc[matched_rows["pair_scoreable"]].copy()
    alpha = compute_day_equal_weights(pairs)
    alpha_map = dict(zip(pairs["event_id"], alpha))
    sub["alpha"] = sub["event_id"].map(alpha_map).to_numpy(dtype=float)
    sub["w_ct"] = sub["alpha"] * sub["ctrl_weight"].to_numpy(dtype=float)

    # Use direction-matched training SD pooled across scoreable pairs' folds (or per-row scaled SD)
    # Per E2.2.4: SMD = (event_mean - ctrl_mean) / train_sd. Compute on standardized scale per fold/dir
    # which equals exact (mean_e - mean_c) / sd_train(fold, dir) inside every (fold, dir), and aggregates cleanly!
    def _std_diff_cols(df_in: pd.DataFrame, prefix: str) -> np.ndarray:
        vals = np.column_stack([
            df_in["direction"].to_numpy(dtype=float) * df_in[f"{prefix}_raw_tsla_ret15"].to_numpy(dtype=float),
            df_in[f"{prefix}_prev_atr_pct"].to_numpy(dtype=float),
            df_in["direction"].to_numpy(dtype=float) * df_in[f"{prefix}_raw_qqq_ret15"].to_numpy(dtype=float),
            df_in[f"{prefix}_prev_rel_vol"].to_numpy(dtype=float),
        ])
        out = np.full_like(vals, np.nan)
        folds = df_in["fold"].to_numpy()
        dirs = df_in["direction"].to_numpy(dtype=int)
        for i in range(len(df_in)):
            st = std_map.get((str(folds[i]), arm, int(dirs[i])))
            if st is None:
                continue
            for k in range(4):
                if st.active_mask[k] and np.isfinite(vals[i, k]):
                    out[i, k] = (vals[i, k] - st.mu[k]) / st.sd[k]
        return out

    # Event standardized matrix (one row per scoreable pair)
    ev_rows = sub.drop_duplicates(subset=["event_id"]).copy()
    ev_alpha = ev_rows["alpha"].to_numpy(dtype=float)
    ev_Z = _std_diff_cols(ev_rows, "ev")
    ct_Z = _std_diff_cols(sub, "ct")
    ct_w = sub["w_ct"].to_numpy(dtype=float)

    # Pre-match baseline: same-slot eligible non-event pool inside same (fold, early_close, slot)
    # Build per-fold standardized mean of eligible non-event pool rows
    pool_sub = pre_pool_opp.loc[
        pre_pool_opp["feature_ready"]
        & (~pre_pool_opp["conflict"])
        & pre_pool_opp[f"clock_eligible_{h}"]
        & pre_pool_opp["context_ready"]
    ]
    if control_group in ("C0", "C1", "C2"):
        pool_sub = pool_sub.loc[pool_sub["intent_side"] == 0]
    if folds_filter is not None:
        pool_sub = pool_sub.loc[pool_sub["fold"].isin(folds_filter)]

    # Group pool averages by (fold, slot_idx) for pre-match comparison
    pool_grp_cache: dict[tuple[str, int, int], np.ndarray] = {}
    if not pool_sub.empty:
        for (fv, sv), g in pool_sub.groupby(["fold", "slot_idx"], sort=False):
            for dv in (1, -1):
                st = std_map.get((str(fv), arm, dv))
                if st is None:
                    continue
                X = _compute_cov_matrix(g, dv)
                Z = _standardize_rows(X, st)
                pool_grp_cache[(str(fv), int(sv), dv)] = np.nanmean(Z, axis=0)

    def _compute_slice_rows(slice_type: str, slice_val: str, ev_mask: np.ndarray, ct_mask: np.ndarray) -> list[dict]:
        rows_out = []
        w_e = ev_alpha[ev_mask]
        w_c = ct_w[ct_mask]
        if w_e.sum() <= 0 or w_c.sum() <= 0:
            return rows_out
        w_e = w_e / w_e.sum()
        w_c = w_c / w_c.sum()
        # Pre-match expected pool standardized mean weighted identically to events
        pre_c_mat = np.full((int(ev_mask.sum()), 4), np.nan)
        ev_sl = ev_rows.loc[ev_mask]
        for idx_i, r_e in enumerate(ev_sl.itertuples(index=False)):
            arr = pool_grp_cache.get((str(r_e.fold), int(r_e.slot_idx), int(r_e.direction)))
            if arr is not None:
                pre_c_mat[idx_i] = arr

        for k, cname in enumerate(COVARIATE_NAMES):
            ez = ev_Z[ev_mask, k]
            cz = ct_Z[ct_mask, k]
            pz = pre_c_mat[:, k]
            ok_e = np.isfinite(ez)
            ok_c = np.isfinite(cz)
            ok_p = np.isfinite(pz)
            ev_m = float(np.sum(w_e[ok_e] * ez[ok_e]) / np.sum(w_e[ok_e])) if ok_e.any() else np.nan
            ct_m = float(np.sum(w_c[ok_c] * cz[ok_c]) / np.sum(w_c[ok_c])) if ok_c.any() else np.nan
            pr_m = float(np.sum(w_e[ok_p] * pz[ok_p]) / np.sum(w_e[ok_p])) if ok_p.any() else np.nan
            rows_out.append({
                "arm": arm,
                "h": h,
                "control_group": control_group,
                "slice_type": slice_type,
                "slice_val": slice_val,
                "covariate": cname,
                "n_events": int(ev_mask.sum()),
                "smd_pre": float(ev_m - pr_m) if np.isfinite(ev_m) and np.isfinite(pr_m) else np.nan,
                "smd_post": float(ev_m - ct_m) if np.isfinite(ev_m) and np.isfinite(ct_m) else np.nan,
                "abs_smd_pre": float(abs(ev_m - pr_m)) if np.isfinite(ev_m) and np.isfinite(pr_m) else np.nan,
                "abs_smd_post": float(abs(ev_m - ct_m)) if np.isfinite(ev_m) and np.isfinite(ct_m) else np.nan,
            })
        return rows_out

    all_rows: list[dict] = []
    e_all = np.ones(len(ev_rows), dtype=bool)
    c_all = np.ones(len(sub), dtype=bool)
    all_rows.extend(_compute_slice_rows("ALL", "ALL", e_all, c_all))

    for d_val, d_lbl in ((1, "LONG"), (-1, "SHORT")):
        em = ev_rows["direction"].to_numpy(dtype=int) == d_val
        cm = sub["direction"].to_numpy(dtype=int) == d_val
        if em.any() and cm.any():
            all_rows.extend(_compute_slice_rows("DIRECTION", d_lbl, em, cm))

    for f_val in sorted(ev_rows["fold"].astype(str).unique()):
        em = ev_rows["fold"].astype(str).to_numpy() == f_val
        cm = sub["fold"].astype(str).to_numpy() == f_val
        if em.any() and cm.any():
            all_rows.extend(_compute_slice_rows("FOLD", f_val, em, cm))

    return pd.DataFrame(all_rows)


def summarize_pairs(
    pairs: pd.DataFrame,
    *,
    matched_rows: pd.DataFrame,
    n_deoverlapped_clock_eligible: int,
    balance_df: pd.DataFrame,
    full_quarters: list[str],
    check_gates: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute day-equal primary summary, quality gates, and per-fold table."""
    if pairs.empty:
        return {
            "n_eligible_events": int(n_deoverlapped_clock_eligible),
            "n_scoreable_pairs": 0,
            "coverage": 0.0,
            "n_event_days": 0,
            "n_full_quarters_ge5": 0,
            "pos_full_quarters_ge5": 0,
            "day_eq_ev_y": np.nan,
            "day_eq_ct_y": np.nan,
            "day_eq_delta": np.nan,
            "event_eq_delta": np.nan,
            "median_delta": np.nan,
            "day_eq_ev_win": np.nan,
            "day_eq_ct_win": np.nan,
            "day_eq_ev_net3": np.nan,
            "day_eq_ev_net6": np.nan,
            "day_eq_ev_net_legacy035": np.nan,
            "day_eq_d_net3": np.nan,
            "ex_best_quarter_delta": np.nan,
            "best_quarter": "",
            "max_abs_smd_pre": np.nan,
            "max_abs_smd_post": np.nan,
            "worst_covariate": "",
            "n_unique_ctrl": 0,
            "max_reuse_count": 0,
            "ess_ctrl": 0.0,
            "max_single_ctrl_day_weight": 1.0,
            "top5_ctrl_days_weight": 1.0,
            "quality_ok": False,
            "quality_failures": "NO_SCOREABLE_PAIRS",
        }, pd.DataFrame()

    # Day-equal within-session averages
    day_df = pairs.groupby(["fold", "is_partial_fold", "session"], as_index=False).agg(
        n_events=("event_id", "count"),
        ev_y=("ev_y", "mean"),
        ct_y=("ct_y", "mean"),
        d_y=("d_y", "mean"),
        ev_win=("ev_win", "mean"),
        ct_win=("ct_win", "mean"),
        ev_net3=("ev_y_net_3", "mean"),
        ev_net6=("ev_y_net_6", "mean"),
        ev_net_leg=("ev_y_net_legacy035", "mean"),
        d_net3=("d_net3", "mean"),
    )

    n_pairs = int(len(pairs))
    n_days = int(len(day_df))
    cov = float(n_pairs / n_deoverlapped_clock_eligible) if n_deoverlapped_clock_eligible > 0 else 0.0

    # Per-fold summary (day-equal within each fold)
    fold_rows: list[dict] = []
    for fv, gd in day_df.groupby("fold", sort=True):
        fp = pairs.loc[pairs["fold"] == fv]
        fold_rows.append({
            "arm": str(pairs["arm"].iloc[0]),
            "h": int(pairs["h"].iloc[0]),
            "control_group": str(pairs["control_group"].iloc[0]),
            "fold": str(fv),
            "is_partial_fold": bool(gd["is_partial_fold"].iloc[0]),
            "n_pairs": int(len(fp)),
            "n_event_days": int(len(gd)),
            "day_eq_ev_y": float(gd["ev_y"].mean()),
            "day_eq_ct_y": float(gd["ct_y"].mean()),
            "day_eq_delta": float(gd["d_y"].mean()),
            "event_eq_delta": float(fp["d_y"].mean()),
            "day_eq_ev_net3": float(gd["ev_net3"].mean()),
            "day_eq_ev_net6": float(gd["ev_net6"].mean()),
            "day_eq_ev_win": float(gd["ev_win"].mean()),
            "day_eq_ct_win": float(gd["ct_win"].mean()),
            "ge5_pairs": int(len(fp)) >= 5,
            "pos_delta_ge5": (int(len(fp)) >= 5) and (float(gd["d_y"].mean()) > 0.0),
        })
    fold_df = pd.DataFrame(fold_rows)

    full_f = fold_df.loc[fold_df["fold"].isin(full_quarters)]
    n_fq_ge5 = int(full_f["ge5_pairs"].sum()) if not full_f.empty else 0
    pos_fq_ge5 = int(full_f["pos_delta_ge5"].sum()) if not full_f.empty else 0

    # Ex-best complete quarter delta (recomputed day-equal over remaining complete quarters!)
    best_q = ""
    ex_best_delta = np.nan
    if not full_f.empty:
        best_row = full_f.loc[full_f["day_eq_delta"].idxmax()]
        best_q = str(best_row["fold"])
        rem_days = day_df.loc[day_df["fold"].isin(full_quarters) & (day_df["fold"] != best_q)]
        if not rem_days.empty:
            ex_best_delta = float(rem_days["d_y"].mean())

    reuse = compute_reuse_stats(matched_rows, pairs)

    max_smd_pre = np.nan
    max_smd_post = np.nan
    worst_cov = ""
    if not balance_df.empty:
        bal_all = balance_df.loc[balance_df["slice_type"] == "ALL"]
        if not bal_all.empty:
            if bal_all["abs_smd_pre"].notna().any():
                max_smd_pre = float(bal_all["abs_smd_pre"].max())
            if bal_all["abs_smd_post"].notna().any():
                idx_w = bal_all["abs_smd_post"].idxmax()
                max_smd_post = float(bal_all.loc[idx_w, "abs_smd_post"])
                worst_cov = str(bal_all.loc[idx_w, "covariate"])

    fails: list[str] = []
    if check_gates:
        if cov < QUALITY_GATES["min_coverage"]:
            fails.append(f"COVERAGE<{QUALITY_GATES['min_coverage']:.2f}({cov:.3f})")
        if n_pairs < QUALITY_GATES["min_pairs"]:
            fails.append(f"PAIRS<{int(QUALITY_GATES['min_pairs'])}({n_pairs})")
        if n_days < QUALITY_GATES["min_event_days"]:
            fails.append(f"EVENT_DAYS<{int(QUALITY_GATES['min_event_days'])}({n_days})")
        if n_fq_ge5 < QUALITY_GATES["min_full_quarters_ge5"]:
            fails.append(f"FULL_Q_GE5<{int(QUALITY_GATES['min_full_quarters_ge5'])}({n_fq_ge5})")
        if np.isfinite(max_smd_post) and max_smd_post > QUALITY_GATES["max_abs_smd"]:
            fails.append(f"MAX_SMD>{QUALITY_GATES['max_abs_smd']:.2f}({max_smd_post:.3f}:{worst_cov})")
        if reuse["ess_ctrl"] < QUALITY_GATES["min_ess"]:
            fails.append(f"ESS<{int(QUALITY_GATES['min_ess'])}({reuse['ess_ctrl']:.1f})")
        if reuse["max_single_ctrl_day_weight"] > QUALITY_GATES["max_single_ctrl_day_weight"]:
            fails.append(f"MAX_CTRL_DAY_W>{QUALITY_GATES['max_single_ctrl_day_weight']:.2f}({reuse['max_single_ctrl_day_weight']:.3f})")

    summary = {
        "n_eligible_events": int(n_deoverlapped_clock_eligible),
        "n_scoreable_pairs": n_pairs,
        "coverage": cov,
        "n_event_days": n_days,
        "n_full_quarters_ge5": n_fq_ge5,
        "pos_full_quarters_ge5": pos_fq_ge5,
        "day_eq_ev_y": float(day_df["ev_y"].mean()),
        "day_eq_ct_y": float(day_df["ct_y"].mean()),
        "day_eq_delta": float(day_df["d_y"].mean()),
        "event_eq_delta": float(pairs["d_y"].mean()),
        "median_delta": float(pairs["d_y"].median()),
        "day_eq_ev_win": float(day_df["ev_win"].mean()),
        "day_eq_ct_win": float(day_df["ct_win"].mean()),
        "day_eq_ev_net3": float(day_df["ev_net3"].mean()),
        "day_eq_ev_net6": float(day_df["ev_net6"].mean()),
        "day_eq_ev_net_legacy035": float(day_df["ev_net_leg"].mean()),
        "day_eq_d_net3": float(day_df["d_net3"].mean()),
        "best_quarter": best_q,
        "ex_best_quarter_delta": ex_best_delta,
        "max_abs_smd_pre": max_smd_pre,
        "max_abs_smd_post": max_smd_post,
        "worst_covariate": worst_cov,
        **reuse,
        "quality_ok": len(fails) == 0,
        "quality_failures": ";".join(fails),
    }
    return summary, fold_df


def build_bootstrap_calendar_draws(
    fold_sessions: dict[str, list[str]],
    *,
    block_len: int,
    n_boot: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Generate shared within-fold circular moving-block day multiplicity matrices.

    Returns dict fold -> int16 array of shape (n_boot, n_days_in_fold) where entry [b, d]
    is how many times original day d appears in bootstrap replicate b.
    """
    rng = np.random.default_rng(seed)
    draws: dict[str, np.ndarray] = {}
    for fv in sorted(fold_sessions.keys()):
        n = len(fold_sessions[fv])
        b_len = max(1, min(block_len, n))
        n_blocks = (n + b_len - 1) // b_len
        starts = rng.integers(0, n, size=(n_boot, n_blocks, 1))
        offsets = np.arange(b_len)
        idx = ((starts + offsets) % n).reshape(n_boot, -1)[:, :n]
        mult = np.zeros((n_boot, n), dtype=np.int16)
        # Vectorized bincount via np.add.at per replicate
        rows_b = np.repeat(np.arange(n_boot, dtype=np.int32), n)
        np.add.at(mult, (rows_b, idx.ravel()), 1)
        draws[fv] = mult
    return draws


def prepare_bootstrap_arm_cache(
    ev_df: pd.DataFrame,
    cand_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    unsigned_paths: pd.DataFrame,
    fold_sessions: dict[str, list[str]],
    *,
    h: int,
) -> dict[str, Any]:
    """Pre-pack event and caliper-passing candidate arrays by fold for fast NumPy re-matching."""
    # Map (session, slot_idx) -> (complete_bool, P, C_h)
    ok_map: dict[tuple[str, int], bool] = {}
    ratio_map: dict[tuple[str, int], float] = {}
    for s_val, k_val, st_val, p_val, c_val in zip(
        unsigned_paths["session"],
        unsigned_paths["slot_idx"],
        unsigned_paths[f"status_{h}"],
        unsigned_paths["P"],
        unsigned_paths[f"C_{h}"],
    ):
        is_ok = (str(st_val) == "complete") and np.isfinite(p_val) and np.isfinite(c_val) and (float(p_val) > 0)
        key = (str(s_val), int(k_val))
        ok_map[key] = is_ok
        ratio_map[key] = (float(c_val) / float(p_val)) if is_ok else np.nan

    # Map opp_id -> (session, slot_idx) fast via parsing or explicit dict
    # Standard format: ARM|YYYY-MM-DD|slotNNN
    def _opp_to_key(oid: str) -> tuple[str, int]:
        parts = oid.split("|")
        return (parts[1], int(parts[2][4:]))

    by_fold: dict[str, dict[str, Any]] = {}
    total_eligible = 0
    for fv, sess_list in sorted(fold_sessions.items()):
        day_to_idx = {d: i for i, d in enumerate(sess_list)}
        fev = ev_df.loc[ev_df["fold"] == fv].sort_values(["session", "slot_idx", "intent_side"]).reset_index(drop=True)
        n_ev = len(fev)
        total_eligible += n_ev
        if n_ev == 0:
            by_fold[fv] = {"n_days": len(sess_list), "n_ev": 0}
            continue

        ev_day = np.empty(n_ev, dtype=np.int32)
        ev_ok = np.zeros(n_ev, dtype=bool)
        ev_y = np.full(n_ev, np.nan, dtype=float)
        has_cands = np.zeros(n_ev, dtype=bool)
        cand_days_list: list[np.ndarray] = []
        cand_y_list: list[np.ndarray] = []
        cand_ok_list: list[np.ndarray] = []
        # Pre-pack candidate count offsets for zero-allocation indexing
        for i, row in enumerate(fev.itertuples(index=False)):
            eid = str(row.event_id)
            ev_s = str(row.session)
            ev_k = int(row.slot_idx)
            s_dir = float(row.intent_side)
            ev_day[i] = day_to_idx[ev_s]
            ok_e = ok_map.get((ev_s, ev_k), False)
            ev_ok[i] = ok_e
            if ok_e:
                ev_y[i] = 10000.0 * s_dir * (ratio_map[(ev_s, ev_k)] - 1.0)
            cc = cand_cache.get(eid)
            if cc is None or len(cc[0]) == 0:
                cand_days_list.append(np.empty(0, dtype=np.int32))
                cand_y_list.append(np.empty(0, dtype=float))
                cand_ok_list.append(np.empty(0, dtype=bool))
                continue
            s_sorted, o_sorted, _ = cc
            c_days = np.array([day_to_idx[str(ds)] for ds in s_sorted], dtype=np.int32)
            c_ok = np.empty(len(o_sorted), dtype=bool)
            c_y = np.full(len(o_sorted), np.nan, dtype=float)
            for j, oid in enumerate(o_sorted):
                cs, ck = _opp_to_key(str(oid))
                ok_c = ok_map.get((cs, ck), False)
                c_ok[j] = ok_c
                if ok_c:
                    c_y[j] = 10000.0 * s_dir * (ratio_map[(cs, ck)] - 1.0)
            cand_days_list.append(c_days)
            cand_y_list.append(c_y)
            cand_ok_list.append(c_ok)
            has_cands[i] = True

        # Store per-event metadata compactly (exact distance order preserved!)
        # For maximum speed in Python/NumPy loop: concatenate flat arrays with offsets
        offsets = np.zeros(n_ev + 1, dtype=np.int64)
        for i in range(n_ev):
            offsets[i + 1] = offsets[i] + len(cand_days_list[i])
        flat_days = np.concatenate(cand_days_list) if offsets[-1] > 0 else np.empty(0, dtype=np.int32)
        flat_y = np.concatenate(cand_y_list) if offsets[-1] > 0 else np.empty(0, dtype=float)
        flat_ok = np.concatenate(cand_ok_list) if offsets[-1] > 0 else np.empty(0, dtype=bool)

        by_fold[fv] = {
            "n_days": len(sess_list),
            "n_ev": n_ev,
            "ev_day": ev_day,
            "ev_ok": ev_ok,
            "ev_y": ev_y,
            "has_cands": has_cands,
            "offsets": offsets,
            "flat_days": flat_days,
            "flat_y": flat_y,
            "flat_ok": flat_ok,
        }

    return {"by_fold": by_fold, "total_eligible": total_eligible}


def bootstrap_with_rematching(
    arm_cache: dict[str, Any],
    calendar_draws: dict[str, np.ndarray],
    *,
    seed: int = 1729,
    top_k_dates: int = 10,
    n_controls: int = 3,
    base_coverage: float = 1.0,
    valid_rate_min: float = 0.95,
    max_cov_drop: float = 0.10,
    alpha_bonf: float = 0.05 / 3.0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Within-fold block bootstrap WITH re-matching inside every bootstrap draw.

    - Shared calendar multiplicity matrix `calendar_draws[fold]` (shape n_boot x n_days)
    - Forbids self-matching to the same original day
    - Selects nearest <= top_k_dates distinct original days present in the draw
    - Samples 3 distinct original control days without replacement with probability
      proportional to each control day's multiplicity m[d_c]
    - Weights each event-day instance equally across all scoreable resampled event-day instances.
    """
    by_fold = arm_cache["by_fold"]
    folds = sorted(by_fold.keys())
    if not folds:
        return {"valid_reps": 0, "n_boot": 0, "valid_rate": 0.0, "reliable": False}, np.array([])

    n_boot = int(next(iter(calendar_draws.values())).shape[0])
    rng = np.random.default_rng(seed)

    boot_means = np.full(n_boot, np.nan, dtype=float)
    boot_covs = np.full(n_boot, np.nan, dtype=float)
    fail_reasons = {"NO_SCOREABLE_DAY": 0}

    # Pre-split per-fold dicts for speed
    fold_entries = [(fv, by_fold[fv], calendar_draws[fv]) for fv in folds if by_fold[fv]["n_ev"] > 0]

    for b in range(n_boot):
        sum_day_means = 0.0
        n_scoreable_day_inst = 0
        n_elig_inst = 0
        n_matched_inst = 0

        for fv, fe, mult_mat in fold_entries:
            mult = mult_mat[b]  # shape (n_days,)
            n_days = fe["n_days"]
            ev_day = fe["ev_day"]
            ev_ok = fe["ev_ok"]
            ev_y = fe["ev_y"]
            offsets = fe["offsets"]
            flat_days = fe["flat_days"]
            flat_y = fe["flat_y"]
            flat_ok = fe["flat_ok"]

            day_sum = np.zeros(n_days, dtype=float)
            day_cnt = np.zeros(n_days, dtype=np.int32)
            day_inst_n = np.zeros(n_days, dtype=np.int32)

            # Accumulate resampled event-day instances
            # Note: each original day d with multiplicity m_d represents m_d copies of day d;
            # sampling 3 controls independently per copy is equivalent to averaging over m_d draws,
            # while summing m_d distinct day-means! Let's run exact per-copy sampling.
            n_ev = fe["n_ev"]
            for i in range(n_ev):
                ed = int(ev_day[i])
                m_e = int(mult[ed])
                if m_e == 0:
                    continue
                n_elig_inst += m_e
                if not ev_ok[i]:
                    continue
                s0 = int(offsets[i])
                s1 = int(offsets[i + 1])
                if s1 - s0 < n_controls:
                    continue
                cd = flat_days[s0:s1]
                cm = mult[cd]
                # Keep nearest <= top_k_dates distinct present original dates (cd already excludes ed)
                pres = np.flatnonzero(cm > 0)
                if pres.size < n_controls:
                    continue
                if pres.size > top_k_dates:
                    pres = pres[:top_k_dates]

                p_weights = cm[pres].astype(float)
                p_probs = p_weights / p_weights.sum()
                idx_pool = s0 + pres
                ey_i = ev_y[i]

                # Draw n_controls distinct indices per resampled copy of event day ed
                for _ in range(m_e):
                    if pres.size == n_controls:
                        chosen = idx_pool
                    else:
                        # Weighted sampling without replacement via Gumbel-max / rng.choice
                        c_loc = rng.choice(pres.size, size=n_controls, replace=False, p=p_probs)
                        chosen = idx_pool[c_loc]
                    if np.all(flat_ok[chosen]):
                        d_i = ey_i - float(np.mean(flat_y[chosen]))
                        day_sum[ed] += d_i
                        day_cnt[ed] += 1
                        n_matched_inst += 1

            # For each original day ed with day_cnt[ed] > 0, its m_e copies contribute total day-mean sum:
            # Since we accumulated day_cnt[ed] total event instances across m_e copies, each copy has mean
            # (day_sum[ed] / day_cnt[ed]) and multiplicity m_e!
            active_days = np.flatnonzero(day_cnt > 0)
            for ed in active_days:
                m_e = int(mult[ed])
                sum_day_means += m_e * (day_sum[ed] / day_cnt[ed])
                n_scoreable_day_inst += m_e

        if n_scoreable_day_inst == 0:
            fail_reasons["NO_SCOREABLE_DAY"] += 1
            continue
        boot_means[b] = sum_day_means / n_scoreable_day_inst
        boot_covs[b] = (n_matched_inst / n_elig_inst) if n_elig_inst > 0 else 0.0

    valid_mask = np.isfinite(boot_means)
    valid_n = int(np.sum(valid_mask))
    valid_rate = float(valid_n / n_boot) if n_boot > 0 else 0.0
    if valid_n == 0:
        return {
            "n_boot": n_boot,
            "valid_reps": 0,
            "valid_rate": 0.0,
            "median_coverage": 0.0,
            "coverage_drop": base_coverage,
            "reliable": False,
            "ci_low_95": np.nan,
            "ci_high_95": np.nan,
            "lower_one_sided_5": np.nan,
            "lower_bonferroni": np.nan,
            "boot_mean": np.nan,
            "boot_sd": np.nan,
            "fail_reasons": str(fail_reasons),
        }, boot_means

    bm = boot_means[valid_mask]
    bc = boot_covs[valid_mask]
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
        "fail_reasons": str(fail_reasons),
    }, boot_means


def run_placebo_label_swap(
    pairs: pd.DataFrame,
    *,
    n_perm: int = 500,
    seed: int = 1729,
) -> dict[str, Any]:
    """Within-(fold, slot_idx, direction) random event/control label swap placebo."""
    if pairs.empty:
        return {"n_perm": n_perm, "obs_delta": np.nan, "p_mean": np.nan, "p_sd": np.nan, "p_025": np.nan, "p_50": np.nan, "p_975": np.nan}

    rng = np.random.default_rng(derive_subseed(seed, "PLACEBO_SWAP", pairs["arm"].iloc[0], int(pairs["h"].iloc[0])))
    ev_y = pairs["ev_y"].to_numpy(dtype=float)
    ct_y = pairs["ct_y"].to_numpy(dtype=float)
    d_obs_arr = ev_y - ct_y
    alpha = compute_day_equal_weights(pairs)
    obs_delta = float(np.sum(alpha * d_obs_arr))

    # Each pair gets sign +1 (keep) or -1 (swap event & control labels) randomly within (fold, slot, direction)
    # Note: symmetric Rademacher flip inside each matched stratum preserves fold, slot, direction exact pairing!
    pseudo = np.empty(n_perm, dtype=float)
    for r in range(n_perm):
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(pairs))
        pseudo[r] = float(np.sum(alpha * signs * d_obs_arr))

    p_abs_ge = float(np.mean(np.abs(pseudo) >= abs(obs_delta)))
    return {
        "n_perm": int(n_perm),
        "n_pairs": int(len(pairs)),
        "obs_delta": obs_delta,
        "p_mean": float(np.mean(pseudo)),
        "p_sd": float(np.std(pseudo, ddof=1)) if n_perm > 1 else 0.0,
        "p_025": float(np.quantile(pseudo, 0.025)),
        "p_50": float(np.quantile(pseudo, 0.50)),
        "p_975": float(np.quantile(pseudo, 0.975)),
        "two_sided_emp_p": p_abs_ge,
    }
