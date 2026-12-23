"""R4 DISC-3 Diagnostics, Dual Martingale Bias Study, and Q5 Frozen Account Replay helpers.

Strictly read-only with respect to frozen R4 predictions and preregistered gates:
- Never refits/tunes thresholds or parameters.
- Separates causal diagnostics (pooled IC, ev_eq, FIRST_DAILY_TAIL, matched C1/C2 controls,
  group permutation importance) from the locked DISC-4 decision criteria.
- Builds Q5 M2 decisions over the FULL 3m bar DataFrame so B1 KAMA trailing stops continue
  ratcheting on unscored late-session bars.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research.r4_features import R4_FEATURE_GROUPS
from research.r4_models import SEED, compute_daily_spearman_ic
from research.strategies import _empty_decision_frame


def simulate_martingale_bias_study(
    *,
    n_worlds: int = 100,
    n_days: int = 689,
    val_days: int = 120,
    bars_per_day: int = 130,
    t_elig: int = 106,
    horizon: int = 20,
    step_sigma_bps: float = 25.0,
    seed: int = SEED,
) -> dict[str, Any]:
    """Monte Carlo proof of Dual Intraday Martingale Bias on a zero-alpha Gaussian random walk.

    For predictor p_t = -X_t (pure causal displacement from session open) and forward return
    y_t = X_{t+h} - X_t (strictly martingale, E[y_t | F_t] = 0):
      1. Within-day Spearman IC is strongly positive (~+0.51) due to within-day path centering.
      2. Triggered-day-equal (day_eq) dual-tail gross bps is strongly positive due to 1/N_d
         weighting (small N_d on V-reversal days vs large N_d on trend days).
      3. Pooled IC, event-equal gross bps, and FIRST_DAILY_TAIL remain unbiased (~0).
    """
    rng = np.random.default_rng(seed)
    w_ic_list = []
    p_ic_list = []
    day_eq_list = []
    ev_eq_list = []
    first_list = []
    d1_day_list = []
    d10_day_list = []
    d1_ev_list = []
    d10_ev_list = []

    for _ in range(n_worlds):
        eps = rng.standard_normal((n_days, bars_per_day)) * step_sigma_bps
        X = np.cumsum(eps, axis=1)
        feat = -X[:, :t_elig]
        y = X[:, horizon : horizon + t_elig] - X[:, :t_elig]

        # Score split strictly after val_days (ex-ante validation quantiles)
        fv = feat[:val_days].ravel()
        q10, q90 = float(np.quantile(fv, 0.10)), float(np.quantile(fv, 0.90))
        fs = feat[val_days:]
        ys = y[val_days:]
        n_s = fs.shape[0]

        # Within-day Spearman IC (fast exact average-rank via argsort)
        ics = np.empty(n_s, dtype=float)
        for d in range(n_s):
            r = spearmanr(fs[d], ys[d]).statistic
            ics[d] = 0.0 if not np.isfinite(r) else float(r)
        w_ic_list.append(float(np.mean(ics)))
        p_ic_r = spearmanr(fs.ravel(), ys.ravel()).statistic
        p_ic_list.append(0.0 if not np.isfinite(p_ic_r) else float(p_ic_r))

        hi = (fs > q90) & (fs > 0.0)
        lo = (fs < q10) & (fs < 0.0)
        side = np.where(hi, 1.0, np.where(lo, -1.0, 0.0))
        any_t = side != 0.0
        dir_y = side * ys

        ev_eq_list.append(float(dir_y[any_t].mean()) if np.any(any_t) else np.nan)
        d10_ev_list.append(float(ys[hi].mean()) if np.any(hi) else np.nan)
        d1_ev_list.append(float(ys[lo].mean()) if np.any(lo) else np.nan)

        day_means = []
        d10_dm = []
        d1_dm = []
        first_vals = []
        for d in range(n_s):
            if np.any(any_t[d]):
                day_means.append(float(dir_y[d, any_t[d]].mean()))
                idx0 = int(np.flatnonzero(any_t[d])[0])
                first_vals.append(float(dir_y[d, idx0]))
            if np.any(hi[d]):
                d10_dm.append(float(ys[d, hi[d]].mean()))
            if np.any(lo[d]):
                d1_dm.append(float(ys[d, lo[d]].mean()))
        day_eq_list.append(float(np.mean(day_means)) if day_means else np.nan)
        d10_day_list.append(float(np.mean(d10_dm)) if d10_dm else np.nan)
        d1_day_list.append(float(np.mean(d1_dm)) if d1_dm else np.nan)
        first_list.append(float(np.mean(first_vals)) if first_vals else np.nan)

    def _stats(arr: list[float]) -> dict[str, float]:
        v = np.array([x for x in arr if np.isfinite(x)], dtype=float)
        return {
            "mean": round(float(np.mean(v)), 4),
            "sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0,
            "p025": round(float(np.quantile(v, 0.025)), 4),
            "p975": round(float(np.quantile(v, 0.975)), 4),
        }

    return {
        "n_worlds": int(n_worlds),
        "n_days": int(n_days),
        "val_days": int(val_days),
        "score_days": int(n_days - val_days),
        "bars_per_day": int(bars_per_day),
        "t_elig": int(t_elig),
        "horizon_bars": int(horizon),
        "step_sigma_bps": round(float(step_sigma_bps), 4),
        "predictor": "causal_neg_displacement_-X_t",
        "within_day_spearman_ic": _stats(w_ic_list),
        "pooled_spearman_ic": _stats(p_ic_list),
        "triggered_day_eq_dual_tail_gross_bps": _stats(day_eq_list),
        "ev_eq_dual_tail_gross_bps": _stats(ev_eq_list),
        "first_trigger_per_day_gross_bps": _stats(first_list),
        "d10_minus_d1_day_eq_bps": _stats([a - b for a, b in zip(d10_day_list, d1_day_list)]),
        "d10_minus_d1_ev_eq_bps": _stats([a - b for a, b in zip(d10_ev_list, d1_ev_list)]),
    }


def compute_error_and_reliability(
    score_fq: pd.DataFrame,
    val_m1_prob: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DISC-3.1 error metrics, unconditional pooled IC/Pearson, and M1 probability calibration."""
    err_rows: list[dict[str, Any]] = []
    subsets = [
        ("ALL_ELIGIBLE", score_fq),
        ("NONOVERLAP_60M", score_fq.loc[score_fq["is_nonoverlap_60m"]]),
    ]
    for sub_name, sdf in subsets:
        y = sdf["y60"].to_numpy(dtype=float)
        sess = sdf["session"].astype(str).to_numpy()
        n_rows = int(len(sdf))
        n_days = int(sdf["session"].nunique())
        for m_name, col in (("M0", "pred_m0"), ("M1", "pred_m1"), ("M2", "pred_m2")):
            p = sdf[col].to_numpy(dtype=float)
            err = p - y
            sq = err * err
            ae = np.abs(err)
            tmp = pd.DataFrame({"session": sess, "sq": sq, "ae": ae, "hit": (np.sign(p) == np.sign(y)).astype(float)})
            gd = tmp.groupby("session").mean()
            ic_d = compute_daily_spearman_ic(sess, y, p, min_rows_per_day=5 if sub_name == "NONOVERLAP_60M" else 20)
            w_ic = float(ic_d.loc[ic_d["scoreable"], "ic"].mean()) if ic_d["scoreable"].any() else np.nan
            p_ic = float(spearmanr(p, y).statistic) if (np.std(p) > 0 and np.std(y) > 0) else 0.0
            p_r = float(np.corrcoef(p, y)[0, 1]) if (np.std(p) > 0 and np.std(y) > 0) else 0.0
            err_rows.append({
                "subset": sub_name,
                "model": m_name,
                "n_rows": n_rows,
                "n_days": n_days,
                "within_day_spearman_ic": round(w_ic, 5) if np.isfinite(w_ic) else np.nan,
                "pooled_spearman_ic": round(p_ic, 5),
                "pooled_pearson_r": round(p_r, 5),
                "day_eq_rmse_bps": round(float(np.sqrt(gd["sq"].mean())), 3),
                "pooled_rmse_bps": round(float(np.sqrt(np.mean(sq))), 3),
                "day_eq_mae_bps": round(float(gd["ae"].mean()), 3),
                "pooled_mae_bps": round(float(np.mean(ae)), 3),
                "dir_hit_pct": round(float(gd["hit"].mean() * 100.0), 2),
            })

    # M1 probability reliability table (10 equal-frequency bins based on validation quantile edges per fold)
    rel_parts = []
    for fv, g in score_fq.groupby("fold", sort=True):
        vp = val_m1_prob.get(str(fv))
        if vp is None or len(vp) < 20:
            continue
        edges = np.quantile(vp[np.isfinite(vp)], np.linspace(0.0, 1.0, 11))
        sp = g["pred_m1_prob"].to_numpy(dtype=float)
        yb = (g["y60"].to_numpy(dtype=float) > 0.0).astype(float)
        b_idx = np.clip(np.searchsorted(edges[1:-1], sp, side="right"), 0, 9) + 1
        rel_parts.append(pd.DataFrame({"bin": b_idx, "p": sp, "y": yb, "brier": (sp - yb) ** 2}))
    if rel_parts:
        rdf = pd.concat(rel_parts, ignore_index=True)
        rel_df = (
            rdf.groupby("bin", as_index=False)
            .agg(
                n_rows=("y", "count"),
                mean_pred_prob=("p", "mean"),
                emp_pos_rate=("y", "mean"),
                brier_mean=("brier", "mean"),
            )
        )
        rel_df["abs_cal_err"] = (rel_df["mean_pred_prob"] - rel_df["emp_pos_rate"]).abs()
        rel_df["brier_contrib"] = rel_df["brier_mean"] * (rel_df["n_rows"] / float(len(rdf)))
        for c in ("mean_pred_prob", "emp_pos_rate", "abs_cal_err", "brier_mean", "brier_contrib"):
            rel_df[c] = rel_df[c].round(5)
    else:
        rel_df = pd.DataFrame(columns=["bin", "n_rows", "mean_pred_prob", "emp_pos_rate", "abs_cal_err", "brier_mean", "brier_contrib"])
    return pd.DataFrame(err_rows), rel_df


def compute_unbiased_tail_diagnostics(
    score_fq: pd.DataFrame,
    val_thresholds: dict[str, dict[str, tuple[float, float]]],
    cal_days: int = 689,
) -> pd.DataFrame:
    """Compare triggered_day_eq vs unbiased ev_eq, cal_689d_sum_per_day, and FIRST_DAILY_TAIL."""
    rows: list[dict[str, Any]] = []
    for m_name, p_col in (("M1", "pred_m1"), ("M2", "pred_m2")):
        parts = []
        for fv, g in score_fq.groupby("fold", sort=True):
            q10, q90 = val_thresholds[m_name][str(fv)]
            p = g[p_col].to_numpy(dtype=float)
            s = np.where((p > q90) & (p > 0.0), 1, np.where((p < q10) & (p < 0.0), -1, 0)).astype(np.int8)
            sub = g.loc[s != 0].copy()
            if not sub.empty:
                sub["side"] = s[s != 0]
                parts.append(sub)
        if not parts:
            continue
        t_all = pd.concat(parts, ignore_index=True).sort_values(["session", "slot_idx"]).reset_index(drop=True)
        t_first = t_all.groupby("session", sort=True, as_index=False).first()
        t_nonov = t_all.loc[t_all["is_nonoverlap_60m"]].copy()

        for label, df_s in (("ALL_TAIL", t_all), ("FIRST_DAILY_TAIL", t_first), ("NONOVERLAP_60M", t_nonov)):
            s_v = df_s["side"].to_numpy(dtype=float)
            y_v = df_s["y60"].to_numpy(dtype=float)
            r_v = df_s["C60_over_P"].to_numpy(dtype=float)
            d_g = s_v * y_v
            d_n3 = s_v * y_v - 3.0 * (1.0 + r_v)
            d_n6 = s_v * y_v - 6.0 * (1.0 + r_v)
            d_w = (d_g > 0.0).astype(float)
            tmp = pd.DataFrame({"session": df_s["session"].to_numpy(), "g": d_g, "n3": d_n3, "n6": d_n6, "w": d_w})
            gd = tmp.groupby("session").mean()
            rows.append({
                "model": m_name,
                "subset": label,
                "n_events": int(len(df_s)),
                "n_days": int(len(gd)),
                "cal_days": int(cal_days),
                "blank_days": int(cal_days - len(gd)),
                "triggered_day_eq_gross_bps": round(float(gd["g"].mean()), 4),
                "triggered_day_eq_net3_bps": round(float(gd["n3"].mean()), 4),
                "triggered_day_eq_net6_bps": round(float(gd["n6"].mean()), 4),
                "ev_eq_gross_bps": round(float(np.mean(d_g)), 4),
                "ev_eq_net3_bps": round(float(np.mean(d_n3)), 4),
                "ev_eq_net6_bps": round(float(np.mean(d_n6)), 4),
                "cal_689d_sum_net3_bps_per_day": round(float(np.sum(d_n3) / float(cal_days)), 4),
                "win_dir_pct_ev": round(float(np.mean(d_w) * 100.0), 2),
                "win_dir_pct_day": round(float(gd["w"].mean() * 100.0), 2),
            })
    return pd.DataFrame(rows)


def compute_m2_tail_matched_controls(
    score_fq: pd.DataFrame,
    bar_ctx: pd.DataFrame,
    val_thresholds_m2: dict[str, tuple[float, float]],
    *,
    min_c1_sessions: int = 5,
    top_k_c2: int = 5,
) -> pd.DataFrame:
    """DISC-3.3 C1 (exact slot) and C2 (top-5 Mahalanobis NN) matched controls on M2 non-tail pool."""
    df = score_fq.merge(
        bar_ctx[["session", "slot_idx", "raw_tsla_ret15", "prev_atr_pct", "raw_qqq_ret15", "prev_rel_vol", "tsla_ret_source", "context_ready"]],
        on=["session", "slot_idx"],
        how="left",
    )
    df["context_ready"] = df["context_ready"].eq(True).to_numpy(dtype=bool)
    df["tsla_ret_source"] = df["tsla_ret_source"].fillna("MISSING").astype(str)

    side = np.zeros(len(df), dtype=np.int8)
    for fv, idx in df.groupby("fold", sort=False).groups.items():
        q10, q90 = val_thresholds_m2[str(fv)]
        pv = df.loc[idx, "pred_m2"].to_numpy(dtype=float)
        side[idx] = np.where((pv > q90) & (pv > 0.0), 1, np.where((pv < q10) & (pv < 0.0), -1, 0)).astype(np.int8)
    df["side"] = side

    # Prepare covariate matrix (raw unsigned; direction s applied during distance check)
    r_tsla = df["raw_tsla_ret15"].to_numpy(dtype=float)
    a_pct = df["prev_atr_pct"].to_numpy(dtype=float)
    r_qqq = df["raw_qqq_ret15"].to_numpy(dtype=float)
    l_rv = np.where(np.isfinite(df["prev_rel_vol"].to_numpy(dtype=float)) & (df["prev_rel_vol"].to_numpy(dtype=float) >= 0), np.log1p(df["prev_rel_vol"].to_numpy(dtype=float)), np.nan)
    df["log_rv"] = l_rv

    ev_all = df.loc[df["side"] != 0].sort_values(["session", "slot_idx"]).copy()
    ev_first = ev_all.groupby("session", sort=True, as_index=False).first()

    def _run_subset(ev_df: pd.DataFrame, subset_label: str) -> list[dict[str, Any]]:
        c1_ev_g, c1_ct_g, c1_sess = [], [], []
        c2_ev_g, c2_ct_g, c2_sess = [], [], []
        c2_ev_X, c2_ct_X = [], []
        n_tot = len(ev_df)

        for fv, ev_f in ev_df.groupby("fold", sort=True):
            pool = df.loc[(df["fold"] == fv) & (df["side"] == 0)].copy()
            if pool.empty:
                continue
            # Pre-index pool by exact slot_idx
            pool_by_slot: dict[int, pd.DataFrame] = {int(k): g for k, g in pool.groupby("slot_idx", sort=False)}
            # Precompute fold covariance inverse for C2 on context_ready pool rows (unsigned proxy)
            p_ctx = pool.loc[pool["context_ready"]]
            if len(p_ctx) >= 20:
                X_cov = np.column_stack([
                    p_ctx["raw_tsla_ret15"].to_numpy(dtype=float),
                    p_ctx["prev_atr_pct"].to_numpy(dtype=float),
                    p_ctx["raw_qqq_ret15"].to_numpy(dtype=float),
                    p_ctx["log_rv"].to_numpy(dtype=float),
                ])
                sd = np.std(X_cov, axis=0, ddof=0)
                sd = np.where(sd > 1e-12, sd, 1.0)
                Xs = X_cov / sd
                cov = np.cov(Xs, rowvar=False) + np.eye(4) * 1e-3
                inv_cov = np.linalg.pinv(cov)
            else:
                sd = np.ones(4)
                inv_cov = np.eye(4)

            for r in ev_f.itertuples(index=False):
                k = int(r.slot_idx)
                s_ev = str(r.session)
                d_ev = float(r.side)
                y_ev = float(r.y60)
                pg = pool_by_slot.get(k)
                if pg is None:
                    continue
                pg_diff = pg.loc[pg["session"] != s_ev]
                if pg_diff["session"].nunique() >= min_c1_sessions:
                    c1_ev_g.append(d_ev * y_ev)
                    c1_ct_g.append(d_ev * float(pg_diff["y60"].mean()))
                    c1_sess.append(s_ev)

                if bool(r.context_ready):
                    src = str(r.tsla_ret_source)
                    cand = pg_diff.loc[pg_diff["context_ready"] & (pg_diff["tsla_ret_source"] == src)]
                    if cand["session"].nunique() >= top_k_c2:
                        xe = np.array([d_ev * float(r.raw_tsla_ret15), float(r.prev_atr_pct), d_ev * float(r.raw_qqq_ret15), float(r.log_rv)]) / sd
                        Xc = np.column_stack([
                            d_ev * cand["raw_tsla_ret15"].to_numpy(dtype=float),
                            cand["prev_atr_pct"].to_numpy(dtype=float),
                            d_ev * cand["raw_qqq_ret15"].to_numpy(dtype=float),
                            cand["log_rv"].to_numpy(dtype=float),
                        ]) / sd
                        diff = Xc - xe[None, :]
                        dists = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
                        # Enforce distinct sessions (best per session first)
                        cand_s = cand["session"].to_numpy()
                        cand_y = cand["y60"].to_numpy(dtype=float)
                        order = np.argsort(dists)
                        chosen_y = []
                        chosen_x = []
                        seen_s: set[str] = set()
                        for oi in order:
                            cs = str(cand_s[oi])
                            if cs in seen_s:
                                continue
                            seen_s.add(cs)
                            chosen_y.append(d_ev * float(cand_y[oi]))
                            chosen_x.append(Xc[oi])
                            if len(chosen_y) == top_k_c2:
                                break
                        if len(chosen_y) == top_k_c2:
                            c2_ev_g.append(d_ev * y_ev)
                            c2_ct_g.append(float(np.mean(chosen_y)))
                            c2_sess.append(s_ev)
                            c2_ev_X.append(xe)
                            c2_ct_X.append(np.mean(chosen_x, axis=0))

        res_rows = []
        for ctrl_name, ev_g, ct_g, ss_l, max_smd in (
            ("C1_EXACT_SLOT", c1_ev_g, c1_ct_g, c1_sess, np.nan),
            ("C2_MAHAL_TOP5", c2_ev_g, c2_ct_g, c2_sess, _compute_max_abs_smd(c2_ev_X, c2_ct_X)),
        ):
            m_n = len(ev_g)
            if m_n == 0:
                res_rows.append({"subset": subset_label, "control": ctrl_name, "n_events": n_tot, "matched_events": 0, "coverage_pct": 0.0, "max_abs_smd": np.nan, "ev_eq_event_gross": np.nan, "ev_eq_ctrl_gross": np.nan, "ev_eq_delta_bps": np.nan, "day_eq_delta_bps": np.nan})
                continue
            ev_arr = np.array(ev_g, dtype=float)
            ct_arr = np.array(ct_g, dtype=float)
            del_arr = ev_arr - ct_arr
            gd = pd.DataFrame({"session": ss_l, "d": del_arr}).groupby("session")["d"].mean()
            res_rows.append({
                "subset": subset_label,
                "control": ctrl_name,
                "n_events": int(n_tot),
                "matched_events": int(m_n),
                "coverage_pct": round(100.0 * m_n / max(1, n_tot), 2),
                "max_abs_smd": round(max_smd, 4) if np.isfinite(max_smd) else np.nan,
                "ev_eq_event_gross": round(float(ev_arr.mean()), 4),
                "ev_eq_ctrl_gross": round(float(ct_arr.mean()), 4),
                "ev_eq_delta_bps": round(float(del_arr.mean()), 4),
                "day_eq_delta_bps": round(float(gd.mean()), 4),
            })
        return res_rows

    out = _run_subset(ev_all, "ALL_TAIL") + _run_subset(ev_first, "FIRST_DAILY_TAIL")
    return pd.DataFrame(out)


def _compute_max_abs_smd(ev_X: list[np.ndarray], ct_X: list[np.ndarray]) -> float:
    if len(ev_X) < 2:
        return np.nan
    E = np.vstack(ev_X)
    C = np.vstack(ct_X)
    smds = []
    for j in range(E.shape[1]):
        vp = 0.5 * (np.var(E[:, j], ddof=1) + np.var(C[:, j], ddof=1))
        if vp > 1e-12:
            smds.append(abs(float(np.mean(E[:, j]) - np.mean(C[:, j]))) / math.sqrt(float(vp)))
    return float(max(smds)) if smds else 0.0


def build_m2_q5_decisions(
    features: pd.DataFrame,
    scored_m2: pd.DataFrame,
    val_thresholds_m2: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """Construct Q5 M2 causal decision frame matching DISC-4 line 77 exactly.

    - Runs over ALL rows of `features` so `trail_stop_long`/`trail_stop_short` equal
      `b1_long_stop`/`b1_short_stop` on every `is_complete` bar (even unscored late-session bars!).
    - Sets `intent_side != 0` ONLY on scored tail bars (`pred_m2 > val_q90 & > 0` => +1;
      `pred_m2 < val_q10 & < 0` => -1). Non-tail bars keep `intent_side = 0` (HOLD, never flatten).
    """
    out = _empty_decision_frame(features)
    is_comp = features["is_complete"].to_numpy(dtype=bool)
    b1_ls = features["b1_long_stop"].to_numpy(dtype=float)
    b1_ss = features["b1_short_stop"].to_numpy(dtype=float)

    # Always preserve B1 KAMA trailing stops on every complete bar
    out["trail_stop_long"] = np.where(is_comp, b1_ls, np.nan)
    out["trail_stop_short"] = np.where(is_comp, b1_ss, np.nan)

    # Map scored (session, bar_end_utc) -> tail signal {-1, 0, +1}
    sig_map = pd.DataFrame({
        "session": scored_m2["session"].astype(str).to_numpy(),
        "bar_end_utc": pd.to_datetime(scored_m2["bar_end_utc"], utc=True),
        "fold": scored_m2["fold"].astype(str).to_numpy(),
        "pred_m2": scored_m2["pred_m2"].to_numpy(dtype=float),
    })
    sig_arr = np.zeros(len(sig_map), dtype=np.int8)
    for fv, idx in sig_map.groupby("fold", sort=False).groups.items():
        if str(fv) not in val_thresholds_m2:
            continue
        q10, q90 = val_thresholds_m2[str(fv)]
        pv = sig_map.loc[idx, "pred_m2"].to_numpy(dtype=float)
        sig_arr[idx] = np.where((pv > q90) & (pv > 0.0), 1, np.where((pv < q10) & (pv < 0.0), -1, 0)).astype(np.int8)
    sig_map["sig_m2"] = sig_arr

    key_df = pd.DataFrame({
        "session": out["session"].astype(str).to_numpy(),
        "bar_end_utc": pd.to_datetime(out["bar_end"], utc=True),
    }).merge(sig_map[["session", "bar_end_utc", "sig_m2"]], on=["session", "bar_end_utc"], how="left")
    joined_sig = key_df["sig_m2"].fillna(0).to_numpy(dtype=np.int8)
    eff_sig = np.where(is_comp, joined_sig, 0).astype(np.int8)

    out["intent_side"] = eff_sig
    out["init_stop"] = np.where(eff_sig == 1, b1_ls, np.where(eff_sig == -1, b1_ss, np.nan))
    out["reason"] = np.where(
        eff_sig == 1, "M2_TAIL_LONG",
        np.where(eff_sig == -1, "M2_TAIL_SHORT", ""),
    )
    return out


def compute_group_permutation_importance(
    fold_bundles: list[dict[str, Any]],
    catboost_feat_imp: dict[str, float],
    *,
    n_perm: int = 20,
    seed: int = SEED,
) -> pd.DataFrame:
    """DISC-3.6 out-of-fold whole-day exact-slot feature-group permutation using frozen M2 models."""
    rng = np.random.default_rng(seed + 314)
    # Build baseline across all 11 full quarters
    base_parts = []
    for fb in fold_bundles:
        if fb["is_partial"]:
            continue
        sc = fb["sc_complete"]
        base_parts.append(pd.DataFrame({
            "fold": fb["fold"],
            "session": sc["session"].to_numpy(),
            "y": sc["y60"].to_numpy(dtype=float),
            "p": fb["base_pred"],
            "q10": fb["q10"],
            "q90": fb["q90"],
        }))
    base_df = pd.concat(base_parts, ignore_index=True)
    base_wic_df = compute_daily_spearman_ic(base_df["session"].to_numpy(), base_df["y"].to_numpy(), base_df["p"].to_numpy())
    base_wic_df["fold"] = base_df.groupby("session")["fold"].first().reindex(base_wic_df["session"]).to_numpy()
    base_wic_mean = float(base_wic_df.loc[base_wic_df["scoreable"], "ic"].mean())
    base_wic_q = base_wic_df.loc[base_wic_df["scoreable"]].groupby("fold")["ic"].mean()

    base_pic = float(spearmanr(base_df["p"], base_df["y"]).statistic)
    base_pic_q = base_df.groupby("fold").apply(lambda g: float(spearmanr(g["p"], g["y"]).statistic), include_groups=False)

    b_side = np.where((base_df["p"] > base_df["q90"]) & (base_df["p"] > 0.0), 1.0, np.where((base_df["p"] < base_df["q10"]) & (base_df["p"] < 0.0), -1.0, 0.0))
    b_any = b_side != 0.0
    base_ev_gross = float((b_side[b_any] * base_df["y"].to_numpy()[b_any]).mean()) if np.any(b_any) else 0.0

    rows: list[dict[str, Any]] = []
    for grp_name, grp_cols in R4_FEATURE_GROUPS.items():
        grp_set = set(grp_cols)
        cb_imp_sum = float(sum(v for k, v in catboost_feat_imp.items() if (k in grp_set) or (k.startswith("isna_") and k[5:] in grp_set)))

        w_drops, p_drops, ev_drops = [], [], []
        w_q_drop_sum = {q: 0.0 for q in base_wic_q.index}
        p_q_drop_sum = {q: 0.0 for q in base_pic_q.index}

        for _ in range(n_perm):
            p_parts = []
            for fb in fold_bundles:
                if fb["is_partial"]:
                    continue
                prep = fb["prep"]
                col_idxs = [i for i, c in enumerate(prep.active_cols) if (c in grp_set) or (c.startswith("isna_") and c[5:] in grp_set)]
                Xp = fb["Xs"].copy()
                if col_idxs:
                    sess_arr = fb["sc_complete"]["session"].astype(str).to_numpy()
                    slot_arr = fb["sc_complete"]["slot_idx"].to_numpy(dtype=int)
                    ec_arr = fb["sc_complete"]["is_early_close"].to_numpy(dtype=bool)
                    # Build lookup (session, slot_idx) -> row index
                    key_to_row = {(sess_arr[i], int(slot_arr[i])): i for i in range(len(sess_arr))}
                    # Permute whole-day rows within is_early_close strata (derangement if >=2 days)
                    day_map: dict[str, str] = {}
                    for ec_val in (False, True):
                        ds = sorted({sess_arr[i] for i in range(len(sess_arr)) if bool(ec_arr[i]) == ec_val})
                        if len(ds) >= 2:
                            perm_ds = rng.permutation(ds)
                            # Break fixed points greedily so no day self-matches
                            for idx_d in range(len(ds)):
                                if perm_ds[idx_d] == ds[idx_d]:
                                    swap_j = (idx_d + 1) % len(ds)
                                    perm_ds[idx_d], perm_ds[swap_j] = perm_ds[swap_j], perm_ds[idx_d]
                            for src, dst in zip(ds, perm_ds):
                                day_map[src] = str(dst)
                    src_rows = np.arange(len(sess_arr))
                    for i in range(len(sess_arr)):
                        dst_s = day_map.get(sess_arr[i])
                        if dst_s is not None:
                            ri = key_to_row.get((dst_s, int(slot_arr[i])))
                            if ri is not None:
                                src_rows[i] = ri
                    Xp[:, col_idxs] = fb["Xs"][src_rows][:, col_idxs]

                pred_p = fb["model"].predict(Xp).astype(float)
                sc = fb["sc_complete"]
                p_parts.append(pd.DataFrame({
                    "fold": fb["fold"],
                    "session": sc["session"].to_numpy(),
                    "y": sc["y60"].to_numpy(dtype=float),
                    "p": pred_p,
                    "q10": fb["q10"],
                    "q90": fb["q90"],
                }))
            pdf = pd.concat(p_parts, ignore_index=True)
            pwic_df = compute_daily_spearman_ic(pdf["session"].to_numpy(), pdf["y"].to_numpy(), pdf["p"].to_numpy())
            pwic_df["fold"] = pdf.groupby("session")["fold"].first().reindex(pwic_df["session"]).to_numpy()
            pwic_mean = float(pwic_df.loc[pwic_df["scoreable"], "ic"].mean())
            pwic_q = pwic_df.loc[pwic_df["scoreable"]].groupby("fold")["ic"].mean()
            w_drops.append(base_wic_mean - pwic_mean)
            for q in w_q_drop_sum:
                w_q_drop_sum[q] += float(base_wic_q[q] - pwic_q.get(q, np.nan))

            ppic = float(spearmanr(pdf["p"], pdf["y"]).statistic)
            ppic_q = pdf.groupby("fold").apply(lambda g: float(spearmanr(g["p"], g["y"]).statistic), include_groups=False)
            p_drops.append(base_pic - ppic)
            for q in p_q_drop_sum:
                p_q_drop_sum[q] += float(base_pic_q[q] - ppic_q.get(q, np.nan))

            ps = np.where((pdf["p"] > pdf["q90"]) & (pdf["p"] > 0.0), 1.0, np.where((pdf["p"] < pdf["q10"]) & (pdf["p"] < 0.0), -1.0, 0.0))
            pa = ps != 0.0
            pev_g = float((ps[pa] * pdf["y"].to_numpy()[pa]).mean()) if np.any(pa) else 0.0
            ev_drops.append(base_ev_gross - pev_g)

        pos_w_q = sum(1 for q in w_q_drop_sum if (w_q_drop_sum[q] / n_perm) > 0.0)
        pos_p_q = sum(1 for q in p_q_drop_sum if (p_q_drop_sum[q] / n_perm) > 0.0)
        rows.append({
            "group": grp_name,
            "n_features": int(len(grp_cols)),
            "catboost_imp_pct": round(cb_imp_sum, 2),
            "within_day_ic_drop_mean": round(float(np.mean(w_drops)), 5),
            "within_day_ic_drop_pos_quarters": f"{pos_w_q}/11",
            "pooled_ic_drop_mean": round(float(np.mean(p_drops)), 5),
            "pooled_ic_drop_pos_quarters": f"{pos_p_q}/11",
            "ev_eq_tail_gross_drop_bps": round(float(np.mean(ev_drops)), 4),
        })
    return pd.DataFrame(rows).sort_values("catboost_imp_pct", ascending=False).reset_index(drop=True)
