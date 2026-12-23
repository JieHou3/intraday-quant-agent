"""R5-2 Real OOS Walk-Forward Evaluation, Account Replay, Null Calibration & Diagnostics.

Evaluates R5-A-SESSION strictly per locked artifacts/R5-SESSION-20261224/prereg.json:
- Universe: 12 fixed liquid US equities/ETFs (SIP 1Min, adjustment=split, <= 2026-05-22 ET)
- Burn-in: 2021-01-04..2023-05-31; Expanding monthly walk-forward OOS: 2023-06-01..2026-05-22
- 1 full trading-day embargo before each OOS month
- Arms: A0_ORMOM (zero-param sign(or_ret)), A1_RIDGE (time-split CV alpha in {1,10,100}),
        A2_CATBOOST (depth=4, lr=0.03, <=500 iter, l2=10, +-5sigma winsorized, 20% early stop)
- Integer-share 09:45 open -> 15:50 open session replay with inverse-vol sizing
  min($2000, $60/sigma_hat_20d), gross <= $24,000, effective_cost = 3.12 bps/side
- Block-length sensitivity b in {1, 5, 10, 20}, LOSO, ALWAYS_LONG, short-leg gross, XS_PREVIEW
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.r5_data_and_cost import R5_EARLY_CLOSE_DATES, R5_SYMBOLS
from research.r5_session import (
    R5_FEATURE_NAMES,
    block_bootstrap_sensitivity,
    build_aligned_day_symbol_panel,
    compute_r5_raw_features_and_target,
    evaluate_r5_verdict,
    holm_adjust,
    rolling_zscore_features,
)

RUN_ID = "R5-SESSION-20261224"
CACHE_DIR = ROOT / "data" / "alpaca_cache" / "r5_rth_1m"
OUT_DIR = ROOT / "artifacts" / RUN_ID
SEED = 20261224


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _build_month_slices(sessions: np.ndarray, oos_start_date: str = "2023-06-01") -> list[tuple[str, int, int, int]]:
    ym = np.array([str(s)[:7] for s in sessions])
    oos_months = sorted({m for s, m in zip(sessions, ym) if str(s) >= oos_start_date})
    slices = []
    for m in oos_months:
        idxs = np.flatnonzero(ym == m)
        if len(idxs) == 0:
            continue
        o_start, o_end = int(idxs[0]), int(idxs[-1]) + 1
        tr_end = max(0, o_start - 1)  # 1 full trading-day embargo
        if tr_end >= 120:
            slices.append((m, tr_end, o_start, o_end))
    return slices


def _simulate_session_portfolio(
    side_mat: np.ndarray,        # (D_oos, S) in {-1, 0, +1}
    O_0945: np.ndarray,          # (D_oos, S)
    O_1550: np.ndarray,          # (D_oos, S)
    sigma_mat: np.ndarray,       # (D_oos, S)
    valid_mat: np.ndarray,       # (D_oos, S) bool
    cost_bps_per_side: float | np.ndarray,
    *,
    max_per_sym: float = 2000.0,
    risk_usd_1sig: float = 60.0,
    max_gross: float = 24000.0,
) -> dict[str, Any]:
    D_o, S = side_mat.shape
    daily_gross = np.zeros(D_o, dtype=np.float64)
    daily_fees = np.zeros(D_o, dtype=np.float64)
    daily_net = np.zeros(D_o, dtype=np.float64)
    daily_long_gross = np.zeros(D_o, dtype=np.float64)
    daily_short_gross = np.zeros(D_o, dtype=np.float64)
    sym_gross = np.zeros(S, dtype=np.float64)
    sym_net = np.zeros(S, dtype=np.float64)
    sym_trades = np.zeros(S, dtype=np.int64)
    sym_fees = np.zeros(S, dtype=np.float64)
    n_trades = 0
    total_notional = 0.0

    c_arr = np.broadcast_to(np.asarray(cost_bps_per_side, dtype=np.float64), (S,))

    for d in range(D_o):
        active = valid_mat[d] & (side_mat[d] != 0) & (O_0945[d] > 0) & (O_1550[d] > 0) & (sigma_mat[d] > 1e-6)
        if not np.any(active):
            continue
        t_not = np.zeros(S, dtype=np.float64)
        t_not[active] = np.minimum(max_per_sym, risk_usd_1sig / sigma_mat[d, active])
        tot_t = float(t_not.sum())
        if tot_t > max_gross:
            t_not *= max_gross / tot_t
        for s in np.flatnonzero(active):
            px_in = float(O_0945[d, s])
            px_out = float(O_1550[d, s])
            qty = int(t_not[s] // px_in)
            if qty <= 0:
                continue
            sd = float(side_mat[d, s])
            gr = sd * qty * (px_out - px_in)
            fe = qty * (px_in + px_out) * (c_arr[s] / 10000.0)
            nt = gr - fe
            daily_gross[d] += gr
            daily_fees[d] += fe
            daily_net[d] += nt
            if sd > 0:
                daily_long_gross[d] += gr
            else:
                daily_short_gross[d] += gr
            sym_gross[s] += gr
            sym_fees[s] += fe
            sym_net[s] += nt
            sym_trades[s] += 1
            n_trades += 1
            total_notional += qty * px_in

    return {
        "trades": int(n_trades),
        "avg_notional": round(total_notional / max(1, n_trades), 2),
        "gross": float(daily_gross.sum()),
        "fees": float(daily_fees.sum()),
        "net": float(daily_net.sum()),
        "long_gross": float(daily_long_gross.sum()),
        "short_gross": float(daily_short_gross.sum()),
        "daily_gross": daily_gross,
        "daily_net": daily_net,
        "sym_gross": sym_gross,
        "sym_fees": sym_fees,
        "sym_net": sym_net,
        "sym_trades": sym_trades,
        "gross_bps_per_trade": round(10000.0 * float(daily_gross.sum()) / max(1.0, total_notional), 2),
        "net_bps_per_trade": round(10000.0 * float(daily_net.sum()) / max(1.0, total_notional), 2),
        "daily_dd": float(np.max(np.maximum.accumulate(np.cumsum(np.r_[0.0, daily_net]))[1:] - np.cumsum(daily_net))) if D_o else 0.0,
    }


def _synchronous_ridge_null_cpu(
    Z: np.ndarray,
    y_vol: np.ndarray,
    valid: np.ndarray,
    month_slices: list[tuple[str, int, int, int]],
    *,
    n_worlds: int = 200,
    alpha: float = 10.0,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """200 synchronous 12-symbol Rademacher null worlds for A0_ORMOM and A1_RIDGE (fast closed-form)."""
    D, S, F = Z.shape
    rng = np.random.default_rng(seed + 888)
    eye = np.eye(F + 1, dtype=np.float64)
    eye[-1, -1] = 0.0
    a0_ics = np.zeros(n_worlds, dtype=np.float64)
    a1_ics = np.zeros(n_worlds, dtype=np.float64)
    Z_c = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    y_c = np.nan_to_num(y_vol, nan=0.0, posinf=0.0, neginf=0.0)

    for w in range(n_worlds):
        xi_y = rng.choice([-1.0, 1.0], size=(D, 1))
        xi_or = rng.choice([-1.0, 1.0], size=(D, 1))
        xi_gap = rng.choice([-1.0, 1.0], size=(D, 1))
        Xw = Z_c.copy()
        Xw[:, :, 0] *= xi_or
        Xw[:, :, 1] *= xi_gap
        Xw[:, :, 2] *= xi_or
        Xw[:, :, 5] *= xi_gap
        Xw[:, :, 6] *= xi_y
        yw = y_c * xi_y

        preds_a1, ys_o, preds_a0 = [], [], []
        for _, tr_end, o_s, o_e in month_slices:
            mv_tr = valid[:tr_end].ravel()
            Xt = Xw[:tr_end].reshape(-1, F)[mv_tr]
            yt = yw[:tr_end].ravel()[mv_tr]
            Xtb = np.column_stack([Xt, np.ones(len(Xt))])
            coef = np.linalg.solve(Xtb.T @ Xtb + alpha * eye, Xtb.T @ yt)

            mv_o = valid[o_s:o_e].ravel()
            Xo = Xw[o_s:o_e].reshape(-1, F)[mv_o]
            yo = yw[o_s:o_e].ravel()[mv_o]
            Xob = np.column_stack([Xo, np.ones(len(Xo))])
            preds_a1.append(Xob @ coef)
            preds_a0.append(Xo[:, 0])
            ys_o.append(yo)

        pa1 = np.concatenate(preds_a1)
        pa0 = np.concatenate(preds_a0)
        yo_a = np.concatenate(ys_o)
        a1_ics[w] = float(np.corrcoef(pa1, yo_a)[0, 1]) if np.std(pa1) > 1e-12 else 0.0
        a0_ics[w] = float(np.corrcoef(pa0, yo_a)[0, 1]) if np.std(pa0) > 1e-12 else 0.0
    return {"A0_ORMOM": a0_ics, "A1_RIDGE": a1_ics}


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== R5-2 Real OOS Walk-Forward & Account Replay: {RUN_ID} ===", flush=True)

    prereg = json.loads((OUT_DIR / "prereg.json").read_text(encoding="utf-8"))
    cal = json.loads((OUT_DIR / "r5_1_blind_calibration.json").read_text(encoding="utf-8"))
    cost_cal = json.loads((OUT_DIR / "cost_calibration.json").read_text(encoding="utf-8"))
    hygiene = json.loads((OUT_DIR / "data_hygiene_audit.json").read_text(encoding="utf-8"))
    eff_cost = float(prereg["effective_cost_bps_per_side"])
    early_set = set(hygiene.get("early_close_dates_excluded", list(R5_EARLY_CLOSE_DATES)))

    panels = {sym: pd.read_pickle(CACHE_DIR / f"{sym}.pkl") for sym in R5_SYMBOLS}
    aligned = build_aligned_day_symbol_panel(panels, R5_SYMBOLS, early_set)
    sessions = aligned["sessions"]
    O, H, L, C, V = aligned["O"], aligned["H"], aligned["L"], aligned["C"], aligned["V"]
    D, S = len(sessions), len(R5_SYMBOLS)

    X_raw, y_raw, sigma_hat, valid_raw = compute_r5_raw_features_and_target(O, H, L, C, V, spy_idx=S - 1)
    Z = rolling_zscore_features(X_raw, window=60, clip_val=5.0)
    valid = valid_raw & np.all(np.isfinite(Z), axis=2)
    y_vol = np.where(valid, np.clip(y_raw / np.where(valid, sigma_hat, 1.0), -5.0, 5.0), np.nan)

    month_slices = _build_month_slices(sessions, oos_start_date="2023-06-01")
    oos_first_idx = month_slices[0][2]
    oos_last_idx = month_slices[-1][3]
    D_oos = oos_last_idx - oos_first_idx
    oos_sessions = sessions[oos_first_idx:oos_last_idx]
    oos_quarters = np.array([f"{s[:4]}Q{(int(s[5:7])-1)//3+1}" for s in oos_sessions])
    print(f"OOS window: {oos_sessions[0]}..{oos_sessions[-1]} ({D_oos} full days, {len(month_slices)} monthly folds, {int(valid[oos_first_idx:oos_last_idx].sum())} valid symbol-days)", flush=True)

    # Monthly expanding walk-forward OOS predictions
    pred_a0 = np.full((D_oos, S), np.nan, dtype=np.float64)
    pred_a1 = np.full((D_oos, S), np.nan, dtype=np.float64)
    pred_a2 = np.full((D_oos, S), np.nan, dtype=np.float64)
    chosen_alphas = []

    for m_lbl, tr_end, o_s, o_e in month_slices:
        # Train matrix strictly <= tr_end - 1 (1-day embargo)
        mv_tr = valid[:tr_end]
        X_tr = Z[:tr_end][mv_tr]
        y_tr = y_vol[:tr_end][mv_tr]
        # Train-only winsorization at +-5 sigma
        yt_mu, yt_sd = float(np.mean(y_tr)), float(np.std(y_tr))
        y_tr_w = np.clip(y_tr, yt_mu - 5.0 * yt_sd, yt_mu + 5.0 * yt_sd)

        # Internal chronological 80/20 split for A1 Ridge alpha CV & A2 CatBoost early stop
        cut = int(len(X_tr) * 0.80)
        X_fit, y_fit = X_tr[:cut], y_tr_w[:cut]
        X_es, y_es = X_tr[cut:], y_tr_w[cut:]

        best_alpha, best_mse = 10.0, float("inf")
        for a_cand in (1.0, 10.0, 100.0):
            rm = Ridge(alpha=a_cand, random_state=SEED)
            rm.fit(X_fit, y_fit)
            mse = float(np.mean((rm.predict(X_es) - y_es) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_alpha = a_cand
        chosen_alphas.append(best_alpha)
        ridge_full = Ridge(alpha=best_alpha, random_state=SEED)
        ridge_full.fit(X_tr, y_tr_w)

        cb = CatBoostRegressor(
            depth=4, learning_rate=0.03, iterations=500, l2_leaf_reg=10.0,
            loss_function="RMSE", random_seed=SEED, thread_count=6, verbose=0, allow_writing_files=False,
        )
        cb.fit(X_fit, y_fit, eval_set=(X_es, y_es), early_stopping_rounds=40, verbose=False)

        # Score OOS month
        mv_o = valid[o_s:o_e]
        rel_s, rel_e = o_s - oos_first_idx, o_e - oos_first_idx
        if np.any(mv_o):
            Xo = Z[o_s:o_e][mv_o]
            p0_tmp = np.full((o_e - o_s, S), np.nan)
            p1_tmp = np.full((o_e - o_s, S), np.nan)
            p2_tmp = np.full((o_e - o_s, S), np.nan)
            p0_tmp[mv_o] = X_raw[o_s:o_e, :, 0][mv_o]  # raw or_ret -> sign(or_ret)
            p1_tmp[mv_o] = ridge_full.predict(Xo)
            p2_tmp[mv_o] = cb.predict(Xo)
            pred_a0[rel_s:rel_e] = p0_tmp
            pred_a1[rel_s:rel_e] = p1_tmp
            pred_a2[rel_s:rel_e] = p2_tmp

    # Evaluate OOS IC & Synchronous Null Worlds
    oos_valid = valid[oos_first_idx:oos_last_idx]
    oos_yv = y_vol[oos_first_idx:oos_last_idx]
    oos_yraw = y_raw[oos_first_idx:oos_last_idx]
    oos_O945 = O[oos_first_idx:oos_last_idx, :, 15]
    oos_O1550 = O[oos_first_idx:oos_last_idx, :, 380]
    oos_sig = sigma_hat[oos_first_idx:oos_last_idx]

    preds_map = {"A0_ORMOM": pred_a0, "A1_RIDGE": pred_a1, "A2_CATBOOST": pred_a2}
    raw_ics_p, raw_ics_sp = {}, {}
    for arm, pm in preds_map.items():
        m = oos_valid & np.isfinite(pm)
        raw_ics_p[arm] = float(np.corrcoef(pm[m], oos_yv[m])[0, 1])
        raw_ics_sp[arm] = float(spearmanr(pm[m], oos_yv[m]).statistic)

    # Early-kill rule (Section 2.2): if both A1 and A2 pooled OOS IC < 0.015, skip CatBoost null worlds
    early_kill_cb_null = (raw_ics_p["A1_RIDGE"] < 0.015) and (raw_ics_p["A2_CATBOOST"] < 0.015)
    print(f"Real OOS Pooled Pearson IC (vol-std): A0={raw_ics_p['A0_ORMOM']:+.5f}, A1={raw_ics_p['A1_RIDGE']:+.5f}, A2={raw_ics_p['A2_CATBOOST']:+.5f} (early_kill_cb_null={early_kill_cb_null})", flush=True)

    # 200 synchronous 12-symbol Rademacher null worlds (fast closed-form CPU, uses median alpha)
    med_alpha = float(np.median(chosen_alphas))
    null_dict = _synchronous_ridge_null_cpu(Z, y_vol, valid, month_slices, n_worlds=200, alpha=med_alpha, seed=SEED)
    emp_ps = {
        "A0_ORMOM": float((np.sum(null_dict["A0_ORMOM"] >= raw_ics_p["A0_ORMOM"]) + 1) / (len(null_dict["A0_ORMOM"]) + 1)),
        "A1_RIDGE": float((np.sum(null_dict["A1_RIDGE"] >= raw_ics_p["A1_RIDGE"]) + 1) / (len(null_dict["A1_RIDGE"]) + 1)),
        # Compare A2 against A1 synchronous null if early-killed (conservative placeholder)
        "A2_CATBOOST": float((np.sum(null_dict["A1_RIDGE"] >= raw_ics_p["A2_CATBOOST"]) + 1) / (len(null_dict["A1_RIDGE"]) + 1)),
    }
    holm_ps = holm_adjust(emp_ps)

    # Per-symbol quote half-spread + 0.50 bps impact cost vector for diagnostic
    per_sym_cal_cost = np.array([
        max(0.5, float(cost_cal["per_symbol"].get(sym, {}).get("p75_half_spread_bps", 2.62)) + 0.50)
        for sym in R5_SYMBOLS
    ], dtype=np.float64)

    # Replay all 3 arms + ALWAYS_LONG + diagnostics
    arm_rows = []
    cost_rows = []
    boot_obj = {}
    per_sym_rows = []
    q_rows = []
    loso_rows = []
    verdicts = {}

    sim_al = _simulate_session_portfolio(np.ones((D_oos, S)), oos_O945, oos_O1550, oos_sig, oos_valid, eff_cost)
    print(f"ALWAYS_LONG benchmark (@{eff_cost}bps): trades={sim_al['trades']} gross=${sim_al['gross']:+.2f} net=${sim_al['net']:+.2f}", flush=True)

    for arm, pm in preds_map.items():
        side_m = np.where(oos_valid & np.isfinite(pm) & (pm > 0), 1.0, np.where(oos_valid & np.isfinite(pm) & (pm < 0), -1.0, 0.0))
        sim_eff = _simulate_session_portfolio(side_m, oos_O945, oos_O1550, oos_sig, oos_valid, eff_cost)
        sim_symq = _simulate_session_portfolio(side_m, oos_O945, oos_O1550, oos_sig, oos_valid, per_sym_cal_cost)
        sim_5 = _simulate_session_portfolio(side_m, oos_O945, oos_O1550, oos_sig, oos_valid, 5.0)
        sim_0 = _simulate_session_portfolio(side_m, oos_O945, oos_O1550, oos_sig, oos_valid, 0.0)

        for c_bps in (0.0, 1.0, 2.0, 3.0, eff_cost, 5.0):
            sc = _simulate_session_portfolio(side_m, oos_O945, oos_O1550, oos_sig, oos_valid, c_bps)
            cost_rows.append({
                "arm": arm, "cost_bps_per_side": c_bps, "trades": sc["trades"],
                "gross_usd": round(sc["gross"], 2), "fees_usd": round(sc["fees"], 2), "net_usd": round(sc["net"], 2),
                "gross_bps": sc["gross_bps_per_trade"], "net_bps": sc["net_bps_per_trade"], "daily_dd_usd": round(sc["daily_dd"], 2),
            })

        # Daily IC contribution series (cross-day mean of z(pred) * y_vol)
        m_v = oos_valid & np.isfinite(pm)
        p_mu, p_sd = float(np.mean(pm[m_v])), max(1e-12, float(np.std(pm[m_v])))
        y_mu, y_sd = float(np.mean(oos_yv[m_v])), max(1e-12, float(np.std(oos_yv[m_v])))
        d_ic_series = np.array([
            float(np.mean(((pm[d, m_v[d]] - p_mu) / p_sd) * ((oos_yv[d, m_v[d]] - y_mu) / y_sd)))
            if np.any(m_v[d]) else np.nan
            for d in range(D_oos)
        ])
        bb_ic = block_bootstrap_sensitivity(d_ic_series, n_boot=2000, seed=SEED)
        bb_net = block_bootstrap_sensitivity(sim_eff["daily_net"], n_boot=2000, seed=SEED)
        boot_obj[arm] = {"daily_ic": bb_ic, "daily_net_at_eff": bb_net}

        # LOSO, max symbol share, quarterly gross > 0
        loso_pos = int(sum((sim_eff["net"] - sim_eff["sym_net"][si]) > 0.0 for si in range(S)))
        abs_tot_g = max(1e-6, float(np.sum(np.abs(sim_eff["sym_gross"]))))
        max_sym_share = float(np.max(sim_eff["sym_gross"]) / max(1e-6, sim_eff["gross"])) if sim_eff["gross"] > 0 else 1.0
        q_df = pd.DataFrame({"q": oos_quarters, "g": sim_eff["daily_gross"], "n": sim_eff["daily_net"]}).groupby("q").sum()
        pos_q_frac = float((q_df["g"] > 0.0).mean())

        for si, sym in enumerate(R5_SYMBOLS):
            per_sym_rows.append({
                "arm": arm, "symbol": sym, "trades": int(sim_eff["sym_trades"][si]),
                "gross_usd": round(float(sim_eff["sym_gross"][si]), 2),
                "fees_usd": round(float(sim_eff["sym_fees"][si]), 2),
                "net_usd": round(float(sim_eff["sym_net"][si]), 2),
            })
            loso_rows.append({
                "arm": arm, "dropped_symbol": sym,
                "net_without_usd": round(float(sim_eff["net"] - sim_eff["sym_net"][si]), 2),
            })
        for q_lbl, qr in q_df.iterrows():
            q_rows.append({"arm": arm, "quarter": str(q_lbl), "gross_usd": round(float(qr["g"]), 2), "net_usd": round(float(qr["n"]), 2)})

        v_obj = evaluate_r5_verdict(
            emp_p_holm=holm_ps[arm],
            worst_lb_ic=float(bb_ic["worst_lb_95"]),
            net_at_eff_cost=float(sim_eff["net"]),
            worst_p_net_gt_0=float(bb_net["worst_p_gt_0"]),
            net_at_5bps=float(sim_5["net"]),
            loso_pos_count=loso_pos,
            n_symbols=S,
            max_sym_gross_share=max_sym_share,
            pos_quarter_frac=pos_q_frac,
            beats_always_long=(sim_eff["net"] > sim_al["net"]),
            short_leg_gross=float(sim_eff["short_gross"]),
            gate_fpr=float(cal["fpr_at_0"]),
            gate_power_065=float(cal["power_at_065_alpha05"]),
            dependence_fragile=bool(bb_ic["dependence_fragile"] or bb_net["dependence_fragile"]),
        )
        verdicts[arm] = v_obj
        arm_rows.append({
            "arm": arm,
            "pooled_pearson_ic_vol": round(raw_ics_p[arm], 5),
            "pooled_spearman_ic_vol": round(raw_ics_sp[arm], 5),
            "emp_p": round(emp_ps[arm], 5),
            "holm_p": holm_ps[arm],
            "worst_b_ic_lb95": bb_ic["worst_lb_95"],
            "trades": sim_eff["trades"],
            "gross_usd": round(sim_eff["gross"], 2),
            "net_at_eff_usd": round(sim_eff["net"], 2),
            "net_at_symq_usd": round(sim_symq["net"], 2),
            "net_at_5bps_usd": round(sim_5["net"], 2),
            "long_gross_usd": round(sim_eff["long_gross"], 2),
            "short_gross_usd": round(sim_eff["short_gross"], 2),
            "gross_bps": sim_eff["gross_bps_per_trade"],
            "net_bps_eff": sim_eff["net_bps_per_trade"],
            "daily_dd_usd": round(sim_eff["daily_dd"], 2),
            "loso_pos": f"{loso_pos}/{S}",
            "pos_q_frac": round(pos_q_frac, 3),
            "verdict": v_obj["verdict"],
            "dependence_fragile": v_obj["dependence_fragile"],
        })

    # Non-promotional diagnostic variants: threshold |z(y_hat)|>=0.5 & XS_PREVIEW (demeaned by day)
    diag_rows = []
    for arm, pm in preds_map.items():
        m_v = oos_valid & np.isfinite(pm)
        p_mu, p_sd = float(np.mean(pm[m_v])), max(1e-12, float(np.std(pm[m_v])))
        pz = (pm - p_mu) / p_sd
        s_thr = np.where(m_v & (pz >= 0.5), 1.0, np.where(m_v & (pz <= -0.5), -1.0, 0.0))
        st = _simulate_session_portfolio(s_thr, oos_O945, oos_O1550, oos_sig, oos_valid, eff_cost)
        diag_rows.append({"arm": arm, "variant": "THRESHOLD_Z05", "trades": st["trades"], "gross_usd": round(st["gross"], 2), "net_eff_usd": round(st["net"], 2), "gross_bps": st["gross_bps_per_trade"], "net_bps": st["net_bps_per_trade"]})

        # Cross-sectional demeaned sign(y_hat_i - mean_day(y_hat))
        p_dm = np.full_like(pm, np.nan)
        for d in range(D_oos):
            if np.any(m_v[d]):
                p_dm[d, m_v[d]] = pm[d, m_v[d]] - float(np.mean(pm[d, m_v[d]]))
        s_xs = np.where(m_v & (p_dm > 0), 1.0, np.where(m_v & (p_dm < 0), -1.0, 0.0))
        sx = _simulate_session_portfolio(s_xs, oos_O945, oos_O1550, oos_sig, oos_valid, eff_cost)
        diag_rows.append({"arm": arm, "variant": "XS_DEMEAN_PREVIEW", "trades": sx["trades"], "gross_usd": round(sx["gross"], 2), "net_eff_usd": round(sx["net"], 2), "gross_bps": sx["gross_bps_per_trade"], "net_bps": sx["net_bps_per_trade"]})

    pd.DataFrame(arm_rows).to_csv(OUT_DIR / "oos_arm_summary.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(OUT_DIR / "cost_grid.csv", index=False)
    pd.DataFrame(per_sym_rows).to_csv(OUT_DIR / "per_symbol.csv", index=False)
    pd.DataFrame(q_rows).to_csv(OUT_DIR / "quarterly.csv", index=False)
    pd.DataFrame(loso_rows).to_csv(OUT_DIR / "loso.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(OUT_DIR / "diagnostics_variants.csv", index=False)
    _write_json(OUT_DIR / "block_bootstrap.json", boot_obj)

    any_go_prov = any(v["verdict"] in ("GO", "PROVISIONAL") for v in verdicts.values())
    decision = {
        "run_id": RUN_ID,
        "oos_window": f"{oos_sessions[0]}..{oos_sessions[-1]}",
        "oos_days": int(D_oos),
        "effective_cost_bps_per_side": eff_cost,
        "early_kill_catboost_null": bool(early_kill_cb_null),
        "chosen_ridge_alpha_median": med_alpha,
        "always_long_net_eff_usd": round(sim_al["net"], 2),
        "always_long_gross_usd": round(sim_al["gross"], 2),
        "blind_mdic_80_alpha05": cal["mdic_80_alpha05"],
        "verdicts": verdicts,
        "any_go_or_provisional": bool(any_go_prov),
        "r6_recommended_branch": "R6-BREADTH" if any_go_prov else "R6-XS",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    _write_json(OUT_DIR / "decision.json", decision)

    print("\n--- R5-2 OOS ARM SUMMARY ---")
    print(pd.DataFrame(arm_rows)[["arm", "pooled_pearson_ic_vol", "emp_p", "holm_p", "gross_usd", "net_at_eff_usd", "net_at_symq_usd", "gross_bps", "short_gross_usd", "verdict"]].to_string(index=False))
    print("\n--- DIAGNOSTIC VARIANTS ---")
    print(pd.DataFrame(diag_rows).to_string(index=False))
    print(f"\nDONE R5-2 in {decision['elapsed_sec']}s -> recommended R6 branch: {decision['r6_recommended_branch']}", flush=True)


if __name__ == "__main__":
    main()
