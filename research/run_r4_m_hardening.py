"""Runner for R4-M Methodological Hardening (non-alpha, non-promotional).

Outputs to artifacts/TSLA-R4-20261223/:
  - r4_m_signflip_null.json & r4_m_signflip_worlds.csv
  - r4_m_group_split.csv
  - r4_m_clustered_ci.json
  - r4_m_2x2_factorial.csv
  - r4_m_b1_11q_scenarios.csv
Does NOT overwrite frozen prereg.json, daily_ic.csv, costs.csv, deciles.csv, or fold_scores.csv.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.data import MAX_ALLOWED_DATE, build_data_bundle, filter_rth_1m, load_1m_csv
from research.engine import CostSpec, EngineConfig, run_simulation
from research.evaluation import moving_block_bootstrap_lower
from research.event_study import build_base_bar_context
from research.features import build_features
from research.r4_disc3_q5 import build_m2_q5_decisions
from research.r4_features import R4_FEATURE_NAMES, build_r4_universe_and_labels
from research.r4_m_hardening import (
    day_clustered_corr_bootstrap,
    day_clustered_ratio_bootstrap,
    evaluate_predictable_metric_gate,
    make_rademacher_1m_world,
    run_hold60_cat_simulation,
)
from research.r4_models import (
    SEED,
    compute_daily_spearman_ic,
    compute_equal_day_weights,
    fit_fold_preprocessor,
    fit_predict_m0,
    fit_predict_m1,
    make_catboost_model,
    transform_features,
)
from research.strategies import generate_decisions

RUN_ID = "TSLA-R4-20261223"
OUT_DIR = ROOT / "artifacts" / RUN_ID
CKPT_PATH = Path(r"C:\Users\Jie Hou\.quant_r4_state\r4_m_signflip_checkpoint.json")


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _eval_world_11q(tsla_1m: pd.DataFrame, qqq_1m: pd.DataFrame, spy_1m: pd.DataFrame) -> dict[str, Any]:
    u, l, fold_specs = build_r4_universe_and_labels(tsla_1m, qqq_1m, spy_1m, symbol="TSLA")
    m = u.merge(l[["session", "bar_end_utc", "C60_over_P", "label_status_60", "y60"]], on=["session", "bar_end_utc"], how="left")
    parts = []
    val_th_m2: dict[str, tuple[float, float]] = {}

    for fs in fold_specs:
        if fs.is_partial:
            continue
        tr = m.loc[m["session"].isin(set(fs.train_sessions)) & m["feature_ready"] & m["clock_eligible_60"] & (m["label_status_60"] == "complete")].copy()
        va = m.loc[m["session"].isin(set(fs.val_sessions)) & m["feature_ready"] & m["clock_eligible_60"] & (m["label_status_60"] == "complete")].copy()
        sc = m.loc[m["session"].isin(set(fs.score_sessions)) & m["feature_ready"] & m["clock_eligible_60"] & (m["label_status_60"] == "complete")].copy().reset_index(drop=True)
        if tr.empty or va.empty or sc.empty:
            continue
        tr = tr.loc[tr["label_available_at"] < va["decision_at"].min()].reset_index(drop=True)
        va = va.loc[va["label_available_at"] < sc["decision_at"].min()].reset_index(drop=True)
        prep = fit_fold_preprocessor(tr, R4_FEATURE_NAMES)
        Xt = transform_features(tr, prep)
        Xv = transform_features(va, prep)
        Xs = transform_features(sc, prep)
        yt = tr["y60"].to_numpy(dtype=float)
        wt = compute_equal_day_weights(tr["session"].to_numpy())

        _, p0_s, _, _ = fit_predict_m0(tr, yt, va, sc)
        _, p1_s, _, _ = fit_predict_m1(Xt, yt, wt, Xv, Xs)
        cb = make_catboost_model("CPU", seed=SEED)
        cb.fit(Xt, yt, sample_weight=wt)
        p2_v = cb.predict(Xv).astype(float)
        p2_s = cb.predict(Xs).astype(float)
        val_th_m2[fs.fold] = (float(np.quantile(p2_v, 0.10)), float(np.quantile(p2_v, 0.90)))

        sub = sc[["fold", "session", "slot_idx", "is_nonoverlap_60m", "C60_over_P", "y60"]].copy()
        sub["p0"] = p0_s
        sub["p1"] = p1_s
        sub["p2"] = p2_s
        parts.append(sub)

    df = pd.concat(parts, ignore_index=True)
    ic0 = compute_daily_spearman_ic(df["session"].to_numpy(), df["y60"].to_numpy(), df["p0"].to_numpy())
    ic1 = compute_daily_spearman_ic(df["session"].to_numpy(), df["y60"].to_numpy(), df["p1"].to_numpy())
    ic2 = compute_daily_spearman_ic(df["session"].to_numpy(), df["y60"].to_numpy(), df["p2"].to_numpy())
    m0_w = float(ic0.loc[ic0["scoreable"], "ic"].mean())
    m1_w = float(ic1.loc[ic1["scoreable"], "ic"].mean())
    m2_w = float(ic2.loc[ic2["scoreable"], "ic"].mean())

    ic2["d"] = ic2["ic"] - ic0["ic"]
    ic2["fold"] = df.groupby("session")["fold"].first().reindex(ic2["session"]).to_numpy()
    pos_q = int((ic2.loc[ic2["scoreable"]].groupby("fold")["d"].mean() > 0.0).sum())

    m1_p = float(spearmanr(df["p1"], df["y60"]).statistic)
    m2_p = float(spearmanr(df["p2"], df["y60"]).statistic)

    t_parts = []
    for fv, g in df.groupby("fold", sort=True):
        q10, q90 = val_th_m2[str(fv)]
        p = g["p2"].to_numpy(dtype=float)
        s = np.where((p > q90) & (p > 0.0), 1.0, np.where((p < q10) & (p < 0.0), -1.0, 0.0))
        sub = g.loc[s != 0.0].copy()
        if not sub.empty:
            sub["side"] = s[s != 0.0]
            t_parts.append(sub)
    if t_parts:
        ta = pd.concat(t_parts, ignore_index=True).sort_values(["session", "slot_idx"])
        ta["dg"] = ta["side"] * ta["y60"]
        ta["dn3"] = ta["dg"] - 3.0 * (1.0 + ta["C60_over_P"])
        gd = ta.groupby("session")[["dg", "dn3"]].mean()
        tf = ta.groupby("session", sort=True, as_index=False).first()
        tno = ta.loc[ta["is_nonoverlap_60m"]]
        day_g = float(gd["dg"].mean())
        day_n3 = float(gd["dn3"].mean())
        ev_g = float(ta["dg"].mean())
        ev_n3 = float(ta["dn3"].mean())
        first_g = float(tf["dg"].mean())
        nonov_g = float(tno["dg"].mean()) if not tno.empty else np.nan
    else:
        day_g = day_n3 = ev_g = ev_n3 = first_g = nonov_g = np.nan

    return {
        "m0_within_day_ic": round(m0_w, 5),
        "m1_within_day_ic": round(m1_w, 5),
        "m2_within_day_ic": round(m2_w, 5),
        "d_m2_m0_within_day_ic": round(m2_w - m0_w, 5),
        "m2_pos_quarters": pos_q,
        "m1_pooled_ic": round(m1_p, 5),
        "m2_pooled_ic": round(m2_p, 5),
        "m2_triggered_day_eq_gross_bps": round(day_g, 4) if np.isfinite(day_g) else None,
        "m2_triggered_day_eq_net3_bps": round(day_n3, 4) if np.isfinite(day_n3) else None,
        "m2_ev_eq_gross_bps": round(ev_g, 4) if np.isfinite(ev_g) else None,
        "m2_ev_eq_net3_bps": round(ev_n3, 4) if np.isfinite(ev_n3) else None,
        "m2_first_daily_gross_bps": round(first_g, 4) if np.isfinite(first_g) else None,
        "m2_nonoverlap_ev_eq_gross_bps": round(nonov_g, 4) if np.isfinite(nonov_g) else None,
        "naive_pos_ic_and_day_eq_gross": bool((m2_w - m0_w > 0.0) and np.isfinite(day_g) and (day_g > 0.0)),
    }


def _pf(net_arr: np.ndarray) -> float:
    gp = float(net_arr[net_arr > 0].sum())
    gn = float(-net_arr[net_arr < 0].sum())
    return round(gp / gn, 4) if gn > 0 else (99.9 if gp > 0 else 0.0)


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== R4-M Methodological Hardening: {RUN_ID} ===", flush=True)

    tsla_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "TSLA.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    qqq_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "QQQ.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)
    spy_raw = load_1m_csv(ROOT / "data" / "sip_3y" / "SPY.csv", feed_label="sip", max_date=MAX_ALLOWED_DATE)

    # 1. Verify World 0 (identity) matches frozen TSLA M2 within_day_ic
    w0 = _eval_world_11q(tsla_raw, qqq_raw, spy_raw)
    print(f"World 0 (real TSLA identity) check: m2_within_day_ic={w0['m2_within_day_ic']:+.5f}, m2_pooled_ic={w0['m2_pooled_ic']:+.5f}", flush=True)
    assert abs(w0["m2_within_day_ic"] - 0.08387) < 2e-4, f"World 0 mismatch: {w0}"

    # 2. Fast parts first: time_pos split + day-clustered CIs + 2x2 factorial attribution
    u, l, fold_specs = build_r4_universe_and_labels(tsla_raw, qqq_raw, spy_raw, symbol="TSLA")
    merged = u.merge(l[["session", "bar_end_utc", "P", "C60_over_P", "label_status_60", "y60"]], on=["session", "bar_end_utc"], how="left")
    ref_preds = pd.read_csv(OUT_DIR / "predictions.csv")

    val_th_m2: dict[str, tuple[float, float]] = {}
    fold_bundles = []
    for fs in fold_specs:
        tr = merged.loc[merged["session"].isin(set(fs.train_sessions)) & merged["feature_ready"] & merged["clock_eligible_60"] & (merged["label_status_60"] == "complete")].copy()
        va = merged.loc[merged["session"].isin(set(fs.val_sessions)) & merged["feature_ready"] & merged["clock_eligible_60"] & (merged["label_status_60"] == "complete")].copy()
        sc = merged.loc[merged["session"].isin(set(fs.score_sessions)) & merged["feature_ready"] & merged["clock_eligible_60"] & (merged["label_status_60"] == "complete")].copy().reset_index(drop=True)
        tr = tr.loc[tr["label_available_at"] < va["decision_at"].min()].reset_index(drop=True)
        va = va.loc[va["label_available_at"] < sc["decision_at"].min()].reset_index(drop=True)
        prep = fit_fold_preprocessor(tr, R4_FEATURE_NAMES)
        Xt = transform_features(tr, prep)
        Xv = transform_features(va, prep)
        Xs = transform_features(sc, prep)
        yt = tr["y60"].to_numpy(dtype=float)
        wt = compute_equal_day_weights(tr["session"].to_numpy())
        cb = make_catboost_model("CPU", seed=SEED)
        cb.fit(Xt, yt, sample_weight=wt)
        p2_v = cb.predict(Xv).astype(float)
        p2_s = cb.predict(Xs).astype(float)
        val_th_m2[fs.fold] = (float(np.quantile(p2_v, 0.10)), float(np.quantile(p2_v, 0.90)))
        if not fs.is_partial:
            fold_bundles.append({"fold": fs.fold, "prep": prep, "model": cb, "Xs": Xs, "sc": sc, "base_pred": p2_s, "q10": val_th_m2[fs.fold][0], "q90": val_th_m2[fs.fold][1]})

    # 2a. Split time_pos into time_clock (3) vs time_level_anchor (6)
    split_groups = {
        "time_clock": ("tp_frac_day", "tp_sin_day", "tp_cos_day"),
        "time_level_anchor": (
            "tp_dist_open_atr", "tp_dist_prev_high_atr", "tp_dist_prev_low_atr",
            "tp_dist_prev_close_atr", "tp_dist_or_high_atr", "tp_dist_or_low_atr",
        ),
    }
    fi_df = pd.read_csv(OUT_DIR / "feature_importance_catboost.csv")
    fi_map = dict(zip(fi_df["feature"], fi_df["mean_pct"]))
    base_df = pd.concat([pd.DataFrame({"fold": fb["fold"], "session": fb["sc"]["session"].to_numpy(), "y": fb["sc"]["y60"].to_numpy(float), "p": fb["base_pred"]}) for fb in fold_bundles], ignore_index=True)
    base_wic = float(compute_daily_spearman_ic(base_df["session"].to_numpy(), base_df["y"].to_numpy(), base_df["p"].to_numpy()).query("scoreable")["ic"].mean())
    base_pic = float(spearmanr(base_df["p"], base_df["y"]).statistic)
    rng_sp = np.random.default_rng(SEED + 555)
    sp_rows = []
    for gname, gcols in split_groups.items():
        gset = set(gcols)
        cb_sum = float(sum(v for k, v in fi_map.items() if (k in gset) or (k.startswith("isna_") and k[5:] in gset)))
        w_drops, p_drops = [], []
        for _ in range(20):
            pparts = []
            for fb in fold_bundles:
                prep = fb["prep"]
                cidx = [i for i, c in enumerate(prep.active_cols) if (c in gset) or (c.startswith("isna_") and c[5:] in gset)]
                Xp = fb["Xs"].copy()
                if cidx:
                    sa = fb["sc"]["session"].astype(str).to_numpy()
                    ka = fb["sc"]["slot_idx"].to_numpy(int)
                    ea = fb["sc"]["is_early_close"].to_numpy(bool)
                    k2r = {(sa[i], int(ka[i])): i for i in range(len(sa))}
                    dmap = {}
                    for ec_v in (False, True):
                        ds = sorted({sa[i] for i in range(len(sa)) if bool(ea[i]) == ec_v})
                        if len(ds) >= 2:
                            pd_ = rng_sp.permutation(ds)
                            for j in range(len(ds)):
                                if pd_[j] == ds[j]:
                                    pd_[j], pd_[(j + 1) % len(ds)] = pd_[(j + 1) % len(ds)], pd_[j]
                            for s0, s1 in zip(ds, pd_):
                                dmap[s0] = str(s1)
                    srows = np.arange(len(sa))
                    for i in range(len(sa)):
                        dst = dmap.get(sa[i])
                        if dst is not None and (dst, int(ka[i])) in k2r:
                            srows[i] = k2r[(dst, int(ka[i]))]
                    Xp[:, cidx] = fb["Xs"][srows][:, cidx]
                pp = fb["model"].predict(Xp).astype(float)
                pparts.append(pd.DataFrame({"session": fb["sc"]["session"].to_numpy(), "y": fb["sc"]["y60"].to_numpy(float), "p": pp}))
            pdf = pd.concat(pparts, ignore_index=True)
            pw = float(compute_daily_spearman_ic(pdf["session"].to_numpy(), pdf["y"].to_numpy(), pdf["p"].to_numpy()).query("scoreable")["ic"].mean())
            pp_ic = float(spearmanr(pdf["p"], pdf["y"]).statistic)
            w_drops.append(base_wic - pw)
            p_drops.append(base_pic - pp_ic)
        sp_rows.append({
            "subgroup": gname, "n_features": len(gcols), "features": ",".join(gcols),
            "catboost_imp_pct": round(cb_sum, 2),
            "within_day_ic_drop_mean": round(float(np.mean(w_drops)), 5),
            "pooled_ic_drop_mean": round(float(np.mean(p_drops)), 5),
        })
    pd.DataFrame(sp_rows).to_csv(OUT_DIR / "r4_m_group_split.csv", index=False)
    print("Saved r4_m_group_split.csv", flush=True)

    # 2b. Day-clustered ratio-of-sums CIs (B6/B7)
    score_fq = ref_preds.loc[(ref_preds["label_status_60"] == "complete") & (~ref_preds["is_partial_fold"])].copy().reset_index(drop=True)
    t_parts = []
    for fv, g in score_fq.groupby("fold", sort=True):
        q10, q90 = val_th_m2[str(fv)]
        p = g["pred_m2"].to_numpy(float)
        s = np.where((p > q90) & (p > 0.0), 1.0, np.where((p < q10) & (p < 0.0), -1.0, 0.0))
        sub = g.loc[s != 0.0].copy()
        if not sub.empty:
            sub["side"] = s[s != 0.0]
            sub["dg"] = sub["side"] * sub["y60"]
            sub["dn3"] = sub["dg"] - 3.0 * (1.0 + sub["C60_over_P"])
            t_parts.append(sub)
    t_all = pd.concat(t_parts, ignore_index=True).sort_values(["session", "slot_idx"])
    t_first = t_all.groupby("session", sort=True, as_index=False).first()
    t_nonov = t_all.loc[t_all["is_nonoverlap_60m"]].copy()

    # Compute exact C1 non-tail deltas per event for clustered CI
    c1_rows_all, c1_rows_first = [], []
    side_map = np.zeros(len(score_fq), dtype=np.int8)
    for fv, idx in score_fq.groupby("fold", sort=False).groups.items():
        q10, q90 = val_th_m2[str(fv)]
        pv = score_fq.loc[idx, "pred_m2"].to_numpy(float)
        side_map[idx] = np.where((pv > q90) & (pv > 0.0), 1, np.where((pv < q10) & (pv < 0.0), -1, 0)).astype(np.int8)
    sc_s = score_fq.copy()
    sc_s["side"] = side_map
    for fv, ev_f in t_all.groupby("fold", sort=True):
        pool = sc_s.loc[(sc_s["fold"] == fv) & (sc_s["side"] == 0)]
        pb = {int(k): g for k, g in pool.groupby("slot_idx")}
        first_keys = set(zip(t_first.loc[t_first["fold"] == fv, "session"], t_first.loc[t_first["fold"] == fv, "slot_idx"]))
        for r in ev_f.itertuples(index=False):
            pg = pb.get(int(r.slot_idx))
            if pg is None:
                continue
            pgd = pg.loc[pg["session"] != r.session]
            if pgd["session"].nunique() >= 5:
                dl = float(r.side) * (float(r.y60) - float(pgd["y60"].mean()))
                c1_rows_all.append((str(r.session), str(r.fold), dl))
                if (r.session, r.slot_idx) in first_keys:
                    c1_rows_first.append((str(r.session), str(r.fold), dl))
    c1_a_df = pd.DataFrame(c1_rows_all, columns=["session", "fold", "d"])
    c1_f_df = pd.DataFrame(c1_rows_first, columns=["session", "fold", "d"])

    clustered_ci = {
        "m2_all_tail_ev_eq_gross": day_clustered_ratio_bootstrap(t_all["session"].to_numpy(), t_all["fold"].to_numpy(), t_all["dg"].to_numpy()),
        "m2_all_tail_ev_eq_net3": day_clustered_ratio_bootstrap(t_all["session"].to_numpy(), t_all["fold"].to_numpy(), t_all["dn3"].to_numpy()),
        "m2_nonoverlap_60m_ev_eq_gross": day_clustered_ratio_bootstrap(t_nonov["session"].to_numpy(), t_nonov["fold"].to_numpy(), t_nonov["dg"].to_numpy()),
        "m2_nonoverlap_60m_ev_eq_net3": day_clustered_ratio_bootstrap(t_nonov["session"].to_numpy(), t_nonov["fold"].to_numpy(), t_nonov["dn3"].to_numpy()),
        "m2_first_daily_gross": day_clustered_ratio_bootstrap(t_first["session"].to_numpy(), t_first["fold"].to_numpy(), t_first["dg"].to_numpy()),
        "m2_first_daily_net3": day_clustered_ratio_bootstrap(t_first["session"].to_numpy(), t_first["fold"].to_numpy(), t_first["dn3"].to_numpy()),
        "m2_c1_delta_all_tail_ev_eq": day_clustered_ratio_bootstrap(c1_a_df["session"].to_numpy(), c1_a_df["fold"].to_numpy(), c1_a_df["d"].to_numpy()),
        "m2_c1_delta_first_daily": day_clustered_ratio_bootstrap(c1_f_df["session"].to_numpy(), c1_f_df["fold"].to_numpy(), c1_f_df["d"].to_numpy()),
        "m2_pooled_corr_11q": day_clustered_corr_bootstrap(score_fq["session"].to_numpy(), score_fq["fold"].to_numpy(), score_fq["pred_m2"].to_numpy(), score_fq["y60"].to_numpy()),
        "predictable_metric_gate_real_m2": evaluate_predictable_metric_gate(
            within_day_ic=w0["m2_within_day_ic"],
            triggered_day_eq_net3_bps=float(t_all.groupby("session")["dn3"].mean().mean()),
            ev_eq_net3_lb5_bps=float(day_clustered_ratio_bootstrap(t_all["session"].to_numpy(), t_all["fold"].to_numpy(), t_all["dn3"].to_numpy())["lower_5"]),
            first_daily_net3_bps=float(t_first["dn3"].mean()),
            nonoverlap_net3_bps=float(t_nonov["dn3"].mean()),
            pooled_ic=w0["m2_pooled_ic"],
        ),
    }
    _write_json(OUT_DIR / "r4_m_clustered_ci.json", clustered_ci)
    print("Saved r4_m_clustered_ci.json", flush=True)

    # 2c. 2x2 post-hoc factorial replay attribution + B1 11Q exact scenario breakdown
    tsla_bundle = build_data_bundle(tsla_raw, symbol="TSLA", feed_label="sip")
    rth_1m = tsla_bundle["rth_1m"]
    features = build_features(rth_1m, bars_3m=tsla_bundle["bars_3m"], bars_15m=tsla_bundle["bars_15m"], bars_60m=tsla_bundle["bars_60m"])
    dec_b1 = generate_decisions("B1", features)
    dec_m2 = build_m2_q5_decisions(features, ref_preds, val_th_m2)
    fq_folds = [fs for fs in fold_specs if not fs.is_partial]

    fact_rows = []
    b1_rows = []
    early_stop_rev_info = {}

    for scen_name, cspec in (("bps_0", CostSpec(mode="bps", one_way_bps=0.0)), ("bps_3", CostSpec(mode="bps", one_way_bps=3.0))):
        cfg = EngineConfig(cost=cspec, processing_delay_sec=1.0)
        # KAMA exit cells (existing engine)
        for entry_name, d_df in (("B1_ENTRY", dec_b1), ("M2_TAIL_ENTRY", dec_m2)):
            tl, dl = [], []
            for fs in fq_folds:
                res = run_simulation(rth_1m, d_df, cfg, sessions_filter=set(fs.score_sessions), symbol="TSLA", arm=entry_name)
                assert bool(res.cash_conserved)
                dl.append(res.daily)
                if not res.trades.empty:
                    tl.append(res.trades)
            td = pd.concat(tl, ignore_index=True)
            dd = pd.concat(dl, ignore_index=True).sort_values("session")
            dn = dd.loc[~dd["invalid"], "net"].to_numpy(float)
            avg_not = float(td["notional"].mean())
            gr, fe, nt = float(td["gross_pnl"].sum()), float(td["fees"].sum()), float(dn.sum())
            stop_pct = float((td["exit_reason"] == "STOP").mean() * 100.0)
            fact_rows.append({
                "scenario": scen_name, "cell": f"{entry_name} x KAMA_EXIT",
                "trades": int(len(td)), "avg_notional_usd": round(avg_not, 2),
                "median_hold_min": round(float(td["duration_min"].median()), 1),
                "gross_usd": round(gr, 2), "fees_usd": round(fe, 2), "net_usd": round(nt, 2),
                "approx_gross_bps_per_trade": round(10000.0 * (gr / len(td)) / avg_not, 2),
                "approx_net_bps_per_trade": round(10000.0 * (nt / len(td)) / avg_not, 2),
                "pf": _pf(td["net_pnl"].to_numpy(float)),
                "stop_exit_pct": round(stop_pct, 2),
                "vs_cash_lb_b5": round(moving_block_bootstrap_lower(dn, block_len=5, seed=SEED), 3),
            })
            if entry_name == "B1_ENTRY":
                b1_rows.append({"scenario": scen_name, "trades": int(len(td)), "avg_notional_usd": round(avg_not, 2), "gross_usd": round(gr, 2), "fees_usd": round(fe, 2), "net_usd": round(nt, 2), "gross_bps_per_trade": round(10000.0 * (gr / len(td)) / avg_not, 2)})
            if entry_name == "M2_TAIL_ENTRY" and scen_name == "bps_3":
                # Check early STOP (<60m) vs realized y60 direction
                es = td.loc[(td["exit_reason"] == "STOP") & (td["duration_min"] < 60)].copy()
                es["entry_bar_floor"] = pd.to_datetime(es["entry_time"], utc=True) - pd.Timedelta(minutes=1)
                es["s"] = np.where(es["side"] == "LONG", 1.0, -1.0)
                j = es.merge(score_fq[["session", "bar_end_utc", "y60"]].assign(bar_end_utc=lambda x: pd.to_datetime(x["bar_end_utc"], utc=True)), left_on=["session", "entry_bar_floor"], right_on=["session", "bar_end_utc"], how="left")
                ok_j = j.loc[np.isfinite(j["y60"])]
                early_stop_rev_info = {
                    "early_stop_trades_lt60m": int(len(es)),
                    "matched_y60_rows": int(len(ok_j)),
                    "pct_favorable_at_60m": round(float(((ok_j["s"] * ok_j["y60"]) > 0).mean() * 100.0), 2) if not ok_j.empty else None,
                    "mean_side_y60_bps": round(float((ok_j["s"] * ok_j["y60"]).mean()), 2) if not ok_j.empty else None,
                }

        # HOLD60_CAT180 exit cells
        for cell_name, d_df, f_only in (
            ("B1_ENTRY x HOLD60_CAT180", dec_b1, False),
            ("M2_TAIL_ENTRY x HOLD60_CAT180", dec_m2, False),
            ("M2_FIRST_DAILY x HOLD60_CAT180", dec_m2, True),
        ):
            tl, dl = [], []
            for fs in fq_folds:
                res = run_hold60_cat_simulation(rth_1m, d_df, cfg, sessions_filter=set(fs.score_sessions), hold_min=60, cat_stop_frac=0.018, first_daily_only=f_only)
                assert bool(res["cash_conserved"])
                dl.append(res["daily"])
                if not res["trades"].empty:
                    tl.append(res["trades"])
            td = pd.concat(tl, ignore_index=True)
            dd = pd.concat(dl, ignore_index=True).sort_values("session")
            dn = dd["net"].to_numpy(float)
            avg_not = float(td["notional"].mean())
            gr, fe, nt = float(td["gross"].sum()), float(td["fees"].sum()), float(dn.sum())
            stop_pct = float((td["exit_reason"] == "CAT_STOP").mean() * 100.0)
            fact_rows.append({
                "scenario": scen_name, "cell": cell_name,
                "trades": int(len(td)), "avg_notional_usd": round(avg_not, 2),
                "median_hold_min": round(float(td["duration_min"].median()), 1),
                "gross_usd": round(gr, 2), "fees_usd": round(fe, 2), "net_usd": round(nt, 2),
                "approx_gross_bps_per_trade": round(10000.0 * (gr / len(td)) / avg_not, 2),
                "approx_net_bps_per_trade": round(10000.0 * (nt / len(td)) / avg_not, 2),
                "pf": _pf(td["net"].to_numpy(float)),
                "stop_exit_pct": round(stop_pct, 2),
                "vs_cash_lb_b5": round(moving_block_bootstrap_lower(dn, block_len=5, seed=SEED), 3),
            })

    pd.DataFrame(fact_rows).to_csv(OUT_DIR / "r4_m_2x2_factorial.csv", index=False)
    pd.DataFrame(b1_rows).to_csv(OUT_DIR / "r4_m_b1_11q_scenarios.csv", index=False)
    print(f"Saved r4_m_2x2_factorial.csv & early_stop_rev_info={early_stop_rev_info}", flush=True)

    # 3. End-to-end 32-feature CatBoost Rademacher Sign-Flip Null (B1/B2)
    # Time World 1 first to adapt N between 50 and 30 if >35s/world
    tsla_rth = filter_rth_1m(tsla_raw)
    qqq_rth = filter_rth_1m(qqq_raw)
    spy_rth = filter_rth_1m(spy_raw)
    base_frames = {"TSLA": tsla_rth[["open", "high", "low", "close", "volume"]], "QQQ": qqq_rth[["open", "high", "low", "close", "volume"]], "SPY": spy_rth[["open", "high", "low", "close", "volume"]]}

    worlds: list[dict[str, Any]] = []
    if CKPT_PATH.exists():
        ck = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
        worlds = list(ck.get("worlds", []))
    target_n = 50
    done_ids = {int(x["world_id"]) for x in worlds}
    print(f"Starting Rademacher sign-flip null (resuming {len(worlds)}/{target_n} worlds)...", flush=True)

    for w_id in range(target_n):
        if w_id in done_ids:
            continue
        tw0 = time.perf_counter()
        w_rng = np.random.default_rng(SEED + 1000 + w_id)
        wf = make_rademacher_1m_world(base_frames, rng=w_rng, identity=False)
        res_w = _eval_world_11q(wf["TSLA"], wf["QQQ"], wf["SPY"])
        res_w["world_id"] = int(w_id)
        res_w["elapsed_sec"] = round(time.perf_counter() - tw0, 2)
        worlds.append(res_w)
        if w_id == 0 and res_w["elapsed_sec"] > 35.0:
            target_n = 30
            print(f"World 1 took {res_w['elapsed_sec']:.1f}s > 35s; capping sign-flip null at N={target_n} worlds.", flush=True)
        if (len(worlds) % 5 == 0) or (len(worlds) >= target_n):
            _write_json(CKPT_PATH, {"target_n": target_n, "worlds": worlds})
            print(f"  Sign-flip progress: {len(worlds)}/{target_n} (last={res_w['elapsed_sec']:.1f}s, m2_wic={res_w['m2_within_day_ic']:+.4f}, m2_pic={res_w['m2_pooled_ic']:+.4f}, day_g={res_w['m2_triggered_day_eq_gross_bps']})", flush=True)
        if len(worlds) >= target_n:
            break

    wdf = pd.DataFrame(worlds).sort_values("world_id").reset_index(drop=True)
    wdf.to_csv(OUT_DIR / "r4_m_signflip_worlds.csv", index=False)

    def _dist(col: str, real_val: float) -> dict[str, Any]:
        vals = wdf[col].dropna().to_numpy(dtype=float)
        emp_ge = float((np.sum(vals >= real_val) + 1) / (len(vals) + 1))
        emp_abs = float((np.sum(np.abs(vals) >= abs(real_val)) + 1) / (len(vals) + 1))
        return {
            "real_tsla": round(float(real_val), 5),
            "null_mean": round(float(np.mean(vals)), 5),
            "null_sd": round(float(np.std(vals, ddof=1)), 5),
            "null_p025": round(float(np.quantile(vals, 0.025)), 5),
            "null_p50": round(float(np.quantile(vals, 0.50)), 5),
            "null_p95": round(float(np.quantile(vals, 0.95)), 5),
            "null_p975": round(float(np.quantile(vals, 0.975)), 5),
            "emp_p_ge": round(emp_ge, 4),
            "emp_p_two_sided": round(emp_abs, 4),
        }

    null_summary = {
        "n_worlds": int(len(wdf)),
        "world0_identity_check": w0,
        "early_stop_reversion_m2_q5_bps3": early_stop_rev_info,
        "frac_worlds_naive_pos_ic_and_day_eq_gross": round(float(wdf["naive_pos_ic_and_day_eq_gross"].mean()), 4),
        "metrics": {
            "m1_within_day_ic": _dist("m1_within_day_ic", w0["m1_within_day_ic"]),
            "m2_within_day_ic": _dist("m2_within_day_ic", w0["m2_within_day_ic"]),
            "d_m2_m0_within_day_ic": _dist("d_m2_m0_within_day_ic", w0["d_m2_m0_within_day_ic"]),
            "m1_pooled_ic": _dist("m1_pooled_ic", w0["m1_pooled_ic"]),
            "m2_pooled_ic": _dist("m2_pooled_ic", w0["m2_pooled_ic"]),
            "m2_triggered_day_eq_gross_bps": _dist("m2_triggered_day_eq_gross_bps", float(w0["m2_triggered_day_eq_gross_bps"])),
            "m2_ev_eq_gross_bps": _dist("m2_ev_eq_gross_bps", float(w0["m2_ev_eq_gross_bps"])),
            "m2_first_daily_gross_bps": _dist("m2_first_daily_gross_bps", float(w0["m2_first_daily_gross_bps"])),
            "m2_nonoverlap_ev_eq_gross_bps": _dist("m2_nonoverlap_ev_eq_gross_bps", float(w0["m2_nonoverlap_ev_eq_gross_bps"])),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    _write_json(OUT_DIR / "r4_m_signflip_null.json", null_summary)
    print(f"DONE R4-M in {null_summary['elapsed_sec']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
