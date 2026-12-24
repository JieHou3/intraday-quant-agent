"""Post-audit R6 diagnostics (Trial #22, diagnostic-only, does NOT alter R6 verdict).

1. Fractional-notional H1 rerun (fixes pre-split GOOGL/AMZN >$2,000 floor()=0 missing trades).
2. Dollar bridge reconciling R5 headline (+$9,038.69) vs R6 Step 0 1m-bar reconcile (+$8,348.77).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.r5_data_and_cost import R5_EARLY_CLOSE_DATES
from research.run_r6_confirmatory import (
    DIR_1D,
    DIR_1M,
    NBBO_PKL,
    _ensure_et_cols,
    worst_b_bootstrap,
)

R6_ART = REPO_ROOT / "artifacts" / "R6-ORMOM-OOU-20261224"
U_ORIG = json.loads((R6_ART / "prereg.json").read_text(encoding="utf-8"))["u_orig"]


def main() -> None:
    nbbo_df = pd.read_pickle(NBBO_PKL)
    n0945 = nbbo_df.loc[nbbo_df["slot"] == "09:45"].set_index(["et_date", "symbol"])
    n1550 = nbbo_df.loc[nbbo_df["slot"] == "15:50"].set_index(["et_date", "symbol"])

    spy_df = _ensure_et_cols(pd.read_pickle(DIR_1M / "SPY.pkl"))
    full_dates = sorted(
        d for d in spy_df["et_date"].astype(str).unique()
        if ("2021-01-04" <= d <= "2026-05-22") and (d not in R5_EARLY_CLOSE_DATES)
    )
    idx = pd.Index(full_dates, name="et_date")
    impact = 0.50e-4

    h1_rows = []
    rec_rows = []
    for sym in U_ORIG:
        df1m = _ensure_et_cols(pd.read_pickle(DIR_1M / f"{sym}.pkl"))
        d_sub = df1m.loc[df1m["et_date"].isin(full_dates)]
        or_sub = d_sub.loc[(d_sub["hhmm"] >= 930) & (d_sub["hhmm"] <= 944)].sort_values(["et_date", "hhmm"])
        b0930 = d_sub.loc[d_sub["hhmm"] == 930].set_index("et_date")["open"].reindex(idx).astype(float)
        b0944 = or_sub.groupby("et_date")["close"].last().reindex(idx).astype(float)
        b0945 = d_sub.loc[d_sub["hhmm"] == 945].set_index("et_date")["open"].reindex(idx).astype(float)
        b1550 = d_sub.loc[d_sub["hhmm"] == 1550].set_index("et_date")["open"].reindex(idx).astype(float)
        df1d = pd.read_pickle(DIR_1D / f"{sym}.pkl")
        o1d = df1d.drop_duplicates("et_date").set_index("et_date")["open"].reindex(idx).astype(float)
        o_open = o1d.where(o1d.notna() & (o1d > 0), b0930)

        sym_idx = pd.MultiIndex.from_product([full_dates, [sym]], names=["et_date", "symbol"])
        bid_en = n0945["bid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        ask_en = n0945["ask_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        mid_en = n0945["mid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        bid_ex = n1550["bid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        ask_ex = n1550["ask_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        mid_ex = n1550["mid_price"].reindex(sym_idx).droplevel("symbol").astype(float)

        ret_mid = np.log(mid_ex / mid_en)
        sig20_mid = ret_mid.rolling(20, min_periods=10).std(ddof=1).shift(1)
        ret_1m = np.log(b1550 / b0945)
        sig20_1m = ret_1m.rolling(20, min_periods=10).std(ddof=1).shift(1)

        or_ret_1d = np.log(b0944 / o_open)
        or_ret_930 = np.log(b0944 / b0930)
        d_1d = np.sign(or_ret_1d)
        d_930 = np.sign(or_ret_930)

        notional_frac_mid = np.minimum(2000.0, 60.0 / sig20_mid.clip(lower=1e-6))
        sh_frac = notional_frac_mid / mid_en
        sh_int = np.floor(notional_frac_mid / mid_en)
        en_ex = pd.Series(np.where(d_1d > 0, ask_en * (1.0 + impact), bid_en * (1.0 - impact)), index=idx)
        ex_ex = pd.Series(np.where(d_1d > 0, bid_ex * (1.0 - impact), ask_ex * (1.0 + impact)), index=idx)

        valid_h1 = (
            (idx <= "2023-05-31")
            & np.isfinite(or_ret_1d) & (d_1d != 0)
            & np.isfinite(mid_en) & (mid_en > 0) & np.isfinite(mid_ex) & (mid_ex > 0)
            & np.isfinite(bid_en) & np.isfinite(ask_en) & np.isfinite(bid_ex) & np.isfinite(ask_ex)
            & np.isfinite(sig20_mid) & (sig20_mid > 1e-6)
        )
        for dt_s in idx[valid_h1]:
            g = float(d_1d.loc[dt_s] * sh_frac.loc[dt_s] * (mid_ex.loc[dt_s] - mid_en.loc[dt_s]))
            n = float(d_1d.loc[dt_s] * sh_frac.loc[dt_s] * (ex_ex.loc[dt_s] - en_ex.loc[dt_s]))
            not_u = float(notional_frac_mid.loc[dt_s])
            ys = float(ret_mid.loc[dt_s] / sig20_mid.loc[dt_s])
            h1_rows.append({
                "et_date": dt_s, "symbol": sym, "dir": float(d_1d.loc[dt_s]),
                "notional": not_u, "gross_usd": g, "net_usd": n,
                "dir_y_std": float(d_1d.loc[dt_s] * ys),
                "was_zero_int": bool(sh_int.loc[dt_s] < 1),
            })

        # R5 window bridge (2023-06-01..2026-05-22)
        notional_1m = np.minimum(2000.0, 60.0 / sig20_1m.clip(lower=1e-6))
        sh_int_1m = np.floor(notional_1m / b0945)
        valid_r5 = (
            (idx >= "2023-06-01")
            & np.isfinite(or_ret_1d) & np.isfinite(or_ret_930)
            & np.isfinite(b0945) & (b0945 > 0) & np.isfinite(b1550) & (b1550 > 0)
            & np.isfinite(mid_en) & np.isfinite(mid_ex) & np.isfinite(sig20_mid) & np.isfinite(sig20_1m)
        )
        for dt_s in idx[valid_r5]:
            # R5 headline style: sign(or_ret_930), 1m-bar simple return, sig20_1m, integer shares at O_0945
            s_930 = float(d_930.loc[dt_s])
            s_1d = float(d_1d.loc[dt_s])
            g_r5_simple = s_930 * float(sh_int_1m.loc[dt_s]) * (float(b1550.loc[dt_s]) - float(b0945.loc[dt_s]))
            g_r5_log_1d = s_1d * float(sh_int.loc[dt_s] * mid_en.loc[dt_s]) * float(ret_1m.loc[dt_s])
            g_nbbo_mid = s_1d * float(sh_int.loc[dt_s]) * (float(mid_ex.loc[dt_s]) - float(mid_en.loc[dt_s]))
            g_930_log_1m_not = s_930 * float(sh_int_1m.loc[dt_s] * b0945.loc[dt_s]) * float(ret_1m.loc[dt_s])
            g_1d_sig1m_simple = s_1d * float(sh_int_1m.loc[dt_s]) * (float(b1550.loc[dt_s]) - float(b0945.loc[dt_s]))
            rec_rows.append({
                "r5_style_o930_simple_sig1m": g_r5_simple,
                "o930_log_sig1m": g_930_log_1m_not,
                "o1d_simple_sig1m": g_1d_sig1m_simple,
                "r6_step0_o1d_log1m_sigmid": g_r5_log_1d,
                "r6_nbbo_mid_simple": g_nbbo_mid,
            })

    hdf = pd.DataFrame(h1_rows)
    d_ew = hdf.groupby("et_date")["dir_y_std"].mean().to_numpy()
    wb = worst_b_bootstrap(d_ew, [1, 5, 10, 20], 2000)
    tot_not = float(hdf["notional"].sum())
    zero_df = hdf.loc[hdf["was_zero_int"]]
    rdf = pd.DataFrame(rec_rows)

    out = {
        "trial_id": "R6-DIAG-FRAC-H1",
        "purpose": "Diagnostic only (Trial #22); does NOT alter R6 preregistered verdict.",
        "fractional_h1_u_orig_2021_2023_05": {
            "n_trades": int(len(hdf)),
            "recovered_zero_int_trades": int(len(zero_df)),
            "recovered_symbols": zero_df["symbol"].value_counts().to_dict(),
            "recovered_gross_usd": float(zero_df["gross_usd"].sum()),
            "n_days": int(hdf["et_date"].nunique()),
            "daily_ew_ic": float(d_ew.mean()),
            "worst_b_p_one_sided": float(wb["worst_p_one_sided"]),
            "worst_b_lb90": float(wb["worst_lb90"]),
            "gross_usd": float(hdf["gross_usd"].sum()),
            "net_usd": float(hdf["net_usd"].sum()),
            "gross_bps_per_trade": float(hdf["gross_usd"].sum() / tot_not * 1e4),
            "net_bps_per_trade": float(hdf["net_usd"].sum() / tot_not * 1e4),
            "h1_still_fails": bool(wb["worst_p_one_sided"] > 0.10 and hdf["net_usd"].sum() < 0),
        },
        "r5_vs_r6_step0_bridge_2023_06_2026_05": {
            "n_matched_trades": int(len(rdf)),
            "r5_headline_reference_usd": 9038.69,
            "r5_style_o930_simple_sig1m_usd": float(rdf["r5_style_o930_simple_sig1m"].sum()),
            "o930_log_sig1m_usd": float(rdf["o930_log_sig1m"].sum()),
            "o1d_simple_sig1m_usd": float(rdf["o1d_simple_sig1m"].sum()),
            "r6_step0_o1d_log1m_sigmid_usd": float(rdf["r6_step0_o1d_log1m_sigmid"].sum()),
            "r6_nbbo_mid_simple_usd": float(rdf["r6_nbbo_mid_simple"].sum()),
            "note": "Difference between R5 (+$9,039) and R6 Step 0 (+$8,349) decomposes into: (1) O_0930 vs O_1Day open price, (2) simple vs log return on big trend days, (3) 1m vs NBBO-mid sizing sigma20, and (4) 33 fewer matched NBBO/bar rows.",
        },
    }
    (R6_ART / "r6_post_audit_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
