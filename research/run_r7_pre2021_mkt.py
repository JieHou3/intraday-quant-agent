"""R7-MKT-PRE2021: Untouched 2016-2020 SPY+QQQ SIP NBBO falsification & clean-OOT test.

Strict governance:
- Sealed window 2026-06-01..2026-11-30 is HARD-BLOCKED (MAX_ALLOWED_DATE = 2026-05-22).
- Never mixes R5 discovery window (2023-06..2026-05) into the clean-OOT gate!
- Uses frozen prereg.json SHA-256 verification before evaluating.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.alpaca_data import fetch_alpaca_bars_df, fetch_alpaca_multi_quotes_snapshot
from research.r5_data_and_cost import R5_EARLY_CLOSE_DATES
from research.run_r6_confirmatory import (
    DIR_1D as R6_DIR_1D,
    DIR_1M as R6_DIR_1M,
    NBBO_PKL as R6_NBBO_PKL,
    _ensure_et_cols,
    synchronous_sign_flip_null,
    worst_b_bootstrap,
)

ART_DIR = REPO_ROOT / "artifacts" / "R7-MKT-PRE2021-20261224"
CACHE_DIR = REPO_ROOT / "data" / "alpaca_cache"
DIR_1D_PRE = CACHE_DIR / "r7_sip_1d_pre2021"
DIR_1M_PRE = CACHE_DIR / "r7_rth_1m_pre2021"
NBBO_PRE_PKL = CACHE_DIR / "r7_nbbo_pre2021.pkl"

_TLS = threading.local()


def _get_session() -> requests.Session:
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        _TLS.session = s
    return s


def _verify_prereg_sha(prereg: dict[str, Any]) -> bool:
    stored = prereg.get("canonical_sha256")
    copy = {k: v for k, v in prereg.items() if k != "canonical_sha256"}
    canon = json.dumps(copy, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canon).hexdigest() == stored


def evaluate_r7_verdict(
    *,
    pre_ic: float,
    pre_gross_bps: float,
    clean_ic: float,
    clean_worst_p: float,
    clean_null_p: float,
    clean_net_usd: float,
    clean_pos_years: int,
    clean_ex_top10_gross: float,
    clean_dedrifted_ic: float,
    alpha: float = 0.05,
    min_pos_years: int = 5,
) -> str:
    """Frozen R7 verdict rules from 15_R7_PREREG_PLAN.md."""
    if pre_ic <= 0.0 or pre_gross_bps <= 0.0:
        return "NO_GO_TERMINAL"
    if (
        clean_ic > 0.0
        and clean_worst_p <= alpha
        and clean_null_p <= alpha
        and clean_net_usd > 0.0
        and clean_pos_years >= min_pos_years
        and clean_ex_top10_gross > 0.0
        and clean_dedrifted_ic > 0.0
    ):
        return "SURVIVE_TO_SHADOW"
    return "UNDERPOWERED_SHADOW_ONLY"


def _fetch_pre2021_bars(syms: list[str]) -> None:
    DIR_1D_PRE.mkdir(parents=True, exist_ok=True)
    DIR_1M_PRE.mkdir(parents=True, exist_ok=True)
    s_utc = "2016-01-04T09:00:00Z"
    e_utc = "2020-12-31T23:59:59Z"
    for sym in syms:
        p1d = DIR_1D_PRE / f"{sym}.pkl"
        if not p1d.exists():
            df = fetch_alpaca_bars_df(sym, s_utc, e_utc, timeframe="1Day", feed="sip", adjustment="split")
            if not df.empty:
                df["et_date"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
            df.to_pickle(p1d)
            print(f"[R7-FETCH] 1Day {sym}: {len(df)} rows")
        p1m = DIR_1M_PRE / f"{sym}.pkl"
        if not p1m.exists():
            df = fetch_alpaca_bars_df(sym, s_utc, e_utc, timeframe="1Min", feed="sip", adjustment="split")
            ts_et = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York")
            hhmm = ts_et.dt.hour * 100 + ts_et.dt.minute
            rth = df.loc[(hhmm >= 930) & (hhmm <= 1559)].copy()
            rth["et_date"] = ts_et.loc[rth.index].dt.strftime("%Y-%m-%d")
            rth["hhmm"] = hhmm.loc[rth.index].astype(np.int16)
            rth.reset_index(drop=True).to_pickle(p1m)
            print(f"[R7-FETCH] 1Min RTH {sym}: {len(rth)} rows")


def _fetch_day_nbbo_pair(et_date: str, syms: list[str]) -> list[dict]:
    sess = _get_session()
    rows: list[dict] = []
    for slot_name in ("09:45", "15:50"):
        t0 = pd.Timestamp(f"{et_date} {slot_name}:00.500", tz="America/New_York").tz_convert("UTC")
        found = fetch_alpaca_multi_quotes_snapshot(
            syms, t0, t0 + pd.Timedelta(seconds=2), feed="sip", limit=2_000, max_pages=1, session_http=sess
        )
        missing = [s for s in syms if s not in found]
        if missing:
            fb = fetch_alpaca_multi_quotes_snapshot(
                missing, t0, t0 + pd.Timedelta(seconds=60), feed="sip", limit=2_000, max_pages=1, session_http=sess
            )
            found.update(fb)
        for s in syms:
            rec = found.get(s)
            if rec is not None:
                rows.append({
                    "et_date": et_date, "slot": slot_name, "symbol": s,
                    "bid_price": rec["bid_price"], "ask_price": rec["ask_price"],
                    "mid_price": rec["mid_price"], "half_spread_bps": rec["half_spread_bps"],
                    "quote_ts": rec["timestamp"],
                })
    return rows


def _fetch_pre2021_nbbo(full_days: list[str], syms: list[str]) -> pd.DataFrame:
    existing_rows: list[dict] = []
    done_days: set[str] = set()
    if NBBO_PRE_PKL.exists():
        old = pd.read_pickle(NBBO_PRE_PKL)
        if not old.empty:
            existing_rows = old.to_dict("records")
            done_days = set(old["et_date"].unique().tolist())
            print(f"[R7-FETCH] Resuming NBBO from {len(done_days)} days")
    todo = [d for d in full_days if d not in done_days]
    if todo:
        t0 = time.time()
        buf = list(existing_rows)
        done = 0
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(_fetch_day_nbbo_pair, d, syms) for d in todo]
            for f in as_completed(futs):
                buf.extend(f.result())
                done += 1
                if done % 250 == 0 or done == len(todo):
                    elapsed = time.time() - t0
                    eta_m = (len(todo) - done) / max(done / max(elapsed, 0.1), 1e-6) / 60.0
                    df_chk = pd.DataFrame(buf)
                    tmp = NBBO_PRE_PKL.with_suffix(".pkl.tmp")
                    df_chk.to_pickle(tmp)
                    tmp.replace(NBBO_PRE_PKL)
                    print(f"[R7-FETCH] NBBO {len(done_days)+done}/{len(full_days)} ({elapsed:.1f}s, ETA {eta_m:.1f}m), rows={len(df_chk)}")
    return pd.read_pickle(NBBO_PRE_PKL)


def _summarize_slice(df: pd.DataFrame, syms: list[str]) -> dict[str, Any]:
    if df.empty:
        return {"n_trades": 0, "n_days": 0}
    tot_not = float(df["notional_usd"].sum())
    g_usd = float(df["gross_pnl_usd"].sum())
    n_usd = float(df["net_pnl_usd"].sum())
    d_ew = df.groupby("et_date")["dir_y_std"].mean().to_numpy(dtype=np.float64)
    wb = worst_b_bootstrap(d_ew, [1, 5, 10, 20], 2000)

    # De-drifted IC: demean y_std across this slice before scoring direction
    mu_y = float(df["y_std"].mean())
    d_dd = (df["dir"] * (df["y_std"] - mu_y)).groupby(df["et_date"]).mean().to_numpy(dtype=np.float64)

    # Synchronous sign-flip null
    pd_piv = df.pivot_table(index="et_date", columns="symbol", values="dir", aggfunc="first").reindex(columns=syms)
    py_piv = df.pivot_table(index="et_date", columns="symbol", values="y_std", aggfunc="first").reindex(columns=syms)
    null_res = synchronous_sign_flip_null(pd_piv.to_numpy(), py_piv.to_numpy(), n_worlds=1000)

    day_g = df.groupby("et_date")["gross_pnl_usd"].sum().sort_values(ascending=False)
    ex_top10 = float(day_g.iloc[10:].sum()) if len(day_g) > 10 else 0.0
    g_bps = g_usd / tot_not * 1e4
    n_bps = n_usd / tot_not * 1e4
    return {
        "n_trades": int(len(df)),
        "n_days": int(df["et_date"].nunique()),
        "gross_usd": g_usd,
        "net_usd": n_usd,
        "gross_bps_per_trade": float(g_bps),
        "net_bps_per_trade": float(n_bps),
        "median_cost_bps_per_side": float(df["cost_bps_per_side"].median()),
        "breakeven_bps_per_side": float(g_bps / 2.0),
        "daily_ew_ic": float(d_ew.mean()),
        "dedrifted_ic": float(d_dd.mean()),
        "long_gross_usd": float(df.loc[df["dir"] > 0, "gross_pnl_usd"].sum()),
        "short_gross_usd": float(df.loc[df["dir"] < 0, "gross_pnl_usd"].sum()),
        "ex_top10_days_gross_usd": ex_top10,
        "worst_b_p_one_sided": float(wb["worst_p_one_sided"]),
        "worst_b_lb95": float(wb["worst_lb95"]),
        "bootstrap": wb,
        "null_1000": null_res,
    }


def main() -> None:
    t0 = time.time()
    prereg = json.loads((ART_DIR / "prereg.json").read_text(encoding="utf-8"))
    assert _verify_prereg_sha(prereg), "R7 PREREG SHA256 MISMATCH"
    syms: list[str] = list(prereg["symbols"])
    early_all = set(R5_EARLY_CLOSE_DATES) | set(prereg["early_close_dates_pre2021"])
    impact = float(prereg["impact_bps_per_side"]) * 1e-4

    _fetch_pre2021_bars(syms)
    spy_pre = pd.read_pickle(DIR_1M_PRE / "SPY.pkl")
    pre_days = sorted(
        d for d in spy_pre["et_date"].astype(str).unique()
        if ("2016-01-04" <= d <= "2020-12-31") and (d not in early_all)
    )
    nbbo_pre = _fetch_pre2021_nbbo(pre_days, syms)
    exp_pre = len(pre_days) * len(syms) * 2
    cov_pre = len(nbbo_pre) / max(1, exp_pre) * 100.0
    inv_pre = int((nbbo_pre["ask_price"] <= nbbo_pre["bid_price"]).sum())
    print(f"[R7] Pre-2021 NBBO: {len(nbbo_pre)}/{exp_pre} ({cov_pre:.2f}%), invalid={inv_pre}")

    # Combine 2016-2020 + 2021-2026-05-22 (strictly <= 2026-05-22)
    nbbo_all = pd.concat([nbbo_pre, pd.read_pickle(R6_NBBO_PKL)], ignore_index=True)
    nbbo_all = nbbo_all.loc[nbbo_all["symbol"].isin(syms)].drop_duplicates(["et_date", "slot", "symbol"])
    assert nbbo_all["et_date"].max() <= prereg["max_allowed_date"], "SEALED VIOLATION"
    n0945 = nbbo_all.loc[nbbo_all["slot"] == "09:45"].set_index(["et_date", "symbol"])
    n1550 = nbbo_all.loc[nbbo_all["slot"] == "15:50"].set_index(["et_date", "symbol"])

    rows = []
    sub_diag: dict[str, list[dict]] = {"2016_2020": [], "2021_2026": []}
    for sym in syms:
        d1m = pd.concat([
            pd.read_pickle(DIR_1M_PRE / f"{sym}.pkl"),
            _ensure_et_cols(pd.read_pickle(R6_DIR_1M / f"{sym}.pkl")),
        ], ignore_index=True)
        d1m = d1m.drop_duplicates("timestamp").sort_values("timestamp")
        assert d1m["et_date"].max() <= prereg["max_allowed_date"], "SEALED VIOLATION"

        d1d = pd.concat([
            pd.read_pickle(DIR_1D_PRE / f"{sym}.pkl"),
            pd.read_pickle(R6_DIR_1D / f"{sym}.pkl"),
        ], ignore_index=True).drop_duplicates("et_date").set_index("et_date")["open"]

        full_dates = sorted(
            d for d in d1m["et_date"].astype(str).unique()
            if ("2016-01-04" <= d <= prereg["max_allowed_date"]) and (d not in early_all)
        )
        idx = pd.Index(full_dates, name="et_date")
        d_sub = d1m.loc[d1m["et_date"].isin(full_dates)]
        or_sub = d_sub.loc[(d_sub["hhmm"] >= 930) & (d_sub["hhmm"] <= 944)].sort_values(["et_date", "hhmm"])
        b0930 = d_sub.loc[d_sub["hhmm"] == 930].set_index("et_date")["open"].reindex(idx).astype(float)
        b0944 = or_sub.groupby("et_date")["close"].last().reindex(idx).astype(float)
        b0945 = d_sub.loc[d_sub["hhmm"] == 945].set_index("et_date")["open"].reindex(idx).astype(float)
        b1530 = d_sub.loc[d_sub["hhmm"] == 1530].set_index("et_date")["open"].reindex(idx).astype(float)
        b1550 = d_sub.loc[d_sub["hhmm"] == 1550].set_index("et_date")["open"].reindex(idx).astype(float)
        b1559 = d_sub.loc[d_sub["hhmm"] == 1559].set_index("et_date")["close"].reindex(idx).astype(float)
        o1d = d1d.reindex(idx).astype(float)
        o_open = o1d.where(o1d.notna() & (o1d > 0), b0930)
        or_ret = np.log(b0944 / o_open)
        dir_s = np.sign(or_ret)

        sym_idx = pd.MultiIndex.from_product([full_dates, [sym]], names=["et_date", "symbol"])
        bid_en = n0945["bid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        ask_en = n0945["ask_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        mid_en = n0945["mid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        hs_en = n0945["half_spread_bps"].reindex(sym_idx).droplevel("symbol").astype(float)
        bid_ex = n1550["bid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        ask_ex = n1550["ask_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        mid_ex = n1550["mid_price"].reindex(sym_idx).droplevel("symbol").astype(float)
        hs_ex = n1550["half_spread_bps"].reindex(sym_idx).droplevel("symbol").astype(float)

        ret_mid = np.log(mid_ex / mid_en)
        sig20 = ret_mid.rolling(20, min_periods=10).std(ddof=1).shift(1)
        notional = np.minimum(2000.0, 60.0 / sig20.clip(lower=1e-6))
        sh_frac = notional / mid_en
        sh_int = np.floor(notional / mid_en)
        en_ex = pd.Series(np.where(dir_s > 0, ask_en * (1.0 + impact), bid_en * (1.0 - impact)), index=idx)
        ex_ex = pd.Series(np.where(dir_s > 0, bid_ex * (1.0 - impact), ask_ex * (1.0 + impact)), index=idx)

        valid = (
            np.isfinite(or_ret) & (dir_s != 0)
            & np.isfinite(mid_en) & (mid_en > 0) & np.isfinite(mid_ex) & (mid_ex > 0)
            & np.isfinite(bid_en) & np.isfinite(ask_en) & np.isfinite(bid_ex) & np.isfinite(ask_ex)
            & np.isfinite(sig20) & (sig20 > 1e-6)
        )
        for dt_s in idx[valid]:
            d_val = float(dir_s.loc[dt_s])
            sf = float(sh_frac.loc[dt_s])
            si = float(sh_int.loc[dt_s])
            me, mx = float(mid_en.loc[dt_s]), float(mid_ex.loc[dt_s])
            rows.append({
                "et_date": dt_s, "year": dt_s[:4], "symbol": sym, "dir": d_val,
                "notional_usd": float(notional.loc[dt_s]),
                "gross_pnl_usd": d_val * sf * (mx - me),
                "net_pnl_usd": d_val * sf * (float(ex_ex.loc[dt_s]) - float(en_ex.loc[dt_s])),
                "net_int_usd": d_val * si * (float(ex_ex.loc[dt_s]) - float(en_ex.loc[dt_s])),
                "cost_bps_per_side": 0.5 * (float(hs_en.loc[dt_s]) + float(hs_ex.loc[dt_s])) + float(prereg["impact_bps_per_side"]),
                "y_std": float(ret_mid.loc[dt_s] / sig20.loc[dt_s]),
                "dir_y_std": d_val * float(ret_mid.loc[dt_s] / sig20.loc[dt_s]),
            })
            # Non-gate 15:30->15:59 diagnostic
            if np.isfinite(b0945.loc[dt_s]) and np.isfinite(b1530.loc[dt_s]) and np.isfinite(b1550.loc[dt_s]) and np.isfinite(b1559.loc[dt_s]):
                r_all = d_val * float(np.log(b1559.loc[dt_s] / b0945.loc[dt_s])) * 1e4
                r_30 = d_val * float(np.log(b1559.loc[dt_s] / b1530.loc[dt_s])) * 1e4
                r_50 = d_val * float(np.log(b1550.loc[dt_s] / b0945.loc[dt_s])) * 1e4
                era = "2016_2020" if dt_s <= "2020-12-31" else "2021_2026"
                sub_diag[era].append({"r_0945_1559_bps": r_all, "r_1530_1559_bps": r_30, "r_0945_1550_bps": r_50})

    panel = pd.DataFrame(rows)
    pre_df = panel.loc[panel["et_date"] <= "2020-12-31"].copy()
    clean_df = panel.loc[panel["et_date"] <= "2023-05-31"].copy()
    r5_df = panel.loc[panel["et_date"] >= "2023-06-01"].copy()

    pre_m = _summarize_slice(pre_df, syms)
    clean_m = _summarize_slice(clean_df, syms)
    r5_m = _summarize_slice(r5_df, syms)
    full_m = _summarize_slice(panel, syms)

    yr_tbl = panel.groupby("year").agg(
        trades=("gross_pnl_usd", "count"),
        gross_usd=("gross_pnl_usd", "sum"),
        net_usd=("net_pnl_usd", "sum"),
        net_int_usd=("net_int_usd", "sum"),
        notional_usd=("notional_usd", "sum"),
        median_cost_bps=("cost_bps_per_side", "median"),
    ).reset_index()
    yr_tbl["gross_bps_per_trade"] = yr_tbl["gross_usd"] / yr_tbl["notional_usd"] * 1e4
    yr_tbl["net_bps_per_trade"] = yr_tbl["net_usd"] / yr_tbl["notional_usd"] * 1e4
    yr_tbl.to_csv(ART_DIR / "yearly_mkt_2016_2026.csv", index=False)

    yr_2016_2022 = yr_tbl.loc[yr_tbl["year"].isin([str(y) for y in range(2016, 2023)])]
    pos_yrs_16_22 = int((yr_2016_2022["gross_usd"] > 0.0).sum())

    verdict = evaluate_r7_verdict(
        pre_ic=pre_m["daily_ew_ic"],
        pre_gross_bps=pre_m["gross_bps_per_trade"],
        clean_ic=clean_m["daily_ew_ic"],
        clean_worst_p=clean_m["worst_b_p_one_sided"],
        clean_null_p=clean_m["null_1000"]["emp_p_one_sided"],
        clean_net_usd=clean_m["net_usd"],
        clean_pos_years=pos_yrs_16_22,
        clean_ex_top10_gross=clean_m["ex_top10_days_gross_usd"],
        clean_dedrifted_ic=clean_m["dedrifted_ic"],
        alpha=float(prereg["gates"]["clean_oot_alpha_one_sided"]),
        min_pos_years=int(prereg["gates"]["min_pos_years_2016_2022"]),
    )

    sub_out = {}
    for era, lst in sub_diag.items():
        sdf = pd.DataFrame(lst)
        tot_b = float(sdf["r_0945_1559_bps"].mean())
        l30_b = float(sdf["r_1530_1559_bps"].mean())
        b50 = float(sdf["r_0945_1550_bps"].mean())
        sub_out[era] = {
            "n_obs": int(len(sdf)),
            "mean_0945_1559_bps": tot_b,
            "mean_0945_1550_bps": b50,
            "mean_1530_1559_bps": l30_b,
            "last30m_share": float(l30_b / tot_b) if abs(tot_b) > 1e-6 else None,
        }
    (ART_DIR / "subwindow_1530_diag.json").write_text(json.dumps(sub_out, indent=2) + "\n", encoding="utf-8")

    def _strip(m: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in m.items() if k not in ("bootstrap", "null_1000")}

    pd.DataFrame([
        {"slice": "PRE2021_2016_2020_UNTOUCHED", **_strip(pre_m)},
        {"slice": "CLEAN_OOT_2016_2023_05", **_strip(clean_m)},
        {"slice": "R5_REF_2023_06_2026_05", **_strip(r5_m)},
        {"slice": "FULL_2016_2026_05_DIAG", **_strip(full_m)},
    ]).to_csv(ART_DIR / "slice_summary.csv", index=False)

    decision = {
        "run_id": prereg["run_id"],
        "verdict": verdict,
        "prereg_sha256_verified": True,
        "prereg_sha256": prereg["canonical_sha256"],
        "pre2021_nbbo_coverage_pct": float(cov_pre),
        "pre2021_nbbo_invalid": inv_pre,
        "pos_years_2016_2022": pos_yrs_16_22,
        "pre2021_2016_2020": pre_m,
        "clean_oot_2016_2023_05": clean_m,
        "r5_ref_2023_06_2026_05": r5_m,
        "full_2016_2026_05_diag": full_m,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (ART_DIR / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(f"[R7] VERDICT={verdict} (elapsed {time.time()-t0:.1f}s)")
    print(json.dumps({
        "verdict": verdict,
        "PRE2021": _strip(pre_m),
        "CLEAN_OOT": _strip(clean_m),
        "pos_years_2016_2022": f"{pos_yrs_16_22}/7",
    }, indent=2))


if __name__ == "__main__":
    main()
