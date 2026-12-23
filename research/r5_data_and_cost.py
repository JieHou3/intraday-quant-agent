"""R5-0: 12-Symbol SIP 1Min Panel Download, Hygiene Audit, and Historical Quotes Cost Calibration.

Strict governance:
- Strictly <= 2026-05-22 ET (sealed windows 2026-06-01..2026-11-30 untouched).
- Never overwrites data/sip_3y or data/raw; caches under data/alpaca_cache/r5_rth_1m/.
- Does NOT compute or view any real R5 OOS strategy returns or IC!
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.alpaca_data import fetch_alpaca_bars_df, fetch_alpaca_quotes_window
from research.data import EARLY_CLOSE_DATES, MAX_ALLOWED_DATE, load_1m_csv

NY_TZ = ZoneInfo("America/New_York")
R5_SYMBOLS: tuple[str, ...] = (
    "TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "META",
    "GOOGL", "AMD", "AVGO", "NFLX", "QQQ", "SPY",
)
R5_EARLY_CLOSE_DATES: frozenset[str] = EARLY_CLOSE_DATES | frozenset({"2021-11-26", "2022-11-25"})
YEAR_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2021-01-04T00:00:00Z", "2021-12-31T23:59:59Z"),
    ("2022-01-01T00:00:00Z", "2022-12-31T23:59:59Z"),
    ("2023-01-01T00:00:00Z", "2023-12-31T23:59:59Z"),
    ("2024-01-01T00:00:00Z", "2024-12-31T23:59:59Z"),
    ("2025-01-01T00:00:00Z", "2025-12-31T23:59:59Z"),
    ("2026-01-01T00:00:00Z", "2026-05-22T23:59:59Z"),
)
CACHE_DIR = ROOT / "data" / "alpaca_cache" / "r5_rth_1m"
OUT_DIR = ROOT / "artifacts" / "R5-SESSION-20261224"
KEYS_FILE = ROOT / "Alpaca_API_Keys.txt"


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _filter_full_rth(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "session", "slot_1m"])
    ts = pd.to_datetime(df["timestamp"], utc=True)
    et = ts.dt.tz_convert(NY_TZ)
    sess = et.dt.strftime("%Y-%m-%d")
    mod = et.dt.hour * 60 + et.dt.minute
    keep = (mod >= 570) & (mod < 960) & (sess <= MAX_ALLOWED_DATE)
    out = df.loc[keep, ["timestamp", "open", "high", "low", "close", "volume"]].copy()
    out["timestamp"] = ts.loc[keep]
    out["session"] = sess.loc[keep].to_numpy()
    out["slot_1m"] = (mod.loc[keep] - 570).astype(np.int16).to_numpy()
    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    return out


def download_symbol_panel(sym: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pkl_path = CACHE_DIR / f"{sym}.pkl"
    if pkl_path.exists():
        df = pd.read_pickle(pkl_path)
        return df, {"symbol": sym, "cached": True, "rows": int(len(df)), "meta_fb_stitched": False}

    parts = []
    meta_fb_stitched = False
    for s_utc, e_utc in YEAR_WINDOWS:
        df_y = fetch_alpaca_bars_df(
            sym, s_utc, e_utc, timeframe="1Min", feed="sip", adjustment="split", keys_file=KEYS_FILE
        )
        if not df_y.empty:
            parts.append(df_y)

    raw_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    # Special ticker rename check for META (formerly FB until 2022-06-08)
    if sym == "META" and not raw_df.empty:
        first_dt = pd.to_datetime(raw_df["timestamp"], utc=True).min().tz_convert(NY_TZ).strftime("%Y-%m-%d")
        if first_dt >= "2022-06-01":
            fb_parts = []
            for s_utc, e_utc in (
                ("2021-01-04T00:00:00Z", "2021-12-31T23:59:59Z"),
                ("2022-01-01T00:00:00Z", "2022-06-08T23:59:59Z"),
            ):
                dfb = fetch_alpaca_bars_df(
                    "FB", s_utc, e_utc, timeframe="1Min", feed="sip", adjustment="split", keys_file=KEYS_FILE
                )
                if not dfb.empty:
                    fb_parts.append(dfb)
            if fb_parts:
                fb_df = pd.concat(fb_parts, ignore_index=True)
                fb_last = float(fb_df.sort_values("timestamp")["close"].iloc[-1])
                meta_first = float(raw_df.sort_values("timestamp")["open"].iloc[0])
                if abs(fb_last - meta_first) / max(1e-6, meta_first) < 0.10:
                    raw_df = pd.concat([fb_df, raw_df], ignore_index=True)
                    meta_fb_stitched = True

    rth = _filter_full_rth(raw_df)
    tmp = pkl_path.with_suffix(".pkl.tmp")
    rth.to_pickle(tmp)
    tmp.replace(pkl_path)
    return rth, {
        "symbol": sym,
        "cached": False,
        "rows": int(len(rth)),
        "meta_fb_stitched": meta_fb_stitched,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_r5_0() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== R5-0: 12-Symbol SIP 1Min Panel + Overlap Audit + Quotes Cost Calibration ===", flush=True)

    # 1. Download/load all 12 symbols
    panels: dict[str, pd.DataFrame] = {}
    dl_meta = []
    for sym in R5_SYMBOLS:
        ts = time.perf_counter()
        df, info = download_symbol_panel(sym)
        panels[sym] = df
        info["elapsed_sec"] = round(time.perf_counter() - ts, 1)
        info["sha256"] = _sha256_file(CACHE_DIR / f"{sym}.pkl")
        dl_meta.append(info)
        print(f"  {sym:5s}: rows={len(df):,} cached={info['cached']} ({info['elapsed_sec']:.1f}s)", flush=True)

    # 2. Auto-detect any extra early-close dates from SPY (<300 bars and last slot <= 215)
    spy_g = panels["SPY"].groupby("session")["slot_1m"].agg(["count", "max"])
    auto_early = set(spy_g.loc[(spy_g["count"] < 300) & (spy_g["max"] <= 215)].index.astype(str))
    all_early = sorted(R5_EARLY_CLOSE_DATES | auto_early)
    early_set = set(all_early)

    # 3. Per-symbol hygiene & coverage audit
    cov_rows = []
    for sym in R5_SYMBOLS:
        df = panels[sym]
        if df.empty:
            continue
        non_early = df.loc[~df["session"].isin(early_set)]
        g_sess = non_early.groupby("session")
        n_full_days = int(g_sess.ngroups)
        # Missing OR bar (09:30..09:44 => slots 0..14 must all 15 exist)
        or_cnt = non_early.loc[non_early["slot_1m"] < 15].groupby("session")["slot_1m"].count()
        or_ok = (or_cnt.reindex(g_sess.groups.keys(), fill_value=0) == 15)
        has_0945 = non_early.loc[non_early["slot_1m"] == 15].groupby("session")["slot_1m"].count().reindex(g_sess.groups.keys(), fill_value=0) > 0
        has_1550 = non_early.loc[non_early["slot_1m"] == 380].groupby("session")["slot_1m"].count().reindex(g_sess.groups.keys(), fill_value=0) > 0
        usable = or_ok & has_0945 & has_1550
        cov_rows.append({
            "symbol": sym,
            "first_date": str(df["session"].min()),
            "last_date": str(df["session"].max()),
            "total_rth_rows": int(len(df)),
            "full_sessions": n_full_days,
            "or_incomplete_skipped": int((~or_ok).sum()),
            "entry_exit_censored": int((or_ok & (~(has_0945 & has_1550))).sum()),
            "usable_sessions": int(usable.sum()),
            "usable_pct": round(100.0 * float(usable.mean()), 2),
        })
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(OUT_DIR / "symbol_coverage.csv", index=False)

    # 4. Overlap audit against data/sip_3y/{TSLA,NVDA,QQQ,SPY}.csv (G-6 #5)
    overlap_audit = {}
    for sym in ("TSLA", "NVDA", "QQQ", "SPY"):
        local = load_1m_csv(ROOT / "data" / "sip_3y" / f"{sym}.csv", max_date=MAX_ALLOWED_DATE).reset_index()
        api = panels[sym][["timestamp", "close", "volume"]].copy()
        api["timestamp"] = pd.to_datetime(api["timestamp"], utc=True)
        m = local[["timestamp", "close", "volume"]].merge(api, on="timestamp", suffixes=("_local", "_api"))
        cdiff = float(np.max(np.abs(m["close_local"] - m["close_api"]))) if not m.empty else None
        vdiff = float(np.max(np.abs(m["volume_local"] - m["volume_api"]))) if not m.empty else None
        # Log return max diff
        lr_l = np.diff(np.log(m["close_local"].to_numpy(float))) if len(m) > 1 else np.array([0.0])
        lr_a = np.diff(np.log(m["close_api"].to_numpy(float))) if len(m) > 1 else np.array([0.0])
        overlap_audit[sym] = {
            "matched_rows": int(len(m)),
            "max_abs_close_diff": round(cdiff, 6) if cdiff is not None else None,
            "max_abs_vol_diff": round(vdiff, 2) if vdiff is not None else None,
            "max_abs_logret_diff": round(float(np.max(np.abs(lr_l - lr_a))), 8),
        }
    print(f"Overlap audit vs data/sip_3y: {json.dumps(overlap_audit)}", flush=True)

    hygiene = {
        "run_id": "R5-SESSION-20261224",
        "adjustment_asof": "2026-12-23",
        "feed": "sip",
        "adjustment": "split",
        "max_allowed_date_et": MAX_ALLOWED_DATE,
        "sealed_windows_touched": False,
        "early_close_dates_excluded": all_early,
        "auto_detected_early_close_dates": sorted(auto_early),
        "symbols_meta": dl_meta,
        "overlap_vs_sip_3y": overlap_audit,
    }
    _write_json(OUT_DIR / "data_hygiene_audit.json", hygiene)

    # 5. Historical SIP Quotes Cost Calibration (G-1): 12 symbols x 20 random OOS dates
    oos_dates = sorted(d for d in spy_g.index.astype(str) if ("2023-06-01" <= d <= MAX_ALLOWED_DATE) and (d not in early_set))
    rng = np.random.default_rng(20261224)
    sampled_dates = sorted(str(d) for d in rng.choice(oos_dates, size=min(20, len(oos_dates)), replace=False))
    q_rows = []
    quotes_error = None
    for d in sampled_dates:
        # Compute exact UTC timestamps for 09:45:00 and 15:50:00 ET (DST-safe!)
        t_en = pd.Timestamp(f"{d} 09:45:00", tz=NY_TZ).tz_convert("UTC")
        t_ex = pd.Timestamp(f"{d} 15:50:00", tz=NY_TZ).tz_convert("UTC")
        for sym in R5_SYMBOLS:
            for slot_label, t_base in (("09:45", t_en), ("15:50", t_ex)):
                try:
                    qdf = fetch_alpaca_quotes_window(
                        sym, t_base, t_base + pd.Timedelta(seconds=10), feed="sip", limit=100, keys_file=KEYS_FILE
                    )
                    if qdf.empty:
                        continue
                    hs = 10000.0 * (qdf["ask_price"] - qdf["bid_price"]) / (qdf["ask_price"] + qdf["bid_price"])
                    hs = hs.loc[(hs > 0) & (hs <= 200.0)]
                    if hs.empty:
                        continue
                    q_rows.append({
                        "session": d, "symbol": sym, "slot": slot_label,
                        "n_quotes": int(len(hs)),
                        "median_half_spread_bps": round(float(hs.median()), 4),
                        "p75_half_spread_bps": round(float(hs.quantile(0.75)), 4),
                    })
                except Exception as exc:
                    quotes_error = f"{type(exc).__name__}: {exc}"
                    break
            if quotes_error:
                break
        if quotes_error:
            break

    q_df = pd.DataFrame(q_rows)
    if not q_df.empty:
        q_df.to_csv(OUT_DIR / "cost_calibration_quotes.csv", index=False)
        panel_med = float(q_df["median_half_spread_bps"].median())
        panel_p75 = float(q_df["p75_half_spread_bps"].quantile(0.75))
        impact_allow = 0.50
        cost_cal = round(panel_p75 + impact_allow, 2)
        eff_cost = max(3.0, cost_cal)
        per_sym = q_df.groupby("symbol")[["median_half_spread_bps", "p75_half_spread_bps"]].median().round(4).to_dict(orient="index")
        cal_obj = {
            "ok": True,
            "sampled_dates": sampled_dates,
            "n_samples": int(len(q_df)),
            "panel_median_half_spread_bps": round(panel_med, 4),
            "panel_p75_half_spread_bps": round(panel_p75, 4),
            "impact_allowance_bps": impact_allow,
            "cost_calibrated_bps_per_side": cost_cal,
            "effective_cost_bps_per_side": eff_cost,
            "per_symbol": per_sym,
            "partial_error": quotes_error,
        }
    else:
        cal_obj = {
            "ok": False,
            "sampled_dates": sampled_dates,
            "error": quotes_error or "NO_QUOTES_RETURNED",
            "effective_cost_bps_per_side": 3.0,
            "fallback_note": "Frozen default 3.0 bps/side because SIP quotes unavailable.",
        }
    _write_json(OUT_DIR / "cost_calibration.json", cal_obj)
    print(f"Cost calibration: effective={cal_obj['effective_cost_bps_per_side']} bps/side (ok={cal_obj['ok']})", flush=True)
    print(f"DONE R5-0 data & cost in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    run_r5_0()
