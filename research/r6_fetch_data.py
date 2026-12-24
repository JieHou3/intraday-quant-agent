"""Multi-threaded sealed-window-safe Alpaca downloader for R6-ORMOM-OOU.

Downloads and caches under data/alpaca_cache/ (all <= 2026-05-22 ET):
1. SIP 1Day official bars (38 symbols, 2021-01-04..2026-05-22) -> r6_sip_1d/<SYM>.pkl
2. SIP 1Min RTH bars (26 U_NEW symbols, 2021-01-04..2026-05-22) -> r5_rth_1m/<SYM>.pkl
3. IEX 1Min opening bars (38 symbols, 2025-01-02..2026-05-22, 09:30..09:50 ET) -> r6_iex_or/<SYM>.pkl
4. Exact SIP NBBO quotes at 09:45:00.500 & 15:50:00.500 ET (1,343 days x 38 syms,
   2 batches of 19, ThreadPoolExecutor(6), checkpoint every 150 days)
   -> data/alpaca_cache/r6_nbbo_quotes.pkl
   -> artifacts/R6-ORMOM-OOU-20261224/nbbo_spread_by_slot_symbol.csv
"""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.alpaca_data import (
    fetch_alpaca_bars_df,
    fetch_alpaca_multi_quotes_snapshot,
    fetch_alpaca_quotes_window,
)

ART_DIR = REPO_ROOT / "artifacts" / "R6-ORMOM-OOU-20261224"
CACHE_DIR = REPO_ROOT / "data" / "alpaca_cache"
DIR_1D = CACHE_DIR / "r6_sip_1d"
DIR_1M = CACHE_DIR / "r5_rth_1m"
DIR_IEX = CACHE_DIR / "r6_iex_or"
NBBO_PKL = CACHE_DIR / "r6_nbbo_quotes.pkl"

PREREG = json.loads((ART_DIR / "prereg.json").read_text(encoding="utf-8"))
U_ORIG: list[str] = list(PREREG["u_orig"])
U_NEW_CROSS: list[str] = list(PREREG["u_new_cross_asset_etfs"])
U_NEW_ETF: list[str] = list(PREREG["u_new_sector_broad_etfs"])
U_NEW_EQ: list[str] = list(PREREG["u_new_nontech_equities"])
U_NEW: list[str] = U_NEW_CROSS + U_NEW_ETF + U_NEW_EQ
ALL_SYMS: list[str] = U_ORIG + U_NEW

START_UTC = "2021-01-04T09:00:00Z"
END_UTC = "2026-05-22T23:00:00Z"
IEX_START_UTC = "2025-01-02T14:00:00Z"
IEX_END_UTC = "2026-05-22T22:00:00Z"


def _filter_rth_1m(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    ts_et = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York")
    hhmm = ts_et.dt.hour * 100 + ts_et.dt.minute
    out = df.loc[(hhmm >= 930) & (hhmm <= 1559)].copy()
    out["et_date"] = ts_et.loc[out.index].dt.strftime("%Y-%m-%d")
    out["hhmm"] = hhmm.loc[out.index].astype(np.int16)
    return out.reset_index(drop=True)


def _filter_iex_or(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    ts_et = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York")
    hhmm = ts_et.dt.hour * 100 + ts_et.dt.minute
    out = df.loc[(hhmm >= 930) & (hhmm <= 950)].copy()
    out["et_date"] = ts_et.loc[out.index].dt.strftime("%Y-%m-%d")
    out["hhmm"] = hhmm.loc[out.index].astype(np.int16)
    return out.reset_index(drop=True)


def _fetch_one_1d(sym: str) -> tuple[str, int]:
    out = DIR_1D / f"{sym}.pkl"
    if out.exists():
        return sym, int(len(pd.read_pickle(out)))
    sess = requests.Session()
    df = fetch_alpaca_bars_df(
        sym, START_UTC, END_UTC, timeframe="1Day", feed="sip", adjustment="split", session_http=sess
    )
    if not df.empty:
        df["et_date"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out)
    return sym, int(len(df))


def _fetch_one_1m(sym: str) -> tuple[str, int]:
    out = DIR_1M / f"{sym}.pkl"
    if out.exists():
        return sym, int(len(pd.read_pickle(out)))
    sess = requests.Session()
    df = fetch_alpaca_bars_df(
        sym, START_UTC, END_UTC, timeframe="1Min", feed="sip", adjustment="split", session_http=sess
    )
    rth = _filter_rth_1m(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    rth.to_pickle(out)
    return sym, int(len(rth))


def _fetch_one_iex_or(sym: str) -> tuple[str, int]:
    out = DIR_IEX / f"{sym}.pkl"
    if out.exists():
        return sym, int(len(pd.read_pickle(out)))
    sess = requests.Session()
    df = fetch_alpaca_bars_df(
        sym, IEX_START_UTC, IEX_END_UTC, timeframe="1Min", feed="iex", adjustment="split", session_http=sess
    )
    filt = _filter_iex_or(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    filt.to_pickle(out)
    return sym, int(len(filt))


_TLS = threading.local()


def _get_session() -> requests.Session:
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        _TLS.session = s
    return s


def _fetch_day_nbbo(et_date: str) -> list[dict]:
    sess = _get_session()
    rows: list[dict] = []
    slots = [
        ("09:45", f"{et_date} 09:45:00.500", 2, 60),
        ("15:50", f"{et_date} 15:50:00.500", 2, 60),
    ]
    for slot_name, et_ts_str, fast_sec, fallback_sec in slots:
        t0 = pd.Timestamp(et_ts_str, tz="America/New_York").tz_convert("UTC")
        t1 = t0 + pd.Timedelta(seconds=fast_sec)
        # Pass 1: single 38-symbol call, limit=10000, max_pages=1 (~32/38 symbols)
        found = fetch_alpaca_multi_quotes_snapshot(
            ALL_SYMS, t0, t1, feed="sip", limit=10_000, max_pages=1, session_http=sess
        )
        # Pass 2: single batched call for the remaining quieter symbols (60s window)
        missing = [s for s in ALL_SYMS if s not in found]
        if missing:
            t_fb = t0 + pd.Timedelta(seconds=fallback_sec)
            fb_snap = fetch_alpaca_multi_quotes_snapshot(
                missing, t0, t_fb, feed="sip", limit=10_000, max_pages=1, session_http=sess
            )
            found.update(fb_snap)
        for s in ALL_SYMS:
            rec = found.get(s)
            if rec is not None:
                rows.append({
                    "et_date": et_date,
                    "slot": slot_name,
                    "symbol": s,
                    "bid_price": rec["bid_price"],
                    "ask_price": rec["ask_price"],
                    "mid_price": rec["mid_price"],
                    "half_spread_bps": rec["half_spread_bps"],
                    "quote_ts": rec["timestamp"],
                })
    return rows


def main() -> None:
    t_all = time.time()
    ART_DIR.mkdir(parents=True, exist_ok=True)
    DIR_1D.mkdir(parents=True, exist_ok=True)
    DIR_1M.mkdir(parents=True, exist_ok=True)
    DIR_IEX.mkdir(parents=True, exist_ok=True)

    # 1. SIP 1Day (38 symbols)
    print(f"[R6-FETCH] Step 1: SIP 1Day for {len(ALL_SYMS)} symbols...")
    t0 = time.time()
    res_1d = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch_one_1d, s): s for s in ALL_SYMS}
        for f in as_completed(futs):
            sym, n = f.result()
            res_1d[sym] = n
    print(f"[R6-FETCH] Step 1 done in {time.time()-t0:.1f}s: min={min(res_1d.values())}, max={max(res_1d.values())}")

    # 2. SIP 1Min RTH (26 U_NEW symbols) — 2 workers to stay comfortably under Alpaca 200 req/min
    print(f"[R6-FETCH] Step 2: SIP 1Min RTH for {len(U_NEW)} U_NEW symbols...")
    t0 = time.time()
    res_1m = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_fetch_one_1m, s): s for s in U_NEW}
        for f in as_completed(futs):
            sym, n = f.result()
            res_1m[sym] = n
            print(f"  1m {sym}: {n} rows")
    print(f"[R6-FETCH] Step 2 done in {time.time()-t0:.1f}s")

    # 3. IEX 1Min OR (38 symbols, 2025-01-02..2026-05-22)
    print(f"[R6-FETCH] Step 3: IEX 1Min OR for {len(ALL_SYMS)} symbols...")
    t0 = time.time()
    res_iex = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_fetch_one_iex_or, s): s for s in ALL_SYMS}
        for f in as_completed(futs):
            sym, n = f.result()
            res_iex[sym] = n
    print(f"[R6-FETCH] Step 3 done in {time.time()-t0:.1f}s: min={min(res_iex.values())}, max={max(res_iex.values())}")

    # Build full RTH trading day list from SPY 1m cache
    spy_1m = pd.read_pickle(DIR_1M / "SPY.pkl")
    if "et_date" not in spy_1m.columns or "hhmm" not in spy_1m.columns:
        ts_et = pd.to_datetime(spy_1m["timestamp"], utc=True).dt.tz_convert("America/New_York")
        spy_1m = spy_1m.copy()
        spy_1m["et_date"] = ts_et.dt.strftime("%Y-%m-%d")
        spy_1m["hhmm"] = (ts_et.dt.hour * 100 + ts_et.dt.minute).astype(np.int16)
    day_counts = spy_1m.groupby("et_date")["hhmm"].agg(["count", "max"])
    full_days = sorted(day_counts.loc[(day_counts["count"] >= 380) & (day_counts["max"] >= 1555)].index.tolist())
    print(f"[R6-FETCH] Full RTH days from SPY: {len(full_days)} ({full_days[0]}..{full_days[-1]})")

    # 4. Exact SIP NBBO snapshots (checkpointed every 150 days)
    print(f"[R6-FETCH] Step 4: Exact SIP NBBO quotes ({len(full_days)} days x {len(ALL_SYMS)} syms x 2 slots)...")
    t0 = time.time()
    existing_rows: list[dict] = []
    done_days: set[str] = set()
    if NBBO_PKL.exists():
        old = pd.read_pickle(NBBO_PKL)
        if not old.empty:
            existing_rows = old.to_dict("records")
            done_days = set(old["et_date"].unique().tolist())
            print(f"  Resuming from checkpoint: {len(done_days)} days already done")

    todo_days = [d for d in full_days if d not in done_days]
    if todo_days:
        buf: list[dict] = list(existing_rows)
        completed = 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_fetch_day_nbbo, d): d for d in todo_days}
            for f in as_completed(futs):
                d = futs[f]
                rows = f.result()
                buf.extend(rows)
                completed += 1
                if completed % 50 == 0 or completed == len(todo_days):
                    elapsed = time.time() - t0
                    rate = completed / max(elapsed, 0.1)
                    eta_s = (len(todo_days) - completed) / max(rate, 1e-6)
                    if completed % 100 == 0 or completed == len(todo_days):
                        df_chk = pd.DataFrame(buf)
                        df_chk.to_pickle(NBBO_PKL)
                        print(f"  NBBO checkpoint: {len(done_days)+completed}/{len(full_days)} days ({elapsed:.1f}s, ETA {eta_s/60:.1f}m), rows={len(df_chk)}")
                    else:
                        print(f"  NBBO progress: {len(done_days)+completed}/{len(full_days)} days ({elapsed:.1f}s, ETA {eta_s/60:.1f}m)")
    nbbo_df = pd.read_pickle(NBBO_PKL)
    print(f"[R6-FETCH] Step 4 done in {time.time()-t0:.1f}s: total NBBO rows={len(nbbo_df)}")

    # Summary CSV for committed artifact
    grp = nbbo_df.groupby(["symbol", "slot"])["half_spread_bps"].agg(
        count="count",
        median="median",
        p75=lambda s: float(np.percentile(s, 75)),
        p90=lambda s: float(np.percentile(s, 90)),
        mean="mean",
    ).reset_index()
    grp["coverage_pct"] = (grp["count"] / float(len(full_days))) * 100.0
    grp.to_csv(ART_DIR / "nbbo_spread_by_slot_symbol.csv", index=False)

    summary = {
        "full_rth_days": len(full_days),
        "n_symbols": len(ALL_SYMS),
        "sip_1d_min_rows": min(res_1d.values()),
        "sip_1m_u_new_min_rows": min(res_1m.values()) if res_1m else 0,
        "iex_or_min_rows": min(res_iex.values()),
        "nbbo_rows": int(len(nbbo_df)),
        "nbbo_expected_max_rows": int(len(full_days) * len(ALL_SYMS) * 2),
        "nbbo_coverage_pct": float(len(nbbo_df) / max(1, len(full_days) * len(ALL_SYMS) * 2) * 100.0),
        "median_half_spread_0945_bps": float(nbbo_df.loc[nbbo_df["slot"] == "09:45", "half_spread_bps"].median()),
        "median_half_spread_1550_bps": float(nbbo_df.loc[nbbo_df["slot"] == "15:50", "half_spread_bps"].median()),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    (ART_DIR / "fetch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[R6-FETCH] COMPLETE:", json.dumps(summary))


if __name__ == "__main__":
    main()
