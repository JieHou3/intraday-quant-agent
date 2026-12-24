"""Targeted backfill of missing (et_date, slot, symbol) NBBO snapshots for R6-ORMOM-OOU."""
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

from research.alpaca_data import fetch_alpaca_multi_quotes_snapshot, fetch_alpaca_quotes_window
from research.r5_data_and_cost import R5_EARLY_CLOSE_DATES

ART_DIR = REPO_ROOT / "artifacts" / "R6-ORMOM-OOU-20261224"
CACHE_DIR = REPO_ROOT / "data" / "alpaca_cache"
DIR_1M = CACHE_DIR / "r5_rth_1m"
NBBO_PKL = CACHE_DIR / "r6_nbbo_quotes.pkl"

PREREG = json.loads((ART_DIR / "prereg.json").read_text(encoding="utf-8"))
ALL_SYMS: list[str] = (
    list(PREREG["u_orig"])
    + list(PREREG["u_new_cross_asset_etfs"])
    + list(PREREG["u_new_sector_broad_etfs"])
    + list(PREREG["u_new_nontech_equities"])
)

_TLS = threading.local()


def _get_session() -> requests.Session:
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        _TLS.session = s
    return s


def _fetch_missing_slot(task: tuple[str, str, list[str]]) -> list[dict]:
    et_date, slot_name, missing_syms = task
    sess = _get_session()
    et_ts_str = f"{et_date} {slot_name}:00.500"
    t0 = pd.Timestamp(et_ts_str, tz="America/New_York").tz_convert("UTC")
    # Pass 1: small chunks of <= 5 symbols over 5s window (never truncates at limit=10000!)
    found: dict[str, dict] = {}
    for i in range(0, len(missing_syms), 5):
        chunk = missing_syms[i : i + 5]
        snap = fetch_alpaca_multi_quotes_snapshot(
            chunk, t0, t0 + pd.Timedelta(seconds=5), feed="sip", limit=10_000, max_pages=1, session_http=sess
        )
        found.update(snap)
        time.sleep(0.05)
    # Pass 2: batched 60s retry for any still missing
    still = [s for s in missing_syms if s not in found]
    if still:
        for i in range(0, len(still), 3):
            chunk = still[i : i + 3]
            snap = fetch_alpaca_multi_quotes_snapshot(
                chunk, t0, t0 + pd.Timedelta(seconds=120), feed="sip", limit=10_000, max_pages=1, session_http=sess
            )
            found.update(snap)
            time.sleep(0.10)
    rows: list[dict] = []
    for s, rec in found.items():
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
    t0 = time.time()
    spy_df = pd.read_pickle(DIR_1M / "SPY.pkl")
    ts_et = pd.to_datetime(spy_df["timestamp"], utc=True).dt.tz_convert("America/New_York")
    full_days = sorted(
        d for d in ts_et.dt.strftime("%Y-%m-%d").unique()
        if ("2021-01-04" <= d <= prereg_max()) and (d not in R5_EARLY_CLOSE_DATES)
    )
    nbbo_df = pd.read_pickle(NBBO_PKL)
    nbbo_df = nbbo_df.loc[nbbo_df["et_date"].isin(full_days)].copy()
    existing = set(zip(nbbo_df["et_date"], nbbo_df["slot"], nbbo_df["symbol"]))

    tasks: list[tuple[str, str, list[str]]] = []
    total_missing = 0
    for d in full_days:
        for slot in ("09:45", "15:50"):
            miss = [s for s in ALL_SYMS if (d, slot, s) not in existing]
            if miss:
                total_missing += len(miss)
                tasks.append((d, slot, miss))

    print(f"[R6-BACKFILL] Full days={len(full_days)}, missing={total_missing} across {len(tasks)} (day,slot) tasks")
    if tasks:
        new_rows: list[dict] = []
        done = 0
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(_fetch_missing_slot, tk) for tk in tasks]
            for f in as_completed(futs):
                rows = f.result()
                new_rows.extend(rows)
                done += 1
                if done % 150 == 0 or done == len(tasks):
                    elapsed = time.time() - t0
                    rate = done / max(elapsed, 0.1)
                    eta_m = (len(tasks) - done) / max(rate, 1e-6) / 60.0
                    print(f"  Backfill {done}/{len(tasks)} tasks ({elapsed:.1f}s, ETA {eta_m:.1f}m), recovered={len(new_rows)}")
                    if new_rows:
                        merged = pd.concat([nbbo_df, pd.DataFrame(new_rows)], ignore_index=True)
                        merged = merged.drop_duplicates(subset=["et_date", "slot", "symbol"], keep="first")
                        merged = merged.sort_values(["et_date", "slot", "symbol"]).reset_index(drop=True)
                        tmp = NBBO_PKL.with_suffix(".pkl.tmp")
                        merged.to_pickle(tmp)
                        tmp.replace(NBBO_PKL)
                        nbbo_df = merged
                        new_rows.clear()

    expected = len(full_days) * len(ALL_SYMS) * 2
    cov_pct = len(nbbo_df) / expected * 100.0
    print(f"[R6-BACKFILL] Final NBBO: {len(nbbo_df)}/{expected} ({cov_pct:.2f}%), invalid={int((nbbo_df['ask_price']<=nbbo_df['bid_price']).sum())}")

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
        "nbbo_rows": int(len(nbbo_df)),
        "nbbo_expected_max_rows": int(expected),
        "nbbo_coverage_pct": float(cov_pct),
        "invalid_ask_le_bid": int((nbbo_df["ask_price"] <= nbbo_df["bid_price"]).sum()),
        "median_half_spread_0945_bps": float(nbbo_df.loc[nbbo_df["slot"] == "09:45", "half_spread_bps"].median()),
        "median_half_spread_1550_bps": float(nbbo_df.loc[nbbo_df["slot"] == "15:50", "half_spread_bps"].median()),
        "min_symbol_slot_coverage_pct": float(grp["coverage_pct"].min()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (ART_DIR / "fetch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[R6-BACKFILL] SUMMARY:", json.dumps(summary))


def prereg_max() -> str:
    return str(PREREG["max_allowed_date"])


if __name__ == "__main__":
    main()
