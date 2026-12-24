"""Sealed-window-safe Alpaca historical market-data fetcher (SIP & IEX).

Security & governance guarantees:
- Read-only market-data endpoint ONLY (`https://data.alpaca.markets/v2/stocks/bars`).
- Hard sealed-window guard: blocks any request whose `end_ts` ET date exceeds
  `max_allowed_date` (defaults to `research.data.MAX_ALLOWED_DATE == '2026-05-22'`).
- Never writes into or overwrites locked baseline directories (`data/sip_3y`, `data/raw`).
- Never prints, logs, or embeds credentials/headers/URLs in exceptions.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests import RequestException

from quant_research.downloaders.alpaca import load_alpaca_keys
from research.data import MAX_ALLOWED_DATE

ALPACA_BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
ALPACA_QUOTES_URL = "https://data.alpaca.markets/v2/stocks/quotes"
SEALED_START = "2026-05-23"
ALLOWED_FEEDS = ("sip", "iex")
ALLOWED_ADJUSTMENTS = ("raw", "split", "all")
FORBIDDEN_OUT_DIRS = ("data/sip_3y", "data/raw")
CANONICAL_COLS = ["timestamp", "open", "high", "low", "close", "volume", "vwap", "trade_count"]

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_utc(ts: str | pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t


def _check_safe_out_dir(out_dir: str | Path) -> Path:
    resolved = Path(out_dir).resolve()
    for rel in FORBIDDEN_OUT_DIRS:
        forbidden = (_REPO_ROOT / rel).resolve()
        if resolved == forbidden or forbidden in resolved.parents:
            raise ValueError(f"FORBIDDEN_OUT_DIR: refusing to write inside locked directory {rel}")
    return resolved


def validate_fetch_request(
    symbol: str,
    start_ts: str | pd.Timestamp,
    end_ts: str | pd.Timestamp,
    feed: str,
    adjustment: str,
    out_dir: str | Path,
    max_allowed_date: str = MAX_ALLOWED_DATE,
) -> tuple[str, pd.Timestamp, pd.Timestamp, Path]:
    """Validate symbol, sealed-window boundary, feed, adjustment, and safe output directory."""
    sym = str(symbol).strip().upper()
    if not sym:
        raise ValueError("INVALID_SYMBOL: symbol must be non-empty")

    feed_l = str(feed).strip().lower()
    if feed_l not in ALLOWED_FEEDS:
        raise ValueError(f"INVALID_FEED: expected one of {ALLOWED_FEEDS}, got {feed_l}")

    adj_l = str(adjustment).strip().lower()
    if adj_l not in ALLOWED_ADJUSTMENTS:
        raise ValueError(f"INVALID_ADJUSTMENT: expected one of {ALLOWED_ADJUSTMENTS}, got {adj_l}")

    t_start = _parse_utc(start_ts)
    t_end = _parse_utc(end_ts)
    if t_start >= t_end:
        raise ValueError("INVALID_RANGE: start_ts must be strictly before end_ts")

    end_et_date = t_end.tz_convert("America/New_York").strftime("%Y-%m-%d")
    if end_et_date > str(max_allowed_date):
        raise ValueError(
            f"SEALED_WINDOW_BLOCKED: end_ts ET date {end_et_date} exceeds max_allowed_date {max_allowed_date}"
        )

    safe_out = _check_safe_out_dir(out_dir)
    return sym, t_start, t_end, safe_out


def fetch_alpaca_bars_df(
    symbol: str,
    start_ts: str | pd.Timestamp,
    end_ts: str | pd.Timestamp,
    *,
    timeframe: str = "1Min",
    feed: str = "sip",
    adjustment: str = "split",
    limit: int = 10_000,
    keys_file: str | Path = "Alpaca_API_Keys.txt",
    max_allowed_date: str = MAX_ALLOWED_DATE,
    session_http: Any | None = None,
    max_retries: int = 6,
    timeout: int = 60,
) -> pd.DataFrame:
    """Fetch paginated Alpaca historical stock bars into a normalized DataFrame."""
    sym, t_start, t_end, _ = validate_fetch_request(
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
        feed=feed,
        adjustment=adjustment,
        out_dir=_REPO_ROOT / "data" / "alpaca_cache",
        max_allowed_date=max_allowed_date,
    )
    feed_l = str(feed).strip().lower()
    adj_l = str(adjustment).strip().lower()

    kpath = Path(keys_file)
    if not kpath.is_absolute() and not kpath.exists():
        kpath = _REPO_ROOT / kpath
    key, secret = load_alpaca_keys(kpath)
    if not key or not secret:
        raise RuntimeError("ALPACA_CREDENTIALS_MISSING")

    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    http = session_http if session_http is not None else requests

    rows: list[dict[str, Any]] = []
    page_token: str | None = None
    start_iso = t_start.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_iso = t_end.strftime("%Y-%m-%dT%H:%M:%SZ")

    while True:
        params: dict[str, Any] = {
            "symbols": sym,
            "timeframe": timeframe,
            "start": start_iso,
            "end": end_iso,
            "feed": feed_l,
            "adjustment": adj_l,
            "limit": int(limit),
        }
        if page_token:
            params["page_token"] = page_token

        payload: dict[str, Any] | None = None
        for attempt in range(max_retries):
            try:
                resp = http.get(ALPACA_BARS_URL, headers=headers, params=params, timeout=timeout)
                status = int(getattr(resp, "status_code", 200))
                if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    wait = 2.0 * (2 ** attempt) if status == 429 else 0.5 * (2 ** attempt)
                    time.sleep(min(30.0, wait))
                    continue
                if status >= 400:
                    raise RuntimeError(
                        f"ALPACA_HTTP_ERROR status={status} symbol={sym} feed={feed_l} timeframe={timeframe}"
                    )
                payload = resp.json()
                break
            except RequestException as exc:
                r = getattr(exc, "response", None)
                status = int(r.status_code) if (r is not None and getattr(r, "status_code", None) is not None) else -1
                if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                raise RuntimeError(
                    f"ALPACA_REQUEST_FAILED status={status} symbol={sym} feed={feed_l} timeframe={timeframe}"
                ) from None

        if payload is None:
            raise RuntimeError(f"ALPACA_EMPTY_PAYLOAD symbol={sym} feed={feed_l} timeframe={timeframe}")

        bars = (payload.get("bars") or {}).get(sym) or []
        rows.extend(bars)
        page_token = payload.get("next_page_token")
        if not page_token:
            break

    if not rows:
        return pd.DataFrame(columns=CANONICAL_COLS)

    df = pd.DataFrame(rows).rename(
        columns={
            "t": "timestamp",
            "o": "open",
            "h": "high",
            "l": "low",
            "c": "close",
            "v": "volume",
            "vw": "vwap",
            "n": "trade_count",
        }
    )
    for col in CANONICAL_COLS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[CANONICAL_COLS].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    return df


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_alpaca_bars(
    symbol: str,
    start_ts: str | pd.Timestamp,
    end_ts: str | pd.Timestamp,
    *,
    out_dir: str | Path = "data/alpaca_cache",
    timeframe: str = "1Min",
    feed: str = "sip",
    adjustment: str = "split",
    keys_file: str | Path = "Alpaca_API_Keys.txt",
    max_allowed_date: str = MAX_ALLOWED_DATE,
    session_http: Any | None = None,
) -> dict[str, Any]:
    """Fetch, atomically cache to CSV, and record metadata in fetch_manifest.json."""
    sym, t_start, t_end, safe_out = validate_fetch_request(
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
        feed=feed,
        adjustment=adjustment,
        out_dir=out_dir,
        max_allowed_date=max_allowed_date,
    )
    feed_l = str(feed).strip().lower()
    adj_l = str(adjustment).strip().lower()

    df = fetch_alpaca_bars_df(
        sym,
        t_start,
        t_end,
        timeframe=timeframe,
        feed=feed_l,
        adjustment=adj_l,
        keys_file=keys_file,
        max_allowed_date=max_allowed_date,
        session_http=session_http,
    )

    sub_dir = safe_out / f"{feed_l}_{adj_l}"
    sub_dir.mkdir(parents=True, exist_ok=True)
    s_tag = t_start.tz_convert("America/New_York").strftime("%Y%m%d")
    e_tag = t_end.tz_convert("America/New_York").strftime("%Y%m%d")
    csv_path = sub_dir / f"{sym}_{timeframe}_{s_tag}_{e_tag}.csv"
    tmp_path = csv_path.with_suffix(".csv.tmp")
    out_df = df.copy()
    if not out_df.empty:
        out_df["timestamp"] = pd.to_datetime(out_df["timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out_df.to_csv(tmp_path, index=False)
    tmp_path.replace(csv_path)

    sha = _sha256_file(csv_path)
    try:
        rel_path = csv_path.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except ValueError:
        rel_path = csv_path.name

    meta = {
        "symbol": sym,
        "feed": feed_l,
        "adjustment": adj_l,
        "timeframe": timeframe,
        "start_utc": t_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_utc": t_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": int(len(df)),
        "first_ts": out_df["timestamp"].iloc[0] if not out_df.empty else None,
        "last_ts": out_df["timestamp"].iloc[-1] if not out_df.empty else None,
        "sha256": sha,
        "rel_path": rel_path,
    }

    man_path = safe_out / "fetch_manifest.json"
    entries: list[dict[str, Any]] = []
    if man_path.exists():
        try:
            loaded = json.loads(man_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                entries = loaded
        except Exception:
            entries = []
    entries = [e for e in entries if e.get("rel_path") != rel_path]
    entries.append(meta)
    man_tmp = man_path.with_suffix(".json.tmp")
    man_tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    man_tmp.replace(man_path)
    return meta


def fetch_alpaca_quotes_window(
    symbol: str,
    start_ts: str | pd.Timestamp,
    end_ts: str | pd.Timestamp,
    *,
    feed: str = "sip",
    limit: int = 500,
    keys_file: str | Path = "Alpaca_API_Keys.txt",
    max_allowed_date: str = MAX_ALLOWED_DATE,
    session_http: Any | None = None,
    max_retries: int = 3,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch read-only historical NBBO/IEX quotes inside a short sealed-window-safe range."""
    sym, t_start, t_end, _ = validate_fetch_request(
        symbol=symbol,
        start_ts=start_ts,
        end_ts=end_ts,
        feed=feed,
        adjustment="raw",
        out_dir=_REPO_ROOT / "data" / "alpaca_cache",
        max_allowed_date=max_allowed_date,
    )
    feed_l = str(feed).strip().lower()

    kpath = Path(keys_file)
    if not kpath.is_absolute() and not kpath.exists():
        kpath = _REPO_ROOT / kpath
    key, secret = load_alpaca_keys(kpath)
    if not key or not secret:
        raise RuntimeError("ALPACA_CREDENTIALS_MISSING")

    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    http = session_http if session_http is not None else requests
    params = {
        "symbols": sym,
        "start": t_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": t_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feed": feed_l,
        "limit": int(limit),
    }

    payload: dict[str, Any] | None = None
    for attempt in range(max_retries):
        try:
            resp = http.get(ALPACA_QUOTES_URL, headers=headers, params=params, timeout=timeout)
            status = int(getattr(resp, "status_code", 200))
            if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(0.5 * (2 ** attempt))
                continue
            if status >= 400:
                raise RuntimeError(f"ALPACA_QUOTES_HTTP_ERROR status={status} symbol={sym} feed={feed_l}")
            payload = resp.json()
            break
        except RequestException as exc:
            r = getattr(exc, "response", None)
            status = int(r.status_code) if (r is not None and getattr(r, "status_code", None) is not None) else -1
            if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise RuntimeError(f"ALPACA_QUOTES_FAILED status={status} symbol={sym} feed={feed_l}") from None

    q_cols = ["timestamp", "bid_price", "bid_size", "ask_price", "ask_size"]
    if payload is None:
        return pd.DataFrame(columns=q_cols)
    quotes = (payload.get("quotes") or {}).get(sym) or []
    if not quotes:
        return pd.DataFrame(columns=q_cols)
    df = pd.DataFrame(quotes).rename(
        columns={"t": "timestamp", "bp": "bid_price", "bs": "bid_size", "ap": "ask_price", "as": "ask_size"}
    )
    for col in q_cols:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[q_cols].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for col in ("bid_price", "ask_price", "bid_size", "ask_size"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.loc[(df["bid_price"] > 0) & (df["ask_price"] > df["bid_price"])].sort_values("timestamp").reset_index(drop=True)
    return df


def fetch_alpaca_multi_quotes_snapshot(
    symbols: list[str],
    start_ts: str | pd.Timestamp,
    end_ts: str | pd.Timestamp,
    *,
    feed: str = "sip",
    limit: int = 10_000,
    max_pages: int = 10,
    keys_file: str | Path = "Alpaca_API_Keys.txt",
    max_allowed_date: str = MAX_ALLOWED_DATE,
    session_http: Any | None = None,
    max_retries: int = 6,
    timeout: int = 30,
) -> dict[str, dict[str, Any]]:
    """Fetch earliest valid NBBO quote per symbol inside [start_ts, end_ts] (sealed-window safe).

    Returns a mapping `symbol -> {timestamp, bid_price, ask_price, bid_size, ask_size, half_spread_bps}`
    for the earliest valid quote with `bid_price > 0` and `ask_price > bid_price`.
    """
    syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
    if not syms:
        raise ValueError("INVALID_SYMBOLS: symbols must be non-empty")
    _, t_start, t_end, _ = validate_fetch_request(
        symbol=syms[0],
        start_ts=start_ts,
        end_ts=end_ts,
        feed=feed,
        adjustment="raw",
        out_dir=_REPO_ROOT / "data" / "alpaca_cache",
        max_allowed_date=max_allowed_date,
    )
    feed_l = str(feed).strip().lower()

    kpath = Path(keys_file)
    if not kpath.is_absolute() and not kpath.exists():
        kpath = _REPO_ROOT / kpath
    key, secret = load_alpaca_keys(kpath)
    if not key or not secret:
        raise RuntimeError("ALPACA_CREDENTIALS_MISSING")

    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    http = session_http if session_http is not None else requests

    start_iso = t_start.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    end_iso = t_end.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    best: dict[str, dict[str, Any]] = {}
    page_token: str | None = None
    pages = 0

    while pages < max_pages:
        pages += 1
        params: dict[str, Any] = {
            "symbols": ",".join(syms),
            "start": start_iso,
            "end": end_iso,
            "feed": feed_l,
            "limit": int(limit),
            "sort": "asc",
        }
        if page_token:
            params["page_token"] = page_token

        payload: dict[str, Any] | None = None
        for attempt in range(max_retries):
            try:
                resp = http.get(ALPACA_QUOTES_URL, headers=headers, params=params, timeout=timeout)
                status = int(getattr(resp, "status_code", 200))
                if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    wait = 2.0 * (2 ** attempt) if status == 429 else 0.5 * (2 ** attempt)
                    time.sleep(min(30.0, wait))
                    continue
                if status >= 400:
                    raise RuntimeError(
                        f"ALPACA_MULTI_QUOTES_HTTP_ERROR status={status} n_syms={len(syms)} feed={feed_l}"
                    )
                payload = resp.json()
                break
            except RequestException as exc:
                r = getattr(exc, "response", None)
                status = int(r.status_code) if (r is not None and getattr(r, "status_code", None) is not None) else -1
                if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                raise RuntimeError(
                    f"ALPACA_MULTI_QUOTES_FAILED status={status} n_syms={len(syms)} feed={feed_l}"
                ) from None

        if payload is None:
            break

        quotes_map = payload.get("quotes") or {}
        for sym, qlist in quotes_map.items():
            if not qlist:
                continue
            for q in qlist:
                try:
                    bp = float(q.get("bp", 0.0) or 0.0)
                    ap = float(q.get("ap", 0.0) or 0.0)
                except (TypeError, ValueError):
                    continue
                if not (bp > 0.0 and ap > bp):
                    continue
                ts_str = q.get("t")
                prev = best.get(sym)
                if prev is None or str(ts_str) < str(prev["timestamp"]):
                    mid = 0.5 * (ap + bp)
                    best[sym] = {
                        "timestamp": str(ts_str),
                        "bid_price": bp,
                        "ask_price": ap,
                        "bid_size": float(q.get("bs", 0.0) or 0.0),
                        "ask_size": float(q.get("as", 0.0) or 0.0),
                        "mid_price": mid,
                        "half_spread_bps": (0.5 * (ap - bp) / mid) * 1e4,
                    }

        page_token = payload.get("next_page_token")
        if not page_token:
            break

    return best
