from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from requests import RequestException


ALPACA_DATA_URL = "https://data.alpaca.markets/v2/stocks/bars"


def download_alpaca_bars(
    symbols: Iterable[str],
    start: str,
    end: str,
    out_dir: str | Path,
    timeframe: str = "1Min",
    feed: str = "sip",
    adjustment: str = "split",
    limit: int = 10_000,
    keys_file: str | Path | None = "Alpaca_API_Keys.txt",
) -> None:
    """Download Alpaca historical bars to one CSV per symbol.

    Requires ALPACA_API_KEY and ALPACA_API_SECRET in the environment.
    Use feed="iex" for free plumbing tests, and feed="sip" for serious research.
    """

    key = os.getenv("ALPACA_API_KEY")
    secret = os.getenv("ALPACA_API_SECRET")
    if (not key or not secret) and keys_file:
        key, secret = load_alpaca_keys(keys_file)
    if not key or not secret:
        raise RuntimeError("Set ALPACA_API_KEY and ALPACA_API_SECRET or provide Alpaca_API_Keys.txt.")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}

    for symbol in symbols:
        rows = []
        token = None
        while True:
            params = {
                "symbols": symbol,
                "timeframe": timeframe,
                "start": start,
                "end": end,
                "feed": feed,
                "adjustment": adjustment,
                "limit": limit,
            }
            if token:
                params["page_token"] = token
            try:
                resp = requests.get(ALPACA_DATA_URL, headers=headers, params=params, timeout=60)
                resp.raise_for_status()
            except RequestException as exc:
                detail = ""
                response = getattr(exc, "response", None)
                if response is not None:
                    detail = f" Status {response.status_code}: {response.text[:300]}"
                raise RuntimeError(f"Alpaca data request failed for {symbol} using feed={feed}.{detail}") from exc
            payload = resp.json()
            bars = payload.get("bars", {}).get(symbol, [])
            rows.extend(bars)
            token = payload.get("next_page_token")
            if not token:
                break

        df = pd.DataFrame(rows)
        if df.empty:
            print(f"{symbol}: no rows")
            continue
        df = df.rename(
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
        keep = [c for c in ["timestamp", "open", "high", "low", "close", "volume", "vwap", "trade_count"] if c in df.columns]
        df[keep].to_csv(out / f"{symbol.upper()}.csv", index=False)
        print(f"{symbol}: wrote {len(df):,} rows")


def load_alpaca_keys(path: str | Path) -> tuple[str | None, str | None]:
    key = None
    secret = None
    path = Path(path)
    if not path.exists():
        return None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        name = name.strip().lower()
        value = value.strip()
        if name == "key":
            key = value
        elif name == "secret":
            secret = value
    return key, secret
