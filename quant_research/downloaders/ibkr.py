from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Iterable

import pandas as pd
from ib_insync import IB, Stock, util


async def download_ibkr_bars_async(
    symbols: Iterable[str],
    out_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 91,
    duration: str = "30 D",
    bar_size: str = "1 min",
    use_rth: bool = True,
) -> None:
    """Download recent IBKR historical bars.

    This requires TWS or IB Gateway to be running and logged in.
    For multi-year 1-minute data, run this repeatedly in date chunks or use a paid data vendor.
    """

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ib = IB()
    await ib.connectAsync(host, port, clientId=client_id)
    try:
        for symbol in symbols:
            contract = Stock(symbol.upper(), "SMART", "USD")
            bars = await ib.reqHistoricalDataAsync(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow="TRADES",
                useRTH=use_rth,
                formatDate=2,
            )
            df = util.df(bars)
            if df is None or df.empty:
                print(f"{symbol}: no rows")
                continue
            df = df.rename(columns={"date": "timestamp"})
            keep = ["timestamp", "open", "high", "low", "close", "volume"]
            df[keep].to_csv(out / f"{symbol.upper()}.csv", index=False)
            print(f"{symbol}: wrote {len(df):,} rows")
    finally:
        ib.disconnect()


def download_ibkr_bars(*args, **kwargs) -> None:
    asyncio.run(download_ibkr_bars_async(*args, **kwargs))

