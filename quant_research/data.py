from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_OHLCV = ("open", "high", "low", "close", "volume")


def load_ohlcv_csv(path: str | Path, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Load an OHLCV CSV and return a timezone-aware, sorted DataFrame."""

    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    if timestamp_col not in df.columns and timestamp_col not in cols:
        raise ValueError(f"Missing timestamp column: {timestamp_col}")

    ts_col = timestamp_col if timestamp_col in df.columns else cols[timestamp_col]
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    df = df.dropna(subset=[ts_col]).set_index(ts_col).sort_index()

    rename_map = {}
    for name in REQUIRED_OHLCV:
        if name in cols:
            rename_map[cols[name]] = name
    df = df.rename(columns=rename_map)
    missing = [c for c in REQUIRED_OHLCV if c not in df.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    return df[list(REQUIRED_OHLCV)].astype(float)


def to_eastern(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.tz is None:
        df = df.tz_localize("UTC")
    return df.tz_convert("America/New_York")


def filter_market_hours(df: pd.DataFrame, session: str = "rth", start: str = "09:30", end: str = "16:00") -> pd.DataFrame:
    """Filter market hours.

    session:
      - rth: 09:30-16:00 ET
      - extended: 04:00-20:00 ET, including premarket and after-hours
      - all: no time filter after Eastern conversion
      - custom: use start/end
    """

    df = to_eastern(df)
    if session == "all":
        return df
    if session == "extended":
        return df.between_time("04:00", "20:00", inclusive="left")
    if session == "custom":
        return df.between_time(start, end, inclusive="left")
    return df.between_time(start, end, inclusive="left")


def filter_rth(df: pd.DataFrame, start: str = "09:30", end: str = "16:00") -> pd.DataFrame:
    return filter_market_hours(df, session="rth", start=start, end=end)


def resample_ohlcv(df: pd.DataFrame, rule: str = "3min") -> pd.DataFrame:
    """Resample 1-minute bars into larger OHLCV bars."""

    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    out = df.resample(rule, label="right", closed="right").agg(agg)
    return out.dropna(subset=["open", "high", "low", "close"])


def load_symbol_csv(data_dir: str | Path, symbol: str) -> pd.DataFrame:
    data_dir = Path(data_dir)
    candidates = [
        data_dir / f"{symbol}.csv",
        data_dir / f"{symbol.lower()}.csv",
        data_dir / f"{symbol.upper()}_1min.csv",
        data_dir / f"{symbol.lower()}_1min.csv",
    ]
    for path in candidates:
        if path.exists():
            return load_ohlcv_csv(path)
    raise FileNotFoundError(f"No CSV found for {symbol} in {data_dir}")
