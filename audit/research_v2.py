"""Reproduce the December discussion on the fixed May snapshot, offline only."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from audit.replay import END, replay
from quant_research.data import filter_market_hours, load_symbol_csv
from run_seed_model_research import add_features, build_windows, date_mask, kama, rq_kernel, trail_direction

OUT = Path("audit/research_v2")
SYMBOLS = ("TSLA", "NVDA", "QQQ", "SPY")
VARIANT = "kama_atr_stop"


def resample_ohlcv(df):
    return df.resample("3min", label="left", closed="left").agg(
        dict(open="first", high="max", low="min", close="last", volume="sum")).dropna()


def wick(x):
    return (x.high - x.low - (x.close - x.open).abs()).sum()


def sweeps(x):
    day = x.groupby(x.index.date)
    low = day.low.transform(lambda v: v.rolling(10).min().shift())
    high = day.high.transform(lambda v: v.rolling(10).max().shift())
    return pd.DataFrame({"long": (x.low < low) & (x.close > low),
                         "short": (x.high > high) & (x.close < high)})


def compare_feeds(symbol, raw, sip):
    a, b = [x.loc["2026-05-18":"2026-05-22"] for x in (raw, sip)]
    if not (a.index.is_unique and b.index.is_unique and len(b) == 1950 and a.index.isin(b.index).all()):
        raise ValueError(f"unexpected overlap: {symbol}")
    result = dict(symbol=symbol, raw_minutes=len(a), sip_minutes=len(b),
                  volume_ratio=a.volume.sum() / b.volume.sum())
    for minutes in (1, 3):
        if minutes == 3:
            a, b = resample_ohlcv(a), resample_ohlcv(b)
        i = a.index.intersection(b.index)
        x, y = a.loc[i], b.loc[i]
        result[f"matched_{minutes}m"] = len(i)
        result[f"range_{minutes}m"] = (x.high - x.low).sum() / (y.high - y.low).sum()
        result[f"wick_{minutes}m"] = wick(x) / wick(y)
    if not a.index.equals(b.index):
        raise ValueError("sweep comparison requires identical 3m timestamps")
    left, right = sweeps(a), sweeps(b)
    result.update(raw_events=left.to_numpy().sum(), sip_events=right.to_numpy().sum(),
                  both=(left & right).to_numpy().sum(), union=(left | right).to_numpy().sum())
    return result


def warm_features(base, mode):
    if mode == "B0":
        return base
    f = base.copy()
    c = f.close
    tr = pd.concat([f.high - f.low, (f.high - c.shift()).abs(), (f.low - c.shift()).abs()], axis=1)
    f["atr"] = tr.max(axis=1).rolling(30).mean()
    if mode == "B1":
        continuous = pd.Series(1, index=c.index)
        f["kama"] = kama(c, continuous)
        f["rq"] = rq_kernel(c, continuous, 8, 8.0, 25)
        f["rq_slope"] = f.rq.diff()
        f["ema"] = c.ewm(span=24, adjust=False).mean()
        f["base_long"] = (f.rq_slope > 0) & (c > f.ema)
        f["base_short"] = (f.rq_slope < 0) & (c < f.ema)
        f["base_dir"] = np.select([f.base_long, f.base_short], [1, -1], default=0)
    # Continuous estimates, but the trail state still starts fresh each session.
    for _, day in f.groupby("session"):
        stops = trail_direction(day.close.to_numpy(), (day.kama - 2.5 * day.atr).to_numpy(),
                                (day.kama + 2.5 * day.atr).to_numpy(), day.base_dir.to_numpy())
        for suffix, values in zip(("_long_stop", "_short_stop", "_dir"), stops):
            f.loc[day.index, VARIANT + suffix] = values
    return f


def repricing(t, bps):
    gross = t.side * t.shares * (t.exit - t.entry)
    return gross - t.shares * (t.entry + t.exit) * bps / 10000


def warmup(sip):
    x = resample_ohlcv(sip.loc["2025-08-19":"2026-05-22"])
    half = np.isin(x.index.strftime("%Y-%m-%d"), ["2025-11-28", "2025-12-24"])
    base = add_features(x.loc[~(half & (x.index.hour >= 13))], 8, 8.0, 25, 30, 2.5, 24)
    rows = []
    for mode in ("B0", "ATR_only", "B1"):
        f = warm_features(base, mode)
        for name, start, end in build_windows(END):
            t, marks, daily = replay(f[date_mask(f, start, end)], VARIANT, "day")
            early = t.entry_time.dt.hour < 11
            rows.append(dict(mode=mode, window=name, first=daily.index[0], last=daily.index[-1],
                             days=len(daily), trades=len(t), per_day=len(t)/len(daily),
                             net=t.pnl.sum(), green=(daily > 0).sum(),
                             dd_usd=(marks.cummax().clip(lower=0) - marks).max(),
                             before_11=early.sum(), early_net=t.pnl[early].sum(),
                             later_net=t.pnl[~early].sum(), repriced_3bps=repricing(t, 3).sum()))
    return pd.DataFrame(rows)


def costs(t):
    np.testing.assert_allclose(repricing(t, 0) - 0.70, t.pnl, atol=1e-8)
    rows = []
    for bps in (0, 1.25, 1.5, 2, 2.5, 3, 5, 6):
        p = repricing(t, bps)
        day = p.groupby(t.entry_time.str[:10]).sum()
        rows.append(dict(bps=bps, net=p.sum(), pf=p[p > 0].sum() / -p[p < 0].sum(),
                         green=(day > 0).sum(), ex_best=p.sum() - day.max(),
                         shares=t.shares.sum(), turnover=(t.shares * (t.entry + t.exit)).sum()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="only for initial snapshot creation")
    create = parser.parse_args().create
    files = [Path("data", feed, symbol + ".csv") for feed in ("raw", "sip_3y") for symbol in SYMBOLS]
    trades = Path("audit/rth_kama_atr_stop_day.csv")
    files.extend([trades, Path("audit/replay.py"), Path("run_seed_model_research.py"),
                  Path("quant_research/data.py")])
    hashes = pd.DataFrame([dict(path=p.as_posix(), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                           for p in files])
    if not create:
        pd.testing.assert_frame_equal(hashes, pd.read_csv(OUT / "inputs.csv"))
    feeds = []
    tables = {"inputs": hashes, "costs": costs(pd.read_csv(trades))}
    for symbol in SYMBOLS:
        raw, sip = [filter_market_hours(load_symbol_csv("data/" + feed, symbol), "rth")
                    for feed in ("raw", "sip_3y")]
        feeds.append(compare_feeds(symbol, raw, sip))
        if symbol == "TSLA":
            tables["warmup"] = warmup(sip)
    tables["feeds"] = pd.DataFrame(feeds)
    if create:
        OUT.mkdir(exist_ok=False)
    for name, frame in tables.items():
        path = OUT / (name + ".csv")
        if create:
            frame.to_csv(path, index=False, mode="x")
        else:
            pd.testing.assert_frame_equal(frame, pd.read_csv(path), check_dtype=False,
                                          rtol=1e-9, atol=1e-8)
        print(name, len(frame), "created" if create else "verified")


if __name__ == "__main__":
    main()
