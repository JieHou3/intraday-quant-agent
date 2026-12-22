"""Offline review of the May 2026 snapshot. Run from root: python -m audit.replay"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.data import filter_market_hours, load_symbol_csv, resample_ohlcv
from run_seed_model_research import add_features, backtest_variant, build_windows, date_mask, summarize


OUT = Path(__file__).parent
RESULTS = Path("quant_research/results")
END = pd.Timestamp("2026-05-22")
COST = 0.70
NOTIONAL = 3000
CASES = [
    ("extended", "chandelier_hl", 1.8),
    ("rth", "chandelier_hl", 1.8),
    ("rth", "kama_atr_stop", 2.5),
]


def audit_fills(trades, bars):
    t = trades.copy()
    b = bars.loc[t.exit_time]
    t["low"], t["high"], t["open"] = [b[c].to_numpy() for c in ("low", "high", "open")]
    stop = t.exit_reason.eq("TRAIL_STOP")
    long = t.side.eq("LONG")
    t["outside"] = stop & ((t.exit_price > t.high + 1e-8) | (t.exit_price < t.low - 1e-8))
    t["open_beyond"] = stop & np.where(long, t.exit_price > t.open, t.exit_price < t.open)
    # A bound for this fixed trade list only, not a fill model.
    t["excess"] = np.where(long, t.exit_price - t.high, t.low - t.exit_price).clip(0) * t.shares
    t["open_delta"] = np.where(t.open_beyond, abs(t.open - t.exit_price) * t.shares, 0)
    return t


def replay(bars, variant, policy, *, delay=0, last_open=False, known_size=False, skip_invalid=False):
    """Match original reversal/re-entry policy except where explicitly specified."""
    signals = np.where(bars.base_dir == bars[variant + "_dir"], bars.base_dir, 0)
    stops = {s: bars[variant + suffix].to_numpy() for s, suffix in
             [(1, "_long_stop"), (-1, "_short_stop")]}
    times = bars.index
    records, equity = [], []
    side = 0
    cash = 0
    intraday = policy == "day"
    days = bars.session.to_numpy()
    for i, (op, hi, lo, close) in enumerate(bars[["open", "high", "low", "close"]].to_numpy()):
        decision = i - 1 - delay
        next_side = signals[decision] if decision >= 0 and (not intraday or days[decision] == days[i]) else 0
        last = i == len(bars)-1 or (intraday and days[i] != days[i+1])
        if last and last_open:
            next_side = 0
        if skip_invalid and next_side and next_side * (op - stops[next_side][i-1]) <= 0:
            next_side = 0
        if next_side and next_side != side:
            if side:
                cash += (op - entry) * side * qty - COST
                records.append((times[start], times[i], side, qty, entry, op, "reverse", cash))
            sizing_price = bars.close.iat[decision] if known_size else op
            side, entry, start, qty = next_side, op, i, int(NOTIONAL // sizing_price)
            assert qty > 0
        if side:
            reason = None
            if last and last_open:
                price, reason = op, "end"
            elif policy != "reverse":
                # Only the last completed bar can define a stop for this bar.
                stop = stops[side][i-1]
                if intraday:
                    cap = entry - side * (0.02 * entry - COST / qty)
                    stop = cap if not np.isfinite(stop) else side * max(side * cap, side * stop)
                if (side == 1 and lo <= stop) or (side == -1 and hi >= stop):
                    price = min(op, stop) if side == 1 else max(op, stop)
                    reason = "stop"
            if not reason and last:
                price, reason = close, "end"
            if reason:
                assert lo <= price <= hi
                cash += (price - entry) * side * qty - COST
                records.append((times[start], times[i], side, qty, entry, price, reason, cash))
                side = 0
        equity.append(cash + ((close - entry) * side * qty - COST/2 if side else 0))
    t = pd.DataFrame(records, columns="entry_time exit_time side shares entry exit reason cumulative".split())
    t["pnl"] = t.side * t.shares * (t.exit - t.entry) - COST
    assert not side and np.isclose(t.pnl.sum(), equity[-1])
    marks = pd.Series(equity, index=times)
    daily = marks.groupby(days).last()
    daily = daily - daily.shift(fill_value=0)
    assert np.isclose(daily.sum(), t.pnl.sum())
    return t, marks, daily


def sensitivity(aligned, windows):
    early = np.isin(aligned.index.strftime("%Y-%m-%d"), ["2025-11-28", "2025-12-24"])
    corrected = aligned.loc[~(early & (aligned.index.hour >= 13))]
    features = add_features(corrected, 8, 8.0, 25, 30, 2.5, 24)
    results, days = [], []
    for name, start, end in windows:
        f = features.loc[date_mask(features, start, end)]
        for scenario, kwargs in [
            ("calendar", {}),
            ("previous_size", dict(known_size=True)),
            ("early_exit", dict(known_size=True, last_open=True)),
            ("delayed", dict(known_size=True, last_open=True, delay=1)),
            ("skip_invalid", dict(skip_invalid=True)),
        ]:
            t, marks, daily = replay(f, "kama_atr_stop", "day", **kwargs)
            assert (t.entry_time.dt.date == t.exit_time.dt.date).all()
            rng = np.random.default_rng(20261222)
            # Resample contiguous 5-session blocks, wrapping at the window boundary.
            ix = rng.integers(0, len(daily), (10000, (len(daily)+4)//5, 1))
            ix = ((ix + np.arange(5)) % len(daily)).reshape(10000, -1)[:, :len(daily)]
            lo, hi = np.quantile(daily.to_numpy()[ix].mean(axis=1), [.025, .975])
            results.append(dict(window=name, scenario=scenario, lo=lo, hi=hi,
                                over_cap=(t.entry*t.shares > NOTIONAL).sum(), **stats(t, marks, daily)))
            days.append(daily.rename("net").rename_axis("date").reset_index().assign(window=name, scenario=scenario))
    pd.DataFrame(results).to_csv(OUT / "sensitivity.csv", index=False)
    pd.concat(days).to_csv(OUT / "daily.csv", index=False)


def stats(t, marks, daily):
    p = t.pnl
    return dict(days=len(daily), trades=len(t), per_day=len(t)/len(daily), pnl=p.sum(),
                gross=p.sum()+COST*len(t), pct=p.sum()/30, pf=p[p>0].sum()/-p[p<0].sum(),
                dd=(marks-marks.cummax().clip(lower=0)).min(), win=(p>0).mean(),
                positive_days=(daily>0).sum(), worst_day=daily.min(), worst_trade=p.min(),
                overnight=(t.entry_time.dt.date != t.exit_time.dt.date).sum(),
                breach=(p < -0.02*t.entry*t.shares-1e-7).sum(),
                stress_net=p.sum()-0.35*len(t), ex_best_day=p.sum()-daily.max())


def main():
    raw = load_symbol_csv("data/sip_3y", "TSLA")
    windows = build_windows(END)
    rows, legacy = [], []
    for session, variant, mult in CASES:
        case = session + "_" + variant
        source = filter_market_hours(raw, session)
        source = source.loc["2025-08-19":"2026-05-22"]
        assert source.index.is_unique and source.index.is_monotonic_increasing
        original = resample_ohlcv(source)
        aligned = source.resample("3min", closed="left", label="left").agg(
            dict(open="first", high="max", low="min", close="last", volume="sum")).dropna()
        if variant == "kama_atr_stop":
            sensitivity(aligned, windows)
        for grid, bars in [("original", original), ("aligned", aligned)]:
            features = add_features(bars, 8, 8.0, 25, 30, mult, 24)
            for name, start, end in windows:
                f = features.loc[date_mask(features, start, end)]
                if grid == "original" and name == "latest_3m":
                    t = backtest_variant(f, "TSLA", variant, "always_in", NOTIONAL, COST, "next_open")
                    ref = pd.read_csv(RESULTS / "seed_model_research" / "TSLA" / session / "all_window_results.csv")
                    ref = ref[(ref.variant == variant) & (ref["mode"] == "always_in") &
                              (ref.mult == mult) & (ref.atr_period == 30) & (ref.window == name)].iloc[0]
                    m = summarize(t, NOTIONAL)
                    for field in ("net_pnl", "profit_factor", "trades", "max_drawdown"):
                        assert np.isclose(m[field], ref[field]), (field, m[field], ref[field])
                    t = audit_fills(t, f)
                    t.to_csv(OUT / (case + "_legacy.csv"), index=False)
                    legacy.append(dict(case=case, **m, days=f.session.nunique(),
                                       stops=t.exit_reason.eq("TRAIL_STOP").sum(), outside=t.outside.sum(),
                                       excess=t.excess.sum(), beyond=t.open_beyond.sum(), delta=t.open_delta.sum(),
                                       overnight=(t.entry_time.dt.date != t.exit_time.dt.date).sum(),
                                       breach=(t.pnl < -0.02*t.entry_price*t.shares).sum()))
                for policy in (["lag"] if grid == "original" else ["lag", "reverse", "day"]):
                    t, marks, daily = replay(f, variant, policy)
                    rows.append(dict(case=case, window=name, grid=grid, policy=policy, **stats(t, marks, daily)))
                    if name == "latest_3m" and grid == "aligned":
                        t.to_csv(OUT / f"{case}_{policy}.csv", index=False)
                if name == "latest_3m" and grid == "aligned":
                    t, marks, daily = replay(f, variant, "day", skip_invalid=True)
                    rows.append(dict(case=case, window=name, grid=grid, policy="day_skip", **stats(t, marks, daily)))
                print(case, grid, name, len(f), flush=True)
    pd.DataFrame(legacy).to_csv(OUT / "legacy_check.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)
    for path in ("data/sip_3y/TSLA.csv", "run_seed_model_research.py", "quant_research/data.py"):
        print(path, hashlib.sha256(Path(path).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
