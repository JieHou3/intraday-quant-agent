from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.backtest import run_event_backtest
from quant_research.config import BacktestConfig, CostModel
from quant_research.data import filter_market_hours, load_symbol_csv, resample_ohlcv
from quant_research.features import add_price_action_features
from quant_research.metrics import summarize_daily, summarize_trades
from quant_research.strategies import generate_all_signals


def parse_floats(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_ints(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def period_summary(trades: pd.DataFrame, start: str | None, end: str | None) -> dict:
    if trades.empty:
        return {}
    df = trades.copy()
    df["entry_time_dt"] = pd.to_datetime(df["entry_time"], utc=True, errors="coerce")
    if start:
        df = df[df["entry_time_dt"] >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df["entry_time_dt"] <= pd.Timestamp(end, tz="UTC")]
    if df.empty:
        return {
            "trades": 0,
            "net_pnl": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
            "positive_day_rate": 0.0,
            "worst_day": 0.0,
            "avg_mfe_r": np.nan,
            "avg_mae_r": np.nan,
        }
    s = summarize_trades(df)
    d = summarize_daily(df)
    all_row = s[s["bucket"] == "ALL"].iloc[0].to_dict()
    day_row = d.iloc[0].to_dict()
    return {
        "trades": int(all_row["trades"]),
        "net_pnl": float(all_row["net_pnl"]),
        "profit_factor": float(all_row["profit_factor"]),
        "win_rate": float(all_row["win_rate"]),
        "positive_day_rate": float(day_row["positive_day_rate"]),
        "worst_day": float(day_row["worst_day"]),
        "avg_mfe_r": float(all_row.get("avg_mfe_r", np.nan)),
        "avg_mae_r": float(all_row.get("avg_mae_r", np.nan)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-running controlled research loop.")
    parser.add_argument("--data-dir", default="data/sip_3y")
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ", "NVDA", "TSLA"])
    parser.add_argument("--bar-size", default="3min")
    parser.add_argument("--session", default="extended", choices=["rth", "extended", "all", "custom"])
    parser.add_argument("--target-r", default="0.8,1.0,1.2,1.3,1.5,1.8,2.0")
    parser.add_argument("--max-hold-bars", default="10,20,30,40,60")
    parser.add_argument("--vwap-lookback", default="2,3,4,5,6,8")
    parser.add_argument("--min-rvol", default="0.6,0.8,1.0,1.2,1.5")
    parser.add_argument("--commission", type=float, default=0.35)
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--risk-per-trade", type=float, default=60.0)
    parser.add_argument("--notional-cap", type=float, default=3000.0)
    parser.add_argument("--max-risk-pct-of-notional", type=float, default=0.02)
    parser.add_argument("--min-reward-r", type=float, default=1.0)
    parser.add_argument("--train-end", default="2025-08-31")
    parser.add_argument("--val-end", default="2026-02-28")
    parser.add_argument("--test-start", default="2026-03-01")
    parser.add_argument("--out-dir", default="quant_research/results/marathon")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "marathon_results.csv"
    done = set()
    if results_path.exists() and results_path.stat().st_size > 0:
        old = pd.read_csv(results_path)
        for _, row in old.iterrows():
            done.add((row["target_r"], row["max_hold_bars"], row["vwap_lookback"], row["min_rvol"]))

    features_by_symbol = {}
    for symbol in args.symbols:
        raw = load_symbol_csv(args.data_dir, symbol)
        bars = resample_ohlcv(filter_market_hours(raw, session=args.session), args.bar_size)
        features_by_symbol[symbol] = add_price_action_features(bars)
        print(f"{symbol}: features={len(features_by_symbol[symbol]):,}", flush=True)

    fieldnames = [
        "target_r",
        "max_hold_bars",
        "vwap_lookback",
        "min_rvol",
        "train_trades",
        "train_net_pnl",
        "train_profit_factor",
        "train_win_rate",
        "train_positive_day_rate",
        "train_worst_day",
        "train_avg_mfe_r",
        "train_avg_mae_r",
        "val_trades",
        "val_net_pnl",
        "val_profit_factor",
        "val_win_rate",
        "val_positive_day_rate",
        "val_worst_day",
        "val_avg_mfe_r",
        "val_avg_mae_r",
        "test_trades",
        "test_net_pnl",
        "test_profit_factor",
        "test_win_rate",
        "test_positive_day_rate",
        "test_worst_day",
        "test_avg_mfe_r",
        "test_avg_mae_r",
        "robust_score",
    ]
    write_header = not results_path.exists()
    with results_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for target_r, max_hold, lookback, min_rvol in product(
            parse_floats(args.target_r),
            parse_ints(args.max_hold_bars),
            parse_ints(args.vwap_lookback),
            parse_floats(args.min_rvol),
        ):
            key = (target_r, max_hold, lookback, min_rvol)
            if key in done:
                continue
            config = BacktestConfig(
                bar_size=args.bar_size,
                max_hold_bars=max_hold,
                risk_per_trade=args.risk_per_trade,
                notional_cap=args.notional_cap,
                max_risk_pct_of_notional=args.max_risk_pct_of_notional,
                min_reward_r=args.min_reward_r,
                cost=CostModel(commission_per_order=args.commission, slippage_bps=args.slippage_bps),
            )
            all_trades = []
            for symbol, features in features_by_symbol.items():
                signals = generate_all_signals(symbol, features, target_r=target_r, vwap_lookback=lookback, min_rvol=min_rvol)
                trades = run_event_backtest(features, signals, config)
                if not trades.empty:
                    all_trades.append(trades)
            if not all_trades:
                continue
            trades_df = pd.concat(all_trades, ignore_index=True)
            train = period_summary(trades_df, None, args.train_end)
            val = period_summary(trades_df, args.train_end, args.val_end)
            test = period_summary(trades_df, args.test_start, None)
            robust_score = (
                min(val.get("profit_factor", 0.0), test.get("profit_factor", 0.0))
                + min(val.get("positive_day_rate", 0.0), test.get("positive_day_rate", 0.0))
                - max(0.0, -test.get("worst_day", 0.0) / 200.0)
            )
            row = {
                "target_r": target_r,
                "max_hold_bars": max_hold,
                "vwap_lookback": lookback,
                "min_rvol": min_rvol,
                "robust_score": robust_score,
            }
            for prefix, stats in [("train", train), ("val", val), ("test", test)]:
                for name, value in stats.items():
                    row[f"{prefix}_{name}"] = value
            writer.writerow(row)
            f.flush()
            print(
                f"target={target_r} hold={max_hold} lookback={lookback} rvol={min_rvol} "
                f"val_pf={val.get('profit_factor', 0):.3f} test_pf={test.get('profit_factor', 0):.3f} "
                f"test_day={test.get('positive_day_rate', 0):.3f} score={robust_score:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
