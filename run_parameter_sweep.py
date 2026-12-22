from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from quant_research.backtest import run_event_backtest
from quant_research.config import BacktestConfig, CostModel
from quant_research.data import filter_rth, load_symbol_csv, resample_ohlcv
from quant_research.features import add_price_action_features
from quant_research.metrics import summarize_trades
from quant_research.strategies import generate_all_signals


def parse_csv_floats(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def parse_csv_ints(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled parameter sweep for price-action baselines.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ", "NVDA", "TSLA"])
    parser.add_argument("--bar-size", default="3min")
    parser.add_argument("--target-r", default="0.8,1.0,1.2,1.5,2.0")
    parser.add_argument("--max-hold-bars", default="5,10,20,30")
    parser.add_argument("--vwap-lookback", default="2,3,4,5,6")
    parser.add_argument("--min-rvol", default="0.8,1.0,1.2")
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--commission", type=float, default=0.35)
    parser.add_argument("--risk-per-trade", type=float, default=50.0)
    parser.add_argument("--notional-cap", type=float, default=3000.0)
    parser.add_argument("--max-risk-pct-of-notional", type=float, default=0.02)
    parser.add_argument("--min-reward-r", type=float, default=1.0)
    parser.add_argument("--max-daily-loss", type=float, default=None)
    parser.add_argument("--max-consecutive-losses", type=int, default=None)
    parser.add_argument("--max-trades-per-day", type=int, default=None)
    parser.add_argument("--max-symbol-trades-per-day", type=int, default=None)
    parser.add_argument("--out-dir", default="quant_research/results/parameter_sweep")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_by_symbol = {}
    for symbol in args.symbols:
        raw = load_symbol_csv(args.data_dir, symbol)
        bars = resample_ohlcv(filter_rth(raw), args.bar_size)
        feature_by_symbol[symbol] = add_price_action_features(bars)

    rows = []
    for target_r, max_hold, lookback, min_rvol in product(
        parse_csv_floats(args.target_r),
        parse_csv_ints(args.max_hold_bars),
        parse_csv_ints(args.vwap_lookback),
        parse_csv_floats(args.min_rvol),
    ):
        config = BacktestConfig(
            bar_size=args.bar_size,
            max_hold_bars=max_hold,
            risk_per_trade=args.risk_per_trade,
            notional_cap=args.notional_cap,
            max_risk_pct_of_notional=args.max_risk_pct_of_notional,
            min_reward_r=args.min_reward_r,
            max_daily_loss=args.max_daily_loss,
            max_consecutive_losses=args.max_consecutive_losses,
            max_trades_per_day=args.max_trades_per_day,
            max_symbol_trades_per_day=args.max_symbol_trades_per_day,
            cost=CostModel(commission_per_order=args.commission, slippage_bps=args.slippage_bps),
        )
        trades_all = []
        for symbol, features in feature_by_symbol.items():
            signals = generate_all_signals(symbol, features, target_r=target_r, vwap_lookback=lookback, min_rvol=min_rvol)
            trades = run_event_backtest(features, signals, config)
            if not trades.empty:
                trades_all.append(trades)
        if not trades_all:
            continue
        trades_df = pd.concat(trades_all, ignore_index=True)
        summary = summarize_trades(trades_df)
        all_row = summary[summary["bucket"] == "ALL"].iloc[0].to_dict()
        trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"], utc=True, errors="coerce")
        trades_df["month"] = trades_df["entry_time"].dt.to_period("M").astype(str)
        monthly = trades_df.groupby("month")["pnl"].sum()
        all_row.update(
            {
                "target_r": target_r,
                "max_hold_bars": max_hold,
                "vwap_lookback": lookback,
                "min_rvol": min_rvol,
                "positive_months": int((monthly > 0).sum()),
                "months": int(len(monthly)),
                "worst_month": float(monthly.min()),
                "median_month": float(monthly.median()),
            }
        )
        rows.append(all_row)
        print(
            f"target_r={target_r}, hold={max_hold}, lookback={lookback}, rvol={min_rvol}: "
            f"trades={int(all_row['trades'])}, pnl={all_row['net_pnl']:.2f}, pf={all_row['profit_factor']:.2f}, "
            f"pos_months={all_row['positive_months']}/{all_row['months']}"
        )

    results = pd.DataFrame(rows)
    if results.empty:
        print("No sweep results.")
        return
    sort_cols = ["positive_months", "profit_factor", "net_pnl"]
    results = results.sort_values(sort_cols, ascending=[False, False, False])
    path = out_dir / "sweep_results.csv"
    results.to_csv(path, index=False)
    print("\nTop 20 by stability and profit factor:")
    print(results.head(20).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
