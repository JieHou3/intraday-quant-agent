from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from quant_research.backtest import run_event_backtest
from quant_research.config import BacktestConfig, CostModel
from quant_research.data import filter_market_hours, load_symbol_csv, resample_ohlcv
from quant_research.features import add_price_action_features
from quant_research.metrics import summarize_daily, summarize_trades
from quant_research.strategies import generate_all_signals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run intraday price-action baseline backtests.")
    parser.add_argument("--data-dir", required=True, help="Folder containing SYMBOL.csv 1-minute OHLCV files.")
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ", "NVDA", "TSLA"])
    parser.add_argument("--bar-size", default="3min")
    parser.add_argument("--session", default="rth", choices=["rth", "extended", "all", "custom"])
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
    parser.add_argument("--target-r", type=float, default=1.5)
    parser.add_argument("--vwap-lookback", type=int, default=4)
    parser.add_argument("--min-rvol", type=float, default=1.0)
    parser.add_argument("--out-dir", default="quant_research/results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = BacktestConfig(
        bar_size=args.bar_size,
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

    all_trades = []
    for symbol in args.symbols:
        raw = load_symbol_csv(args.data_dir, symbol)
        bars = resample_ohlcv(filter_market_hours(raw, session=args.session), args.bar_size)
        features = add_price_action_features(bars)
        signals = generate_all_signals(
            symbol,
            features,
            target_r=args.target_r,
            vwap_lookback=args.vwap_lookback,
            min_rvol=args.min_rvol,
        )
        trades = run_event_backtest(features, signals, config)
        if not trades.empty:
            all_trades.append(trades)
        print(f"{symbol}: bars={len(features):,}, signals={len(signals):,}, trades={len(trades):,}")

    if not all_trades:
        print("No trades generated.")
        return
    trades = pd.concat(all_trades, ignore_index=True)
    summary = summarize_trades(trades)
    daily_summary = summarize_daily(trades)
    trades_path = out_dir / "trades.csv"
    summary_path = out_dir / "summary.csv"
    daily_summary_path = out_dir / "daily_summary.csv"
    trades.to_csv(trades_path, index=False)
    summary.to_csv(summary_path, index=False)
    daily_summary.to_csv(daily_summary_path, index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nDaily summary:")
    print(daily_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Wrote {trades_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {daily_summary_path}")


if __name__ == "__main__":
    main()
