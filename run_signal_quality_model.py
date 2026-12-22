from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from quant_research.backtest import run_event_backtest, simulate_trade
from quant_research.config import BacktestConfig, CostModel
from quant_research.data import filter_market_hours, load_symbol_csv, resample_ohlcv
from quant_research.features import add_price_action_features
from quant_research.metrics import summarize_daily, summarize_trades
from quant_research.strategies import generate_all_signals


FEATURE_COLUMNS = [
    "bar_in_session",
    "atr_14",
    "rvol_20",
    "bar_range_atr",
    "dist_vwap_atr",
    "dist_open_atr",
    "ema_9_slope",
    "above_vwap",
    "below_vwap",
    "above_ema_stack",
    "below_ema_stack",
    "above_opening_range",
    "below_opening_range",
    "compression_5",
    "wide_body",
    "trend_up_5",
    "trend_down_5",
]


def make_dataset(symbols: list[str], data_dir: str, config: BacktestConfig, target_r: float, vwap_lookback: int, min_rvol: float, session: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows = []
    features_by_symbol = {}
    for symbol in symbols:
        raw = load_symbol_csv(data_dir, symbol)
        bars = resample_ohlcv(filter_market_hours(raw, session=session), config.bar_size)
        features = add_price_action_features(bars)
        features_by_symbol[symbol] = features
        signals = generate_all_signals(symbol, features, target_r=target_r, vwap_lookback=vwap_lookback, min_rvol=min_rvol)
        for sig in signals:
            trade = simulate_trade(features, sig, config)
            if trade is None or sig.signal_time not in features.index:
                continue
            row = asdict(sig)
            row.update(asdict(trade))
            feat = features.loc[sig.signal_time, FEATURE_COLUMNS].to_dict()
            row.update(feat)
            row["label"] = int(trade.pnl > 0)
            row["target_good_r"] = int(trade.r_multiple >= 0.5)
            rows.append(row)
    return pd.DataFrame(rows), features_by_symbol


def encode_features(df: pd.DataFrame, encoder: OneHotEncoder | None = None):
    num = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    cat = df[["symbol", "strategy", "side"]].astype(str)
    if encoder is None:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        cat_arr = encoder.fit_transform(cat)
    else:
        cat_arr = encoder.transform(cat)
    x = np.hstack([num.to_numpy(), cat_arr])
    return x, encoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a setup-quality filter on rule-generated price-action signals.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ", "NVDA", "TSLA"])
    parser.add_argument("--bar-size", default="3min")
    parser.add_argument("--session", default="extended", choices=["rth", "extended", "all", "custom"])
    parser.add_argument("--commission", type=float, default=0.35)
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--risk-per-trade", type=float, default=50.0)
    parser.add_argument("--notional-cap", type=float, default=3000.0)
    parser.add_argument("--max-risk-pct-of-notional", type=float, default=0.02)
    parser.add_argument("--min-reward-r", type=float, default=1.0)
    parser.add_argument("--max-daily-loss", type=float, default=None)
    parser.add_argument("--max-consecutive-losses", type=int, default=None)
    parser.add_argument("--max-trades-per-day", type=int, default=None)
    parser.add_argument("--target-r", type=float, default=1.3)
    parser.add_argument("--vwap-lookback", type=int, default=4)
    parser.add_argument("--min-rvol", type=float, default=1.0)
    parser.add_argument("--train-end", default="2026-03-31")
    parser.add_argument("--threshold", type=float, default=0.58)
    parser.add_argument("--out-dir", default="quant_research/results/signal_quality_model")
    args = parser.parse_args()

    config = BacktestConfig(
        bar_size=args.bar_size,
        risk_per_trade=args.risk_per_trade,
        notional_cap=args.notional_cap,
        max_risk_pct_of_notional=args.max_risk_pct_of_notional,
        min_reward_r=args.min_reward_r,
        max_daily_loss=args.max_daily_loss,
        max_consecutive_losses=args.max_consecutive_losses,
        max_trades_per_day=args.max_trades_per_day,
        cost=CostModel(commission_per_order=args.commission, slippage_bps=args.slippage_bps),
    )
    data, features_by_symbol = make_dataset(args.symbols, args.data_dir, config, args.target_r, args.vwap_lookback, args.min_rvol, args.session)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(out_dir / "candidate_signals.csv", index=False)
    if data.empty:
        print("No candidate signals.")
        return

    data["entry_time_dt"] = pd.to_datetime(data["entry_time"], utc=True, errors="coerce")
    split = pd.Timestamp(args.train_end, tz="UTC")
    train = data[data["entry_time_dt"] <= split].copy()
    test = data[data["entry_time_dt"] > split].copy()
    x_train, encoder = encode_features(train)
    x_test, _ = encode_features(test, encoder)
    y_train = train["label"].astype(int)
    y_test = test["label"].astype(int)

    model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=12, l2_regularization=1.0, random_state=42)
    model.fit(x_train, y_train)
    test["prob_win"] = model.predict_proba(x_test)[:, 1]
    print(f"Candidates: train={len(train)}, test={len(test)}, train_win={y_train.mean():.3f}, test_win={y_test.mean():.3f}")
    if len(np.unique(y_test)) > 1:
        print(f"Test ROC AUC: {roc_auc_score(y_test, test['prob_win']):.3f}")
    print(classification_report(y_test, (test["prob_win"] >= args.threshold).astype(int), digits=3, zero_division=0))

    selected = test[test["prob_win"] >= args.threshold].sort_values("entry_time_dt")
    selected.to_csv(out_dir / "selected_signals.csv", index=False)
    signals = []
    from quant_research.strategies import SetupSignal

    for _, row in selected.iterrows():
        signals.append(
            SetupSignal(
                symbol=row["symbol"],
                strategy=f"MODEL_{row['strategy']}",
                side=row["side"],
                signal_time=pd.Timestamp(row["signal_time"]),
                entry_time=pd.Timestamp(row["entry_time"]),
                entry_price=float(row["entry_price"]),
                stop_price=float(row["stop_price"]),
                target_price=float(row["target_price"]),
                reason=f"model_prob={row['prob_win']:.3f}; {row['reason']}",
            )
        )

    trades_all = []
    for symbol in args.symbols:
        symbol_signals = [s for s in signals if s.symbol == symbol]
        trades = run_event_backtest(features_by_symbol[symbol], symbol_signals, config)
        if not trades.empty:
            trades_all.append(trades)
    if not trades_all:
        print("No selected trades after event constraints.")
        return
    trades = pd.concat(trades_all, ignore_index=True)
    trades.to_csv(out_dir / "model_filtered_trades.csv", index=False)
    summary = summarize_trades(trades)
    daily = summarize_daily(trades)
    summary.to_csv(out_dir / "summary.csv", index=False)
    daily.to_csv(out_dir / "daily_summary.csv", index=False)
    print("\nFiltered trade summary:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nFiltered daily summary:")
    print(daily.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
