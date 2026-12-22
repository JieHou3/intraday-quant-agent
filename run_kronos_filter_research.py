from __future__ import annotations

import argparse
import csv
import sys
import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch

from quant_research.backtest import simulate_trade
from quant_research.config import BacktestConfig, CostModel
from quant_research.data import filter_market_hours, load_symbol_csv, resample_ohlcv
from quant_research.features import add_price_action_features
from quant_research.strategies import generate_all_signals


def load_kronos(repo_path: str, model_name: str, tokenizer_name: str, device: str, max_context: int):
    sys.path.insert(0, str(Path(repo_path).resolve()))
    from model import Kronos, KronosPredictor, KronosTokenizer

    tokenizer = KronosTokenizer.from_pretrained(tokenizer_name)
    model = Kronos.from_pretrained(model_name).to(device)
    return KronosPredictor(model, tokenizer, device=device, max_context=max_context)


def make_prediction_input(bars: pd.DataFrame, signal_time: pd.Timestamp, pred_len: int, lookback: int):
    if signal_time not in bars.index:
        return None
    loc = bars.index.get_loc(signal_time)
    if isinstance(loc, slice):
        loc = loc.start
    if loc < lookback or loc + pred_len >= len(bars):
        return None
    hist = bars.iloc[loc - lookback : loc][["open", "high", "low", "close", "volume"]].reset_index(drop=True)
    x_ts = pd.Series(pd.to_datetime(list(bars.index[loc - lookback : loc])))
    y_ts = pd.Series(pd.to_datetime(list(bars.index[loc + 1 : loc + pred_len + 1])))
    return hist, x_ts, y_ts


def main() -> None:
    parser = argparse.ArgumentParser(description="Kronos-base path filter research for price-action candidates.")
    parser.add_argument("--data-dir", default="data/sip_3y")
    parser.add_argument("--symbols", nargs="+", default=["SPY", "QQQ", "NVDA", "TSLA"])
    parser.add_argument("--repo-path", default="external/Kronos")
    parser.add_argument("--model-name", default="NeoQuasar/Kronos-base")
    parser.add_argument("--tokenizer-name", default="NeoQuasar/Kronos-Tokenizer-base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bar-size", default="3min")
    parser.add_argument("--session", default="extended", choices=["rth", "extended", "all", "custom"])
    parser.add_argument("--lookback", type=int, default=512)
    parser.add_argument("--pred-len", type=int, default=10)
    parser.add_argument("--target-r", type=float, default=1.3)
    parser.add_argument("--vwap-lookback", type=int, default=4)
    parser.add_argument("--min-rvol", type=float, default=1.0)
    parser.add_argument("--commission", type=float, default=0.35)
    parser.add_argument("--risk-per-trade", type=float, default=60.0)
    parser.add_argument("--notional-cap", type=float, default=3000.0)
    parser.add_argument("--max-risk-pct-of-notional", type=float, default=0.02)
    parser.add_argument("--start", default="2026-03-01")
    parser.add_argument("--limit-per-symbol", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-dir", default="quant_research/results/kronos_filter")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "kronos_signal_rows.csv"
    done = set()
    if rows_path.exists() and rows_path.stat().st_size > 0:
        existing = pd.read_csv(rows_path)
        for _, row in existing.iterrows():
            done.add((row["symbol"], row["signal_time"], row["strategy"], row["side"]))

    print(f"Loading Kronos on {args.device}...", flush=True)
    print(f"python={sys.executable}", flush=True)
    print(f"pid={os.getpid()}", flush=True)
    print(f"torch_cuda={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"torch_device={torch.cuda.get_device_name(0)}", flush=True)
    predictor = load_kronos(args.repo_path, args.model_name, args.tokenizer_name, args.device, args.lookback)
    if torch.cuda.is_available():
        print(f"after_load_cuda_alloc_gb={torch.cuda.memory_allocated() / 1024**3:.2f}", flush=True)
    config = BacktestConfig(
        bar_size=args.bar_size,
        risk_per_trade=args.risk_per_trade,
        notional_cap=args.notional_cap,
        max_risk_pct_of_notional=args.max_risk_pct_of_notional,
        cost=CostModel(commission_per_order=args.commission, slippage_bps=0.0),
    )

    fieldnames = [
        "symbol",
        "strategy",
        "side",
        "signal_time",
        "entry_time",
        "entry_price",
        "stop_price",
        "target_price",
        "true_pnl",
        "true_r",
        "true_mfe_r",
        "true_mae_r",
        "pred_close_return",
        "pred_mfe_r",
        "pred_mae_r",
        "pred_reward_to_risk",
    ]
    write_header = not rows_path.exists()
    with rows_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for symbol in args.symbols:
            raw = load_symbol_csv(args.data_dir, symbol)
            bars = resample_ohlcv(filter_market_hours(raw, session=args.session), args.bar_size)
            features = add_price_action_features(bars)
            signals = generate_all_signals(symbol, features, target_r=args.target_r, vwap_lookback=args.vwap_lookback, min_rvol=args.min_rvol)
            start_ts = pd.Timestamp(args.start, tz="UTC")
            signals = [s for s in signals if pd.Timestamp(s.signal_time) >= start_ts]
            signals = signals[: args.limit_per_symbol]
            print(f"{symbol}: kronos candidates={len(signals)}", flush=True)
            pending = []
            for sig in signals:
                key = (sig.symbol, str(sig.signal_time), sig.strategy, sig.side)
                if key in done:
                    continue
                trade = simulate_trade(features, sig, config)
                pred_input = make_prediction_input(features, sig.signal_time, args.pred_len, args.lookback)
                if trade is None or pred_input is None:
                    continue
                pending.append((sig, trade, pred_input))

            for batch_start in range(0, len(pending), args.batch_size):
                batch = pending[batch_start : batch_start + args.batch_size]
                df_list = [item[2][0] for item in batch]
                x_ts_list = [item[2][1] for item in batch]
                y_ts_list = [item[2][2] for item in batch]
                with torch.no_grad():
                    preds = predictor.predict_batch(
                        df_list=df_list,
                        x_timestamp_list=x_ts_list,
                        y_timestamp_list=y_ts_list,
                        pred_len=args.pred_len,
                        T=1.0,
                        top_p=0.9,
                        sample_count=1,
                        verbose=False,
                    )
                if torch.cuda.is_available():
                    print(
                        f"{symbol}: batch {batch_start // args.batch_size + 1}, size={len(batch)}, "
                        f"cuda_mem_gb={torch.cuda.memory_allocated() / 1024**3:.2f}",
                        flush=True,
                    )

                for (sig, trade, _), pred in zip(batch, preds):
                    if pred is None or pred.empty:
                        continue
                risk = abs(sig.entry_price - sig.stop_price)
                if sig.side == "LONG":
                    pred_mfe = float(pred["high"].max() - sig.entry_price)
                    pred_mae = float(sig.entry_price - pred["low"].min())
                    pred_close_return = float(pred["close"].iloc[-1] / sig.entry_price - 1.0)
                else:
                    pred_mfe = float(sig.entry_price - pred["low"].min())
                    pred_mae = float(pred["high"].max() - sig.entry_price)
                    pred_close_return = float(1.0 - pred["close"].iloc[-1] / sig.entry_price)
                row = {
                    "symbol": sig.symbol,
                    "strategy": sig.strategy,
                    "side": sig.side,
                    "signal_time": str(sig.signal_time),
                    "entry_time": str(sig.entry_time),
                    "entry_price": sig.entry_price,
                    "stop_price": sig.stop_price,
                    "target_price": sig.target_price,
                    "true_pnl": trade.pnl,
                    "true_r": trade.r_multiple,
                    "true_mfe_r": trade.mfe_r,
                    "true_mae_r": trade.mae_r,
                    "pred_close_return": pred_close_return,
                    "pred_mfe_r": max(0.0, pred_mfe / risk) if risk else 0.0,
                    "pred_mae_r": max(0.0, pred_mae / risk) if risk else 0.0,
                    "pred_reward_to_risk": max(0.0, pred_mfe) / max(max(0.0, pred_mae), 1e-9),
                }
                writer.writerow(row)
                f.flush()
                print(
                    f"{symbol} {sig.strategy} {sig.side} {sig.signal_time}: "
                    f"pred_mfe={row['pred_mfe_r']:.2f} pred_mae={row['pred_mae_r']:.2f} true_r={trade.r_multiple:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
