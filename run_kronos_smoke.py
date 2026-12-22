from __future__ import annotations

import argparse

from quant_research.data import filter_rth, load_symbol_csv, resample_ohlcv
from quant_research.models.kronos_adapter import load_kronos, predict_next_bars


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a minimal Kronos forecast on local OHLCV data.")
    parser.add_argument("--data-dir", default="data/sip_6mo")
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--bar-size", default="3min")
    parser.add_argument("--lookback", type=int, default=128)
    parser.add_argument("--pred-len", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    raw = load_symbol_csv(args.data_dir, args.symbol)
    bars = resample_ohlcv(filter_rth(raw), args.bar_size)
    predictor = load_kronos(device=args.device, max_context=args.lookback)
    pred = predict_next_bars(predictor, bars, pred_len=args.pred_len, lookback=args.lookback)
    print(pred[["open", "high", "low", "close"]].to_string(index=False))
    print(f"Actual last close: {bars['close'].iloc[-1]:.4f}")


if __name__ == "__main__":
    main()

