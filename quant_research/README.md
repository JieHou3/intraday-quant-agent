# Quant Research Layer

This folder is the first standalone research layer for the intraday price-action system. It is intentionally separate from the current IBKR execution script.

## What It Does

- Loads 1-minute OHLCV CSV files.
- Filters regular trading hours.
- Resamples into 3-minute bars.
- Builds structured price-action features: VWAP, ATR, relative volume, opening range, previous-day levels, sweep/reclaim flags.
- Tests three baseline strategies: ORB, VWAP reclaim/rejection, previous-day liquidity sweep.
- Uses next-bar execution and conservative stop/target handling.
- Applies slippage, commission, risk-per-trade, notional cap, and daily trade limits.
- Records MFE/MAE in R units, so each setup can be studied as a path-quality problem rather than only win/loss.

## Expected CSV Format

Each symbol should have a CSV in the data folder, for example:

```text
data/raw/SPY.csv
data/raw/QQQ.csv
data/raw/NVDA.csv
data/raw/TSLA.csv
```

Required columns:

```text
timestamp,open,high,low,close,volume
```

Timestamps can be UTC or timezone-aware strings. The loader normalizes to Eastern time for session logic.

## Run

```powershell
python .\run_research_backtest.py --data-dir .\data\raw --symbols SPY QQQ NVDA TSLA --bar-size 3min --commission 0.35 --risk-per-trade 60 --notional-cap 3000 --max-risk-pct-of-notional 0.02
```

Results are written to:

```text
quant_research/results/trades.csv
quant_research/results/summary.csv
```

## Next Step

The next milestone is data acquisition. For serious intraday research, prefer SIP-quality 1-minute data. Free IEX-only data is useful for plumbing tests, but it is not enough for deciding whether a live intraday strategy has edge.

## Optional Data Download

Alpaca:

```powershell
python .\download_alpaca_bars.py --symbols SPY QQQ NVDA TSLA --start 2024-01-01T00:00:00Z --end 2024-12-31T23:59:59Z --feed sip --out-dir .\data\raw
```

By default this reads `Alpaca_API_Keys.txt` in the project root. You can also use `ALPACA_API_KEY` and `ALPACA_API_SECRET` environment variables.

IBKR:

```powershell
python .\download_ibkr_bars.py --symbols SPY QQQ NVDA TSLA --duration "30 D" --bar-size "1 min" --use-rth --out-dir .\data\raw
```

IBKR download requires TWS or IB Gateway to be running and logged in.

## Kronos

Kronos is optional and is used as a forecast/filter module, not as a direct order generator.

```powershell
git clone https://github.com/shiyu-coder/Kronos.git .\external\Kronos
python .\run_kronos_smoke.py --data-dir .\data\sip_6mo --symbol SPY --bar-size 3min --lookback 128 --pred-len 5
```

The first run downloads `NeoQuasar/Kronos-mini` and `NeoQuasar/Kronos-Tokenizer-2k` from Hugging Face.
