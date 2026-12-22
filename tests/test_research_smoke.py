from __future__ import annotations

import pandas as pd

from quant_research.backtest import run_event_backtest
from quant_research.config import BacktestConfig
from quant_research.features import add_price_action_features
from quant_research.strategies import generate_all_signals


def test_research_pipeline_smoke() -> None:
    idx = pd.date_range("2025-01-02 14:30", periods=180, freq="1min", tz="UTC")
    base = pd.Series(range(len(idx)), index=idx) * 0.02 + 100
    raw = pd.DataFrame(
        {
            "open": base,
            "high": base + 0.08,
            "low": base - 0.08,
            "close": base + 0.03,
            "volume": 1000.0,
        },
        index=idx,
    )
    bars = raw.resample("3min", label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    features = add_price_action_features(bars)
    signals = generate_all_signals("SPY", features)
    trades = run_event_backtest(features, signals, BacktestConfig())
    assert isinstance(signals, list)
    assert trades is not None

