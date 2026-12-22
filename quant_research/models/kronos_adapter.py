from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def load_kronos(repo_path: str | Path = "external/Kronos", device: str = "cpu", max_context: int = 128):
    """Load Kronos-mini from the local cloned Kronos repository."""

    repo = Path(repo_path)
    if not repo.exists():
        raise FileNotFoundError("Kronos repository not found. Clone https://github.com/shiyu-coder/Kronos to external/Kronos.")
    sys.path.insert(0, str(repo.resolve()))
    from model import Kronos, KronosPredictor, KronosTokenizer

    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-2k")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-mini")
    return KronosPredictor(model, tokenizer, device=device, max_context=max_context)


def predict_next_bars(
    predictor,
    bars: pd.DataFrame,
    pred_len: int = 5,
    lookback: int = 128,
) -> pd.DataFrame:
    """Predict the next bars from a DataFrame with timestamp/open/high/low/close/volume."""

    df = bars.copy().reset_index()
    if "timestamp" not in df.columns:
        df = df.rename(columns={df.columns[0]: "timestamp"})
    if len(df) < lookback + pred_len:
        raise ValueError(f"Need at least lookback + pred_len rows, got {len(df)}.")
    hist = df.iloc[-lookback - pred_len : -pred_len]
    future = df.iloc[-pred_len:]
    x_df = hist[["open", "high", "low", "close", "volume"]].reset_index(drop=True)
    x_ts = pd.Series(pd.to_datetime(hist["timestamp"]).reset_index(drop=True))
    y_ts = pd.Series(pd.to_datetime(future["timestamp"]).reset_index(drop=True))
    return predictor.predict(x_df, x_ts, y_ts, pred_len=pred_len, T=1.0, top_p=0.9, sample_count=1, verbose=False)

