from __future__ import annotations

import numpy as np
import pandas as pd


def summarize_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    rows = []
    groups = [("ALL", trades)]
    groups.extend((str(k), v) for k, v in trades.groupby("strategy"))
    groups.extend((str(k), v) for k, v in trades.groupby("symbol"))
    for name, df in groups:
        wins = df[df["pnl"] > 0]
        losses = df[df["pnl"] < 0]
        gross_profit = wins["pnl"].sum()
        gross_loss = abs(losses["pnl"].sum())
        equity = df.sort_values("exit_time")["pnl"].cumsum()
        peak = equity.cummax()
        drawdown = equity - peak
        rows.append(
            {
                "bucket": name,
                "trades": len(df),
                "win_rate": len(wins) / len(df),
                "net_pnl": df["pnl"].sum(),
                "avg_pnl": df["pnl"].mean(),
                "expectancy_r": df["r_multiple"].mean(),
                "profit_factor": gross_profit / gross_loss if gross_loss else np.inf,
                "max_drawdown": drawdown.min(),
                "avg_win": wins["pnl"].mean() if len(wins) else 0.0,
                "avg_loss": losses["pnl"].mean() if len(losses) else 0.0,
                "avg_mfe_r": df["mfe_r"].mean() if "mfe_r" in df else np.nan,
                "avg_mae_r": df["mae_r"].mean() if "mae_r" in df else np.nan,
            }
        )
    return pd.DataFrame(rows)


def summarize_daily(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    df = trades.copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True, errors="coerce")
    df["date"] = df["entry_time"].dt.tz_convert("America/New_York").dt.date.astype(str)
    daily = df.groupby("date").agg(
        trades=("pnl", "size"),
        pnl=("pnl", "sum"),
        win_rate=("pnl", lambda x: (x > 0).mean()),
    )
    equity = daily["pnl"].cumsum()
    drawdown = equity - equity.cummax()
    return pd.DataFrame(
        [
            {
                "active_days": len(daily),
                "positive_days": int((daily["pnl"] > 0).sum()),
                "positive_day_rate": (daily["pnl"] > 0).mean(),
                "net_pnl": daily["pnl"].sum(),
                "avg_daily_pnl": daily["pnl"].mean(),
                "median_daily_pnl": daily["pnl"].median(),
                "best_day": daily["pnl"].max(),
                "worst_day": daily["pnl"].min(),
                "max_daily_drawdown": drawdown.min(),
            }
        ]
    )
