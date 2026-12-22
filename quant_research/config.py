from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


DEFAULT_SYMBOLS = ("SPY", "QQQ", "NVDA", "TSLA")


@dataclass(frozen=True)
class CostModel:
    """Simple conservative cost model for bar-based intraday tests."""

    commission_per_order: float = 0.35
    slippage_bps: float = 0.0


@dataclass(frozen=True)
class BacktestConfig:
    bar_size: str = "3min"
    initial_cash: float = 25_000.0
    notional_cap: float = 3_000.0
    risk_per_trade: float = 50.0
    max_risk_pct_of_notional: float = 0.02
    min_reward_r: float = 1.0
    max_trades_per_day: Optional[int] = None
    max_symbol_trades_per_day: Optional[int] = None
    max_strategy_trades_per_day: Optional[int] = None
    max_daily_loss: Optional[float] = None
    max_consecutive_losses: Optional[int] = None
    max_hold_bars: int = 20
    rth_start: str = "09:30"
    rth_end: str = "16:00"
    cost: CostModel = CostModel()
