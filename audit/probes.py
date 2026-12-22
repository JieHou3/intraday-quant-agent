"""Offline evidence collection. No import or startup of the trading application."""
import ast
import asyncio
import datetime
import re
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pandas as pd

from quant_research.data import filter_market_hours, load_symbol_csv, resample_ohlcv
from quant_research.features import add_price_action_features


async def order_probe():
    # Isolate two unmodified methods. No IB library, gateway, account or network.
    code = next(Path("IB_transc").glob("Quant-trding-*.py")).read_text(encoding="utf-8-sig")
    tree = ast.parse(code)
    env = dict(datetime=datetime, time=time, pytz=NS(timezone=lambda _: datetime.timezone.utc),
               logger=Mock(), Order=NS, OrderStatus=NS(Filled="Filled"),
               asyncio=NS(sleep=AsyncMock()))
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"STOCK_SYMBOL", "TARGET_TIMEZONE", "ORDER_AMOUNT_USD",
                                      "RTH_MIDPRICE_ATTEMPTS", "RTH_MIDPRICE_WAIT_SEC",
                                      "COMMISSION_PER_ORDER", "MAX_UNREALIZED_LOSS_PCT",
                                      "MAX_REALIZED_LOSS_PCT", "MAX_ACCOUNT_DRAWDOWN_PCT"}:
                env[node.targets[0].id] = ast.literal_eval(node.value)
    methods = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name in ("place_order", "check_risk_limits")]
    assert len(methods) == 2
    exec(compile(ast.Module(body=methods, type_ignores=[]), "<offline>", "exec"), env)
    fills, requests = [], []

    async def partial_then_full(order, *_):
        requests.append(order.totalQuantity)
        complete = len(requests) > 1
        fills.append(order.totalQuantity if complete else 3)
        status = NS(status="Filled" if complete else "Submitted", filled=fills[-1],
                    avgFillPrice=400, remaining=order.totalQuantity-fills[-1])
        return NS(order=NS(orderId=len(requests), permId=len(requests), action="BUY"),
                  isDone=lambda: complete, orderStatus=status)

    bot = NS(is_connected=True, positions={}, is_rth=lambda _: True, ib=NS(cancelOrder=Mock()),
             _try_lmt_order=partial_then_full, _log_trade_to_record=Mock(), console=Mock(),
             open_orders={}, bars=pd.DataFrame(), drawdown_stop_triggered=False,
             initial_account_value=3000, current_account_value=2925,
             account_summary={"UnrealizedPnL": -75.0})
    result = await env["place_order"](bot, "BUY", 7, "offline")
    assert result is not None and bot.ib.cancelOrder.call_count == 1
    print("Order target=7 requested=", requests, "filled=", fills, "total=", sum(fills),
          "logged=", bot._log_trade_to_record.call_args.kwargs["quantity"])
    bot.positions["TSLA"] = {"size": 7}
    for summary in ({"UnrealizedPnL": -75.0}, {}, {"UnrealizedPnL": -151.0}):
        bot.last_risk_check_time = 0
        bot.account_summary = summary
        print("risk", summary, "triggered", env["check_risk_limits"](bot))


def inventory():
    night = Path("quant_research/results/night_run")
    cols = pd.read_csv(night / "marathon_extended/SPY/marathon_results.csv", nrows=0).columns
    for path in sorted(night.glob("marathon_extended/*/*.csv")):
        df = pd.read_csv(path, header=None, names=cols).apply(pd.to_numeric, errors="coerce")
        df = df.dropna(subset=["test_profit_factor"])
        print(path.parent.name, len(df), df.test_profit_factor.max(), df.test_net_pnl.max())
    gpu = pd.read_csv(night / "kronos_filter_base_extended/kronos_signal_rows.csv")
    sizes = re.findall(r"batch \d+, size=(\d+)", (night / "gpu.out.log").read_text())
    print("batches, inputs, saved", len(sizes), sum(map(int, sizes)), gpu.groupby("symbol").size().to_dict())
    for path in sorted(Path("data/sip_3y").glob("*.csv")):
        b = pd.read_csv(path)
        bad = (b.high < b[["open", "low", "close"]].max(axis=1)) | (b.low > b[["open", "close"]].min(axis=1))
        print(path.stem, len(b), b.timestamp.iloc[0], b.timestamp.iloc[-1],
              b.timestamp.duplicated().sum(), b.isna().any(axis=1).sum(), bad.sum())
    raw = load_symbol_csv("data/sip_3y", "TSLA")
    bars = filter_market_hours(raw, "extended").loc["2026-02-22":"2026-05-22"]
    x = add_price_action_features(resample_ohlcv(bars))
    print("bars", len(x), "valid", x[["prev_day_high", "prev_day_low", "prev_day_close",
                                      "premarket_low", "premarket_high"]].count().to_dict())
    print("OR equals running highs/lows", (x.opening_range_high == x.session_high_so_far).sum(),
          (x.opening_range_low == x.session_low_so_far).sum())
    print("RTH open equals session open", (x.rth_open == x.session_open).sum())
    print(x.filter(regex="sweep|opening_drive|above_opening|below_opening").sum())


if __name__ == "__main__":
    asyncio.run(order_probe())
    inventory()
