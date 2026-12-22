from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant_research.data import filter_market_hours, load_symbol_csv, resample_ohlcv
from run_seed_model_research import ET, add_features, backtest_variant, build_windows, date_mask, summarize


def color_bars(values: pd.Series, up: str = "#19b394", down: str = "#e05260") -> list[str]:
    return [up if value >= 0 else down for value in values]


def trade_segments(trades: pd.DataFrame, winners: bool) -> tuple[list, list]:
    xs: list = []
    ys: list = []
    selected = trades[trades["pnl"].gt(0) if winners else trades["pnl"].le(0)]
    for trade in selected.itertuples(index=False):
        xs.extend([trade.entry_time, trade.exit_time, None])
        ys.extend([trade.entry_price, trade.exit_price, None])
    return xs, ys


def enrich_trade_times(trades: pd.DataFrame) -> pd.DataFrame:
    out = trades.copy()
    if out.empty:
        return out
    out["entry_time"] = pd.to_datetime(out["entry_time"], utc=True).dt.tz_convert(ET)
    out["exit_time"] = pd.to_datetime(out["exit_time"], utc=True).dt.tz_convert(ET)
    out = out.sort_values("exit_time").reset_index(drop=True)
    out["equity"] = out["pnl"].cumsum()
    out["drawdown"] = out["equity"] - out["equity"].cummax()
    return out


AUTO_Y_POST_SCRIPT = r"""
(function() {
  const gd = document.getElementById('{plot_id}');
  if (!gd) return;

  function asTime(value) {
    const t = new Date(value).getTime();
    return Number.isFinite(t) ? t : null;
  }

  function rangeKey(axisId) {
    if (!axisId || axisId === 'y') return 'yaxis.range';
    return 'yaxis' + axisId.slice(1) + '.range';
  }

  function addValue(bucket, value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return;
    bucket.min = Math.min(bucket.min, number);
    bucket.max = Math.max(bucket.max, number);
  }

  function updateAutoY(x0, x1) {
    const start = asTime(x0);
    const end = asTime(x1);
    if (start === null || end === null) return;
    const lo = Math.min(start, end);
    const hi = Math.max(start, end);
    const buckets = {};

    (gd.data || []).forEach(function(trace) {
      const axisId = trace.yaxis || 'y';
      if (!buckets[axisId]) buckets[axisId] = {min: Infinity, max: -Infinity};
      const bucket = buckets[axisId];
      const xs = trace.x || [];

      if (trace.type === 'candlestick') {
        const lows = trace.low || [];
        const highs = trace.high || [];
        for (let i = 0; i < xs.length; i++) {
          const t = asTime(xs[i]);
          if (t !== null && t >= lo && t <= hi) {
            addValue(bucket, lows[i]);
            addValue(bucket, highs[i]);
          }
        }
      } else {
        const ys = trace.y || [];
        for (let i = 0; i < xs.length; i++) {
          const t = asTime(xs[i]);
          if (t !== null && t >= lo && t <= hi) addValue(bucket, ys[i]);
        }
      }
    });

    const relayout = {};
    Object.keys(buckets).forEach(function(axisId) {
      const bucket = buckets[axisId];
      if (!Number.isFinite(bucket.min) || !Number.isFinite(bucket.max)) return;
      let pad = (bucket.max - bucket.min) * 0.08;
      if (!Number.isFinite(pad) || pad === 0) pad = Math.max(Math.abs(bucket.max) * 0.03, 1);
      relayout[rangeKey(axisId)] = [bucket.min - pad, bucket.max + pad];
    });
    if (Object.keys(relayout).length > 0) Plotly.relayout(gd, relayout);
  }

  gd.on('plotly_relayout', function(eventData) {
    if (!eventData) return;
    const x0 = eventData['xaxis.range[0]'];
    const x1 = eventData['xaxis.range[1]'];
    const hasManualYRange = Object.keys(eventData).some(function(key) {
      return key.startsWith('yaxis') && key.includes('.range');
    });
    if (x0 !== undefined && x1 !== undefined) {
      if (!hasManualYRange) {
        window.requestAnimationFrame(function() { updateAutoY(x0, x1); });
      }
    } else if (eventData['xaxis.autorange'] && gd._fullLayout && gd._fullLayout.xaxis && gd._fullLayout.xaxis.range) {
      window.requestAnimationFrame(function() {
        updateAutoY(gd._fullLayout.xaxis.range[0], gd._fullLayout.xaxis.range[1]);
      });
    }
  });

  window.requestAnimationFrame(function() {
    if (gd._fullLayout && gd._fullLayout.xaxis && gd._fullLayout.xaxis.range) {
      updateAutoY(gd._fullLayout.xaxis.range[0], gd._fullLayout.xaxis.range[1]);
    }
  });
})();
"""


def add_trade_markers(fig: go.Figure, trades: pd.DataFrame, max_trade_lines: int) -> None:
    if trades.empty:
        return

    long_entries = trades[trades["side"] == "LONG"]
    short_entries = trades[trades["side"] == "SHORT"]
    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] <= 0]

    hover_entry = (
        "Side=%{customdata[0]}<br>"
        "Entry=%{y:.2f}<br>"
        "Shares=%{customdata[1]}<br>"
        "Exit=%{customdata[2]:.2f}<br>"
        "PnL=$%{customdata[3]:.2f}<extra></extra>"
    )
    if not long_entries.empty:
        fig.add_trace(
            go.Scatter(
                x=long_entries["entry_time"],
                y=long_entries["entry_price"],
                mode="markers",
                name="Long Entry",
                marker=dict(symbol="triangle-up", size=13, color="#ffd84d", line=dict(width=2, color="#111111")),
                customdata=long_entries[["side", "shares", "exit_price", "pnl"]],
                hovertemplate=hover_entry,
            ),
            row=1,
            col=1,
        )
    if not short_entries.empty:
        fig.add_trace(
            go.Scatter(
                x=short_entries["entry_time"],
                y=short_entries["entry_price"],
                mode="markers",
                name="Short Entry",
                marker=dict(symbol="triangle-down", size=13, color="#b983ff", line=dict(width=2, color="#111111")),
                customdata=short_entries[["side", "shares", "exit_price", "pnl"]],
                hovertemplate=hover_entry,
            ),
            row=1,
            col=1,
        )

    hover_exit = "Exit=%{y:.2f}<br>PnL=$%{customdata[0]:.2f}<br>Bars=%{customdata[1]}<br>%{customdata[2]}<extra></extra>"
    for label, subset, color, symbol in [
        ("Winning Exit", wins, "#47f2ff", "circle-open"),
        ("Losing Exit", losses, "#ff9f1c", "x-thin-open"),
    ]:
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["exit_time"],
                y=subset["exit_price"],
                mode="markers",
                name=label,
                marker=dict(symbol=symbol, size=11, color=color, line=dict(width=2)),
                customdata=subset[["pnl", "bars_held", "exit_reason"]],
                hovertemplate=hover_exit,
            ),
            row=1,
            col=1,
        )

    lines = trades.tail(max_trade_lines) if max_trade_lines > 0 else trades.iloc[0:0]
    for winners, name, color in [(True, "Winning Trade Path", "rgba(32,208,160,0.35)"), (False, "Losing Trade Path", "rgba(255,105,120,0.32)")]:
        xs, ys = trade_segments(lines, winners=winners)
        if xs:
            fig.add_trace(
                go.Scatter(x=xs, y=ys, mode="lines", name=name, line=dict(width=1, color=color), hoverinfo="skip"),
                row=1,
                col=1,
            )


def build_report(
    features: pd.DataFrame,
    trades: pd.DataFrame,
    symbol: str,
    session: str,
    variant: str,
    mode: str,
    notional: float,
    out_path: Path,
    max_trade_lines: int,
) -> None:
    features = features.copy()
    features.index = features.index.tz_convert(ET)
    trades = enrich_trade_times(trades)
    metrics = summarize(trades, notional)

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.58, 0.12, 0.18, 0.12],
        subplot_titles=("Price & Trades", "Volume", "Equity Curve", "Trade PnL"),
    )

    fig.add_trace(
        go.Candlestick(
            x=features.index,
            open=features["open"],
            high=features["high"],
            low=features["low"],
            close=features["close"],
            name="OHLC",
            increasing_line_color="#14c8a0",
            decreasing_line_color="#e05260",
            increasing_fillcolor="#14c8a0",
            decreasing_fillcolor="#e05260",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=features.index, y=features["rq"], name="RQK", line=dict(color="#00d5ff", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=features.index, y=features["ema"], name="EMA", line=dict(color="#f6c945", width=1.1)), row=1, col=1)

    long_stop = f"{variant}_long_stop"
    short_stop = f"{variant}_short_stop"
    if long_stop in features:
        fig.add_trace(
            go.Scatter(x=features.index, y=features[long_stop], name="Long Stop", line=dict(color="#48df80", width=1, dash="dot")),
            row=1,
            col=1,
        )
    if short_stop in features:
        fig.add_trace(
            go.Scatter(x=features.index, y=features[short_stop], name="Short Stop", line=dict(color="#ff5c7a", width=1, dash="dot")),
            row=1,
            col=1,
        )

    add_trade_markers(fig, trades, max_trade_lines=max_trade_lines)

    fig.add_trace(
        go.Bar(
            x=features.index,
            y=features["volume"],
            name="Volume",
            marker_color=color_bars(features["close"].diff().fillna(0), up="rgba(20,200,160,0.55)", down="rgba(224,82,96,0.55)"),
            hovertemplate="Volume=%{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    if not trades.empty:
        fig.add_trace(
            go.Scatter(
                x=trades["exit_time"],
                y=trades["equity"],
                name="Equity",
                mode="lines+markers",
                line=dict(color="#22f0c8", width=4),
                marker=dict(size=6, color="#22f0c8", line=dict(width=1, color="#071b18")),
                hovertemplate="Equity=$%{y:.2f}<extra></extra>",
            ),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=trades["exit_time"],
                y=trades["drawdown"],
                name="Drawdown",
                mode="lines",
                line=dict(color="#ff6978", width=1),
                fill="tozeroy",
                fillcolor="rgba(255,105,120,0.18)",
                hovertemplate="Drawdown=$%{y:.2f}<extra></extra>",
            ),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=trades["exit_time"],
                y=trades["pnl"],
                name="Trade PnL",
                marker_color=color_bars(trades["pnl"]),
                customdata=trades[["side", "bars_held", "exit_reason"]],
                hovertemplate="PnL=$%{y:.2f}<br>%{customdata[0]}<br>Bars=%{customdata[1]}<br>%{customdata[2]}<extra></extra>",
            ),
            row=4,
            col=1,
        )

    title = (
        f"{symbol} {session.upper()} 3min | {variant} / {mode} | "
        f"Trades {metrics['trades']} | Avg/day {metrics['avg_trades_per_day']:.2f} | "
        f"Return {metrics['return_pct']:.2f}% | PF {metrics['profit_factor']:.3f} | "
        f"Win {metrics['win_rate']:.2%} | Day+ {metrics['positive_day_rate']:.2%} | "
        f"MaxDD ${metrics['max_drawdown']:.2f}"
    )

    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=980,
        hovermode="x unified",
        dragmode="zoom",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=40, t=95, b=50),
        xaxis_rangeslider_visible=False,
        paper_bgcolor="#151719",
        plot_bgcolor="#181b20",
    )
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", showline=True)
    fig.update_yaxes(showspikes=True, spikemode="across", showline=True)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="$", row=3, col=1)
    fig.update_yaxes(title_text="$", row=4, col=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        out_path,
        include_plotlyjs=True,
        full_html=True,
        config={
            "scrollZoom": True,
            "displaylogo": False,
            "responsive": True,
            "modeBarButtonsToAdd": ["drawline", "eraseshape"],
            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
        },
        post_script=AUTO_Y_POST_SCRIPT,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an interactive TradingView-like backtest visualization report.")
    parser.add_argument("--data-dir", default="data/sip_3y")
    parser.add_argument("--symbol", default="TSLA")
    parser.add_argument("--session", default="extended", choices=["rth", "extended", "all"])
    parser.add_argument("--bar-size", default="3min")
    parser.add_argument("--window", default="latest_3m", choices=["train_3m", "valid_3m", "latest_3m", "custom"])
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--variant", default="chandelier_hl")
    parser.add_argument("--mode", default="always_in", choices=["always_in", "flat_on_neutral"])
    parser.add_argument("--atr-period", type=int, default=30)
    parser.add_argument("--mult", type=float, default=1.8)
    parser.add_argument("--rq-lookback", type=int, default=8)
    parser.add_argument("--rq-relative-weight", type=float, default=8.0)
    parser.add_argument("--rq-start-bar", type=int, default=25)
    parser.add_argument("--ema-period", type=int, default=24)
    parser.add_argument("--notional", type=float, default=3000.0)
    parser.add_argument("--round-trip-cost", type=float, default=0.70)
    parser.add_argument("--fill-mode", default="next_open", choices=["next_open", "signal_close"])
    parser.add_argument("--max-trade-lines", type=int, default=700)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    raw = load_symbol_csv(args.data_dir, args.symbol)
    bars = resample_ohlcv(filter_market_hours(raw, session=args.session), args.bar_size)
    latest_date = pd.Timestamp(bars.index.tz_convert(ET).date.max())
    windows = dict((name, (start, end)) for name, start, end in build_windows(latest_date))
    if args.window == "custom":
        if not args.start_date or not args.end_date:
            raise ValueError("--start-date and --end-date are required for --window custom")
        start = pd.Timestamp(args.start_date)
        end = pd.Timestamp(args.end_date)
    else:
        start, end = windows[args.window]

    features = add_features(
        bars,
        rq_lookback=args.rq_lookback,
        rq_rel_weight=args.rq_relative_weight,
        rq_start_bar=args.rq_start_bar,
        atr_period=args.atr_period,
        mult=args.mult,
        ema_period=args.ema_period,
    )
    window_features = features.loc[date_mask(features, start, end)]
    trades = backtest_variant(
        window_features,
        symbol=args.symbol,
        variant=args.variant,
        mode=args.mode,
        notional=args.notional,
        round_trip_cost=args.round_trip_cost,
        fill_mode=args.fill_mode,
    )

    default_name = (
        f"{args.symbol}_{args.session}_{args.window}_{args.variant}_{args.mode}_"
        f"atr{args.atr_period}_m{str(args.mult).replace('.', 'p')}.html"
    )
    out_path = Path(args.out) if args.out else Path("quant_research/results/visual_reports") / default_name
    build_report(
        window_features,
        trades,
        symbol=args.symbol,
        session=args.session,
        variant=args.variant,
        mode=args.mode,
        notional=args.notional,
        out_path=out_path,
        max_trade_lines=args.max_trade_lines,
    )
    metrics = summarize(trades, args.notional)
    print(f"window: {start.date().isoformat()} to {end.date().isoformat()}")
    print(f"trades: {metrics['trades']} avg/day: {metrics['avg_trades_per_day']:.2f}")
    print(f"return_pct: {metrics['return_pct']:.2f} profit_factor: {metrics['profit_factor']:.3f} max_dd: {metrics['max_drawdown']:.2f}")
    print(f"wrote: {out_path.resolve()}")


if __name__ == "__main__":
    main()
