"""Render the daily P&L audit figure from replay output."""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import StrMethodFormatter


def main():
    out = Path(__file__).parent
    df = pd.read_csv(out / "daily.csv", parse_dates=["date"])
    df = df.loc[df.scenario == "calendar"].reset_index(drop=True)
    if "Microsoft YaHei" in font_manager.get_font_names():
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams.update({"axes.unicode_minus": False, "text.color": "#162735",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": "#496174", "ytick.color": "#496174"})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 6.3), gridspec_kw={"height_ratios": [1.4, 1]})
    fig.subplots_adjust(top=.81, left=.08, right=.97, bottom=.10, hspace=.42)
    fig.text(.025, .925, "TSLA   /   KAMA 日内复算", size=18, weight="bold")
    fig.text(.025, .866, "常规时段  |  3 分钟线  |  每次往返成本 0.70 美元  |  每段独立起算", size=11)
    colors = ["#087a72", "#386cb0", "#8840a4"]
    for color, (window, sub) in zip(colors, df.groupby("window", sort=False)):
        x = sub.index
        top.plot([x[0]-1, *x], [0, *sub.net.cumsum()], color=color, lw=2)
        top.text(x[0]+2, 880, f"{len(sub)} 个交易日   {sub.net.sum():+.2f} 美元", color=color, weight="bold")
        if x[0] > 0:
            top.axvline(x[0]-1, color="#c3cfda", lw=.8)
    top.set_ylim(-200, 970)
    top.set_title("各段累计净收益（美元）", loc="left", fontsize=11)
    sub = sub.reset_index(drop=True)
    bottom.set_title("最后 64 个交易日的单日盈亏（美元）", loc="left", fontsize=11)
    bottom.bar(sub.index, sub.net, color=["#087a72" if x >= 0 else "#c15337" for x in sub.net])
    best = sub.net.idxmax()
    bottom.annotate(f"5 月 11 日   +{sub.net.max():.2f}", (best, sub.net.max()),
                    xytext=(best-15, 116), arrowprops=dict(arrowstyle="->", color="#496174"))
    for ax, table, step in [(top, df, 22), (bottom, sub, 8)]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4ebf0")
        ax.axhline(0, color="#8295a5", lw=.9)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xlim(-1, len(table))
        labels = list(range(0, len(table)-step//2, step)) + [len(table)-1]
        ax.set_xticks(labels, table.date.iloc[labels].dt.strftime("%m/%d"))
        ax.tick_params(length=0, pad=6)
    fig.savefig(out / "kama.png", dpi=140)


if __name__ == "__main__":
    main()
