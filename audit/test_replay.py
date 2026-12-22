import pandas as pd
import pytest

from audit.replay import replay


def bars():
    x = pd.DataFrame({
        "open": [100, 100, 102, 101], "high": [101, 104, 103, 102],
        "low": [99, 99, 100, 100], "close": [100, 103, 101, 101],
        "base_dir": [1, 0, 0, 0], "v_dir": [1, 1, 1, 1],
        "v_long_stop": [98, 101, 101, 101], "v_short_stop": [105]*4,
    }, index=pd.date_range("2026-05-11 09:30", periods=4, freq="3min", tz="America/New_York"))
    x["session"] = x.index.strftime("%Y-%m-%d")
    return x


def test_stop_changes_only_after_bar():
    x = bars()
    t, _, _ = replay(x, "v", "lag")
    assert t.exit_time.tolist() == [x.index[2]]
    assert t.pnl.iloc[0] == pytest.approx(29.30)


@pytest.mark.parametrize("side, opening", [(1, 96), (-1, 107)])
def test_adverse_gap(side, opening):
    x = bars()
    x["base_dir"] *= side
    x["v_dir"] *= side
    x.loc[x.index[2], ["open", "high", "low", "close"]] = [opening, opening+1, opening-1, opening]
    t, _, _ = replay(x, "v", "lag")
    assert t.exit.tolist() == [opening]


def test_flat_at_boundary_and_no_stale_entry():
    x = bars()
    x.loc[x.index[2]:, "session"] = "next"
    x.loc[x.index[1], "base_dir"] = 1
    t, _, _ = replay(x, "v", "day")
    assert t.exit_time.tolist() == [x.index[1]]
    assert t.exit.tolist() == [103]


def test_reversal_and_end_mark():
    x = bars()
    x.loc[x.index[1], ["base_dir", "v_dir"]] = -1
    t, equity, _ = replay(x, "v", "reverse")
    assert t.reason.tolist() == ["reverse", "end"]
    assert t.exit_time.iloc[0] == t.entry_time.iloc[1]
    assert equity.iloc[-1] == pytest.approx(60+29-1.4)
