"""Unit tests for zero-lookahead intraday Opening Range Breakout."""

from __future__ import annotations

from datetime import date, time

import pandas as pd
import pytest

from src.intraday_orb import OrbConfig, run_orb_backtest


def _session_times(day: date) -> pd.DatetimeIndex:
    start = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=9, minute=15, tz="Asia/Kolkata")
    end = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=15, minute=25, tz="Asia/Kolkata")
    return pd.date_range(start, end, freq="5min")


def _flat_day(day: date, base: float = 22_000.0, noise: float = 1.0) -> pd.DataFrame:
    stamps = _session_times(day)
    n = len(stamps)
    closes = [base + ((i % 3) - 1) * noise for i in range(n)]
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "open": closes,
            "high": [c + 2.0 for c in closes],
            "low": [c - 2.0 for c in closes],
            "close": closes,
            "volume": [1_000.0] * n,
        }
    )


def _set_bar(df: pd.DataFrame, hhmm: str, open_: float, high: float, low: float, close: float) -> None:
    hour, minute = map(int, hhmm.split(":"))
    mask = (df["timestamp"].dt.hour == hour) & (df["timestamp"].dt.minute == minute)
    assert mask.any(), f"missing bar {hhmm}"
    idx = df.index[mask][0]
    df.loc[idx, ["open", "high", "low", "close"]] = [open_, high, low, close]


def _cfg(**overrides) -> OrbConfig:
    base = dict(
        or_minutes=30,
        min_or_pct=0.0001,
        max_or_pct=0.05,
        last_entry="13:30",
        stop_mult=0.75,
        target_mult=2.0,
        allow_short=True,
        lot_size=65,
        capital=1_500_000.0,
        risk_per_trade=0.01,
        max_leverage=2.0,
        slippage_ticks=0,  # isolate fill logic in unit tests
        min_bars_per_day=60,
        brokerage_per_order=0.0,
    )
    base.update(overrides)
    # Zero statutory fees for pure path tests unless overridden.
    return OrbConfig(**base)


def test_zero_lookahead_entry_at_next_open_not_signal_close() -> None:
    day = date(2024, 6, 3)  # Monday
    df = _flat_day(day, base=22_000.0)
    # Tight OR: 09:15–09:40 around 22000 ± 10 → width 20
    for hhmm in ("09:15", "09:20", "09:25", "09:30", "09:35", "09:40"):
        _set_bar(df, hhmm, 22_000.0, 22_010.0, 21_990.0, 22_000.0)

    # Signal bar 09:45 closes above OR high; next open is deliberately different.
    _set_bar(df, "09:45", 22_005.0, 22_040.0, 22_000.0, 22_030.0)  # close > 22010
    _set_bar(df, "09:50", 22_050.0, 22_060.0, 22_045.0, 22_055.0)  # entry open
    # Hold through EOD without stop/target (target far / stop below)
    _set_bar(df, "15:15", 22_080.0, 22_090.0, 22_070.0, 22_085.0)

    result = run_orb_backtest(
        df,
        cfg=_cfg(
            target_mult=0.0,
            # Widen stop so EOD exit wins; stop_mult large keeps stop near OR low.
            stop_mult=5.0,
            segment="index_futures",
        ),
    )
    trades = result["trades"]
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["side"] == "long"
    assert trade["entry_fill"] == pytest.approx(22_050.0)
    assert trade["entry_fill"] != pytest.approx(22_030.0)  # not signal close
    assert pd.Timestamp(trade["entry_ts"]).time() == time(9, 50)


def test_intrabar_stop_triggers_before_eod_and_caps_loss() -> None:
    day = date(2024, 6, 4)
    df = _flat_day(day, base=22_000.0)
    for hhmm in ("09:15", "09:20", "09:25", "09:30", "09:35", "09:40"):
        _set_bar(df, hhmm, 22_000.0, 22_010.0, 21_990.0, 22_000.0)

    _set_bar(df, "09:45", 22_005.0, 22_040.0, 22_000.0, 22_030.0)  # breakout close
    _set_bar(df, "09:50", 22_020.0, 22_025.0, 22_015.0, 22_022.0)  # entry
    # Stop for long: max(or_low=21990, entry - 0.75*20 = 22020-15=22005) = 22005
    # Next bar tags the stop via low.
    _set_bar(df, "09:55", 22_018.0, 22_020.0, 21_995.0, 22_000.0)
    _set_bar(df, "15:15", 21_500.0, 21_510.0, 21_400.0, 21_450.0)  # would be disaster if held

    result = run_orb_backtest(df, cfg=_cfg(target_mult=0.0, stop_mult=0.75))
    trades = result["trades"]
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["exit_reason"] == "stop"
    assert trade["exit_fill"] == pytest.approx(trade["stop_price"])
    assert pd.Timestamp(trade["exit_ts"]).time() == time(9, 55)
    # Loss roughly 1R, not the 15:15 blowout.
    assert trade["pnl_inr"] < 0
    points_lost = trade["entry_fill"] - trade["exit_fill"]
    assert points_lost < 50  # far smaller than 22020-21450


def test_hard_eod_flatten_at_1515_zero_overnight() -> None:
    day = date(2024, 6, 5)
    df = _flat_day(day, base=22_000.0)
    for hhmm in ("09:15", "09:20", "09:25", "09:30", "09:35", "09:40"):
        _set_bar(df, hhmm, 22_000.0, 22_010.0, 21_990.0, 22_000.0)

    _set_bar(df, "09:45", 22_005.0, 22_040.0, 22_000.0, 22_030.0)
    _set_bar(df, "09:50", 22_020.0, 22_030.0, 22_015.0, 22_025.0)
    # Keep price between stop and target all day; force EOD.
    for ts in df["timestamp"]:
        t = ts.time()
        if t <= time(9, 50) or t == time(15, 15):
            continue
        if t > time(15, 15):
            continue
        _set_bar(df, f"{t.hour:02d}:{t.minute:02d}", 22_040.0, 22_050.0, 22_030.0, 22_045.0)
    _set_bar(df, "15:15", 22_060.0, 22_070.0, 22_050.0, 22_065.0)
    _set_bar(df, "15:20", 21_000.0, 21_010.0, 20_900.0, 20_950.0)  # after flatten — ignored
    _set_bar(df, "15:25", 20_900.0, 20_910.0, 20_800.0, 20_850.0)

    result = run_orb_backtest(df, cfg=_cfg(target_mult=0.0, stop_mult=5.0))
    trades = result["trades"]
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["exit_reason"] == "eod"
    assert pd.Timestamp(trade["exit_ts"]).time() == time(15, 15)
    assert trade["exit_fill"] == pytest.approx(22_065.0)


def test_max_one_trade_per_day() -> None:
    day = date(2024, 6, 6)
    df = _flat_day(day, base=22_000.0)
    for hhmm in ("09:15", "09:20", "09:25", "09:30", "09:35", "09:40"):
        _set_bar(df, hhmm, 22_000.0, 22_010.0, 21_990.0, 22_000.0)

    # First breakout long → stop out quickly, then another breakout later same day.
    _set_bar(df, "09:45", 22_005.0, 22_040.0, 22_000.0, 22_030.0)
    _set_bar(df, "09:50", 22_020.0, 22_025.0, 22_015.0, 22_022.0)
    _set_bar(df, "09:55", 22_018.0, 22_020.0, 21_995.0, 22_000.0)  # stop
    # Second signal attempt mid-day
    _set_bar(df, "11:00", 22_005.0, 22_050.0, 22_000.0, 22_040.0)
    _set_bar(df, "11:05", 22_045.0, 22_060.0, 22_040.0, 22_055.0)
    _set_bar(df, "15:15", 22_080.0, 22_090.0, 22_070.0, 22_085.0)

    result = run_orb_backtest(df, cfg=_cfg(target_mult=0.0, stop_mult=0.75))
    trades = result["trades"]
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "stop"


def test_or_pct_filter_skips_wide_opening_range() -> None:
    day = date(2024, 6, 7)
    df = _flat_day(day, base=22_000.0)
    # Huge OR (~2%) should be filtered by max_or_pct=0.012
    for hhmm in ("09:15", "09:20", "09:25", "09:30", "09:35", "09:40"):
        _set_bar(df, hhmm, 22_000.0, 22_500.0, 21_500.0, 22_000.0)
    _set_bar(df, "09:45", 22_600.0, 22_700.0, 22_550.0, 22_650.0)
    _set_bar(df, "09:50", 22_660.0, 22_700.0, 22_650.0, 22_680.0)

    result = run_orb_backtest(
        df,
        cfg=_cfg(min_or_pct=0.002, max_or_pct=0.012, target_mult=0.0),
    )
    assert len(result["trades"]) == 0


def test_short_breakout_and_target() -> None:
    day = date(2024, 6, 10)
    df = _flat_day(day, base=22_000.0)
    for hhmm in ("09:15", "09:20", "09:25", "09:30", "09:35", "09:40"):
        _set_bar(df, hhmm, 22_000.0, 22_010.0, 21_990.0, 22_000.0)

    _set_bar(df, "09:45", 21_995.0, 22_000.0, 21_970.0, 21_980.0)  # close < or_low
    _set_bar(df, "09:50", 21_985.0, 21_990.0, 21_980.0, 21_982.0)  # short entry
    # Keep 09:55 below short stop (~22000) so target can fire on 10:00.
    _set_bar(df, "09:55", 21_970.0, 21_980.0, 21_960.0, 21_965.0)
    # Target = entry - 2.0 * width = 21985 - 40 = 21945
    _set_bar(df, "10:00", 21_970.0, 21_975.0, 21_940.0, 21_945.0)

    result = run_orb_backtest(df, cfg=_cfg(target_mult=2.0, stop_mult=0.75, allow_short=True))
    trades = result["trades"]
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["side"] == "short"
    assert trade["exit_reason"] == "target"
    assert trade["pnl_inr"] > 0
