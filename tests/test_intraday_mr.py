"""Unit tests for zero-lookahead intraday TWAP mean-reversion."""

from __future__ import annotations

from datetime import date, time

import numpy as np
import pandas as pd
import pytest

from src.intraday_mr import MrConfig, compute_session_twap_features, run_mr_backtest


def _session_times(day: date) -> pd.DatetimeIndex:
    start = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=9, minute=15, tz="Asia/Kolkata")
    end = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=15, minute=25, tz="Asia/Kolkata")
    return pd.date_range(start, end, freq="5min")


def _flat_day(day: date, base: float = 22_000.0) -> pd.DataFrame:
    stamps = _session_times(day)
    n = len(stamps)
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [base] * n,
            "high": [base + 2.0] * n,
            "low": [base - 2.0] * n,
            "close": [base] * n,
            "volume": [0.0] * n,  # Kite spot 5m has zero volume
        }
    )


def _set_bar(df: pd.DataFrame, hhmm: str, open_: float, high: float, low: float, close: float) -> None:
    hour, minute = map(int, hhmm.split(":"))
    mask = (df["timestamp"].dt.hour == hour) & (df["timestamp"].dt.minute == minute)
    assert mask.any(), f"missing bar {hhmm}"
    idx = df.index[mask][0]
    df.loc[idx, ["open", "high", "low", "close"]] = [open_, high, low, close]


def _narrow_or(df: pd.DataFrame, base: float = 22_000.0) -> None:
    # Calm OR (~0.09%) so max_or_pct=0.008 passes.
    for hhmm in ("09:15", "09:20", "09:25", "09:30", "09:35", "09:40"):
        _set_bar(df, hhmm, base, base + 10.0, base - 10.0, base)


def _cfg(**overrides) -> MrConfig:
    base = dict(
        entry_z=2.0,
        stop_std=1.5,
        max_or_pct=0.008,
        start_time="10:15",
        last_entry="13:45",
        lot_size=65,
        capital=1_500_000.0,
        risk_per_trade=0.01,
        max_leverage=2.0,
        slippage_ticks=0,
        brokerage_per_order=0.0,
        min_bars_per_day=60,
        min_twap_bars=6,
    )
    base.update(overrides)
    return MrConfig(**base)


def test_twap_zscore_zero_lookahead_uses_bars_through_i_only() -> None:
    day = date(2024, 7, 1)
    df = _flat_day(day, base=100.0)
    # Ramp typical prices so expanding stats change through the morning.
    for i, ts in enumerate(df["timestamp"]):
        t = ts.time()
        if t <= time(10, 10):
            px = 100.0 + i
            _set_bar(df, f"{t.hour:02d}:{t.minute:02d}", px, px + 1, px - 1, px)

    feat = compute_session_twap_features(df)
    i = feat.index[(feat["timestamp"].dt.hour == 10) & (feat["timestamp"].dt.minute == 10)][0]
    # Mutate a FUTURE bar; z at i must be unchanged.
    z_before = float(feat.at[i, "z_score"])
    twap_before = float(feat.at[i, "twap"])
    fut = feat.index[(feat["timestamp"].dt.hour == 11) & (feat["timestamp"].dt.minute == 0)][0]
    df2 = df.copy()
    _set_bar(df2, "11:00", 9_999.0, 10_000.0, 9_998.0, 9_999.0)
    feat2 = compute_session_twap_features(df2)
    assert float(feat2.at[i, "z_score"]) == pytest.approx(z_before)
    assert float(feat2.at[i, "twap"]) == pytest.approx(twap_before)
    # Sanity: z is finite by mid-morning.
    assert np.isfinite(z_before)


def test_signal_executes_at_next_open_not_signal_close() -> None:
    day = date(2024, 7, 2)
    df = _flat_day(day, base=22_000.0)
    _narrow_or(df)

    # Build enough dispersion so z can exceed 2.0, then spike close at 10:15.
    for ts in df["timestamp"]:
        t = ts.time()
        if time(9, 45) <= t <= time(10, 10):
            # mild oscillation around 22000
            delta = 5.0 if (t.minute // 5) % 2 == 0 else -5.0
            _set_bar(df, f"{t.hour:02d}:{t.minute:02d}", 22_000 + delta, 22_005 + delta, 21_995 + delta, 22_000 + delta)

    # Extreme upside close at 10:15 for short fade; next open deliberately different.
    _set_bar(df, "10:15", 22_050.0, 22_200.0, 22_040.0, 22_180.0)
    _set_bar(df, "10:20", 22_100.0, 22_110.0, 22_090.0, 22_095.0)  # entry open for short
    # Revert to TWAP quickly without hitting a far stop.
    for ts in df["timestamp"]:
        t = ts.time()
        if time(10, 25) <= t < time(15, 15):
            _set_bar(df, f"{t.hour:02d}:{t.minute:02d}", 22_000.0, 22_010.0, 21_980.0, 22_000.0)
    _set_bar(df, "15:15", 22_000.0, 22_005.0, 21_995.0, 22_000.0)

    # Confirm z at 10:15 is extended before running.
    feat = compute_session_twap_features(df)
    i = feat.index[(feat["timestamp"].dt.hour == 10) & (feat["timestamp"].dt.minute == 15)][0]
    assert float(feat.at[i, "z_score"]) >= 2.0

    result = run_mr_backtest(df, cfg=_cfg(entry_z=2.0, stop_std=10.0, max_or_pct=0.01))
    trades = result["trades"]
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["side"] == "short"
    assert trade["entry_fill"] == pytest.approx(22_100.0)
    assert trade["entry_fill"] != pytest.approx(22_180.0)
    assert pd.Timestamp(trade["entry_ts"]).time() == time(10, 20)


def test_stop_wins_when_same_bar_hits_stop_and_target() -> None:
    day = date(2024, 7, 3)
    df = _flat_day(day, base=22_000.0)
    _narrow_or(df)
    for ts in df["timestamp"]:
        t = ts.time()
        if time(9, 45) <= t <= time(10, 10):
            delta = 5.0 if (t.minute // 5) % 2 == 0 else -5.0
            _set_bar(df, f"{t.hour:02d}:{t.minute:02d}", 22_000 + delta, 22_005 + delta, 21_995 + delta, 22_000 + delta)

    _set_bar(df, "10:15", 22_050.0, 22_200.0, 22_040.0, 22_180.0)  # short signal
    _set_bar(df, "10:20", 22_100.0, 22_110.0, 22_090.0, 22_100.0)  # entry
    # Next bar: high tags stop AND low tags TWAP (~22000) — stop must win.
    feat = compute_session_twap_features(df)
    i = feat.index[(feat["timestamp"].dt.hour == 10) & (feat["timestamp"].dt.minute == 15)][0]
    std_i = float(feat.at[i, "twap_std"])
    # With stop_std=1.5, stop ≈ 22100 + 1.5*std
    stop_approx = 22_100.0 + 1.5 * std_i
    _set_bar(df, "10:25", 22_100.0, stop_approx + 5.0, 21_990.0, 22_000.0)

    result = run_mr_backtest(df, cfg=_cfg(entry_z=2.0, stop_std=1.5, max_or_pct=0.01))
    trades = result["trades"]
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "stop"
    assert trades.iloc[0]["exit_fill"] == pytest.approx(trades.iloc[0]["stop_price"])


def test_hard_eod_flatten_and_max_one_trade_per_day() -> None:
    day = date(2024, 7, 4)
    df = _flat_day(day, base=22_000.0)
    _narrow_or(df)
    for ts in df["timestamp"]:
        t = ts.time()
        if time(9, 45) <= t <= time(10, 10):
            delta = 5.0 if (t.minute // 5) % 2 == 0 else -5.0
            _set_bar(df, f"{t.hour:02d}:{t.minute:02d}", 22_000 + delta, 22_005 + delta, 21_995 + delta, 22_000 + delta)

    _set_bar(df, "10:15", 22_050.0, 22_200.0, 22_040.0, 22_180.0)
    _set_bar(df, "10:20", 22_100.0, 22_110.0, 22_090.0, 22_100.0)
    # Hold short above TWAP (~22k) until EOD; wide stop so only 15:15 can exit.
    for ts in df["timestamp"]:
        t = ts.time()
        if time(10, 25) <= t < time(15, 15):
            _set_bar(df, f"{t.hour:02d}:{t.minute:02d}", 22_150.0, 22_160.0, 22_140.0, 22_150.0)
    _set_bar(df, "15:15", 22_140.0, 22_145.0, 22_135.0, 22_138.0)

    result = run_mr_backtest(df, cfg=_cfg(entry_z=2.0, stop_std=20.0, max_or_pct=0.01))
    trades = result["trades"]
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "eod"
    assert pd.Timestamp(trades.iloc[0]["exit_ts"]).time() == time(15, 15)
    assert trades.iloc[0]["exit_fill"] == pytest.approx(22_138.0)

    # Same session already traded — a second late spike must not open another trade.
    day2 = date(2024, 7, 8)
    df2 = _flat_day(day2, base=22_000.0)
    _narrow_or(df2)
    for ts in df2["timestamp"]:
        t = ts.time()
        if time(9, 45) <= t <= time(10, 10):
            delta = 5.0 if (t.minute // 5) % 2 == 0 else -5.0
            _set_bar(df2, f"{t.hour:02d}:{t.minute:02d}", 22_000 + delta, 22_005 + delta, 21_995 + delta, 22_000 + delta)
    _set_bar(df2, "10:15", 22_050.0, 22_200.0, 22_040.0, 22_180.0)
    _set_bar(df2, "10:20", 22_100.0, 22_110.0, 22_090.0, 22_100.0)
    _set_bar(df2, "10:25", 22_000.0, 22_010.0, 21_980.0, 22_000.0)  # target hit, trade closes
    _set_bar(df2, "11:00", 22_050.0, 22_250.0, 22_040.0, 22_240.0)  # second signal candidate
    _set_bar(df2, "11:05", 22_200.0, 22_210.0, 22_190.0, 22_200.0)
    _set_bar(df2, "15:15", 22_000.0, 22_005.0, 21_995.0, 22_000.0)
    result2 = run_mr_backtest(df2, cfg=_cfg(entry_z=2.0, stop_std=20.0, max_or_pct=0.01))
    assert len(result2["trades"]) == 1


def test_or_filter_skips_wide_opening_range_days() -> None:
    day = date(2024, 7, 5)
    df = _flat_day(day, base=22_000.0)
    # Wide OR (~2.3%) > max_or_pct 0.008
    for hhmm in ("09:15", "09:20", "09:25", "09:30", "09:35", "09:40"):
        _set_bar(df, hhmm, 22_000.0, 22_500.0, 21_500.0, 22_000.0)
    _set_bar(df, "10:15", 22_050.0, 22_400.0, 22_040.0, 22_350.0)
    _set_bar(df, "10:20", 22_300.0, 22_310.0, 22_290.0, 22_300.0)

    result = run_mr_backtest(df, cfg=_cfg(entry_z=1.0, max_or_pct=0.008))
    assert len(result["trades"]) == 0
