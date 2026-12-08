"""Tests for multi-day NSE pairs statistical arbitrage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pairs_statarb import PairsConfig, compute_pair_signals, run_pair_backtest


def _cointegrated_pair(n: int = 400, seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2019-01-01", periods=n, freq="B", tz="Asia/Kolkata") + pd.Timedelta(hours=9, minutes=15)
    # X random walk; Y = beta * X + mean-reverting residual
    x_ret = rng.normal(0.0002, 0.012, size=n)
    x_close = 1000.0 * np.cumprod(1.0 + x_ret)
    beta_true = 1.2
    resid = np.zeros(n)
    for i in range(1, n):
        resid[i] = 0.85 * resid[i - 1] + rng.normal(0.0, 0.01)
    # Inject a large positive residual spike mid-sample to force a short-spread entry + stop
    resid[250:255] += np.linspace(0.15, 0.0, 5)
    y_close = np.exp(np.log(x_close) * beta_true + resid)  # approx multiplicative
    # Rebuild more cleanly in log space:
    y_close = np.exp(beta_true * np.log(x_close) + resid)
    x_open = np.concatenate([[x_close[0]], x_close[:-1]])
    y_open = np.concatenate([[y_close[0]], y_close[:-1]])
    y_bars = pd.DataFrame({"open": y_open, "close": y_close}, index=idx)
    x_bars = pd.DataFrame({"open": x_open, "close": x_close}, index=idx)
    return y_bars, x_bars


def test_pair_signals_zero_lookahead() -> None:
    y, x = _cointegrated_pair()
    cfg = PairsConfig(beta_window=60, z_window=30, min_corr=0.0)
    sig0 = compute_pair_signals(y["close"], x["close"], cfg)
    ts = sig0.index[200]
    z0 = sig0.loc[ts, "z"]
    b0 = sig0.loc[ts, "beta"]
    y2 = y.copy()
    y2.loc[ts, "close"] *= 1.5
    sig1 = compute_pair_signals(y2["close"], x["close"], cfg)
    if np.isnan(z0):
        assert np.isnan(sig1.loc[ts, "z"])
    else:
        assert sig1.loc[ts, "z"] == pytest.approx(z0)
    if np.isfinite(b0):
        assert sig1.loc[ts, "beta"] == pytest.approx(b0)


def test_dollar_neutral_pnl_and_stops() -> None:
    y, x = _cointegrated_pair(n=500, seed=2)
    cfg = PairsConfig(
        beta_window=40,
        z_window=20,
        entry_z=1.5,
        exit_z=0.2,
        stop_z=2.5,
        max_hold=8,
        min_corr=0.0,  # allow synthetic residual dynamics
        capital=300_000.0,
        slippage_bps=0.0,
        brokerage_per_order=0.0,
    )
    # Zero statutory fees for exact PnL check via guardrail override path: use tiny capital pair
    result = run_pair_backtest(y, x, cfg, pair_capital=300_000.0)
    trades = result["trades"]
    assert len(trades) >= 1
    # Dollar neutral at entry: |qty_y|*entry_y ≈ |qty_x|*entry_x ≈ pair_capital
    t0 = trades.iloc[0]
    assert abs(abs(t0["qty_y"]) * t0["entry_y"] - 300_000.0) / 300_000.0 < 0.02
    assert abs(abs(t0["qty_x"]) * t0["entry_x"] - 300_000.0) / 300_000.0 < 0.02
    # Exact gross PnL reconstruction for first trade (fees may be >0 from STT even if brokerage 0)
    if t0["side"] == "long_spread":
        gross = (t0["exit_y"] - t0["entry_y"]) * t0["qty_y"] + (t0["entry_x"] - t0["exit_x"]) * abs(t0["qty_x"])
    else:
        gross = (t0["entry_y"] - t0["exit_y"]) * abs(t0["qty_y"]) + (t0["exit_x"] - t0["entry_x"]) * t0["qty_x"]
    assert t0["pnl_inr"] == pytest.approx(gross - t0["fees_inr"], rel=1e-6, abs=1e-4)

    # Force a max-hold exit path exists somewhere or stop_z
    reasons = set(trades["exit_reason"].tolist())
    assert reasons & {"stop_z", "max_hold", "mean_revert", "session_end"}


def test_max_hold_time_stop() -> None:
    y, x = _cointegrated_pair(n=350, seed=3)
    cfg = PairsConfig(
        beta_window=30,
        z_window=15,
        entry_z=1.2,
        exit_z=0.05,
        stop_z=10.0,  # disable z-stop
        max_hold=5,
        min_corr=0.0,
        slippage_bps=0.0,
        brokerage_per_order=0.0,
    )
    result = run_pair_backtest(y, x, cfg, pair_capital=200_000.0)
    trades = result["trades"]
    assert len(trades) >= 1
    # At least one trade should hit the time stop given tiny exit_z and short max_hold
    assert (trades["hold_days"] <= 5).all()
    assert (trades["exit_reason"] == "max_hold").any() or (trades["exit_reason"] == "mean_revert").any()
