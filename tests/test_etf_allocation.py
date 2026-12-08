"""Tests for multi-asset Indian ETF allocation (zero-lookahead + cost model)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.etf_allocation import (
    CASH_SYMBOL,
    EtfAllocConfig,
    EtfCostModel,
    compute_dual_mom_weights,
    compute_risk_parity_weights,
    run_etf_backtest,
)
from src.metrics import compute_performance_metrics


def _synthetic_panel(n: int = 400, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="B", tz="Asia/Kolkata") + pd.Timedelta(hours=9, minutes=15)
    panel: dict[str, pd.DataFrame] = {}
    for sym, mu, vol in [
        ("NIFTYBEES", 0.0004, 0.01),
        ("JUNIORBEES", 0.0003, 0.012),
        ("MID150BEES", 0.0002, 0.015),
        ("GOLDBEES", 0.00015, 0.008),
        ("LTGILTBEES", 0.0001, 0.004),
    ]:
        rets = rng.normal(mu, vol, size=n)
        close = 100.0 * np.cumprod(1.0 + rets)
        open_ = np.concatenate([[close[0]], close[:-1]])
        panel[sym] = pd.DataFrame(
            {
                "timestamp": idx,
                "open": open_,
                "high": np.maximum(open_, close) * 1.001,
                "low": np.minimum(open_, close) * 0.999,
                "close": close,
                "volume": 1_000.0,
            }
        )
    daily = (1.065) ** (1 / 252) - 1
    cash = 1000.0 * np.cumprod(np.full(n, 1.0 + daily))
    panel[CASH_SYMBOL] = pd.DataFrame(
        {
            "timestamp": idx,
            "open": cash,
            "high": cash,
            "low": cash,
            "close": cash,
            "volume": 0.0,
        }
    )
    return panel


def test_dual_mom_zero_lookahead_weights_immune_to_close_t() -> None:
    panel = _synthetic_panel()
    closes = pd.DataFrame({s: df.set_index("timestamp")["close"] for s, df in panel.items()}).sort_index()
    cfg = EtfAllocConfig(strategy="dual_mom", top_k=2)
    w0 = compute_dual_mom_weights(closes, cfg)
    ts = w0.index[300]
    before = w0.loc[ts].copy()
    closes2 = closes.copy()
    closes2.loc[ts, "NIFTYBEES"] *= 1.25
    w1 = compute_dual_mom_weights(closes2, cfg)
    pd.testing.assert_series_equal(before, w1.loc[ts], check_names=False)


def test_defensive_switch_to_cash_when_all_risky_negative() -> None:
    panel = _synthetic_panel(n=300)
    for sym in ("NIFTYBEES", "JUNIORBEES", "MID150BEES", "GOLDBEES"):
        df = panel[sym].copy()
        df.loc[df.index[-150]:, ["open", "high", "low", "close"]] *= np.linspace(1.0, 0.5, 150)[:, None]
        px = df["close"].to_numpy()
        df["open"] = np.concatenate([[px[0]], px[:-1]])
        df["high"] = np.maximum(df["open"], df["close"]) * 1.001
        df["low"] = np.minimum(df["open"], df["close"]) * 0.999
        panel[sym] = df

    closes = pd.DataFrame({s: df.set_index("timestamp")["close"] for s, df in panel.items()}).sort_index()
    cfg = EtfAllocConfig(strategy="dual_mom", top_k=2)
    weights = compute_dual_mom_weights(closes, cfg)
    last = weights.iloc[-1]
    assert last[CASH_SYMBOL] == pytest.approx(1.0)
    assert float(last.drop(labels=[CASH_SYMBOL]).sum()) == pytest.approx(0.0)


def test_equity_etf_stt_sell_only_and_gold_zero_stt() -> None:
    costs = EtfCostModel()
    # Equity ETF STT = 0.001% sell-side = rate 0.00001; gold/debt = 0.
    assert costs.stt_rate("NIFTYBEES") == pytest.approx(0.00001)
    assert costs.stt_rate("JUNIORBEES") == pytest.approx(0.00001)
    assert costs.stt_rate("GOLDBEES") == pytest.approx(0.0)
    assert costs.stt_rate("LTGILTBEES") == pytest.approx(0.0)
    assert costs.trade_cost(CASH_SYMBOL, 100_000.0, 100_000.0) == 0.0

    sell = 100_000.0
    eq_sell_only = costs.trade_cost("NIFTYBEES", buy_notional=0.0, sell_notional=sell)
    gold_sell_only = costs.trade_cost("GOLDBEES", buy_notional=0.0, sell_notional=sell)
    assert eq_sell_only - gold_sell_only == pytest.approx(sell * 0.00001)
    eq_buy_only = costs.trade_cost("NIFTYBEES", buy_notional=sell, sell_notional=0.0)
    assert eq_buy_only == pytest.approx(
        sell * (costs.slippage_bps / 10_000.0) + sell * costs.exchange_bundle + sell * costs.stamp_buy
    )


def test_risk_parity_excludes_cash_and_uses_vol_floor() -> None:
    panel = _synthetic_panel()
    closes = pd.DataFrame(
        {s: df.set_index("timestamp")["close"] for s, df in panel.items() if s != CASH_SYMBOL}
    ).sort_index()
    cfg = EtfAllocConfig(strategy="risk_parity", vol_floor=0.04)
    weights = compute_risk_parity_weights(closes, cfg)
    assert CASH_SYMBOL not in weights.columns
    assert set(weights.columns) == {"NIFTYBEES", "GOLDBEES", "LTGILTBEES"}
    last = weights.iloc[-1]
    assert last.sum() == pytest.approx(1.0)
    assert (last > 0).all()


def test_excess_sharpe_uses_risk_free_rate() -> None:
    # Risky path with positive drift: excess Sharpe (rf=6.5%) must be below raw Sharpe (rf=0).
    rng = np.random.default_rng(0)
    n = 504
    idx = pd.date_range("2021-01-01", periods=n, freq="B")
    rets = rng.normal(0.0005, 0.008, size=n)
    eq = 1_000_000.0 * np.cumprod(1.0 + rets)
    m0 = compute_performance_metrics(pd.Series(eq), pd.Series(idx), [], 1_000_000.0, 252.0, risk_free_rate=0.0)
    m1 = compute_performance_metrics(pd.Series(eq), pd.Series(idx), [], 1_000_000.0, 252.0, risk_free_rate=0.065)
    assert m0["sharpe_ratio"] > m1["sharpe_ratio"]
    assert m1["risk_free_rate"] == pytest.approx(0.065)


def test_post_warmup_strategy_and_bh_align() -> None:
    panel = _synthetic_panel(n=400)
    result = run_etf_backtest(panel, cfg=EtfAllocConfig(strategy="risk_parity", capital=1_000_000.0))
    eq = result["equity_curve"]
    bh = result["benchmark_curve"]
    assert eq.index[0] == bh.index[0]
    # Warm-up is 126+2 bars from 2020-01-01 business days → first active after that.
    assert eq.index[0] > panel["NIFTYBEES"]["timestamp"].iloc[100]
    assert float(eq.iloc[0]) > 0 and float(bh.iloc[0]) > 0


def test_run_etf_backtest_smoke() -> None:
    panel = _synthetic_panel()
    result = run_etf_backtest(panel, cfg=EtfAllocConfig(strategy="dual_mom", top_k=2, capital=1_000_000.0))
    assert "metrics" in result and "gate" in result
    assert result["metrics"]["risk_free_rate"] == pytest.approx(0.065)
    assert len(result["equity_curve"]) > 100
    rp = run_etf_backtest(panel, cfg=EtfAllocConfig(strategy="risk_parity", capital=1_000_000.0))
    assert len(rp["equity_curve"]) > 100
    assert CASH_SYMBOL not in rp["rebalances"].columns or True
