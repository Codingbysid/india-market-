"""Unit tests for monthly etf_risk_parity Kite rebalance guardrails."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.live_rebalance_etf import (
    RebalanceConfig,
    SpreadAbortError,
    assert_spread_guards,
    build_rebalance_plan,
    place_limit_orders,
    plan_to_frame,
    run_rebalance,
)


def _quotes(ltp: float = 100.0, spread_pct: float = 0.1) -> dict[str, dict[str, float]]:
    # bid/ask from mid and spread
    half = ltp * (spread_pct / 100.0) / 2.0
    return {
        "NIFTYBEES": {"ltp": ltp, "bid": ltp - half, "ask": ltp + half, "spread_pct": spread_pct},
        "GOLDBEES": {"ltp": ltp, "bid": ltp - half, "ask": ltp + half, "spread_pct": spread_pct},
        "LTGILTBEES": {"ltp": ltp, "bid": ltp - half, "ask": ltp + half, "spread_pct": spread_pct},
    }


def test_drift_buffer_suppresses_small_weight_diffs() -> None:
    target = pd.Series({"NIFTYBEES": 0.34, "GOLDBEES": 0.33, "LTGILTBEES": 0.33})
    vols = pd.Series({"NIFTYBEES": 0.12, "GOLDBEES": 0.10, "LTGILTBEES": 0.05})
    # Equal holdings → current weights ~1/3; target within 3% → all HOLD
    qty = {"NIFTYBEES": 100, "GOLDBEES": 100, "LTGILTBEES": 100}
    cfg = RebalanceConfig(drift_buffer=0.03, max_capital=None, dry_run=True)
    legs, _ = build_rebalance_plan(target, vols, qty, _quotes(100.0), deployable_cash=0.0, cfg=cfg)
    assert all(leg.action == "HOLD" and leg.delta_qty == 0 for leg in legs)


def test_sells_queued_before_buys() -> None:
    target = pd.Series({"NIFTYBEES": 0.10, "GOLDBEES": 0.10, "LTGILTBEES": 0.80})
    vols = pd.Series({"NIFTYBEES": 0.20, "GOLDBEES": 0.15, "LTGILTBEES": 0.05})
    qty = {"NIFTYBEES": 200, "GOLDBEES": 200, "LTGILTBEES": 50}
    cfg = RebalanceConfig(drift_buffer=0.03, dry_run=True)
    legs, _ = build_rebalance_plan(target, vols, qty, _quotes(100.0), deployable_cash=0.0, cfg=cfg)
    actions = [leg.action for leg in legs if leg.action != "HOLD"]
    if "SELL" in actions and "BUY" in actions:
        assert actions.index("SELL") < actions.index("BUY")
    # All sells appear before any buy in the full ordered list
    seen_buy = False
    for leg in legs:
        if leg.action == "BUY":
            seen_buy = True
        if leg.action == "SELL":
            assert not seen_buy


def test_wide_spread_aborts_order_placement() -> None:
    target = pd.Series({"NIFTYBEES": 0.5, "GOLDBEES": 0.25, "LTGILTBEES": 0.25})
    vols = pd.Series({"NIFTYBEES": 0.2, "GOLDBEES": 0.1, "LTGILTBEES": 0.05})
    qty = {"NIFTYBEES": 0, "GOLDBEES": 100, "LTGILTBEES": 100}
    quotes = _quotes(100.0, spread_pct=0.1)
    quotes["LTGILTBEES"] = {"ltp": 100.0, "bid": 99.0, "ask": 101.0, "spread_pct": 2.0}
    cfg = RebalanceConfig(drift_buffer=0.03, max_spread_pct=0.5, dry_run=False, execute=True, yes=True)
    legs, _ = build_rebalance_plan(target, vols, qty, quotes, deployable_cash=50_000.0, cfg=cfg)
    kite = MagicMock()
    kite.TRANSACTION_TYPE_BUY = "BUY"
    kite.TRANSACTION_TYPE_SELL = "SELL"
    kite.VARIETY_REGULAR = "regular"
    kite.EXCHANGE_NSE = "NSE"
    kite.PRODUCT_CNC = "CNC"
    kite.ORDER_TYPE_LIMIT = "LIMIT"
    with pytest.raises(SpreadAbortError):
        place_limit_orders(kite, legs, cfg)
    kite.place_order.assert_not_called()


def test_dry_run_never_calls_place_order(monkeypatch: pytest.MonkeyPatch) -> None:
    kite = MagicMock()
    kite.holdings.return_value = [
        {"tradingsymbol": "NIFTYBEES", "quantity": 10},
        {"tradingsymbol": "GOLDBEES", "quantity": 10},
        {"tradingsymbol": "LTGILTBEES", "quantity": 10},
    ]
    kite.positions.return_value = {"net": [], "day": []}
    kite.margins.return_value = {"available": {"live_balance": 100_000.0}}
    kite.ltp.return_value = {
        "NSE:NIFTYBEES": {"last_price": 100.0},
        "NSE:GOLDBEES": {"last_price": 100.0},
        "NSE:LTGILTBEES": {"last_price": 100.0},
    }
    kite.quote.return_value = {
        "NSE:NIFTYBEES": {"last_price": 100.0, "depth": {"buy": [{"price": 99.95}], "sell": [{"price": 100.05}]}},
        "NSE:GOLDBEES": {"last_price": 100.0, "depth": {"buy": [{"price": 99.95}], "sell": [{"price": 100.05}]}},
        "NSE:LTGILTBEES": {"last_price": 100.0, "depth": {"buy": [{"price": 99.95}], "sell": [{"price": 100.05}]}},
    }
    kite.place_order = MagicMock()
    adapter = SimpleNamespace(kite=kite)

    idx = pd.date_range("2026-01-01", periods=80, freq="B", tz="Asia/Kolkata") + pd.Timedelta(
        hours=9, minutes=15
    )
    rng = __import__("numpy").random.default_rng(0)
    closes = pd.DataFrame(
        {
            "NIFTYBEES": 100 * (1 + pd.Series(rng.normal(0.0004, 0.01, size=80))).cumprod().to_numpy(),
            "GOLDBEES": 100 * (1 + pd.Series(rng.normal(0.0002, 0.008, size=80))).cumprod().to_numpy(),
            "LTGILTBEES": 100 * (1 + pd.Series(rng.normal(0.0001, 0.004, size=80))).cumprod().to_numpy(),
        },
        index=idx,
    )

    monkeypatch.setattr("src.live_rebalance_etf.fetch_completed_etf_closes", lambda *a, **k: closes)
    monkeypatch.setattr("src.live_rebalance_etf._try_kite", lambda: adapter)

    cfg = RebalanceConfig(dry_run=True, execute=False, max_capital=150_000, yes=False)
    result = run_rebalance(cfg, adapter=adapter)
    assert result["dry_run"] is True
    kite.place_order.assert_not_called()
    assert result["orders"] == []
