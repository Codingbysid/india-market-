"""Tests for 1D resampling, overnight holding, equity delivery costs, and swing strategy."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.backtest import make_synthetic_nse_15m, run_backtest
from src.broker_data import KiteDataAdapter
from src.compliance_risk import SebiGuardrails, estimate_indian_txn_costs
from src.data_loader import resample_nse_bars
from src.data_scrub import scrub_nse_ohlcv
from src.fetch_basket import fetch_basket_kite, resolve_kite_tokens
from src.portfolio import main as portfolio_main
from src.strategy import ConfluenceConfig
from src.swing_strategy import SwingConfig, generate_swing_setups
from src.walk_forward import main as wf_main


def test_resample_nse_bars_1d_aggregates_each_session_and_scrubs() -> None:
    day1 = pd.date_range("2024-04-12 09:15", periods=4, freq="60min", tz="Asia/Kolkata")
    day2 = pd.date_range("2024-04-15 09:15", periods=4, freq="60min", tz="Asia/Kolkata")
    stamps = day1.append(day2)
    df = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [100.0, 102.0, 101.0, 103.0, 105.0, 104.0, 106.0, 107.0],
            "high": [103.0, 105.0, 104.0, 106.0, 108.0, 107.0, 110.0, 109.0],
            "low": [99.0, 101.0, 100.0, 102.0, 103.0, 102.0, 105.0, 106.0],
            "close": [102.0, 101.0, 103.0, 104.0, 104.0, 106.0, 107.0, 108.0],
            "volume": [100.0, 200.0, 300.0, 400.0, 150.0, 250.0, 350.0, 450.0],
            "oi": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        }
    )

    daily = resample_nse_bars(df, "1D")
    assert len(daily) == 2
    assert daily.loc[0, "open"] == pytest.approx(100.0)
    assert daily.loc[0, "high"] == pytest.approx(106.0)
    assert daily.loc[0, "low"] == pytest.approx(99.0)
    assert daily.loc[0, "close"] == pytest.approx(104.0)
    assert daily.loc[0, "volume"] == pytest.approx(1000.0)
    assert daily.loc[0, "oi"] == pytest.approx(40.0)

    assert daily.loc[1, "open"] == pytest.approx(105.0)
    assert daily.loc[1, "high"] == pytest.approx(110.0)
    assert daily.loc[1, "low"] == pytest.approx(102.0)
    assert daily.loc[1, "close"] == pytest.approx(108.0)
    assert daily.loc[1, "volume"] == pytest.approx(1200.0)
    assert daily.loc[1, "oi"] == pytest.approx(80.0)

    clean, report = scrub_nse_ohlcv(daily)
    assert len(clean) == 2
    assert report.dropped_outside_session == 0


def test_equity_delivery_charges_both_sides_stt_and_stamp_duty() -> None:
    delivery = SebiGuardrails.for_instrument("equity_delivery")
    assert delivery.buy_stt_rate == pytest.approx(0.001)
    assert delivery.stt_rate == pytest.approx(0.001)
    assert delivery.stamp_duty_rate == pytest.approx(0.00015)

    buy_val = 100_000.0
    sell_val = 110_000.0
    turnover = buy_val + sell_val
    exchange = turnover * delivery.exchange_txn_rate
    sebi = (turnover / 1e7) * delivery.sebi_fee_per_crore
    expected = (
        buy_val * 0.001
        + sell_val * 0.001
        + exchange
        + sebi
        + buy_val * 0.00015
        + (exchange + sebi) * delivery.gst_rate
    )
    assert estimate_indian_txn_costs(buy_val, sell_val, delivery) == pytest.approx(expected)


def test_hold_overnight_carries_position_past_1515_ist(tmp_path, monkeypatch) -> None:
    stamps = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-04-15 14:15", tz="Asia/Kolkata"),
            pd.Timestamp("2024-04-15 14:45", tz="Asia/Kolkata"),
            pd.Timestamp("2024-04-15 15:15", tz="Asia/Kolkata"),
            pd.Timestamp("2024-04-16 09:15", tz="Asia/Kolkata"),
            pd.Timestamp("2024-04-16 10:15", tz="Asia/Kolkata"),
        ]
    )
    df = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [100.0, 100.5, 101.0, 102.0, 105.0],
            "high": [101.0, 102.0, 102.5, 103.5, 112.0],
            "low": [99.0, 99.5, 100.0, 101.0, 104.0],
            "close": [100.5, 101.0, 101.5, 102.5, 111.0],
            "volume": [1_000.0] * 5,
        }
    )

    def _fake_setups(frame: pd.DataFrame, cfg: ConfluenceConfig) -> pd.DataFrame:
        out = frame.copy()
        out["setup_long"] = False
        out["setup_short"] = False
        out.loc[0, "setup_long"] = True
        out["macd_hist"] = 1.0
        out["long_entry"] = 100.0
        out["long_stop"] = 95.0
        out["long_target"] = 110.0
        out["short_entry"] = 90.0
        out["short_stop"] = 110.0
        out["short_target"] = 80.0
        out["square_off_bar"] = out["timestamp"].dt.time >= pd.Timestamp("15:15").time()
        return out

    monkeypatch.setattr("src.backtest.generate_setups", _fake_setups)

    intraday_audit = tmp_path / "intraday.jsonl"
    run_backtest(
        df,
        qty=10,
        guardrails=SebiGuardrails(slippage_bps=0.0),
        audit_path=intraday_audit,
        already_scrubbed=True,
        hold_overnight=False,
    )
    intraday_closed = [
        json.loads(line)
        for line in intraday_audit.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["event_type"] == "POSITION_CLOSED"
    ]
    assert intraday_closed[0]["payload"]["reason"] == "INTRADAY_SQUAREOFF"

    overnight_audit = tmp_path / "overnight.jsonl"
    run_backtest(
        df,
        qty=10,
        guardrails=SebiGuardrails(slippage_bps=0.0),
        audit_path=overnight_audit,
        already_scrubbed=True,
        hold_overnight=True,
        zero_cost=True,
    )
    overnight_closed = [
        json.loads(line)
        for line in overnight_audit.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["event_type"] == "POSITION_CLOSED"
    ]
    assert overnight_closed[0]["payload"]["reason"] == "TARGET_HIT"
    assert overnight_closed[0]["payload"]["timestamp"].startswith("2024-04-16T10:15:00")


def test_swing_setups_trailing_stop_and_walk_forward_cli(tmp_path) -> None:
    # Build an uptrend followed by a mild pullback and bullish reclaim on bar 64.
    stamps = pd.date_range("2024-01-01 09:15", periods=70, freq="60min", tz="Asia/Kolkata")
    closes = [100.0 + i * 1.5 for i in range(62)]
    # Pullback bars 62, 63 dip below/near ema_fast, bar 64 reclaims with bullish close > open.
    closes.extend([180.0, 175.0, 194.0, 198.0, 206.0, 202.0, 190.0, 180.0])
    df = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [c - 0.5 for c in closes],
            "high": [c + 1.5 for c in closes],
            "low": [c - 1.5 for c in closes],
            "close": closes,
            "volume": [10_000.0] * len(closes),
        }
    )
    # Force bar 64 to dip well below ema_fast and close strongly above ema_fast (close > open).
    df.loc[64, ["open", "high", "low", "close"]] = [174.0, 195.0, 170.0, 194.0]
    sig = generate_swing_setups(df, SwingConfig())
    assert bool(sig.loc[64, "setup_long"])

    # Verify trailing stop ratchets upward and locks profit when price later reverses.
    audit_path = tmp_path / "swing_trail.jsonl"
    run_backtest(
        df,
        qty=10,
        guardrails=SebiGuardrails(slippage_bps=0.0),
        audit_path=audit_path,
        already_scrubbed=True,
        zero_cost=True,
        strategy="swing",
        swing_cfg=SwingConfig(stop_atr_mult=1.5, rr_ratio=100.0, trail_atr_mult=1.5),
        hold_overnight=True,
    )
    events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    filled = [e["payload"] for e in events if e["event_type"] == "ORDER_FILLED"][-1]
    closed = [e["payload"] for e in events if e["event_type"] == "POSITION_CLOSED"][-1]
    assert closed["reason"] == "STOP_LOSS"
    assert closed["exit_price"] > filled["stop_price"]

    report_path = tmp_path / "swing_oos.html"
    report = wf_main(
        [
            "--strategy",
            "swing",
            "--resample",
            "60min",
            "--hold-overnight",
            "--report",
            str(report_path),
            "--audit",
            str(tmp_path / "wf_swing.jsonl"),
        ]
    )
    assert report["oos_label"] == "Swing + HMM OOS"
    assert report["baseline_label"] == "Fixed Swing"
    assert report["lift"]["folds_evaluated"] >= 1.0
    assert report_path.exists()


def test_stock_futures_segment_override_and_fold_consistency_metrics(tmp_path) -> None:
    fut_g = SebiGuardrails.for_instrument("stock_futures", slippage_bps=2.0)
    assert fut_g.buy_stt_rate == 0.0
    assert fut_g.stt_rate == pytest.approx(0.0005)
    assert fut_g.stamp_duty_rate == pytest.approx(0.00002)
    assert fut_g.exchange_txn_rate == pytest.approx(0.0000183)
    assert fut_g.slippage_bps == pytest.approx(2.0)

    report_path = tmp_path / "swing_fut_oos.html"
    audit_path = tmp_path / "wf_swing_fut.jsonl"
    report = wf_main(
        [
            "--strategy",
            "swing",
            "--resample",
            "60min",
            "--hold-overnight",
            "--segment",
            "stock_futures",
            "--slippage-bps",
            "2.0",
            "--report",
            str(report_path),
            "--audit",
            str(audit_path),
        ]
    )
    assert "positive_folds_pct" in report["tuned_oos"]
    assert "top_fold_share_pct" in report["tuned_oos"]
    assert "positive_folds_pct" in report["baseline_oos"]
    assert "top_fold_share_pct" in report["baseline_oos"]
    html = report_path.read_text(encoding="utf-8")
    assert "positive_folds_pct" in html
    assert "top_fold_share_pct" in html


def test_swing_allow_short_trailing_stop_and_target(tmp_path) -> None:
    # Build a steady downtrend so ema_fast < ema_slow, then bounce and bearish rejection on bar 64.
    stamps = pd.date_range("2024-01-01 09:15", periods=70, freq="60min", tz="Asia/Kolkata")
    closes = [300.0 - i * 1.5 for i in range(62)]
    closes.extend([220.0, 224.0, 200.0, 195.0, 185.0, 188.0, 198.0, 210.0])
    df = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [c + 0.5 for c in closes],
            "high": [c + 1.5 for c in closes],
            "low": [c - 1.5 for c in closes],
            "close": closes,
            "volume": [10_000.0] * len(closes),
        }
    )
    # Bar 64 rallies above ema_fast on high and closes bearishly below ema_fast.
    df.loc[64, ["open", "high", "low", "close"]] = [225.0, 232.0, 199.0, 200.0]

    sig = generate_swing_setups(df, SwingConfig(allow_short=True, rsi_short_pullback=55.0))
    assert bool(sig.loc[64, "setup_short"])
    assert not bool(sig.loc[64, "setup_long"])
    assert sig.loc[64, "stop_short_ref"] > 200.0
    assert sig.loc[64, "target_short_ref"] < 200.0

    audit_path = tmp_path / "swing_short_trail.jsonl"
    run_backtest(
        df,
        qty=10,
        guardrails=SebiGuardrails(slippage_bps=0.0),
        audit_path=audit_path,
        already_scrubbed=True,
        zero_cost=True,
        strategy="swing",
        swing_cfg=SwingConfig(allow_short=True, stop_atr_mult=1.5, rr_ratio=100.0, trail_atr_mult=1.5),
        hold_overnight=True,
    )
    events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    filled = [e["payload"] for e in events if e["event_type"] == "ORDER_FILLED"][-1]
    closed = [e["payload"] for e in events if e["event_type"] == "POSITION_CLOSED"][-1]
    assert filled["side"] == "SHORT"
    assert closed["reason"] == "STOP_LOSS"
    assert closed["exit_price"] < filled["stop_price"]


def test_portfolio_cli_allow_short(tmp_path) -> None:
    f1 = tmp_path / "SYM1_15m.csv"
    f2 = tmp_path / "SYM2_15m.csv"
    make_synthetic_nse_15m(bars=1800, seed=13).to_csv(f1, index=False)
    make_synthetic_nse_15m(bars=1800, seed=31).to_csv(f2, index=False)

    result = portfolio_main(
        [
            "--csv-glob",
            str(tmp_path / "*_15m.csv"),
            "--resample",
            "60min",
            "--hold-overnight",
            "--allow-short",
            "--segment",
            "stock_futures",
            "--slippage-bps",
            "2.0",
        ]
    )
    assert len(result["per_symbol"]) == 2
    assert "portfolio_tuned_metrics" in result


def test_fetch_basket_resolves_skips_and_handles_errors(tmp_path) -> None:
    class _MockKite:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def instruments(self, exchange: str):
            assert exchange == "NSE"
            return [
                {"tradingsymbol": "INFY", "instrument_token": 408065},
                {"tradingsymbol": "SBIN", "instrument_token": 779521},
                {"tradingsymbol": "BAD", "instrument_token": 999999},
            ]

        def historical_data(self, instrument_token, from_date, to_date, interval, continuous, oi):
            self.calls.append(int(instrument_token))
            if int(instrument_token) == 999999:
                raise RuntimeError("simulated api error")
            return [
                {
                    "date": "2024-04-15 09:15:00",
                    "open": 100,
                    "high": 102,
                    "low": 99,
                    "close": 101,
                    "volume": 1000,
                }
            ]

    # Pre-cache INFY (408065) so it should be skipped.
    (tmp_path / "408065_20240101_20260101_15m.parquet").write_bytes(b"cached")
    kite = _MockKite()
    adapter = KiteDataAdapter(client=kite)
    resolved = resolve_kite_tokens(adapter, ["INFY", "SBIN", "MISSING"])
    assert resolved == {"INFY": 408065, "SBIN": 779521}

    statuses = fetch_basket_kite(
        ["INFY", "BAD", "SBIN"],
        days_back=10,
        cache_dir=tmp_path,
        sleep_seconds=0.0,
        adapter=adapter,
    )
    assert statuses["INFY"] == "skipped"
    assert statuses["BAD"].startswith("error:")
    assert statuses["SBIN"] == "ok"
    assert 408065 not in kite.calls
    assert 779521 in kite.calls
