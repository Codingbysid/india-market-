"""Futures pivot tests: MACD exit toggle, instrument guardrails, and IST resampling."""

from __future__ import annotations

import json
from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.backtest import run_backtest
from src.compliance_risk import (
    SebiGuardrails,
    bind_risk_state,
    check_order_allowed,
    guardrails_for_instrument,
)
from src.data_loader import resample_nse_bars
from src.instruments import InstrumentSpec
from src.strategy import ConfluenceConfig
from src.walk_forward import INSTRUMENT_PRESETS, default_param_grid, main as wf_main

IST = ZoneInfo("Asia/Kolkata")


def _two_day_15m_bars() -> pd.DataFrame:
    """Create 15m IST bars across Friday and Monday (separated by a weekend)."""

    day1 = pd.date_range("2024-04-12 09:15", periods=25, freq="15min", tz="Asia/Kolkata")
    day2 = pd.date_range("2024-04-15 09:15", periods=25, freq="15min", tz="Asia/Kolkata")
    stamps = day1.append(day2)
    rows = []
    for idx, ts in enumerate(stamps):
        base = 22_000.0 + idx * 10.0
        rows.append(
            {
                "timestamp": ts,
                "open": base,
                "high": base + 8.0,
                "low": base - 4.0,
                "close": base + 5.0,
                "volume": 100.0 + idx,
                "oi": 5_000.0 + idx * 2.0,
            }
        )
    return pd.DataFrame(rows)


def _macd_dip_bars() -> pd.DataFrame:
    stamps = pd.date_range("2024-04-15 09:15", periods=10, freq="15min", tz="Asia/Kolkata")
    rows = []
    for i, ts in enumerate(stamps):
        rows.append(
            {
                "timestamp": ts,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "volume": 1_000.0,
            }
        )
    frame = pd.DataFrame(rows)
    # Bar 2 enters long at 100, bar 3 dips MACD hist <= 0 while staying above stop, bar 4 hits target 110.
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 102.0, 99.0, 101.0]
    frame.loc[3, ["open", "high", "low", "close"]] = [101.0, 103.0, 98.0, 100.0]
    frame.loc[4, ["open", "high", "low", "close"]] = [100.0, 111.0, 99.5, 110.0]
    return frame


def test_use_macd_exit_default_false_holds_through_dip(tmp_path, monkeypatch) -> None:
    assert ConfluenceConfig().use_macd_exit is False

    def _fake_long_setups(df: pd.DataFrame, cfg: ConfluenceConfig) -> pd.DataFrame:
        out = df.copy()
        out["setup_long"] = False
        out["setup_short"] = False
        out.loc[1, "setup_long"] = True
        out["macd_hist"] = 1.0
        out.loc[3, "macd_hist"] = -0.5
        out["long_entry"] = 100.0
        out["long_stop"] = 95.0
        out["long_target"] = 110.0
        out["short_entry"] = 90.0
        out["short_stop"] = 110.0
        out["short_target"] = 80.0
        out["square_off_bar"] = out["timestamp"].dt.time >= time(15, 15)
        return out

    monkeypatch.setattr("src.backtest.generate_setups", _fake_long_setups)
    guardrails = SebiGuardrails(slippage_bps=0.0)

    held_audit = tmp_path / "held_long.jsonl"
    summary_held, _ = run_backtest(
        _macd_dip_bars(),
        qty=10,
        unit_delta=0.05,
        cfg=ConfluenceConfig(),
        guardrails=guardrails,
        audit_path=held_audit,
        already_scrubbed=True,
    )
    assert summary_held["total_trades"] == 1
    assert summary_held["win_rate_pct"] == pytest.approx(100.0)
    held_events = [json.loads(line) for line in held_audit.read_text(encoding="utf-8").splitlines()]
    closed_held = [e for e in held_events if e["event_type"] == "POSITION_CLOSED"]
    assert len(closed_held) == 1
    assert closed_held[0]["payload"]["reason"] == "TARGET_HIT"

    early_audit = tmp_path / "early_long.jsonl"
    summary_early, _ = run_backtest(
        _macd_dip_bars(),
        qty=10,
        unit_delta=0.05,
        cfg=ConfluenceConfig(use_macd_exit=True),
        guardrails=guardrails,
        audit_path=early_audit,
        already_scrubbed=True,
    )
    assert summary_early["total_trades"] == 1
    early_events = [json.loads(line) for line in early_audit.read_text(encoding="utf-8").splitlines()]
    closed_early = [e for e in early_events if e["event_type"] == "POSITION_CLOSED"]
    assert len(closed_early) == 1
    assert closed_early[0]["payload"]["reason"] == "MACD_HIST_EXIT"


def test_use_macd_exit_default_false_holds_short_through_dip(tmp_path, monkeypatch) -> None:
    short_bars = _macd_dip_bars()
    short_bars.loc[2, ["open", "high", "low", "close"]] = [100.0, 101.0, 98.0, 99.0]
    short_bars.loc[3, ["open", "high", "low", "close"]] = [99.0, 102.0, 97.0, 100.0]
    short_bars.loc[4, ["open", "high", "low", "close"]] = [100.0, 100.5, 89.0, 90.0]

    def _fake_short_setups(df: pd.DataFrame, cfg: ConfluenceConfig) -> pd.DataFrame:
        out = df.copy()
        out["setup_long"] = False
        out["setup_short"] = False
        out.loc[1, "setup_short"] = True
        out["macd_hist"] = -1.0
        out.loc[3, "macd_hist"] = 0.5
        out["long_entry"] = 110.0
        out["long_stop"] = 90.0
        out["long_target"] = 120.0
        out["short_entry"] = 100.0
        out["short_stop"] = 105.0
        out["short_target"] = 90.0
        out["square_off_bar"] = out["timestamp"].dt.time >= time(15, 15)
        return out

    monkeypatch.setattr("src.backtest.generate_setups", _fake_short_setups)
    guardrails = SebiGuardrails(slippage_bps=0.0)

    held_audit = tmp_path / "held_short.jsonl"
    run_backtest(
        short_bars,
        qty=10,
        unit_delta=0.05,
        cfg=ConfluenceConfig(),
        guardrails=guardrails,
        audit_path=held_audit,
        already_scrubbed=True,
    )
    held_events = [json.loads(line) for line in held_audit.read_text(encoding="utf-8").splitlines()]
    closed_held = [e for e in held_events if e["event_type"] == "POSITION_CLOSED"]
    assert closed_held[0]["payload"]["reason"] == "TARGET_HIT"

    early_audit = tmp_path / "early_short.jsonl"
    run_backtest(
        short_bars,
        qty=10,
        unit_delta=0.05,
        cfg=ConfluenceConfig(use_macd_exit=True),
        guardrails=guardrails,
        audit_path=early_audit,
        already_scrubbed=True,
    )
    early_events = [json.loads(line) for line in early_audit.read_text(encoding="utf-8").splitlines()]
    closed_early = [e for e in early_events if e["event_type"] == "POSITION_CLOSED"]
    assert closed_early[0]["payload"]["reason"] == "MACD_HIST_EXIT"


def test_guardrails_for_instrument_approves_nifty_and_banknifty_futures() -> None:
    nifty = INSTRUMENT_PRESETS["nifty_fut"]
    banknifty = INSTRUMENT_PRESETS["banknifty_fut"]
    assert nifty.lot_size == 75 and nifty.asset_type == "FUTURES"
    assert banknifty.lot_size == 30 and banknifty.asset_type == "FUTURES"

    nifty_g = guardrails_for_instrument(nifty)
    assert nifty_g.stt_rate == pytest.approx(0.0005)
    assert nifty_g.max_net_delta == pytest.approx(150.0)
    assert nifty_g.max_notional_exposure_inr == pytest.approx(10_000_000.0)

    bank_g = guardrails_for_instrument(banknifty)
    assert bank_g.stt_rate == pytest.approx(0.0005)
    assert bank_g.max_net_delta == pytest.approx(60.0)
    assert bank_g.max_notional_exposure_inr == pytest.approx(10_000_000.0)

    one_lot = guardrails_for_instrument(nifty, max_lots=1, segment="index_futures")
    assert one_lot.max_net_delta == pytest.approx(75.0)
    assert one_lot.max_notional_exposure_inr == pytest.approx(5_000_000.0)

    now = datetime(2024, 4, 15, 10, 0, tzinfo=IST)
    allowed, reason = check_order_allowed(
        now=now,
        notional_inr=1_800_000.0,
        order_delta=75.0,
        daily_pnl_inr=0.0,
        guardrails=one_lot,
        state=bind_risk_state(one_lot),
        equity_inr=500_000.0,
    )
    assert allowed is True and reason == "APPROVED"

    default_g = SebiGuardrails()
    blocked, blocked_reason = check_order_allowed(
        now=now,
        notional_inr=1_800_000.0,
        order_delta=75.0,
        daily_pnl_inr=0.0,
        guardrails=default_g,
        state=bind_risk_state(default_g),
        equity_inr=500_000.0,
    )
    assert blocked is False and blocked_reason == "MAX_NET_DELTA_EXCEEDED"


def test_resample_nse_bars_aligns_ist_sessions_without_day_bridging() -> None:
    df = _two_day_15m_bars()

    res30 = resample_nse_bars(df, "30min")
    assert len(res30) == 26
    day1_30 = res30[res30["timestamp"].dt.date == df["timestamp"].dt.date.iloc[0]]
    day2_30 = res30[res30["timestamp"].dt.date == df["timestamp"].dt.date.iloc[-1]]
    expected_30 = [
        "09:15", "09:45", "10:15", "10:45", "11:15", "11:45",
        "12:15", "12:45", "13:15", "13:45", "14:15", "14:45", "15:15",
    ]
    assert [ts.strftime("%H:%M") for ts in day1_30["timestamp"]] == expected_30
    assert [ts.strftime("%H:%M") for ts in day2_30["timestamp"]] == expected_30

    # First 30m bin combines 09:15 (idx 0) and 09:30 (idx 1).
    first_bin = res30.iloc[0]
    assert first_bin["open"] == pytest.approx(df.loc[0, "open"])
    assert first_bin["high"] == pytest.approx(max(df.loc[0, "high"], df.loc[1, "high"]))
    assert first_bin["low"] == pytest.approx(min(df.loc[0, "low"], df.loc[1, "low"]))
    assert first_bin["close"] == pytest.approx(df.loc[1, "close"])
    assert first_bin["volume"] == pytest.approx(df.loc[0, "volume"] + df.loc[1, "volume"])
    assert first_bin["oi"] == pytest.approx(df.loc[1, "oi"])

    # Last bar of day 1 (15:15, idx 24) stays isolated from day 2's 09:15 bar (idx 25).
    day1_last = day1_30.iloc[-1]
    assert day1_last["open"] == pytest.approx(df.loc[24, "open"])
    assert day1_last["close"] == pytest.approx(df.loc[24, "close"])
    assert day1_last["volume"] == pytest.approx(df.loc[24, "volume"])

    res60 = resample_nse_bars(df, "60min")
    assert len(res60) == 14
    expected_60 = ["09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15"]
    day1_60 = res60[res60["timestamp"].dt.date == df["timestamp"].dt.date.iloc[0]]
    assert [ts.strftime("%H:%M") for ts in day1_60["timestamp"]] == expected_60


def test_walk_forward_grid_and_cli_futures_presets(tmp_path) -> None:
    rr_values = {choice[2] for choice in default_param_grid()}
    assert rr_values == {1.5, 2.0}

    report_nifty = wf_main(
        [
            "--instrument",
            "nifty_fut",
            "--resample",
            "30min",
            "--zero-cost",
            "--audit",
            str(tmp_path / "wf_nifty.jsonl"),
        ]
    )
    assert report_nifty["lift"]["folds_evaluated"] >= 1.0
    assert "tuned_oos" in report_nifty and "baseline_oos" in report_nifty

    report_bank = wf_main(
        [
            "--instrument",
            "banknifty_fut",
            "--audit",
            str(tmp_path / "wf_banknifty.jsonl"),
        ]
    )
    assert report_bank["lift"]["folds_evaluated"] >= 1.0
