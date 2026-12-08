"""Pipeline tests: scrub, weapon-candle rules, SEBI checks, costs, and the audit chain."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from dataclasses import FrozenInstanceError

from src.audit_log import HashChainedAuditLog, verify_audit_chain
from src.backtest import (
    OpenPosition,
    _exit_fill,
    main,
    make_synthetic_nse_15m,
    run_backtest,
    walk_forward_windows,
)
from src.compliance_risk import (
    SebiGuardrails,
    bind_risk_state,
    check_order_allowed,
    estimate_indian_txn_costs,
    parameter_fingerprint,
    size_position,
)
from src.data_scrub import scrub_nse_ohlcv
from src.metrics import compute_performance_metrics
from src.strategy import ConfluenceConfig, apply_setup_rules, generate_setups

IST = ZoneInfo("Asia/Kolkata")


def _session_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _indicator_row(
    stamp: str,
    open_: float,
    high: float,
    low: float,
    close: float,
    volume: float,
    ema: float,
    hist: float,
    rsi: float,
    vwap: float,
    vol_ma: float = 1_000.0,
) -> dict:
    return {
        "timestamp": pd.Timestamp(stamp, tz="Asia/Kolkata"),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "ema": ema,
        "macd_hist": hist,
        "rsi": rsi,
        "vwap": vwap,
        "vol_ma": vol_ma,
        "atr": 1.0,
    }


def test_scrub_drops_duplicates_session_breaks_and_bad_ohlc() -> None:
    raw = _session_frame(
        [
            {
                "timestamp": "2024-04-15 09:15:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 10,
                "contract": "APR",
            },
            {
                "timestamp": "2024-04-15 09:15:00",
                "open": 100,
                "high": 102,
                "low": 99,
                "close": 101,
                "volume": 12,
                "contract": "APR",
            },
            {
                "timestamp": "2024-04-15 08:00:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 12,
            },
            {
                "timestamp": "2024-04-13 10:00:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 12,
            },
            {
                "timestamp": "2024-04-15 09:30:00",
                "open": 100,
                "high": 100,
                "low": 101,
                "close": 100,
                "volume": 12,
            },
            {
                "timestamp": "2024-04-15 09:45:00",
                "open": -1,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 12,
            },
            {
                "timestamp": "2024-04-15 10:00:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 0,
            },
            {
                "timestamp": "not-a-timestamp",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 12,
            },
            {
                "timestamp": "2024-04-15 10:15:00",
                "open": 100,
                "high": 103,
                "low": 99,
                "close": 102,
                "volume": 20,
                "contract": "APR",
            },
            {
                "timestamp": "2024-04-15 10:30:00",
                "open": 108,
                "high": 130,
                "low": 107,
                "close": 128,
                "volume": 20,
                "contract": "MAY",
                "oi": 100,
            },
        ]
    )
    clean, report = scrub_nse_ohlcv(raw, gap_return_threshold=0.05)
    assert report.dropped_duplicates == 1
    assert report.dropped_outside_session == 2
    assert report.dropped_bad_timestamps == 1
    assert report.dropped_invalid_ohlc == 3
    assert list(clean["close"]) == [101.0, 102.0, 128.0]
    assert bool(clean.loc[2, "gap_flag"])
    assert bool(clean.loc[2, "rollover_flag"])
    assert report.gaps_flagged == 1
    assert report.rollovers_flagged == 1

    kept, _ = scrub_nse_ohlcv(raw, allow_zero_volume_index=True)
    assert 100.0 in set(kept["close"])


def test_scrub_can_drop_flagged_gaps_and_rejects_missing_columns() -> None:
    raw = _session_frame(
        [
            {
                "timestamp": "2024-04-15 09:15:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 10,
            },
            {
                "timestamp": "2024-04-15 09:30:00",
                "open": 120,
                "high": 121,
                "low": 119,
                "close": 120,
                "volume": 10,
            },
        ]
    )
    clean, report = scrub_nse_ohlcv(raw, gap_return_threshold=0.05, drop_gaps=True)
    assert len(clean) == 1
    assert report.dropped_gaps == 1
    with pytest.raises(ValueError, match="Missing required columns"):
        scrub_nse_ohlcv(pd.DataFrame({"timestamp": ["2024-04-15 09:15:00"]}))


def test_weapon_candle_long_levels_match_paper_and_short_is_symmetric() -> None:
    rows = pd.DataFrame(
        [
            _indicator_row("2024-04-15 09:15", 90, 91, 89, 90, 1_000, 100, 0.2, 55, 95),
            _indicator_row("2024-04-15 09:30", 98, 105, 97, 104, 5_000, 100, 0.4, 60, 100),
            _indicator_row("2024-04-15 09:45", 110, 112, 108, 111, 1_000, 100, -0.1, 40, 112),
            _indicator_row("2024-04-15 10:00", 102, 103, 96, 97, 4_000, 100, -0.3, 45, 100),
        ]
    )
    cfg = ConfluenceConfig()
    out = apply_setup_rules(rows, cfg)

    assert bool(out.loc[1, "setup_long"])
    assert not bool(out.loc[1, "setup_short"])
    assert out.loc[1, "long_entry"] == 105
    assert out.loc[1, "long_stop"] == 97
    assert out.loc[1, "long_target"] == pytest.approx(105 + (105 - 97))

    assert bool(out.loc[3, "setup_short"])
    assert out.loc[3, "short_entry"] == 96
    assert out.loc[3, "short_stop"] == 103
    assert out.loc[3, "short_target"] == pytest.approx(96 - (103 - 96))

    blocked = rows.copy()
    blocked.loc[1, "rsi"] = 85
    assert not bool(apply_setup_rules(blocked, cfg).loc[1, "setup_long"])

    long_only = apply_setup_rules(rows, ConfluenceConfig(allow_short=False))
    assert not bool(long_only["setup_short"].any())


def test_config_is_frozen_and_indicators_are_deterministic() -> None:
    with pytest.raises(FrozenInstanceError):
        ConfluenceConfig().ema_period = 20  # type: ignore[misc]
    frame = make_synthetic_nse_15m(80, seed=7)
    first = generate_setups(frame, ConfluenceConfig())
    second = generate_setups(frame, ConfluenceConfig())
    assert first["setup_long"].equals(second["setup_long"])
    for column in ("ema", "macd_hist", "vwap", "rsi", "atr"):
        assert column in first.columns


def test_order_limits_kill_switch_delta_and_immutable_parameters() -> None:
    guardrails = SebiGuardrails(max_orders_per_minute=2, max_orders_per_day=3, max_net_delta=2)
    state = bind_risk_state(guardrails)
    now = datetime(2024, 4, 15, 10, 0, tzinfo=IST)

    assert check_order_allowed(now, 10_000, 0.5, 0, guardrails, state, equity_inr=100_000)[0]
    assert check_order_allowed(now, 10_000, 0.5, 0, guardrails, state, equity_inr=100_000)[0]
    allowed, reason = check_order_allowed(now, 10_000, 0.5, 0, guardrails, state, equity_inr=100_000)
    assert not allowed and reason == "ORDER_RATE_LIMIT_EXCEEDED"

    later = now + timedelta(minutes=2)
    assert check_order_allowed(later, 10_000, 0.5, 0, guardrails, state, equity_inr=100_000)[0]
    allowed, reason = check_order_allowed(later, 10_000, 0.5, 0, guardrails, state, equity_inr=100_000)
    assert not allowed and reason == "MAX_ORDERS_PER_DAY_EXCEEDED"

    fresh = bind_risk_state(guardrails)
    allowed, reason = check_order_allowed(
        now, 10_000, 0.5, -15_000, guardrails, fresh, equity_inr=100_000
    )
    assert reason == "DAILY_LOSS_KILL_SWITCH_TRIGGERED"

    allowed, reason = check_order_allowed(
        now, 2_500_000, 0.5, 0, guardrails, fresh, equity_inr=1_000_000
    )
    assert reason == "MAX_NOTIONAL_EXPOSURE_EXCEEDED"

    allowed, reason = check_order_allowed(now, 10_000, 3.0, 0, guardrails, fresh, equity_inr=100_000)
    assert reason == "MAX_NET_DELTA_EXCEEDED"

    allowed, reason = check_order_allowed(now, 1_000_000, 0.1, 0, guardrails, fresh, equity_inr=10_000)
    assert reason == "MARGIN_INSUFFICIENT"

    mutated = SebiGuardrails(max_orders_per_minute=2, max_orders_per_day=3, max_daily_loss_inr=1)
    allowed, reason = check_order_allowed(now, 10_000, 0.1, 0, mutated, fresh, equity_inr=100_000)
    assert reason == "PARAMETER_MUTATION_REJECTED"
    assert parameter_fingerprint(guardrails) != parameter_fingerprint(mutated)
    with pytest.raises(FrozenInstanceError):
        guardrails.max_daily_loss_inr = 1  # type: ignore[misc]


def test_position_size_respects_risk_notional_and_delta() -> None:
    guardrails = SebiGuardrails(max_notional_exposure_inr=500_000, max_net_delta=2, risk_per_trade=0.01)
    sized = size_position(entry=100, stop=95, equity=100_000, unit_delta=0.05, guardrails=guardrails)
    assert sized.qty == 40
    assert sized.notional_inr == 4_000
    assert sized.net_delta == pytest.approx(2.0)
    assert sized.risk_inr == pytest.approx(200)


def test_indian_cost_formula() -> None:
    guardrails = SebiGuardrails()
    buy, sell = 100_000.0, 101_000.0
    turnover = buy + sell
    exchange = turnover * guardrails.exchange_txn_rate
    sebi = (turnover / 1e7) * guardrails.sebi_fee_per_crore
    expected = (
        sell * guardrails.stt_rate
        + exchange
        + sebi
        + buy * guardrails.stamp_duty_rate
        + (exchange + sebi) * guardrails.gst_rate
    )
    assert estimate_indian_txn_costs(buy, sell, guardrails) == pytest.approx(expected)
    futures = SebiGuardrails.for_instrument("index_futures")
    options = SebiGuardrails.for_instrument("index_options")
    assert futures.stt_rate == pytest.approx(0.0005)
    assert options.stt_rate == pytest.approx(0.0015)
    assert options.exercise_stt_rate == pytest.approx(0.0015)
    exercised = estimate_indian_txn_costs(0.0, 1_000.0, options, exercise_intrinsic_inr=2_000.0)
    premium_only = estimate_indian_txn_costs(0.0, 1_000.0, options)
    assert exercised - premium_only == pytest.approx(2_000.0 * 0.0015)


def test_audit_chain_links_and_detects_tampering(tmp_path) -> None:
    path = tmp_path / "audit.jsonl"
    log = HashChainedAuditLog(path)
    first = log.append("SIGNAL", {"price": 100})
    second = log.append("ORDER_FILLED", {"qty": 1})
    assert second["prev_hash"] == first["entry_hash"]
    ok, count = verify_audit_chain(path)
    assert ok and count == 2

    lines = path.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace("SIGNAL", "TAMPERED")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok, failed_at = verify_audit_chain(path)
    assert not ok and failed_at == 0


def test_metrics_cagr_calmar_and_profit_factor() -> None:
    start = pd.Timestamp("2024-01-01", tz="Asia/Kolkata")
    end = start + pd.Timedelta(seconds=365.25 * 86400)
    equity = pd.Series([100_000.0, 110_000.0, 90_000.0, 120_000.0])
    stamps = pd.Series([start, start, start, end])
    stats = compute_performance_metrics(equity, stamps, [100.0, -50.0, 25.0], 100_000.0)
    assert stats["cagr_pct"] == pytest.approx(20.0)
    assert stats["max_drawdown_inr"] == pytest.approx(20_000.0)
    assert stats["max_drawdown_pct"] == pytest.approx(round(20_000 / 110_000 * 100, 4))
    assert stats["calmar_ratio"] == pytest.approx(1.1)
    assert stats["profit_factor"] == pytest.approx(2.5)
    assert stats["win_rate_pct"] == pytest.approx(200 / 3)
    assert stats["average_trade_inr"] == pytest.approx(25.0)
    assert "sharpe_ratio" in stats and "sortino_ratio" in stats


def test_stop_is_filled_before_target_on_the_same_bar() -> None:
    row = pd.Series(
        {
            "open": 100.0,
            "high": 110.0,
            "low": 90.0,
            "close": 100.0,
            "square_off_bar": False,
            "macd_hist": 1.0,
        }
    )
    position = OpenPosition(
        side=1,
        qty=1,
        entry_price=100.0,
        stop_price=95.0,
        target_price=105.0,
        entry_time=datetime(2024, 4, 15, 10, 0, tzinfo=IST),
        notional_inr=100.0,
        net_delta=0.05,
    )
    reason, price = _exit_fill(row, position, True, "intrabar")
    assert reason == "STOP_LOSS" and price == 95.0

    close_row = row.copy()
    close_row["close"] = 106.0
    reason, price = _exit_fill(close_row, position, True, "close")
    assert reason == "TARGET_HIT" and price == 106.0


def _forced_bars() -> pd.DataFrame:
    start = pd.Timestamp("2024-04-15 09:15", tz="Asia/Kolkata")
    stamps = pd.date_range(start, periods=25, freq="15min")
    rows = []
    for stamp in stamps:
        rows.append(
            {
                "timestamp": stamp,
                "open": 99.0,
                "high": 100.5,
                "low": 98.5,
                "close": 100.0,
                "volume": 1_000.0,
            }
        )
    frame = pd.DataFrame(rows)
    frame.loc[6, ["open", "high", "low", "close"]] = [99.0, 101.0, 98.0, 100.0]
    frame.loc[7, ["open", "high", "low", "close"]] = [101.0, 106.0, 100.0, 104.0]
    return frame


def test_backtest_enters_next_bar_and_books_target_net_of_costs(tmp_path, monkeypatch) -> None:
    def _fake_setups(df: pd.DataFrame, cfg: ConfluenceConfig) -> pd.DataFrame:
        out = df.copy()
        out["setup_long"] = False
        out["setup_short"] = False
        out.loc[5, "setup_long"] = True
        out["macd_hist"] = 1.0
        out["long_entry"] = 100.0
        out["long_stop"] = 95.0
        out["long_target"] = 105.0
        out["short_entry"] = 90.0
        out["short_stop"] = 110.0
        out["short_target"] = 80.0
        cutoff = time(15, 15)
        out["square_off_bar"] = out["timestamp"].dt.time >= cutoff
        return out

    monkeypatch.setattr("src.backtest.generate_setups", _fake_setups)
    guardrails = SebiGuardrails(slippage_bps=0.0)
    summary, frame = run_backtest(
        _forced_bars(),
        initial_capital=100_000,
        qty=25,
        unit_delta=0.05,
        guardrails=guardrails,
        audit_path=tmp_path / "audit.jsonl",
    )
    gross = (105.0 - 100.0) * 25
    fees = estimate_indian_txn_costs(100.0 * 25, 105.0 * 25, guardrails)
    assert summary["total_trades"] == 1
    assert summary["net_profit_inr"] == pytest.approx(gross - fees, abs=0.02)
    assert summary["audit_chain_valid"] == 1.0
    assert frame["equity"].iloc[-1] == pytest.approx(100_000 + gross - fees, abs=0.02)
    events = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "TARGET_HIT" in events
    assert "PARAMETERS_LOCKED" in events


def test_breakout_that_never_trades_is_not_filled(tmp_path, monkeypatch) -> None:
    def _fake_setups(df: pd.DataFrame, cfg: ConfluenceConfig) -> pd.DataFrame:
        out = df.copy()
        out["setup_long"] = False
        out["setup_short"] = False
        out.loc[5, "setup_long"] = True
        out["macd_hist"] = 1.0
        out["long_entry"] = 1_000.0
        out["long_stop"] = 900.0
        out["long_target"] = 1_100.0
        out["short_entry"] = 1.0
        out["short_stop"] = 2.0
        out["short_target"] = 0.5
        out["square_off_bar"] = False
        return out

    monkeypatch.setattr("src.backtest.generate_setups", _fake_setups)
    summary, _ = run_backtest(
        _forced_bars(),
        qty=25,
        guardrails=SebiGuardrails(slippage_bps=0.0),
        audit_path=tmp_path / "audit.jsonl",
    )
    assert summary["total_trades"] == 0.0


def test_walk_forward_windows_keep_test_after_train() -> None:
    days = list(pd.bdate_range("2024-04-15", periods=10).date)
    windows = walk_forward_windows(days, train_sessions=4, test_sessions=2, step_sessions=2)
    assert len(windows) == 3
    for train, test in windows:
        assert max(train) < min(test)
        assert set(train).isdisjoint(test)


def test_synthetic_cli_smoke(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    summary = main(["--audit", str(tmp_path / "audit.jsonl"), "--qty", "25"])
    captured = capsys.readouterr()
    assert "cagr_pct" in captured.out
    assert summary["audit_chain_valid"] == 1.0
    assert summary["initial_capital_inr"] == 100_000.0


def test_scrubbed_empty_input_raises(tmp_path) -> None:
    raw = _session_frame(
        [
            {
                "timestamp": "2024-04-15 08:00:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 10,
            }
        ]
    )
    with pytest.raises(ValueError, match="No rows left"):
        run_backtest(raw, audit_path=tmp_path / "audit.jsonl")
