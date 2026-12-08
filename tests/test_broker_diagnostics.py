"""Broker cache, April 2026 STT presets, and the OOS HTML report."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.broker_data import (
    DHAN_CHUNK_DAYS,
    KITE_CHUNK_DAYS,
    DhanDataAdapter,
    KiteDataAdapter,
    fetch_and_cache_15m,
    iter_date_chunks,
)
from src.compliance_risk import SebiGuardrails
from src.diagnostics import generate_oos_report


class _Kite:
    def __init__(self) -> None:
        self.calls: list[tuple[datetime, datetime]] = []

    def historical_data(self, instrument_token, from_date, to_date, interval, continuous, oi):
        self.calls.append((from_date, to_date))
        assert interval == "15minute"
        assert oi is True
        assert int(instrument_token) == 256265
        return [
            {
                "date": "2024-04-15 09:15:00",
                "open": 100,
                "high": 102,
                "low": 99,
                "close": 101,
                "volume": 1000,
                "oi": 40,
            }
        ]


class _Dhan:
    def __init__(self) -> None:
        self.calls = 0

    def intraday_minute_data(self, **kwargs):
        self.calls += 1
        assert kwargs["security_id"] == "13"
        assert kwargs["interval"] == "15"
        return {
            "timestamp": [1713152700],
            "open": [22000],
            "high": [22010],
            "low": [21990],
            "close": [22005],
            "volume": [5000],
            "open_interest": [12],
        }


def test_kite_chunks_cover_the_range_without_overlap() -> None:
    start = datetime(2024, 1, 1)
    end = datetime(2024, 4, 1)
    chunks = list(iter_date_chunks(start, end, KITE_CHUNK_DAYS))
    assert chunks[0][0] == start
    assert chunks[-1][1] == end
    assert all(right <= left_next for (_, right), (left_next, _) in zip(chunks, chunks[1:]))
    assert all((right - left).days <= KITE_CHUNK_DAYS for left, right in chunks)
    assert DHAN_CHUNK_DAYS == 30


def test_fetch_scrubs_and_reuses_the_parquet_cache(tmp_path) -> None:
    kite = _Kite()
    adapter = KiteDataAdapter(client=kite)
    start = datetime(2024, 4, 1)
    end = datetime(2024, 4, 20)
    first = fetch_and_cache_15m(adapter, "256265", start, end, cache_dir=tmp_path)
    second = fetch_and_cache_15m(adapter, "256265", start, end, cache_dir=tmp_path)
    assert len(kite.calls) == 1
    assert len(first) == 1
    assert first.loc[0, "oi"] == 40
    assert list(second["close"]) == list(first["close"])

    dhan_client = _Dhan()
    dhan = DhanDataAdapter(client=dhan_client, exchange_segment="IDX_I", instrument_type="INDEX")
    bars = dhan.fetch_15m("13", start, end)
    assert dhan_client.calls >= 1
    assert "oi" in bars.columns
    assert bars.loc[0, "close"] == 22005


def test_missing_kite_credentials_are_rejected(monkeypatch) -> None:
    monkeypatch.delenv("KITE_API_KEY", raising=False)
    monkeypatch.delenv("KITE_ACCESS_TOKEN", raising=False)
    try:
        KiteDataAdapter()
    except RuntimeError as exc:
        assert "KITE_API_KEY" in str(exc)
    except ImportError:
        assert True
    else:
        raise AssertionError("adapter should not build without credentials")


def test_oos_report_writes_html_and_pngs(tmp_path) -> None:
    folds = pd.DataFrame(
        [
            {
                "fold": 0,
                "rsi_long_min": 40.0,
                "rsi_long_max": 70.0,
                "rr_ratio": 1.0,
                "volume_mult": 1.0,
                "allowed_regimes": "TREND_DRIFT",
                "tuned_oos_pnl_inr": 120.0,
                "baseline_oos_pnl_inr": -40.0,
                "lift_pnl_inr": 160.0,
            },
            {
                "fold": 1,
                "rsi_long_min": 50.0,
                "rsi_long_max": 75.0,
                "rr_ratio": 1.5,
                "volume_mult": 1.2,
                "allowed_regimes": "TREND_DRIFT,LOW_VOL_RANGE",
                "tuned_oos_pnl_inr": -20.0,
                "baseline_oos_pnl_inr": 10.0,
                "lift_pnl_inr": -30.0,
            },
        ]
    )
    report = {
        "tuned_oos": {"net_profit_inr": 100.0, "cagr_pct": 8.0, "calmar_ratio": 1.2, "profit_factor": 1.4, "max_drawdown_pct": 3.0, "max_drawdown_inr": 50.0, "win_rate_pct": 50.0, "total_trades": 4},
        "baseline_oos": {"net_profit_inr": -30.0, "cagr_pct": -2.0, "calmar_ratio": -0.4, "profit_factor": 0.8, "max_drawdown_pct": 5.0, "max_drawdown_inr": 80.0, "win_rate_pct": 40.0, "total_trades": 4},
        "lift": {"net_profit_lift_inr": 130.0, "calmar_lift": 1.6, "folds_evaluated": 2.0},
        "equity_curves": {
            "timestamp": ["2024-04-15T09:15:00+05:30", "2024-04-15T09:30:00+05:30", "2024-04-15T09:45:00+05:30"],
            "tuned_oos": [100000.0, 100400.0, 100100.0],
            "baseline_oos": [100000.0, 99800.0, 99700.0],
        },
    }
    html_path = tmp_path / "oos_diagnostics.html"
    written = generate_oos_report(report, folds, html_path)
    text = written.read_text(encoding="utf-8")
    assert "Parameter Stability" in text
    assert "Calmar" in text or "calmar_ratio" in text
    assert "data:image/png;base64," in text
    assert html_path.with_name("oos_diagnostics_equity.png").exists()
    assert html_path.with_name("oos_diagnostics_folds.png").exists()
    assert SebiGuardrails.for_instrument("stock_futures").stt_rate == 0.0005
