"""Unit tests for NSE F&O bhavcopy normalization and holiday guard."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.fetch_nse_fo_bhavcopy import (
    assert_trade_date_matches,
    normalize_legacy,
    normalize_udiff,
)


def test_normalize_udiff_to_unified_schema() -> None:
    frame = pd.DataFrame(
        {
            "TradDt": ["2024-07-08", "2024-07-08", "2024-07-08"],
            "TckrSymb": ["NIFTY", "NIFTY", "RELIANCE"],
            "FinInstrmTp": ["IDO", "IDF", "STO"],
            "XpryDt": ["2024-07-25", "2024-07-25", "2024-07-25"],
            "StrkPric": [24000.0, 0.0, 3000.0],
            "OptnTp": ["CE", "XX", "PE"],
            "OpnPric": [100.0, 24050.0, 10.0],
            "HghPric": [110.0, 24100.0, 11.0],
            "LwPric": [90.0, 24000.0, 9.0],
            "ClsPric": [105.0, 24080.0, 10.5],
            "SttlmPric": [104.0, 24080.0, 10.4],
            "UndrlygPric": [24100.0, 24100.0, 3020.0],
            "TtlTradgVol": [10, 5, 100],
            "OpnIntrst": [1000, 200, 5000],
        }
    )
    out = normalize_udiff(frame, {"NIFTY", "BANKNIFTY"})
    assert set(out["symbol"]) == {"NIFTY"}
    assert set(out["instrument_type"]) == {"OPTIDX", "FUTIDX"}
    assert len(out) == 2
    opt = out[out["instrument_type"] == "OPTIDX"].iloc[0]
    assert opt["option_type"] == "CE"
    assert float(opt["strike"]) == 24000.0
    assert float(opt["close"]) == 105.0


def test_normalize_legacy_to_unified_schema() -> None:
    frame = pd.DataFrame(
        {
            "INSTRUMENT": ["OPTIDX", "FUTIDX", "OPTSTK"],
            "SYMBOL": ["BANKNIFTY", "BANKNIFTY", "SBIN"],
            "EXPIRY_DT": ["25-Jul-2024", "25-Jul-2024", "25-Jul-2024"],
            "STRIKE_PR": [52000.0, 0.0, 800.0],
            "OPTION_TYP": ["PE", "XX", "CE"],
            "OPEN": [200.0, 52100.0, 5.0],
            "HIGH": [220.0, 52200.0, 6.0],
            "LOW": [180.0, 52000.0, 4.0],
            "CLOSE": [210.0, 52150.0, 5.5],
            "SETTLE_PR": [209.0, 52150.0, 5.4],
            "CONTRACTS": [12, 3, 50],
            "OPEN_INT": [900, 100, 1000],
            "TIMESTAMP": ["08-JUL-2024", "08-JUL-2024", "08-JUL-2024"],
            "UNDERLYING_VALUE": [52100.0, 52100.0, 810.0],
        }
    )
    out = normalize_legacy(frame, {"NIFTY", "BANKNIFTY"})
    assert set(out["symbol"]) == {"BANKNIFTY"}
    assert set(out["instrument_type"]) == {"OPTIDX", "FUTIDX"}
    assert len(out) == 2


def test_holiday_date_guard_rejects_mismatched_traddt() -> None:
    frame = pd.DataFrame({"TradDt": ["2024-07-05", "2024-07-05"], "x": [1, 2]})
    with pytest.raises(ValueError, match="Holiday/mismatch"):
        assert_trade_date_matches(frame, date(2024, 7, 8))
    ok = pd.DataFrame({"TradDt": ["2024-07-08", "2024-07-08"]})
    assert assert_trade_date_matches(ok, date(2024, 7, 8)) == date(2024, 7, 8)
