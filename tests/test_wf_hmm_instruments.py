"""CSV loading, option delta, purged walk-forward, and HMM label order."""

from __future__ import annotations

from datetime import time

import pandas as pd
import pytest

from src.backtest import make_synthetic_nse_15m, run_backtest
from src.compliance_risk import SebiGuardrails
from src.data_loader import load_nse_market_data
from src.data_scrub import scrub_nse_ohlcv
from src.hmm_regime import HmmConfig, MarketRegimeHMM, order_states
from src.instruments import (
    InstrumentSpec,
    bs_call_delta,
    bs_price,
    bs_put_delta,
    implied_vol,
    resolve_observed_delta,
)
from src.strategy import ConfluenceConfig
from src.walk_forward import run_walk_forward


def _forced_bars() -> pd.DataFrame:
    start = pd.Timestamp("2024-04-15 09:15", tz="Asia/Kolkata")
    stamps = pd.date_range(start, periods=25, freq="15min")
    frame = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": 99.0,
            "high": 100.5,
            "low": 98.5,
            "close": 100.0,
            "volume": 1_000.0,
            "underlying_close": 20_000.0,
            "delta": 0.25,
        }
    )
    frame.loc[6, ["open", "high", "low", "close"]] = [99.0, 101.0, 98.0, 100.0]
    frame.loc[7, ["open", "high", "low", "close"]] = [101.0, 106.0, 100.0, 104.0]
    return frame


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
    out["square_off_bar"] = out["timestamp"].dt.time >= time(15, 15)
    return out


def test_load_csv_keeps_option_fields_and_drops_the_out_of_session_bar(tmp_path) -> None:
    path = tmp_path / "nifty.csv"
    path.write_text(
        "\n".join(
            [
                "Datetime,Open,High,Low,Close,Volume,open_interest,delta,iv,spot,strike,option_type",
                "2024-04-15 09:15:00,100,101,99,100,10,1000,0.4,0.18,22000,22100,CE",
                "2024-04-15 09:15:00,100,102,99,101,12,1100,0.42,0.19,22010,22100,CE",
                "2024-04-15 08:00:00,100,101,99,100,12,1100,0.42,0.19,22010,22100,CE",
                "2024-04-13 10:00:00,100,101,99,100,12,1100,0.4,0.18,22000,22100,CE",
            ]
        ),
        encoding="utf-8",
    )
    clean, report = load_nse_market_data(path)
    assert report.dropped_duplicates == 1
    assert report.dropped_outside_session == 2
    assert len(clean) == 1
    assert clean.loc[0, "close"] == pytest.approx(101)
    assert clean.loc[0, "oi"] == pytest.approx(1100)
    assert clean.loc[0, "delta"] == pytest.approx(0.42)
    assert clean.loc[0, "underlying_close"] == pytest.approx(22010)
    assert clean.loc[0, "option_type"] == "CE"
    with pytest.raises(FileNotFoundError):
        load_nse_market_data(tmp_path / "missing.csv")
    rejected = tmp_path / "notes.json"
    rejected.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_nse_market_data(rejected)


def test_option_delta_notional_and_implied_vol() -> None:
    spec = InstrumentSpec(symbol="NIFTY24APR22100CE", asset_type="OPTION", lot_size=75, default_delta=0.4)
    assert spec.position_delta(2, observed_delta=0.5) == pytest.approx(0.5 * 2 * 75)
    assert spec.notional_inr(120.0, 2, underlying_price=22_000.0, observed_delta=0.5) == pytest.approx(
        22_000 * 0.5 * 2 * 75
    )
    future = InstrumentSpec(symbol="NIFTY_FUT", asset_type="FUTURES", lot_size=75)
    assert future.notional_inr(22_000, 1) == pytest.approx(22_000 * 75)
    assert future.round_to_tick(100.03) == pytest.approx(100.05)

    call = bs_call_delta(100, 100, 1.0, 0.0, 0.2)
    assert call > 0.5
    assert bs_put_delta(100, 100, 1.0, 0.0, 0.2) == pytest.approx(call - 1.0)
    assert bs_call_delta(100, 50, 1.0, 0.0, 0.2) > 0.9
    premium = bs_price(100, 100, 0.5, 0.06, 0.22, put=False)
    assert implied_vol(premium, 100, 100, 0.5, 0.06, put=False) == pytest.approx(0.22, abs=1e-3)

    row = pd.Series(
        {
            "timestamp": pd.Timestamp("2024-04-15 10:00", tz="Asia/Kolkata"),
            "close": premium,
            "underlying_close": 100.0,
            "strike": 100.0,
            "expiry": pd.Timestamp("2024-10-15 15:30", tz="Asia/Kolkata"),
            "option_type": "CE",
        }
    )
    bare = InstrumentSpec(symbol="OPT", asset_type="OPTION", lot_size=1, default_delta=0.1)
    solved = resolve_observed_delta(row, bare, rate=0.06)
    assert solved == pytest.approx(bs_call_delta(100, 100, (row["expiry"] - row["timestamp"]).total_seconds() / (365.25 * 86400), 0.06, 0.22), abs=0.03)


def test_instrument_backtest_uses_lot_and_observed_delta(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("src.backtest.generate_setups", _fake_setups)
    option = InstrumentSpec(symbol="NIFTY_CE", asset_type="OPTION", lot_size=40, default_delta=0.1)
    guardrails = SebiGuardrails(slippage_bps=0.0, max_net_delta=100, max_notional_exposure_inr=5_000_000)
    summary, _ = run_backtest(
        _forced_bars(),
        initial_capital=100_000,
        contracts=1,
        instrument=option,
        guardrails=guardrails,
        audit_path=tmp_path / "audit.jsonl",
        already_scrubbed=True,
    )
    assert summary["total_trades"] == 1
    assert summary["max_abs_delta"] == pytest.approx(0.25 * 40)
    assert summary["max_notional_inr"] == pytest.approx(20_000 * 0.25 * 40)


def test_regime_gate_blocks_without_zeroing_volume(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("src.backtest.generate_setups", _fake_setups)
    bars = _forced_bars()
    regimes = pd.Series(["TREND_DRIFT"] * len(bars))
    regimes.iloc[5] = "HIGH_VOL_CHOP"
    blocked, _ = run_backtest(
        bars,
        qty=10,
        unit_delta=0.05,
        regime_series=regimes,
        allowed_regimes=("TREND_DRIFT",),
        guardrails=SebiGuardrails(slippage_bps=0.0),
        audit_path=tmp_path / "blocked.jsonl",
        already_scrubbed=True,
    )
    opened, frame = run_backtest(
        bars,
        qty=10,
        unit_delta=0.05,
        regime_series=regimes,
        allowed_regimes=("TREND_DRIFT", "HIGH_VOL_CHOP"),
        guardrails=SebiGuardrails(slippage_bps=0.0),
        audit_path=tmp_path / "open.jsonl",
        already_scrubbed=True,
    )
    assert blocked["total_trades"] == 0
    assert opened["total_trades"] == 1
    assert frame["volume"].iloc[5] == pytest.approx(1_000)


def test_hmm_orders_states_by_volatility_and_is_causal() -> None:
    assert order_states([5.0, 1.0, 3.0], [0.0, 0.2, 0.1]) == {
        1: "LOW_VOL_RANGE",
        2: "TREND_DRIFT",
        0: "HIGH_VOL_CHOP",
    }
    frame = _regime_frame()
    model = MarketRegimeHMM(HmmConfig(n_states=3, n_iter=25, n_restarts=3, random_state=1)).fit(frame)
    labels = model.predict_regimes(frame)
    assert set(model.state_to_label.values()) == {"LOW_VOL_RANGE", "TREND_DRIFT", "HIGH_VOL_CHOP"}
    features = MarketRegimeHMM.build_features(frame)
    means = {name: float(features.loc[labels == name, "roll_vol"].mean()) for name in set(labels)}
    assert means["LOW_VOL_RANGE"] <= means["TREND_DRIFT"] <= means["HIGH_VOL_CHOP"]

    fitted = MarketRegimeHMM(HmmConfig(n_iter=15, n_restarts=2, random_state=1)).fit(frame.iloc[:150])
    held_out = frame.iloc[150:]
    full = fitted.predict_regimes(held_out)
    early = fitted.predict_regimes(held_out.iloc[:40])
    assert list(early) == list(full.iloc[:40])


def test_walk_forward_purges_train_from_test_and_fits_only_on_train(tmp_path, monkeypatch) -> None:
    frame = make_synthetic_nse_15m(160, seed=3)
    seen: list[pd.DataFrame] = []
    original = MarketRegimeHMM.fit

    def _record(self, train_df):
        seen.append(train_df.copy())
        return original(self, train_df)

    monkeypatch.setattr(MarketRegimeHMM, "fit", _record)
    grid = [(40.0, 70.0, 1.0, 1.0, ("TREND_DRIFT", "LOW_VOL_RANGE"))]
    report, folds = run_walk_forward(
        frame,
        train_bars=60,
        purge_bars=12,
        test_bars=30,
        step_bars=40,
        contracts=1,
        param_grid=grid,
        hmm_cfg=HmmConfig(n_iter=8, n_restarts=1, random_state=1),
        audit_path=tmp_path / "wf.jsonl",
        mode="rolling",
    )
    assert report["lift"]["folds_evaluated"] == 2
    assert report["lift"]["audit_chain_valid"] == 1.0
    assert len(seen) == 2
    clean, _ = scrub_nse_ohlcv(frame)
    for fold_id, train_df in enumerate(seen):
        train_end = pd.Timestamp(folds.loc[fold_id, "train_end"])
        test_start = pd.Timestamp(folds.loc[fold_id, "test_start"])
        train_pos = int(clean.index[clean["timestamp"] == train_end][0])
        test_pos = int(clean.index[clean["timestamp"] == test_start][0])
        assert test_pos - train_pos - 1 == 12
        assert train_df["timestamp"].max() < test_start
        assert set(train_df["timestamp"]).isdisjoint(set(clean.iloc[test_pos : test_pos + 30]["timestamp"]))

    expanding, expanding_folds = run_walk_forward(
        frame,
        train_bars=40,
        purge_bars=5,
        test_bars=20,
        step_bars=20,
        contracts=1,
        param_grid=grid,
        hmm_cfg=HmmConfig(n_iter=5, n_restarts=1, random_state=1),
        audit_path=None,
        mode="expanding",
    )
    assert expanding["lift"]["folds_evaluated"] >= 2
    assert expanding_folds["train_start"].nunique() == 1
    assert "stability" in report
    assert report["stability"]["rr_ratio_unique"] == 1.0


def test_walk_forward_aggregates_trade_level_pnls_and_zero_cost(tmp_path) -> None:
    from src.backtest import run_backtest
    from src.compliance_risk import SebiGuardrails, estimate_indian_txn_costs, make_zero_cost_guardrails

    zero = make_zero_cost_guardrails(SebiGuardrails())
    assert zero.slippage_bps == 0.0
    assert zero.stt_rate == 0.0
    assert zero.exchange_txn_rate == 0.0
    assert zero.sebi_fee_per_crore == 0.0
    assert zero.stamp_duty_rate == 0.0
    assert zero.gst_rate == 0.0
    assert estimate_indian_txn_costs(100_000.0, 100_500.0, zero) == 0.0

    frame = make_synthetic_nse_15m(120, seed=5)
    grid = [(40.0, 70.0, 1.0, 1.0, ("TREND_DRIFT", "LOW_VOL_RANGE"))]
    report, folds = run_walk_forward(
        frame,
        train_bars=40,
        purge_bars=8,
        test_bars=20,
        step_bars=20,
        contracts=1,
        param_grid=grid,
        hmm_cfg=HmmConfig(n_iter=5, n_restarts=1, random_state=1),
        audit_path=None,
        mode="rolling",
    )
    assert report["tuned_oos"]["total_trades"] == pytest.approx(float(folds["tuned_trades"].sum()))
    assert report["baseline_oos"]["total_trades"] == pytest.approx(float(folds["baseline_trades"].sum()))

    metrics, out = run_backtest(
        frame.iloc[:80].reset_index(drop=True),
        qty=10,
        unit_delta=0.05,
        guardrails=SebiGuardrails(slippage_bps=5.0, stt_rate=0.00025),
        audit_path=None,
        already_scrubbed=True,
        zero_cost=True,
    )
    assert "trade_pnls" in out.attrs
    assert metrics["total_trades"] == pytest.approx(float(len(out.attrs["trade_pnls"])))
    assert all(isinstance(pnl, float) for pnl in out.attrs["trade_pnls"])


def _regime_frame() -> pd.DataFrame:
    """Three sessions-worth of bars whose return volatility steps up by block."""

    import numpy as np

    stamps = make_synthetic_nse_15m(240, seed=1)["timestamp"]
    rng = np.random.default_rng(1)
    scales = np.array([0.0004] * 80 + [0.004] * 80 + [0.02] * 80)
    shocks = rng.normal(0.0, 1.0, size=len(scales)) * scales
    close = 22_000.0 * np.cumprod(1.0 + shocks)
    open_px = np.roll(close, 1)
    open_px[0] = 22_000.0
    width = np.abs(shocks) * close + 1.0
    return pd.DataFrame(
        {
            "timestamp": stamps.to_numpy(),
            "open": open_px,
            "high": np.maximum(open_px, close) + width,
            "low": np.minimum(open_px, close) - width,
            "close": close,
            "volume": 100_000,
        }
    )
