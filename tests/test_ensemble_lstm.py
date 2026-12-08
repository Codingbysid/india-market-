"""Majority vote, the 09:20 entry gate, and causal LSTM predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import make_synthetic_nse_15m
from src.diagnostics import generate_oos_report
from src.ensemble import EnsembleConfig, compute_agent_votes
from src.lstm_agent import LstmAgentConfig, LstmSignalAgent
from src.metrics import compute_performance_metrics
from src.walk_forward import run_walk_forward


def _rising_frame(n: int = 40) -> pd.DataFrame:
    start = pd.Timestamp("2024-04-15 09:15", tz="Asia/Kolkata")
    stamps = pd.date_range(start, periods=n, freq="15min")
    close = pd.Series(100.0 + np.arange(n), dtype=float)
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1_000,
            "rsi": 70.0,
            "macd_hist": 0.4,
            "setup_long": True,
            "setup_short": False,
        }
    )


def test_majority_vote_needs_the_configured_threshold() -> None:
    frame = _rising_frame()
    agreed = compute_agent_votes(frame, EnsembleConfig(min_votes=3), lstm_votes=pd.Series(1, index=frame.index))
    # SMA5/13/26 are defined only after the slow window. Those bars have all five agents long.
    ready = agreed.iloc[26]
    assert int(ready["vote_sum"]) == 5
    assert int(ready["ensemble_signal"]) == 0  # 09:15 + 26*15min is still checked below; time gate is separate

    thin = frame.copy()
    thin["macd_hist"] = 0.0
    thin["setup_long"] = False
    thin["rsi"] = 70.0
    two_votes = compute_agent_votes(thin, EnsembleConfig(min_votes=3), lstm_votes=pd.Series(0, index=thin.index))
    assert int(two_votes.iloc[-1]["vote_sma"]) == 1
    assert int(two_votes.iloc[-1]["vote_rsi"]) == 1
    assert int(two_votes.iloc[-1]["vote_sum"]) == 2
    assert int(two_votes.iloc[-1]["ensemble_signal"]) == 0

    three = thin.copy()
    three["macd_hist"] = 0.2
    three_votes = compute_agent_votes(three, EnsembleConfig(min_votes=3), lstm_votes=pd.Series(0, index=three.index))
    assert int(three_votes.iloc[-1]["vote_sum"]) == 3


def test_entries_are_blocked_before_0920_and_at_square_off() -> None:
    frame = _rising_frame()
    frame.loc[frame.index[-4], "timestamp"] = pd.Timestamp("2024-04-16 09:15", tz="Asia/Kolkata")
    frame.loc[frame.index[-3], "timestamp"] = pd.Timestamp("2024-04-16 09:20", tz="Asia/Kolkata")
    frame.loc[frame.index[-2], "timestamp"] = pd.Timestamp("2024-04-16 15:00", tz="Asia/Kolkata")
    frame.loc[frame.index[-1], "timestamp"] = pd.Timestamp("2024-04-16 15:15", tz="Asia/Kolkata")
    voted = compute_agent_votes(frame, EnsembleConfig(min_votes=3), lstm_votes=pd.Series(1, index=frame.index))
    signals = voted["ensemble_signal"].iloc[-4:].tolist()
    assert signals == [0, 1, 1, 0]
    assert int(voted.iloc[-4]["vote_sum"]) >= 3


def test_short_majority_is_symmetric() -> None:
    frame = _rising_frame()
    frame["close"] = 200.0 - np.arange(len(frame))
    frame["rsi"] = 30.0
    frame["macd_hist"] = -0.3
    frame["setup_long"] = False
    frame["setup_short"] = True
    frame.loc[frame.index[-1], "timestamp"] = pd.Timestamp("2024-04-16 10:00", tz="Asia/Kolkata")
    voted = compute_agent_votes(frame, EnsembleConfig(min_votes=3), lstm_votes=pd.Series(-1, index=frame.index))
    assert int(voted.iloc[-1]["vote_sum"]) == -5
    assert int(voted.iloc[-1]["ensemble_signal"]) == -1


def test_lstm_predictions_do_not_change_when_future_bars_change() -> None:
    rng = np.random.default_rng(7)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.35, size=90))
    stamps = pd.date_range("2024-04-15 09:30", periods=90, freq="15min", tz="Asia/Kolkata")
    frame = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": close,
            "high": close + 0.4,
            "low": close - 0.4,
            "close": close,
            "volume": 1_000,
        }
    )
    agent = LstmSignalAgent(LstmAgentConfig(seq_len=8, epochs=3, backend="numpy", prob_threshold=0.5))
    agent.fit(frame.iloc[:55])
    assert agent.backend_used == "numpy"
    test = frame.iloc[55:].reset_index(drop=True)
    original = agent.predict_votes(test)

    cut = 14
    mutated = test.copy()
    mutated.loc[cut:, ["open", "high", "low", "close"]] *= 1.7
    changed = agent.predict_votes(mutated)
    assert original.iloc[:cut].tolist() == changed.iloc[:cut].tolist()
    assert any(value != 0 for value in original.iloc[:cut].tolist())

    longer = pd.concat([test, test.iloc[:6]], ignore_index=True)
    longer.loc[len(test) :, ["open", "high", "low", "close"]] *= 2.4
    extended = agent.predict_votes(longer)
    assert extended.iloc[: len(test)].tolist() == original.tolist()


def test_weapon_candle_hard_gate_blocks_standalone_majority() -> None:
    frame = _rising_frame()
    frame["setup_long"] = False
    frame["setup_short"] = False
    frame["rsi"] = 70.0
    frame["macd_hist"] = 0.4
    frame.loc[frame.index[-1], "timestamp"] = pd.Timestamp("2024-04-16 10:00", tz="Asia/Kolkata")
    gated = compute_agent_votes(
        frame,
        EnsembleConfig(min_votes=3, require_weapon_candle=True),
        lstm_votes=pd.Series(1, index=frame.index),
    )
    assert int(gated.iloc[-1]["vote_weapon"]) == 0
    assert int(gated.iloc[-1]["vote_sum"]) >= 3
    assert int(gated.iloc[-1]["ensemble_signal"]) == 0

    ungated = compute_agent_votes(
        frame,
        EnsembleConfig(min_votes=3, require_weapon_candle=False),
        lstm_votes=pd.Series(1, index=frame.index),
    )
    assert int(ungated.iloc[-1]["ensemble_signal"]) == 1

    armed = frame.copy()
    armed["setup_long"] = True
    confirmed = compute_agent_votes(
        armed,
        EnsembleConfig(min_votes=3, require_weapon_candle=True),
        lstm_votes=pd.Series(1, index=armed.index),
    )
    assert int(confirmed.iloc[-1]["vote_weapon"]) == 1
    assert int(confirmed.iloc[-1]["ensemble_signal"]) == 1


def test_tail_metrics_and_ensemble_walk_forward(tmp_path) -> None:
    equity = pd.Series([100.0, 110.0, 90.0, 120.0, 80.0])
    stamps = pd.Series(pd.date_range("2024-04-15", periods=5, freq="D", tz="Asia/Kolkata"))
    stats = compute_performance_metrics(equity, stamps, [10.0, -20.0, 30.0], 100.0)
    assert "avg_daily_return_pct" in stats
    assert "skewness" in stats
    assert "kurtosis" in stats
    assert stats["skewness"] != 0.0

    frame = make_synthetic_nse_15m(bars=90, seed=3)
    report, folds = run_walk_forward(
        frame,
        train_bars=40,
        purge_bars=8,
        test_bars=20,
        step_bars=20,
        initial_capital=100_000.0,
        contracts=1,
        param_grid=[],
        audit_path=None,
        use_ensemble=True,
        lstm_cfg=LstmAgentConfig(seq_len=8, epochs=2, backend="numpy"),
    )
    assert report["oos_label"] == "Ensemble + HMM OOS"
    assert len(report["equity_curves"]["buy_hold_oos"]) == len(report["equity_curves"]["tuned_oos"])
    assert "skewness" in report["buy_hold_oos"]
    assert "kurtosis" in report["tuned_oos"]
    assert "buy_hold_oos_pnl_inr" in folds.columns

    written = generate_oos_report(report, folds, tmp_path / "oos_diagnostics.html")
    html = written.read_text(encoding="utf-8")
    assert "Buy and Hold" in html
    assert "skewness" in html
    assert "avg_daily_return_pct" in html
