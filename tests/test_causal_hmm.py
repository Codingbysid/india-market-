"""The regime label at bar t is unchanged if bars after t are edited or extended."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import make_synthetic_nse_15m
from src.hmm_regime import HmmConfig, MarketRegimeHMM, causal_forward_filter


def _params(seed: int = 0):
    rng = np.random.default_rng(seed)
    means = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [-1.0, 0.5, 2.0]])
    covars = np.full((3, 3), 0.4)
    transmat = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.1, 0.1, 0.8],
        ]
    )
    startprob = np.array([0.5, 0.3, 0.2])
    features = rng.normal(size=(40, 3))
    return features, startprob, transmat, means, covars


def test_forward_filter_is_bit_identical_when_the_future_changes() -> None:
    features, startprob, transmat, means, covars = _params()
    states, probs = causal_forward_filter(features, startprob, transmat, means, covars)
    prefix_states, prefix_probs = causal_forward_filter(features[:15], startprob, transmat, means, covars)
    assert np.array_equal(states[:15], prefix_states)
    assert np.array_equal(probs[:15], prefix_probs)

    mutated = features.copy()
    mutated[15:] += 8.0
    mutated_states, mutated_probs = causal_forward_filter(mutated, startprob, transmat, means, covars)
    assert np.array_equal(states[:15], mutated_states[:15])
    assert np.array_equal(probs[:15], mutated_probs[:15])

    extra = np.vstack([features, np.full((12, 3), 5.0)])
    extended_states, extended_probs = causal_forward_filter(extra, startprob, transmat, means, covars)
    assert np.array_equal(states, extended_states[: len(features)])
    assert np.array_equal(probs, extended_probs[: len(features)])


def test_regime_labels_ignore_future_bars() -> None:
    frame = make_synthetic_nse_15m(140, seed=4)
    model = MarketRegimeHMM(HmmConfig(backend="numpy", n_iter=8, n_restarts=1, random_state=4)).fit(frame.iloc[:70])
    held_out = frame.iloc[70:].reset_index(drop=True)
    original = model.predict_regimes(held_out).to_numpy()

    mutated = held_out.copy()
    cut = 20
    for column in ("open", "high", "low", "close"):
        mutated.loc[cut:, column] = mutated.loc[cut:, column] * 1.8
    changed = model.predict_regimes(mutated).to_numpy()
    assert list(original[:cut]) == list(changed[:cut])

    extra_stamp = held_out["timestamp"].iloc[-1] + pd.Timedelta(days=3)
    extra = held_out.iloc[[-1]].copy()
    extra["timestamp"] = extra_stamp
    extra["close"] = extra["close"] * 3
    appended = pd.concat([held_out, extra], ignore_index=True)
    extended = model.predict_regimes(appended).to_numpy()
    assert list(original) == list(extended[: len(original)])
