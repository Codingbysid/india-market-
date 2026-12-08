"""Majority vote across the weapon candle and the Sahu technical agents.

A bar becomes LONG or SHORT only when at least ``min_votes`` agents agree and
the bar sits inside the entry window. With ``require_weapon_candle=True`` (the
default), RSI, SMA, MACD, and LSTM may only confirm or veto a weapon-candle
setup; they cannot invent a standalone trade. The default window is 09:20
through 15:15 IST. 15:15 itself is excluded because that is the square-off bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EnsembleConfig:
    rsi_long_thresh: float = 60.0
    rsi_short_thresh: float = 40.0
    sma_fast: int = 5
    sma_mid: int = 13
    sma_slow: int = 26
    min_votes: int = 3
    require_weapon_candle: bool = True
    entry_start_time: str = "09:20"
    entry_end_time: str = "15:15"

    def __post_init__(self) -> None:
        if self.min_votes < 1:
            raise ValueError("min_votes must be >= 1")
        if self.sma_fast < 1 or self.sma_mid < 1 or self.sma_slow < 1:
            raise ValueError("SMA windows must be >= 1")
        start = pd.to_datetime(self.entry_start_time, format="%H:%M").time()
        end = pd.to_datetime(self.entry_end_time, format="%H:%M").time()
        if start >= end:
            raise ValueError("entry_start_time must be earlier than entry_end_time")


def apply_ensemble_gate(out: pd.DataFrame, cfg: EnsembleConfig) -> pd.DataFrame:
    """Apply the entry window and optional weapon-candle hard gate to ``vote_sum``."""

    clock = pd.to_datetime(out["timestamp"]).dt.time
    start_t = pd.to_datetime(cfg.entry_start_time, format="%H:%M").time()
    end_t = pd.to_datetime(cfg.entry_end_time, format="%H:%M").time()
    in_window = (clock >= start_t) & (clock < end_t)
    if cfg.require_weapon_candle:
        long_gate = out["vote_weapon"].eq(1)
        short_gate = out["vote_weapon"].eq(-1)
    else:
        long_gate = pd.Series(True, index=out.index)
        short_gate = pd.Series(True, index=out.index)
    out["ensemble_signal"] = np.where(
        in_window & long_gate & (out["vote_sum"] >= cfg.min_votes),
        1,
        np.where(in_window & short_gate & (out["vote_sum"] <= -cfg.min_votes), -1, 0),
    ).astype(int)
    return out


def compute_agent_votes(
    df: pd.DataFrame,
    cfg: EnsembleConfig | None = None,
    lstm_votes: pd.Series | None = None,
) -> pd.DataFrame:
    """Attach one column per agent and the majority-vote ``ensemble_signal``.

    ``df`` needs ``close``, ``timestamp``, and ``rsi``. ``macd_hist`` is used
    when present (MACD line minus signal). ``setup_long`` and ``setup_short``
    are the weapon-candle votes. ``lstm_votes`` is optional and must match the
    row count when supplied.
    """

    cfg = cfg or EnsembleConfig()
    out = df.copy()
    close = out["close"].astype(float)

    out["vote_rsi"] = np.where(
        out["rsi"] > cfg.rsi_long_thresh,
        1,
        np.where(out["rsi"] < cfg.rsi_short_thresh, -1, 0),
    )

    sma_fast = close.rolling(cfg.sma_fast, min_periods=cfg.sma_fast).mean()
    sma_mid = close.rolling(cfg.sma_mid, min_periods=cfg.sma_mid).mean()
    sma_slow = close.rolling(cfg.sma_slow, min_periods=cfg.sma_slow).mean()
    long_sma = (sma_fast > sma_mid) & (sma_fast > sma_slow)
    short_sma = (sma_fast < sma_mid) & (sma_fast < sma_slow)
    out["vote_sma"] = np.where(long_sma, 1, np.where(short_sma, -1, 0))

    if "macd_hist" in out.columns:
        hist = out["macd_hist"].astype(float)
    else:
        macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        hist = macd - macd.ewm(span=9, adjust=False).mean()
    out["vote_macd"] = np.where(hist > 0, 1, np.where(hist < 0, -1, 0))

    weapon_long = out["setup_long"].astype(bool).astype(int) if "setup_long" in out.columns else 0
    weapon_short = out["setup_short"].astype(bool).astype(int) if "setup_short" in out.columns else 0
    out["vote_weapon"] = weapon_long - weapon_short

    if lstm_votes is not None:
        aligned = pd.Series(lstm_votes).reset_index(drop=True)
        if len(aligned) != len(out):
            raise ValueError("lstm_votes length must match the bar frame")
        out["vote_lstm"] = aligned.fillna(0).astype(int).to_numpy()
    else:
        out["vote_lstm"] = 0

    vote_cols = ["vote_rsi", "vote_sma", "vote_macd", "vote_weapon", "vote_lstm"]
    out["vote_sum"] = out[vote_cols].sum(axis=1)
    return apply_ensemble_gate(out, cfg)