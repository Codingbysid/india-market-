"""Multi-day Trend-Pullback Swing strategy for 60m and Daily NSE bars.

Identifies pullbacks within an established EMA trend (``ema_fast > ema_slow``)
that dip to ``ema_fast`` or ``rsi_pullback`` and reclaim ``ema_fast`` with a
bullish bar. Evaluates signals on bar ``t`` for next-bar open entry on ``t+1``,
using ATR-scaled initial stops, R:R targets, and an optional ATR trailing stop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SwingConfig:
    """Immutable trend-pullback swing parameters."""

    ema_fast: int = 20
    ema_slow: int = 50
    rsi_period: int = 14
    rsi_pullback: float = 45.0
    rsi_short_pullback: float = 55.0
    atr_period: int = 14
    stop_atr_mult: float = 1.5
    rr_ratio: float = 2.5
    trail_atr_mult: float | None = 2.0
    allow_short: bool = False
    square_off_time: str = "15:15"
    exit_on: str = "intrabar"
    allowed_regimes: tuple[str, ...] | None = None
    regime_size_scales: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if not (1 <= self.ema_fast < self.ema_slow):
            raise ValueError("Must satisfy 1 <= ema_fast < ema_slow")
        if self.rsi_period < 1 or self.atr_period < 1:
            raise ValueError("rsi_period and atr_period must be >= 1")
        if not (0.0 < self.rsi_pullback < 100.0):
            raise ValueError("rsi_pullback must satisfy 0 < rsi_pullback < 100")
        if not (0.0 < self.rsi_short_pullback < 100.0):
            raise ValueError("rsi_short_pullback must satisfy 0 < rsi_short_pullback < 100")
        if self.stop_atr_mult <= 0 or self.rr_ratio <= 0:
            raise ValueError("stop_atr_mult and rr_ratio must be positive")
        if self.trail_atr_mult is not None and self.trail_atr_mult < 0:
            raise ValueError("trail_atr_mult must be >= 0 or None")
        if self.exit_on not in {"intrabar", "close"}:
            raise ValueError("exit_on must be 'intrabar' or 'close'")
        pd.to_datetime(self.square_off_time, format="%H:%M").time()
        seen: set[str] = set()
        for name, scale in self.regime_size_scales:
            if name in seen:
                raise ValueError(f"duplicate regime scale for {name}")
            seen.add(name)
            if scale < 0:
                raise ValueError("regime size scales must be >= 0")


def compute_swing_indicators(df: pd.DataFrame, cfg: SwingConfig) -> pd.DataFrame:
    """Compute fast/slow EMAs, Wilder RSI, and Wilder ATR."""

    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    d = df.copy()
    close = d["close"].astype(float)
    high = d["high"].astype(float)
    low = d["low"].astype(float)

    d["ema_fast"] = close.ewm(span=cfg.ema_fast, adjust=False).mean()
    d["ema_slow"] = close.ewm(span=cfg.ema_slow, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / cfg.rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / cfg.rsi_period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    d["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    prev_close = close.shift(1).fillna(close)
    true_range = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr"] = true_range.ewm(alpha=1.0 / cfg.atr_period, adjust=False).mean()
    return d


def generate_swing_setups(df: pd.DataFrame, cfg: SwingConfig | None = None) -> pd.DataFrame:
    """Generate causal trend-pullback swing setups on bar ``t``."""

    cfg = cfg or SwingConfig()
    d = compute_swing_indicators(df, cfg)

    open_px = d["open"].astype(float)
    high = d["high"].astype(float)
    low = d["low"].astype(float)
    close = d["close"].astype(float)

    long_trend = (close > d["ema_slow"]) & (d["ema_fast"] > d["ema_slow"])
    long_pullback = (low <= d["ema_fast"]) | (d["rsi"] <= cfg.rsi_pullback) | (
        d["rsi"].shift(1) <= cfg.rsi_pullback
    )
    long_reclaim = (close > d["ema_fast"]) & (close > open_px)
    long_cond = long_trend & long_pullback & long_reclaim

    if cfg.allow_short:
        short_trend = (close < d["ema_slow"]) & (d["ema_fast"] < d["ema_slow"])
        short_pullback = (
            (high >= d["ema_fast"])
            | (d["rsi"] >= cfg.rsi_short_pullback)
            | (d["rsi"].shift(1) >= cfg.rsi_short_pullback)
        )
        short_reclaim = (close < d["ema_fast"]) & (close < open_px)
        short_cond = short_trend & short_pullback & short_reclaim
    else:
        short_cond = pd.Series(False, index=d.index)

    both = long_cond & short_cond
    d["setup_long"] = (long_cond & ~both).fillna(False)
    d["setup_short"] = (short_cond & ~both).fillna(False)

    stop_dist = (d["atr"].fillna(0.0) * cfg.stop_atr_mult).clip(lower=0.05)
    entry_ref = close
    d["entry_ref"] = entry_ref
    d["long_entry"] = entry_ref
    d["long_stop"] = entry_ref - stop_dist
    d["long_target"] = entry_ref + stop_dist * cfg.rr_ratio
    d["short_entry"] = entry_ref
    d["short_stop"] = entry_ref + stop_dist
    d["short_target"] = entry_ref - stop_dist * cfg.rr_ratio
    d["stop_ref"] = d["long_stop"]
    d["target_ref"] = d["long_target"]
    d["stop_short_ref"] = d["short_stop"]
    d["target_short_ref"] = d["short_target"]

    cutoff = pd.to_datetime(cfg.square_off_time, format="%H:%M").time()
    d["square_off_bar"] = d["timestamp"].dt.time >= cutoff
    return d
