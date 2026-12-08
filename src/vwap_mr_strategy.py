"""Intraday VWAP-band mean-reversion strategy for NSE bars.

Evaluates stretched deviations from session-anchored VWAP using a rolling
root-mean-square deviation band and RSI extremes on bar ``t`` for next-bar
execution on bar ``t + 1``. Exits target session VWAP (or a fixed R:R
multiple), an ATR-based stop, or the 15:15 IST intraday square-off.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VwapMrConfig:
    """Immutable indicator, entry, and risk parameters for VWAP mean reversion."""

    band_window: int = 20
    band_mult: float = 1.5
    rsi_period: int = 14
    rsi_long_oversold: float = 35.0
    rsi_short_overbought: float = 65.0
    atr_period: int = 14
    stop_atr_mult: float = 1.5
    target_mode: str = "vwap"
    rr_ratio: float = 1.2
    volume_mult: float = 0.8
    allow_short: bool = True
    entry_start_time: str = "09:30"
    entry_end_time: str = "15:10"
    square_off_time: str = "15:15"
    exit_on: str = "intrabar"
    allowed_regimes: tuple[str, ...] | None = None
    regime_size_scales: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.band_window < 2:
            raise ValueError("band_window must be >= 2")
        if self.band_mult <= 0:
            raise ValueError("band_mult must be positive")
        if self.rsi_period < 1 or self.atr_period < 1:
            raise ValueError("rsi_period and atr_period must be >= 1")
        if not (0 <= self.rsi_long_oversold < self.rsi_short_overbought <= 100):
            raise ValueError("RSI thresholds must satisfy 0 <= long_oversold < short_overbought <= 100")
        if self.stop_atr_mult <= 0 or self.rr_ratio <= 0:
            raise ValueError("stop_atr_mult and rr_ratio must be positive")
        if self.volume_mult < 0:
            raise ValueError("volume_mult must be >= 0")
        if self.target_mode not in {"vwap", "rr"}:
            raise ValueError("target_mode must be 'vwap' or 'rr'")
        if self.exit_on not in {"intrabar", "close"}:
            raise ValueError("exit_on must be 'intrabar' or 'close'")
        entry_start = pd.to_datetime(self.entry_start_time, format="%H:%M").time()
        entry_end = pd.to_datetime(self.entry_end_time, format="%H:%M").time()
        square_off = pd.to_datetime(self.square_off_time, format="%H:%M").time()
        if not (entry_start < entry_end <= square_off):
            raise ValueError("Must satisfy entry_start_time < entry_end_time <= square_off_time")
        seen: set[str] = set()
        for name, scale in self.regime_size_scales:
            if name in seen:
                raise ValueError(f"duplicate regime scale for {name}")
            seen.add(name)
            if scale < 0:
                raise ValueError("regime size scales must be >= 0")


def compute_mr_indicators(df: pd.DataFrame, cfg: VwapMrConfig) -> pd.DataFrame:
    """Compute session VWAP, rolling deviation band, RSI, ATR, and volume baseline."""

    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    d = df.copy()
    close = d["close"].astype(float)
    high = d["high"].astype(float)
    low = d["low"].astype(float)
    vol = d["volume"].astype(float).replace(0, np.nan)

    session_date = d["timestamp"].dt.date
    tp = (high + low + close) / 3.0
    cum_pv = (tp * vol).groupby(session_date).cumsum()
    cum_v = vol.groupby(session_date).cumsum()
    d["vwap"] = (cum_pv / cum_v).ffill().fillna(close)

    sq_dev = (close - d["vwap"]) ** 2
    d["band_std"] = np.sqrt(sq_dev.rolling(cfg.band_window, min_periods=5).mean()).ffill().fillna(0.0)
    d["upper_band"] = d["vwap"] + cfg.band_mult * d["band_std"]
    d["lower_band"] = d["vwap"] - cfg.band_mult * d["band_std"]

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / cfg.rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / cfg.rsi_period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    d["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr"] = tr.rolling(cfg.atr_period, min_periods=1).mean().bfill()
    d["vol_ma"] = d["volume"].astype(float).rolling(20, min_periods=1).mean()
    return d


def generate_vwap_mr_setups(
    df: pd.DataFrame, cfg: VwapMrConfig | None = None
) -> pd.DataFrame:
    """Generate causal long and short VWAP-band mean-reversion setups on bar ``t``."""

    cfg = cfg or VwapMrConfig()
    d = compute_mr_indicators(df, cfg)

    t = d["timestamp"].dt.time
    start_t = pd.to_datetime(cfg.entry_start_time, format="%H:%M").time()
    end_t = pd.to_datetime(cfg.entry_end_time, format="%H:%M").time()
    sq_t = pd.to_datetime(cfg.square_off_time, format="%H:%M").time()

    in_window = (t >= start_t) & (t < end_t)
    vol_ok = d["volume"].astype(float) >= (d["vol_ma"] * cfg.volume_mult)
    valid_band = d["band_std"] > 0.0

    long_cond = in_window & valid_band & vol_ok & (d["close"] <= d["lower_band"]) & (d["rsi"] <= cfg.rsi_long_oversold)
    short_cond = (
        in_window & valid_band & vol_ok & (d["close"] >= d["upper_band"]) & (d["rsi"] >= cfg.rsi_short_overbought)
        if cfg.allow_short
        else pd.Series(False, index=d.index)
    )

    both = long_cond & short_cond
    d["setup_long"] = (long_cond & ~both).fillna(False)
    d["setup_short"] = (short_cond & ~both).fillna(False)

    stop_dist = (d["atr"] * cfg.stop_atr_mult).clip(lower=0.05)
    entry_ref = d["close"].astype(float)
    d["entry_ref"] = entry_ref
    d["stop_long_ref"] = entry_ref - stop_dist
    d["stop_short_ref"] = entry_ref + stop_dist

    if cfg.target_mode == "vwap":
        d["target_long_ref"] = np.where(
            d["vwap"] > entry_ref, d["vwap"], entry_ref + stop_dist * cfg.rr_ratio
        )
        d["target_short_ref"] = np.where(
            d["vwap"] < entry_ref, d["vwap"], entry_ref - stop_dist * cfg.rr_ratio
        )
    else:
        d["target_long_ref"] = entry_ref + stop_dist * cfg.rr_ratio
        d["target_short_ref"] = entry_ref - stop_dist * cfg.rr_ratio

    d["long_entry"] = entry_ref
    d["long_stop"] = d["stop_long_ref"]
    d["long_target"] = d["target_long_ref"]
    d["short_entry"] = entry_ref
    d["short_stop"] = d["stop_short_ref"]
    d["short_target"] = d["target_short_ref"]
    d["square_off_bar"] = t >= sq_t
    return d
