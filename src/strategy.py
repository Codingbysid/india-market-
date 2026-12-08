"""Confluence Weapon strategy.

Long setup follows Mengshetti et al. (2024): the candle left of the signal has
both open and close below the 9-EMA, the signal candle closes above the 9-EMA,
and the MACD histogram is positive. The published experiment then buys the next
bar at the signal high, stops at the signal low, and targets an equal distance
(1:1). RSI (30-70) and rising participation versus a volume average are the
other confirmations described in their workflow; session VWAP is an additional
trend filter.

Short setups mirror those rules. They are an extension: the paper traded long
only. MACD defaults are the standard 12, 26, 9. The paper's tuned slow length
was 24; pass ``macd_slow=24`` to match that backtest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ConfluenceConfig:
    """Immutable indicator and signal parameters. Re-build the config to change them."""

    ema_period: int = 9
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_period: int = 14
    rsi_long_min: float = 30.0
    rsi_long_max: float = 70.0
    rsi_short_min: float = 30.0
    rsi_short_max: float = 70.0
    volume_lookback: int = 20
    volume_mult: float = 1.0
    rr_ratio: float = 1.0
    use_vwap_filter: bool = True
    use_volume_filter: bool = True
    use_rsi_filter: bool = True
    allow_short: bool = True
    square_off_time: str = "15:15"
    entry_start_time: str = "09:20"
    atr_period: int = 14
    atr_buffer: float = 0.0
    use_macd_exit: bool = False
    exit_on: str = "intrabar"
    allowed_regimes: tuple[str, ...] | None = None
    regime_size_scales: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.ema_period < 1 or self.rsi_period < 1 or self.atr_period < 1:
            raise ValueError("indicator periods must be >= 1")
        if self.macd_fast >= self.macd_slow:
            raise ValueError("macd_fast must be shorter than macd_slow")
        if self.rr_ratio <= 0:
            raise ValueError("rr_ratio must be positive")
        if self.exit_on not in {"intrabar", "close"}:
            raise ValueError("exit_on must be 'intrabar' or 'close'")
        if not (0 <= self.rsi_long_min < self.rsi_long_max <= 100):
            raise ValueError("long RSI bounds must satisfy 0 <= min < max <= 100")
        if not (0 <= self.rsi_short_min < self.rsi_short_max <= 100):
            raise ValueError("short RSI bounds must satisfy 0 <= min < max <= 100")
        if self.volume_mult < 0:
            raise ValueError("volume_mult must be >= 0")
        entry_start = pd.to_datetime(self.entry_start_time, format="%H:%M").time()
        square_off = pd.to_datetime(self.square_off_time, format="%H:%M").time()
        if entry_start >= square_off:
            raise ValueError("entry_start_time must be earlier than square_off_time")
        seen: set[str] = set()
        for name, scale in self.regime_size_scales:
            if name in seen:
                raise ValueError(f"duplicate regime scale for {name}")
            seen.add(name)
            if scale < 0:
                raise ValueError("regime size scales must be >= 0")


def compute_indicators(df: pd.DataFrame, cfg: ConfluenceConfig) -> pd.DataFrame:
    """Add 9-EMA, MACD histogram, session VWAP, RSI, volume average, and ATR."""

    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = df.copy()
    close = data["close"].astype(float)
    volume = data["volume"].astype(float).replace(0, np.nan)

    data["ema"] = close.ewm(span=cfg.ema_period, adjust=False).mean()

    ema_fast = close.ewm(span=cfg.macd_fast, adjust=False).mean()
    ema_slow = close.ewm(span=cfg.macd_slow, adjust=False).mean()
    data["macd_line"] = ema_fast - ema_slow
    data["signal_line"] = data["macd_line"].ewm(span=cfg.macd_signal, adjust=False).mean()
    data["macd_hist"] = data["macd_line"] - data["signal_line"]

    session = data["timestamp"].dt.date
    typical = (data["high"].astype(float) + data["low"].astype(float) + close) / 3.0
    cumulative_pv = (typical * volume).groupby(session).cumsum()
    cumulative_v = volume.groupby(session).cumsum()
    data["vwap"] = (cumulative_pv / cumulative_v).ffill()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    data["rsi"] = (100 - (100 / (1 + rs))).fillna(50.0)

    data["vol_ma"] = data["volume"].astype(float).rolling(cfg.volume_lookback, min_periods=1).mean()

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            data["high"].astype(float) - data["low"].astype(float),
            (data["high"].astype(float) - prev_close).abs(),
            (data["low"].astype(float) - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["atr"] = true_range.ewm(alpha=1 / cfg.atr_period, adjust=False).mean()
    return data


def apply_setup_rules(data: pd.DataFrame, cfg: ConfluenceConfig) -> pd.DataFrame:
    """Flag weapon-candle rows. Execution belongs on the following bar, not here.

    ``data`` must already contain ``ema``, ``macd_hist``, ``rsi``, ``vwap``,
    ``vol_ma``, and ``atr`` plus OHLCV. Levels are the signal candle's extreme,
    widened by ``atr_buffer`` ATR when that buffer is non-zero.
    """

    d = data.copy()
    left_open = d["open"].shift(1)
    left_close = d["close"].shift(1)
    left_ema = d["ema"].shift(1)

    left_below = (left_open < left_ema) & (left_close < left_ema)
    left_above = (left_open > left_ema) & (left_close > left_ema)
    macd_up = d["macd_hist"] > 0
    macd_down = d["macd_hist"] < 0

    if cfg.use_rsi_filter:
        rsi_long = (d["rsi"] >= cfg.rsi_long_min) & (d["rsi"] <= cfg.rsi_long_max)
        rsi_short = (d["rsi"] >= cfg.rsi_short_min) & (d["rsi"] <= cfg.rsi_short_max)
    else:
        rsi_long = pd.Series(True, index=d.index)
        rsi_short = rsi_long

    if cfg.use_volume_filter:
        vol_ok = d["volume"] >= (d["vol_ma"] * cfg.volume_mult)
    else:
        vol_ok = pd.Series(True, index=d.index)

    if cfg.use_vwap_filter:
        vwap_long = d["close"] >= d["vwap"]
        vwap_short = d["close"] <= d["vwap"]
    else:
        vwap_long = pd.Series(True, index=d.index)
        vwap_short = vwap_long

    cutoff = pd.to_datetime(cfg.square_off_time, format="%H:%M").time()
    entry_start = pd.to_datetime(cfg.entry_start_time, format="%H:%M").time()
    clock = d["timestamp"].dt.time
    in_entry_window = (clock >= entry_start) & (clock < cutoff)

    long_setup = (
        left_below
        & (d["close"] > d["ema"])
        & macd_up
        & rsi_long
        & vol_ok
        & vwap_long
        & in_entry_window
    )
    short_setup = (
        left_above
        & (d["close"] < d["ema"])
        & macd_down
        & rsi_short
        & vol_ok
        & vwap_short
        & in_entry_window
    )
    if not cfg.allow_short:
        short_setup = pd.Series(False, index=d.index)

    both = long_setup & short_setup
    d["setup_long"] = (long_setup & ~both).fillna(False)
    d["setup_short"] = (short_setup & ~both).fillna(False)

    risk = (d["high"].astype(float) - d["low"].astype(float)).clip(lower=0.0)
    buffer = d["atr"].fillna(0.0) * cfg.atr_buffer
    d["long_entry"] = d["high"].astype(float)
    d["long_stop"] = d["low"].astype(float) - buffer
    d["long_target"] = d["long_entry"] + (risk * cfg.rr_ratio) + buffer
    d["short_entry"] = d["low"].astype(float)
    d["short_stop"] = d["high"].astype(float) + buffer
    d["short_target"] = d["short_entry"] - (risk * cfg.rr_ratio) - buffer

    d["entry_ref"] = d["long_entry"]
    d["stop_ref"] = d["long_stop"]
    d["target_ref"] = d["long_target"]
    d["square_off_bar"] = d["timestamp"].dt.time >= cutoff

    tradable_long = d["long_entry"] > d["long_stop"]
    tradable_short = d["short_entry"] < d["short_stop"]
    d.loc[~tradable_long, "setup_long"] = False
    d.loc[~tradable_short, "setup_short"] = False
    return d


def generate_setups(df: pd.DataFrame, cfg: ConfluenceConfig | None = None) -> pd.DataFrame:
    """Compute indicators and both long and short weapon-candle setups."""

    cfg = cfg or ConfluenceConfig()
    return apply_setup_rules(compute_indicators(df, cfg), cfg)


def generate_long_setups(df: pd.DataFrame, cfg: ConfluenceConfig | None = None) -> pd.DataFrame:
    """Long-and-short frame, kept under the original long-setup name."""

    return generate_setups(df, cfg)
