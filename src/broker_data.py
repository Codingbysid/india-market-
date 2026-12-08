"""Historical 15-minute bars from Zerodha Kite Connect and Dhan.

Credentials are read from the environment when a live client is not injected.
Nothing in this module prints tokens. Fetches are chunked, scrubbed to the NSE
session, and cached as Parquet so a walk-forward rerun does not repeat the call.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .data_scrub import scrub_nse_ohlcv

KITE_CHUNK_DAYS = 60
DHAN_CHUNK_DAYS = 30


class MarketDataAdapter(ABC):
    """Source of raw 15-minute OHLCV bars, optionally with open interest."""

    @abstractmethod
    def fetch_15m(self, symbol_id: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Return bars covering ``start`` inclusive through ``end`` exclusive."""


def iter_date_chunks(start: datetime, end: datetime, window_days: int):
    """Yield ``[cursor, chunk_end)`` slices. The next slice starts where this one ends."""

    if window_days < 1:
        raise ValueError("window_days must be >= 1")
    if end <= start:
        return
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=window_days), end)
        yield cursor, chunk_end
        cursor = chunk_end


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Set the {name} environment variable before fetching broker data.")
    return value


class KiteDataAdapter(MarketDataAdapter):
    """Zerodha Kite ``historical_data`` at 15 minutes, in 60-day windows."""

    def __init__(
        self,
        api_key: str | None = None,
        access_token: str | None = None,
        client: object | None = None,
    ):
        if client is not None:
            self.kite = client
            return
        from kiteconnect import KiteConnect

        key = api_key or _require_env("KITE_API_KEY")
        token = access_token or _require_env("KITE_ACCESS_TOKEN")
        kite = KiteConnect(api_key=key)
        kite.set_access_token(token)
        self.kite = kite

    def fetch_15m(self, symbol_id: str, start: datetime, end: datetime) -> pd.DataFrame:
        token = int(symbol_id)
        frames: list[pd.DataFrame] = []
        for chunk_start, chunk_end in iter_date_chunks(start, end, KITE_CHUNK_DAYS):
            candles = self.kite.historical_data(
                instrument_token=token,
                from_date=chunk_start,
                to_date=chunk_end,
                interval="15minute",
                continuous=False,
                oi=True,
            )
            if candles:
                frames.append(pd.DataFrame(candles))
        if not frames:
            return _empty_bars()
        frame = pd.concat(frames, ignore_index=True)
        return _normalize_ohlcv(frame)


class DhanDataAdapter(MarketDataAdapter):
    """Dhan intraday historical charts, chunked so each request stays inside the API window."""

    def __init__(
        self,
        client_id: str | None = None,
        access_token: str | None = None,
        client: object | None = None,
        exchange_segment: str = "NSE_EQ",
        instrument_type: str = "EQUITY",
    ):
        self.exchange_segment = exchange_segment
        self.instrument_type = instrument_type
        if client is not None:
            self.client = client
            return
        from dhanhq import dhanhq

        resolved_id = client_id if client_id is not None else _require_env("DHAN_CLIENT_ID")
        resolved_token = access_token if access_token is not None else _require_env("DHAN_ACCESS_TOKEN")
        self.client = dhanhq(resolved_id, resolved_token)

    def fetch_15m(self, symbol_id: str, start: datetime, end: datetime) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for chunk_start, chunk_end in iter_date_chunks(start, end, DHAN_CHUNK_DAYS):
            payload = _call_dhan(
                self.client,
                security_id=str(symbol_id),
                exchange_segment=self.exchange_segment,
                instrument_type=self.instrument_type,
                start=chunk_start,
                end=chunk_end,
            )
            frame = _frame_from_dhan(payload)
            if not frame.empty:
                frames.append(frame)
        if not frames:
            return _empty_bars()
        return _normalize_ohlcv(pd.concat(frames, ignore_index=True))


def fetch_and_cache_15m(
    adapter: MarketDataAdapter,
    symbol_id: str,
    start: datetime,
    end: datetime,
    cache_dir: str | Path = "data/cache",
) -> pd.DataFrame:
    """Return scrubbed 15-minute bars, reading and writing ``data/cache/*.parquet``."""

    cache_path = Path(cache_dir) / (
        f"{_safe_symbol(symbol_id)}_{start.strftime('%Y%m%d')}_{end.strftime('%Y%m%d')}_15m.parquet"
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    raw = _normalize_ohlcv(adapter.fetch_15m(symbol_id, start, end))
    if raw.empty:
        clean = raw
    else:
        clean, _report = scrub_nse_ohlcv(raw)
    try:
        clean.to_parquet(cache_path, index=False)
    except ImportError as exc:
        raise ImportError("Writing the broker cache requires pyarrow or fastparquet.") from exc
    return clean


def _call_dhan(
    client: object,
    security_id: str,
    exchange_segment: str,
    instrument_type: str,
    start: datetime,
    end: datetime,
) -> object:
    payload = {
        "security_id": security_id,
        "exchange_segment": exchange_segment,
        "instrument_type": instrument_type,
        "instrument": instrument_type,
        "interval": "15",
        "from_date": start.strftime("%Y-%m-%d %H:%M:%S"),
        "to_date": end.strftime("%Y-%m-%d %H:%M:%S"),
        "fromDate": start.strftime("%Y-%m-%d %H:%M:%S"),
        "toDate": end.strftime("%Y-%m-%d %H:%M:%S"),
    }
    for name in ("intraday_minute_data", "historical_minute_charts", "intraday_historical_data"):
        method = getattr(client, name, None)
        if method is None:
            continue
        try:
            return method(**payload)
        except TypeError:
            continue
    raise RuntimeError("The Dhan client has no supported 15-minute historical method.")


def _frame_from_dhan(payload: object) -> pd.DataFrame:
    if payload is None:
        return _empty_bars()
    if isinstance(payload, pd.DataFrame):
        return payload
    if isinstance(payload, list):
        return pd.DataFrame(payload)
    if not isinstance(payload, dict):
        raise TypeError("Unexpected Dhan historical payload.")
    if "data" in payload and isinstance(payload["data"], (dict, list)):
        return _frame_from_dhan(payload["data"])
    close = payload.get("close")
    if isinstance(close, list):
        stamps = payload.get("timestamp") or payload.get("start_Time") or payload.get("start_time")
        frame = pd.DataFrame(
            {
                "timestamp": _epochs_to_ist(stamps),
                "open": payload.get("open", []),
                "high": payload.get("high", []),
                "low": payload.get("low", []),
                "close": close,
                "volume": payload.get("volume", []),
            }
        )
        oi = payload.get("open_interest", payload.get("oi"))
        if oi is not None:
            frame["oi"] = oi
        return frame
    return pd.DataFrame(payload)


def _epochs_to_ist(values: object) -> pd.Series:
    series = pd.Series(values)
    if series.empty:
        return series
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        unit = "ms" if float(numeric.iloc[0]) > 10_000_000_000 else "s"
        return pd.to_datetime(numeric, unit=unit, utc=True).dt.tz_convert("Asia/Kolkata")
    return pd.to_datetime(series, errors="coerce")


def _normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return _empty_bars()
    out = frame.copy()
    out.columns = [str(column).strip().lower() for column in out.columns]
    if "timestamp" not in out.columns:
        for alias in ("date", "datetime", "time", "ts"):
            if alias in out.columns:
                out = out.rename(columns={alias: "timestamp"})
                break
    if "oi" not in out.columns and "open_interest" in out.columns:
        out = out.rename(columns={"open_interest": "oi"})
    keep = [column for column in ("timestamp", "open", "high", "low", "close", "volume", "oi") if column in out.columns]
    return out.loc[:, keep]


def _empty_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "oi"])


def _safe_symbol(symbol_id: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in str(symbol_id))
    return cleaned or "symbol"
