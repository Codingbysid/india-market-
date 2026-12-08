"""Zerodha Kite Connect helpers for ETF daily history and live rebalance."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import pandas as pd


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Set the {name} environment variable before fetching broker data.")
    return value


class KiteDataAdapter:
    """Thin wrapper around ``kiteconnect.KiteConnect`` with env/token credentials."""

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


def iter_date_chunks(start: datetime, end: datetime, window_days: int):
    """Yield ``[cursor, chunk_end)`` slices."""

    if window_days < 1:
        raise ValueError("window_days must be >= 1")
    if end <= start:
        return
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=window_days), end)
        yield cursor, chunk_end
        cursor = chunk_end


def _normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "oi"])
    out = frame.copy()
    out.columns = [str(column).strip().lower() for column in out.columns]
    if "timestamp" not in out.columns:
        for alias in ("date", "datetime", "time", "ts"):
            if alias in out.columns:
                out = out.rename(columns={alias: "timestamp"})
                break
    if "oi" not in out.columns and "open_interest" in out.columns:
        out = out.rename(columns={"open_interest": "oi"})
    keep = [c for c in ("timestamp", "open", "high", "low", "close", "volume", "oi") if c in out.columns]
    return out.loc[:, keep]


def resolve_kite_tokens(adapter: KiteDataAdapter, symbols: list[str]) -> dict[str, int]:
    """Map NSE trading symbols to Kite instrument tokens."""

    instruments = adapter.kite.instruments("NSE")
    lookup = {str(row["tradingsymbol"]).upper(): int(row["instrument_token"]) for row in instruments}
    resolved: dict[str, int] = {}
    for sym in symbols:
        key = sym.strip().upper()
        if key in lookup:
            resolved[key] = lookup[key]
        else:
            print(f"[WARN] Symbol not found in NSE instruments: {sym}")
    return resolved


def _safe_symbol(symbol_id: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in str(symbol_id))
    return cleaned or "symbol"
