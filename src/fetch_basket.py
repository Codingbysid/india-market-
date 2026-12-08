"""Batch-fetch 2 years of 15-minute NSE bars for a cross-sector F&O basket."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import time

from .broker_data import DhanDataAdapter, KiteDataAdapter, _safe_symbol, fetch_and_cache_15m

DEFAULT_FNO_BASKET: list[str] = [
    "HDFCBANK",
    "INFY",
    "SBIN",
    "RELIANCE",
    "ICICIBANK",
    "LT",
    "SUNPHARMA",
    "M&M",
    "BHARTIARTL",
    "TCS",
]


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


def _existing_cache(symbol_id: str, cache_dir: str | Path) -> Path | None:
    matches = sorted(Path(cache_dir).glob(f"{_safe_symbol(symbol_id)}_*_15m.parquet"))
    return matches[0] if matches else None


def fetch_basket_kite(
    symbols: list[str],
    days_back: int = 730,
    cache_dir: str | Path = "data/cache",
    sleep_seconds: float = 0.4,
    adapter: KiteDataAdapter | None = None,
) -> dict[str, str]:
    """Fetch and cache 15m bars via Kite Connect, skipping already-cached tokens."""

    client = adapter or KiteDataAdapter()
    token_map = resolve_kite_tokens(client, symbols)
    end = datetime.now()
    start = end - timedelta(days=days_back)
    statuses: dict[str, str] = {}

    for sym, token in token_map.items():
        token_str = str(token)
        cached = _existing_cache(token_str, cache_dir)
        if cached is not None:
            print(f"[SKIP] {sym} ({token}): already cached at {cached}")
            statuses[sym] = "skipped"
            continue
        try:
            df = fetch_and_cache_15m(
                adapter=client,
                symbol_id=token_str,
                start=start,
                end=end,
                cache_dir=cache_dir,
            )
            print(f"[OK] {sym} ({token}): {len(df)} scrubbed 15m bars cached.")
            statuses[sym] = "ok"
        except Exception as exc:
            print(f"[ERR] {sym} ({token}): {exc}")
            statuses[sym] = f"error: {exc}"
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    return statuses


def fetch_basket_dhan(
    security_ids: list[str],
    days_back: int = 730,
    cache_dir: str | Path = "data/cache",
    sleep_seconds: float = 0.4,
    adapter: DhanDataAdapter | None = None,
) -> dict[str, str]:
    """Fetch and cache 15m bars via Dhan using numeric security IDs."""

    client = adapter or DhanDataAdapter()
    end = datetime.now()
    start = end - timedelta(days=days_back)
    statuses: dict[str, str] = {}

    for sec_id in security_ids:
        cached = _existing_cache(sec_id, cache_dir)
        if cached is not None:
            print(f"[SKIP] {sec_id}: already cached at {cached}")
            statuses[sec_id] = "skipped"
            continue
        try:
            df = fetch_and_cache_15m(
                adapter=client,
                symbol_id=str(sec_id),
                start=start,
                end=end,
                cache_dir=cache_dir,
            )
            print(f"[OK] {sec_id}: {len(df)} scrubbed 15m bars cached.")
            statuses[sec_id] = "ok"
        except Exception as exc:
            print(f"[ERR] {sec_id}: {exc}")
            statuses[sec_id] = f"error: {exc}"
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    return statuses


def main(argv: list[str] | None = None) -> dict[str, str]:
    parser = argparse.ArgumentParser(description="Batch-fetch 15m NSE F&O basket into data/cache/")
    parser.add_argument("--broker", choices=("kite", "dhan"), default="kite")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_FNO_BASKET)
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--cache-dir", default="data/cache")
    args = parser.parse_args(argv)

    if args.broker == "dhan":
        return fetch_basket_dhan(args.symbols, days_back=args.days, cache_dir=args.cache_dir)
    return fetch_basket_kite(args.symbols, days_back=args.days, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
