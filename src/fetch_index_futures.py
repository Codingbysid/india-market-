"""Fetch continuous NIFTY / BANKNIFTY futures daily bars (Kite) with spot-index fallback."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import time
import urllib.request

import pandas as pd

from .broker_data import KiteDataAdapter, _normalize_ohlcv, _safe_symbol
from .data_scrub import scrub_nse_ohlcv

DEFAULT_CACHE_DIR = Path("data/cache_futures")
KITE_NFO_INSTRUMENTS_URL = "https://api.kite.trade/instruments/NFO"
KITE_NSE_INSTRUMENTS_URL = "https://api.kite.trade/instruments/NSE"

# Spot-index tokens (NSE INDICES) used by --source spot_proxy and as Kite fallback.
SPOT_INDEX_TOKENS: dict[str, tuple[str, int]] = {
    "NIFTY": ("NIFTY 50", 256265),
    "BANKNIFTY": ("NIFTY BANK", 260105),
}

YAHOO_SPOT: dict[str, str] = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
}

DEFAULT_SYMBOLS: tuple[str, ...] = ("NIFTY", "BANKNIFTY")


def _load_instruments_csv(url: str) -> pd.DataFrame:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; research-backtest/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return pd.read_csv(resp)


def resolve_front_month_fut_token(symbol: str) -> tuple[int, str, int]:
    """Return (instrument_token, tradingsymbol, lot_size) for the nearest NFO future."""

    key = symbol.strip().upper()
    if key not in {"NIFTY", "BANKNIFTY"}:
        raise ValueError("symbol must be NIFTY or BANKNIFTY")
    frame = _load_instruments_csv(KITE_NFO_INSTRUMENTS_URL)
    fut = frame[(frame["name"] == key) & (frame["instrument_type"] == "FUT")].copy()
    if fut.empty:
        raise RuntimeError(f"No NFO futures listed for {key}")
    fut["expiry"] = pd.to_datetime(fut["expiry"])
    fut = fut.sort_values("expiry")
    row = fut.iloc[0]
    return int(row["instrument_token"]), str(row["tradingsymbol"]), int(row["lot_size"])


def fetch_daily_chunked_continuous(
    adapter: KiteDataAdapter,
    instrument_token: int,
    start: datetime,
    end: datetime,
    chunk_days: int = 1800,
    sleep_seconds: float = 0.35,
    continuous: bool = True,
) -> pd.DataFrame:
    """Fetch multi-year daily bars; ``continuous=True`` stitches front-month NFO futures."""

    frames: list[pd.DataFrame] = []
    cur = start
    while cur < end:
        nxt = min(cur + timedelta(days=chunk_days), end)
        rows = adapter.kite.historical_data(
            instrument_token=instrument_token,
            from_date=cur,
            to_date=nxt,
            interval="day",
            continuous=continuous,
            oi=False,
        )
        if rows:
            frames.append(pd.DataFrame(rows))
        cur = nxt + timedelta(days=1)
        if sleep_seconds > 0 and cur < end:
            time.sleep(sleep_seconds)

    if not frames:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    frame = _normalize_ohlcv(pd.concat(frames, ignore_index=True))
    if frame.empty:
        return frame
    stamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    if stamps.dt.tz is None:
        stamps = stamps.dt.tz_localize("UTC")
    stamps = stamps.dt.tz_convert("Asia/Kolkata")
    frame["timestamp"] = stamps.dt.normalize() + pd.Timedelta(hours=9, minutes=15)
    frame = frame.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    return frame.reset_index(drop=True)


def fetch_spot_index_daily(
    symbol: str,
    start: datetime,
    end: datetime,
    adapter: KiteDataAdapter | None = None,
    sleep_seconds: float = 0.35,
    chunk_days: int = 1800,
) -> pd.DataFrame:
    """Fetch NIFTY 50 / NIFTY BANK spot daily bars via Kite, else Yahoo."""

    key = symbol.strip().upper()
    if key not in SPOT_INDEX_TOKENS:
        raise ValueError(f"No spot proxy mapping for {symbol}")
    spot_name, spot_token = SPOT_INDEX_TOKENS[key]

    if adapter is not None:
        print(f"[INFO] Fetching spot index '{spot_name}' (token={spot_token}) as futures proxy.")
        return fetch_daily_chunked_continuous(
            adapter,
            spot_token,
            start=start,
            end=end,
            chunk_days=chunk_days,
            sleep_seconds=sleep_seconds,
            continuous=False,
        )

    import yfinance as yf

    ysym = YAHOO_SPOT[key]
    print(
        f"[WARN] spot_proxy via Yahoo ({ysym}): roll yield/basis is approximated; "
        "not a true continuous futures series."
    )
    raw = yf.download(
        ysym,
        start=start.strftime("%Y-%m-%d"),
        end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [str(col[0]).lower() for col in raw.columns]
    else:
        raw.columns = [str(col).lower() for col in raw.columns]
    frame = raw.reset_index()
    date_col = "date" if "date" in frame.columns else frame.columns[0]
    stamps = pd.to_datetime(frame[date_col], utc=True, errors="coerce")
    if stamps.dt.tz is None:
        stamps = stamps.dt.tz_localize("UTC")
    stamps = stamps.dt.tz_convert("Asia/Kolkata")
    out = pd.DataFrame(
        {
            "timestamp": stamps.dt.normalize() + pd.Timedelta(hours=9, minutes=15),
            "open": pd.to_numeric(frame.get("open"), errors="coerce"),
            "high": pd.to_numeric(frame.get("high"), errors="coerce"),
            "low": pd.to_numeric(frame.get("low"), errors="coerce"),
            "close": pd.to_numeric(frame.get("close"), errors="coerce"),
            "volume": pd.to_numeric(frame.get("volume"), errors="coerce").fillna(0),
        }
    )
    return (
        out.dropna(subset=["timestamp", "open", "high", "low", "close"])
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def _try_kite_adapter() -> KiteDataAdapter | None:
    try:
        return KiteDataAdapter()
    except Exception as exc:
        print(f"[INFO] Kite credentials unavailable ({exc}).")
        return None


def _out_path(cache_dir: Path, symbol: str) -> Path:
    return cache_dir / f"{_safe_symbol(symbol)}_fut_1d.parquet"


def fetch_index_futures(
    symbols: list[str] | None = None,
    years: float = 7.0,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    source: str = "kite_continuous",
    sleep_seconds: float = 0.35,
    chunk_days: int = 1800,
    adapter: KiteDataAdapter | None = None,
) -> dict[str, str]:
    """Fetch continuous futures (or spot proxy) daily bars, scrub, and cache."""

    if years <= 0:
        raise ValueError("years must be positive")
    if source not in {"kite_continuous", "spot_proxy"}:
        raise ValueError("source must be 'kite_continuous' or 'spot_proxy'")

    wanted = [s.strip().upper() for s in (symbols or list(DEFAULT_SYMBOLS))]
    for sym in wanted:
        if sym not in SPOT_INDEX_TOKENS:
            raise ValueError(f"Unsupported symbol {sym}; expected NIFTY or BANKNIFTY")

    client = adapter if adapter is not None else _try_kite_adapter()
    end = datetime.now()
    start = end - timedelta(days=int(years * 365.25))
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    statuses: dict[str, str] = {}

    for sym in wanted:
        out = _out_path(out_dir, sym)
        if out.is_file():
            print(f"[SKIP] {sym}: already cached at {out}")
            statuses[sym] = "skipped"
            continue

        try:
            resolved_source = source
            if source == "kite_continuous":
                if client is None:
                    print(
                        f"[WARN] {sym}: kite_continuous requested but no Kite session; "
                        "falling back to spot_proxy (roll yield/basis approximated)."
                    )
                    resolved_source = "spot_proxy"
                else:
                    token, tsym, lot = resolve_front_month_fut_token(sym)
                    print(
                        f"[INFO] {sym}: continuous front-month via {tsym} "
                        f"(token={token}, lot={lot})"
                    )
                    raw = fetch_daily_chunked_continuous(
                        client,
                        token,
                        start=start,
                        end=end,
                        chunk_days=chunk_days,
                        sleep_seconds=sleep_seconds,
                        continuous=True,
                    )
                    if raw.empty:
                        print(
                            f"[WARN] {sym}: continuous futures empty; "
                            "falling back to spot_proxy (roll yield/basis approximated)."
                        )
                        resolved_source = "spot_proxy"

            if resolved_source == "spot_proxy":
                if source == "spot_proxy":
                    print(
                        f"[WARN] {sym}: --source spot_proxy — roll yield/basis is approximated."
                    )
                raw = fetch_spot_index_daily(
                    sym,
                    start=start,
                    end=end,
                    adapter=client,
                    sleep_seconds=sleep_seconds,
                    chunk_days=chunk_days,
                )

            if raw.empty:
                print(f"[WARN] {sym}: no daily bars returned")
                statuses[sym] = "empty"
                continue

            clean, report = scrub_nse_ohlcv(raw, gap_return_threshold=0.20)
            clean.to_parquet(out, index=False)
            print(
                f"[OK] {sym}: {len(clean)} daily bars via {resolved_source} "
                f"(quality={report.quality_score:.2f}) -> {out.name}"
            )
            statuses[sym] = f"ok:{resolved_source}"
        except Exception as exc:
            print(f"[ERR] {sym}: {exc}")
            statuses[sym] = f"error: {exc}"
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    return statuses


def main(argv: list[str] | None = None) -> dict[str, str]:
    parser = argparse.ArgumentParser(description="Fetch NIFTY/BANKNIFTY continuous futures daily bars")
    parser.add_argument("--years", type=float, default=7.0)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--symbols", nargs="*", default=None, help="Default: NIFTY BANKNIFTY")
    parser.add_argument(
        "--source",
        choices=("kite_continuous", "spot_proxy"),
        default="kite_continuous",
        help="kite_continuous uses NFO continuous=True; spot_proxy uses index spot bars.",
    )
    parser.add_argument("--chunk-days", type=int, default=1800)
    parser.add_argument("--sleep", type=float, default=0.35)
    args = parser.parse_args(argv)

    statuses = fetch_index_futures(
        symbols=args.symbols,
        years=args.years,
        cache_dir=args.cache_dir,
        source=args.source,
        sleep_seconds=args.sleep,
        chunk_days=args.chunk_days,
    )
    ready = sum(1 for value in statuses.values() if value.startswith("ok") or value == "skipped")
    print(f"DONE: {ready}/{len(statuses)} symbols ready in {args.cache_dir}")
    return statuses


if __name__ == "__main__":
    main()
