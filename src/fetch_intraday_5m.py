"""Fetch multi-year NIFTY / BANKNIFTY 5-minute bars (continuous futures or spot proxy)."""

from __future__ import annotations

import argparse
from datetime import datetime, time, timedelta
from pathlib import Path
import time as time_mod

import pandas as pd

from .broker_data import KiteDataAdapter, _normalize_ohlcv, _safe_symbol, iter_date_chunks
from .data_scrub import scrub_nse_ohlcv
from .fetch_index_futures import (
    SPOT_INDEX_TOKENS,
    YAHOO_SPOT,
    resolve_front_month_fut_token,
)

DEFAULT_CACHE_DIR = Path("data/cache_intraday")
DEFAULT_SYMBOLS: tuple[str, ...] = ("NIFTY", "BANKNIFTY")
SESSION_START = time(9, 15)
SESSION_END = time(15, 25)
KITE_INTRADAY_CHUNK_DAYS = 55


def _try_kite_adapter() -> KiteDataAdapter | None:
    try:
        return KiteDataAdapter()
    except Exception as exc:
        print(f"[INFO] Kite credentials unavailable ({exc}).")
        return None


def _out_path(cache_dir: Path, symbol: str) -> Path:
    return cache_dir / f"{_safe_symbol(symbol)}_5m.parquet"


def _to_ist(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame.copy()
    stamps = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    if getattr(stamps.dt, "tz", None) is None:
        stamps = stamps.dt.tz_localize("UTC")
    out["timestamp"] = stamps.dt.tz_convert("Asia/Kolkata")
    return out.dropna(subset=["timestamp"]).reset_index(drop=True)


def filter_session_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep NSE regular-session 5m bars only (09:15–15:25 IST, weekdays)."""

    if frame.empty:
        return frame
    out = _to_ist(frame)
    clock = out["timestamp"].dt.time
    weekday = out["timestamp"].dt.day_of_week
    mask = (clock >= SESSION_START) & (clock <= SESSION_END) & (weekday < 5)
    return (
        out.loc[mask]
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def fetch_5m_chunked(
    adapter: KiteDataAdapter,
    instrument_token: int,
    start: datetime,
    end: datetime,
    chunk_days: int = KITE_INTRADAY_CHUNK_DAYS,
    sleep_seconds: float = 0.35,
    continuous: bool = True,
) -> pd.DataFrame:
    """Fetch 5-minute bars in <=60-day windows (default 55) with optional continuous futures."""

    frames: list[pd.DataFrame] = []
    chunks = list(iter_date_chunks(start, end, chunk_days))
    for idx, (chunk_start, chunk_end) in enumerate(chunks):
        rows = adapter.kite.historical_data(
            instrument_token=instrument_token,
            from_date=chunk_start,
            to_date=chunk_end,
            interval="5minute",
            continuous=continuous,
            oi=False,
        )
        if rows:
            frames.append(pd.DataFrame(rows))
        if sleep_seconds > 0 and idx < len(chunks) - 1:
            time_mod.sleep(sleep_seconds)

    if not frames:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    return filter_session_bars(_normalize_ohlcv(pd.concat(frames, ignore_index=True)))


def fetch_spot_index_5m_kite(
    adapter: KiteDataAdapter,
    symbol: str,
    start: datetime,
    end: datetime,
    sleep_seconds: float = 0.35,
    chunk_days: int = KITE_INTRADAY_CHUNK_DAYS,
) -> pd.DataFrame:
    key = symbol.strip().upper()
    if key not in SPOT_INDEX_TOKENS:
        raise ValueError(f"No spot proxy mapping for {symbol}")
    spot_name, spot_token = SPOT_INDEX_TOKENS[key]
    print(f"[INFO] Fetching spot index '{spot_name}' (token={spot_token}) 5m as futures proxy.")
    return fetch_5m_chunked(
        adapter,
        spot_token,
        start=start,
        end=end,
        chunk_days=chunk_days,
        sleep_seconds=sleep_seconds,
        continuous=False,
    )


def fetch_spot_index_5m_yahoo(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Yahoo 5m is capped at ~60 days — use only as a last-resort short window."""

    import yfinance as yf

    key = symbol.strip().upper()
    ysym = YAHOO_SPOT[key]
    # yfinance 5m history max ~60 calendar days regardless of requested start.
    yahoo_start = max(start, end - timedelta(days=59))
    print(
        f"[WARN] Yahoo 5m for {ysym} is capped at ~60 days "
        f"(requesting {yahoo_start.date()} → {end.date()}); not suitable for multi-year ORB."
    )
    raw = yf.download(
        ysym,
        start=yahoo_start.strftime("%Y-%m-%d"),
        end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="5m",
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
    date_col = "datetime" if "datetime" in frame.columns else ("date" if "date" in frame.columns else frame.columns[0])
    out = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(frame[date_col], utc=True, errors="coerce"),
            "open": pd.to_numeric(frame.get("open"), errors="coerce"),
            "high": pd.to_numeric(frame.get("high"), errors="coerce"),
            "low": pd.to_numeric(frame.get("low"), errors="coerce"),
            "close": pd.to_numeric(frame.get("close"), errors="coerce"),
            "volume": pd.to_numeric(frame.get("volume"), errors="coerce").fillna(0.0),
        }
    )
    return filter_session_bars(out)


def fetch_intraday_5m(
    symbols: list[str] | None = None,
    years: float = 3.0,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    source: str = "kite_continuous",
    sleep_seconds: float = 0.35,
    chunk_days: int = KITE_INTRADAY_CHUNK_DAYS,
    adapter: KiteDataAdapter | None = None,
    force: bool = False,
) -> dict[str, str]:
    """Fetch, scrub, and cache 5-minute continuous futures (or spot proxy) bars."""

    if years <= 0:
        raise ValueError("years must be positive")
    if chunk_days < 1 or chunk_days > 60:
        raise ValueError("chunk_days must be in 1..60 (Kite intraday cap)")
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
        if out.is_file() and not force:
            print(f"[SKIP] {sym}: already cached at {out}")
            statuses[sym] = "skipped"
            continue

        try:
            resolved_source = source
            raw = pd.DataFrame()

            if source == "kite_continuous":
                if client is None:
                    print(
                        f"[WARN] {sym}: kite_continuous requested but no Kite session; "
                        "falling back to spot_proxy."
                    )
                    resolved_source = "spot_proxy"
                else:
                    token, tsym, lot = resolve_front_month_fut_token(sym)
                    print(
                        f"[INFO] {sym}: trying 5m continuous front-month via {tsym} "
                        f"(token={token}, lot={lot}, chunk={chunk_days}d)"
                    )
                    try:
                        raw = fetch_5m_chunked(
                            client,
                            token,
                            start=start,
                            end=end,
                            chunk_days=chunk_days,
                            sleep_seconds=sleep_seconds,
                            continuous=True,
                        )
                    except Exception as exc:
                        # Kite only allows continuous=True on day candles; 5m/minute raise.
                        print(
                            f"[WARN] {sym}: continuous 5m unavailable ({exc}); "
                            "falling back to Kite spot-index 5m (roll yield/basis approximated)."
                        )
                        resolved_source = "spot_proxy"
                        raw = pd.DataFrame()
                    if resolved_source == "kite_continuous" and raw.empty:
                        print(f"[WARN] {sym}: continuous 5m empty; falling back to spot_proxy.")
                        resolved_source = "spot_proxy"

            if resolved_source == "spot_proxy":
                if source == "spot_proxy":
                    print(f"[WARN] {sym}: --source spot_proxy — roll yield/basis approximated.")
                if client is not None:
                    raw = fetch_spot_index_5m_kite(
                        client,
                        sym,
                        start=start,
                        end=end,
                        sleep_seconds=sleep_seconds,
                        chunk_days=chunk_days,
                    )
                else:
                    raw = fetch_spot_index_5m_yahoo(sym, start=start, end=end)

            if raw.empty:
                print(f"[WARN] {sym}: no 5m bars returned")
                statuses[sym] = "empty"
                continue

            # Spot/index 5m can carry zero volume; futures usually do not.
            allow_zero_vol = resolved_source == "spot_proxy"
            clean, report = scrub_nse_ohlcv(
                raw,
                session_start="09:15",
                session_end="15:25",
                allow_zero_volume_index=allow_zero_vol,
                gap_return_threshold=0.05,
            )
            clean.to_parquet(out, index=False)
            print(
                f"[OK] {sym}: {len(clean)} 5m bars via {resolved_source} "
                f"(quality={report.quality_score:.2f}) -> {out.name}"
            )
            statuses[sym] = f"ok:{resolved_source}"
        except Exception as exc:
            print(f"[ERR] {sym}: {exc}")
            statuses[sym] = f"error: {exc}"
        if sleep_seconds > 0:
            time_mod.sleep(sleep_seconds)

    return statuses


def main(argv: list[str] | None = None) -> dict[str, str]:
    parser = argparse.ArgumentParser(
        description="Fetch NIFTY/BANKNIFTY continuous futures 5-minute bars (Kite)"
    )
    parser.add_argument("--years", type=float, default=3.0)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--symbols", nargs="*", default=None, help="Default: NIFTY BANKNIFTY")
    parser.add_argument(
        "--source",
        choices=("kite_continuous", "spot_proxy"),
        default="kite_continuous",
        help="kite_continuous uses NFO continuous=True; spot_proxy uses index spot 5m.",
    )
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=KITE_INTRADAY_CHUNK_DAYS,
        help="Kite intraday request window (must be <= 60; default 55).",
    )
    parser.add_argument("--sleep", type=float, default=0.35)
    parser.add_argument("--force", action="store_true", help="Refetch even if cache exists.")
    args = parser.parse_args(argv)

    statuses = fetch_intraday_5m(
        symbols=args.symbols,
        years=args.years,
        cache_dir=args.cache_dir,
        source=args.source,
        sleep_seconds=args.sleep,
        chunk_days=args.chunk_days,
        force=args.force,
    )
    ready = sum(1 for value in statuses.values() if value.startswith("ok") or value == "skipped")
    print(f"DONE: {ready}/{len(statuses)} symbols ready in {args.cache_dir}")
    return statuses


if __name__ == "__main__":
    main()
