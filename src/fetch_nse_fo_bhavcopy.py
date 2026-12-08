"""Resumable NSE F&O Bhavcopy downloader (legacy + UDiFF) → partitioned Parquet chains."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

UDIFF_CUTOVER = date(2024, 7, 8)
DEFAULT_RAW_DIR = Path("data/raw_fo_bhavcopy")
DEFAULT_OUT_DIR = Path("data/options_chain")
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

UNIFIED_COLUMNS = [
    "trade_date",
    "symbol",
    "instrument_type",
    "expiry_date",
    "strike",
    "option_type",
    "open",
    "high",
    "low",
    "close",
    "settle_pr",
    "underlying_close",
    "volume",
    "open_interest",
]


def _month_token(d: date) -> str:
    return d.strftime("%b").upper()


def bhavcopy_url(d: date) -> str:
    """NSE archive URL for a calendar date (UDiFF from 2024-07-08, else legacy)."""

    if d >= UDIFF_CUTOVER:
        ymd = d.strftime("%Y%m%d")
        return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
    mon = _month_token(d)
    return (
        f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/"
        f"{d.year}/{mon}/fo{d.strftime('%d')}{mon}{d.year}bhav.csv.zip"
    )


def raw_zip_path(raw_dir: Path, d: date) -> Path:
    return Path(raw_dir) / f"fo_bhav_{d.strftime('%Y%m%d')}.zip"


def download_bhavcopy_zip(
    d: date,
    raw_dir: Path = DEFAULT_RAW_DIR,
    sleep_seconds: float = 1.0,
    force: bool = False,
) -> Path | None:
    """Download (or reuse) the raw zip for ``d``. Returns None on HTTP miss."""

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_zip_path(raw_dir, d)
    if out.is_file() and not force:
        return out
    url = bhavcopy_url(d)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in {404, 403}:
            print(f"[SKIP] {d}: HTTP {exc.code}")
            return None
        print(f"[ERR] {d}: HTTP {exc.code}")
        return None
    except Exception as exc:
        print(f"[ERR] {d}: {exc}")
        return None
    if not payload or len(payload) < 64:
        print(f"[SKIP] {d}: empty payload")
        return None
    out.write_bytes(payload)
    if sleep_seconds > 0:
        time.sleep(sleep_seconds)
    return out


def _read_csv_from_zip(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError(f"No CSV inside {zip_path}")
        with zf.open(names[0]) as fh:
            text = fh.read().decode("utf-8", errors="replace")
    return pd.read_csv(StringIO(text))


def parse_trade_date_from_frame(frame: pd.DataFrame) -> date | None:
    """Extract the dominant trade date from UDiFF ``TradDt`` or legacy ``TIMESTAMP``."""

    if "TradDt" in frame.columns:
        series = pd.to_datetime(frame["TradDt"], errors="coerce")
    elif "TIMESTAMP" in frame.columns:
        series = pd.to_datetime(frame["TIMESTAMP"], errors="coerce")
    else:
        return None
    series = series.dropna()
    if series.empty:
        return None
    # Mode of calendar dates.
    days = series.dt.date
    return days.value_counts().idxmax()


def assert_trade_date_matches(frame: pd.DataFrame, expected: date) -> date:
    """Holiday guard: reject archives whose trade-date column ≠ requested date."""

    found = parse_trade_date_from_frame(frame)
    if found is None:
        raise ValueError(f"Could not parse trade date columns for {expected}")
    if found != expected:
        raise ValueError(
            f"Holiday/mismatch guard: requested {expected.isoformat()} but file trade date is {found.isoformat()}"
        )
    return found


def normalize_udiff(frame: pd.DataFrame, symbols: set[str]) -> pd.DataFrame:
    """Map UDiFF F&O bhavcopy columns to the unified schema."""

    # UDiFF common columns (names can vary slightly; be defensive).
    colmap = {c.lower(): c for c in frame.columns}
    def col(*cands: str) -> str | None:
        for c in cands:
            if c in frame.columns:
                return c
            if c.lower() in colmap:
                return colmap[c.lower()]
        return None

    tcol = col("TradDt", "BizDt")
    scol = col("TckrSymb", "Symbol")
    icol = col("FinInstrmTp", "InstrumentType", "InstType")
    ecol = col("XpryDt", "ExpiryDt", "ExpiryDate")
    kcol = col("StrkPric", "StrikePrice", "Strike")
    ocol = col("OptnTp", "OptionType")
    open_c = col("OpnPric", "Open")
    high_c = col("HghPric", "High")
    low_c = col("LwPric", "Low")
    close_c = col("ClsPric", "Close")
    settle_c = col("SttlmPric", "SettlePrice", "SettlementPrice")
    und_c = col("UndrlygPric", "UnderlyingValue", "Underlying")
    vol_c = col("TtlTradgVol", "Contracts", "Volume")
    oi_c = col("OpnIntrst", "OpenInterest", "OI")

    required = [tcol, scol, icol, ecol, open_c, high_c, low_c, close_c]
    if any(c is None for c in required):
        missing = [name for name, c in zip(
            ["TradDt", "symbol", "instrument", "expiry", "open", "high", "low", "close"],
            required,
        ) if c is None]
        raise ValueError(f"UDiFF frame missing columns: {missing}; have {list(frame.columns)[:20]}")

    out = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(frame[tcol], errors="coerce").dt.normalize(),
            "symbol": frame[scol].astype(str).str.strip().str.upper(),
            "instrument_type": frame[icol].astype(str).str.strip().str.upper(),
            "expiry_date": pd.to_datetime(frame[ecol], errors="coerce").dt.normalize(),
            "strike": pd.to_numeric(frame[kcol], errors="coerce") if kcol else np.nan,
            "option_type": frame[ocol].astype(str).str.strip().str.upper() if ocol else "",
            "open": pd.to_numeric(frame[open_c], errors="coerce"),
            "high": pd.to_numeric(frame[high_c], errors="coerce"),
            "low": pd.to_numeric(frame[low_c], errors="coerce"),
            "close": pd.to_numeric(frame[close_c], errors="coerce"),
            "settle_pr": pd.to_numeric(frame[settle_c], errors="coerce") if settle_c else pd.NA,
            "underlying_close": pd.to_numeric(frame[und_c], errors="coerce") if und_c else pd.NA,
            "volume": pd.to_numeric(frame[vol_c], errors="coerce").fillna(0) if vol_c else 0,
            "open_interest": pd.to_numeric(frame[oi_c], errors="coerce").fillna(0) if oi_c else 0,
        }
    )
    # UDiFF: IDO=index options, IDF=index futures. Map onto legacy OPTIDX/FUTIDX labels.
    inst_map = {"IDO": "OPTIDX", "IDF": "FUTIDX", "OPTIDX": "OPTIDX", "FUTIDX": "FUTIDX"}
    out["instrument_type"] = out["instrument_type"].map(lambda x: inst_map.get(str(x).upper(), str(x).upper()))
    out = out.loc[out["instrument_type"].isin({"OPTIDX", "FUTIDX"}) & out["symbol"].isin(symbols)].copy()
    out["option_type"] = out["option_type"].replace(
        {"CE": "CE", "PE": "PE", "CA": "CE", "PA": "PE", "XX": "", "NAN": "", "NA": ""}
    )
    return out.reset_index(drop=True)


def normalize_legacy(frame: pd.DataFrame, symbols: set[str]) -> pd.DataFrame:
    """Map pre-UDiFF fo*bhav columns to the unified schema."""

    cols = {c.upper(): c for c in frame.columns}

    def col(*cands: str) -> str | None:
        for c in cands:
            if c in frame.columns:
                return c
            if c.upper() in cols:
                return cols[c.upper()]
        return None

    tcol = col("TIMESTAMP", "TIMESTAMP")
    scol = col("SYMBOL")
    icol = col("INSTRUMENT")
    ecol = col("EXPIRY_DT")
    kcol = col("STRIKE_PR")
    ocol = col("OPTION_TYP")
    open_c = col("OPEN")
    high_c = col("HIGH")
    low_c = col("LOW")
    close_c = col("CLOSE")
    settle_c = col("SETTLE_PR")
    und_c = col("UNDERLYING_VALUE", "UNDERLYING")
    vol_c = col("CONTRACTS")
    oi_c = col("OPEN_INT")

    required = [tcol, scol, icol, ecol, open_c, high_c, low_c, close_c]
    if any(c is None for c in required):
        raise ValueError(f"Legacy frame missing required columns; have {list(frame.columns)}")

    out = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(frame[tcol], errors="coerce").dt.normalize(),
            "symbol": frame[scol].astype(str).str.strip().str.upper(),
            "instrument_type": frame[icol].astype(str).str.strip().str.upper(),
            "expiry_date": pd.to_datetime(frame[ecol], errors="coerce").dt.normalize(),
            "strike": pd.to_numeric(frame[kcol], errors="coerce") if kcol else np.nan,
            "option_type": frame[ocol].astype(str).str.strip().str.upper() if ocol else "",
            "open": pd.to_numeric(frame[open_c], errors="coerce"),
            "high": pd.to_numeric(frame[high_c], errors="coerce"),
            "low": pd.to_numeric(frame[low_c], errors="coerce"),
            "close": pd.to_numeric(frame[close_c], errors="coerce"),
            "settle_pr": pd.to_numeric(frame[settle_c], errors="coerce") if settle_c else pd.NA,
            "underlying_close": pd.to_numeric(frame[und_c], errors="coerce") if und_c else pd.NA,
            "volume": pd.to_numeric(frame[vol_c], errors="coerce").fillna(0) if vol_c else 0,
            "open_interest": pd.to_numeric(frame[oi_c], errors="coerce").fillna(0) if oi_c else 0,
        }
    )
    out = out.loc[out["instrument_type"].isin({"OPTIDX", "FUTIDX"}) & out["symbol"].isin(symbols)].copy()
    out["option_type"] = out["option_type"].replace({"XX": ""})
    return out.reset_index(drop=True)


def normalize_bhavcopy(frame: pd.DataFrame, symbols: set[str], requested: date) -> pd.DataFrame:
    """Holiday-guard + format detect + unified schema."""

    assert_trade_date_matches(frame, requested)
    if "TradDt" in frame.columns or "TckrSymb" in frame.columns or "FinInstrmTp" in frame.columns:
        out = normalize_udiff(frame, symbols)
    else:
        out = normalize_legacy(frame, symbols)
    out = out[UNIFIED_COLUMNS]
    out = out.drop_duplicates(subset=["trade_date", "symbol", "expiry_date", "strike", "option_type"])
    return out.reset_index(drop=True)


def _write_partitioned(frame: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Append/merge into ``data/options_chain/<SYMBOL>/<YYYY-MM>.parquet``."""

    written: list[Path] = []
    if frame.empty:
        return written
    frame = frame.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
    frame["expiry_date"] = pd.to_datetime(frame["expiry_date"]).dt.normalize()
    for symbol, sym_df in frame.groupby("symbol"):
        for period, chunk in sym_df.groupby(sym_df["trade_date"].dt.to_period("M")):
            month_key = str(period)  # YYYY-MM
            path = Path(out_dir) / str(symbol) / f"{month_key}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file():
                existing = pd.read_parquet(path)
                merged = pd.concat([existing, chunk], ignore_index=True)
                merged = merged.drop_duplicates(
                    subset=["trade_date", "symbol", "expiry_date", "strike", "option_type"]
                )
            else:
                merged = chunk
            merged.to_parquet(path, index=False)
            written.append(path)
    return written


def iter_weekdays(start: date, end: date):
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            yield cur
        cur += timedelta(days=1)


def fetch_fo_bhavcopy_range(
    start: date,
    end: date,
    symbols: list[str] | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    sleep_seconds: float = 1.0,
    force: bool = False,
) -> dict[str, str]:
    """Download, normalize, and partition NIFTY/BANKNIFTY OPTIDX/FUTIDX bhavcopies."""

    if end < start:
        raise ValueError("end must be >= start")
    wanted = {s.strip().upper() for s in (symbols or ["NIFTY", "BANKNIFTY"])}
    statuses: dict[str, str] = {}
    for d in iter_weekdays(start, end):
        key = d.isoformat()
        try:
            zpath = download_bhavcopy_zip(d, raw_dir=raw_dir, sleep_seconds=sleep_seconds, force=force)
            if zpath is None:
                statuses[key] = "missing"
                continue
            raw = _read_csv_from_zip(zpath)
            try:
                unified = normalize_bhavcopy(raw, wanted, d)
            except ValueError as exc:
                msg = str(exc)
                if "Holiday/mismatch" in msg or "mismatch" in msg.lower():
                    print(f"[GUARD] {d}: {exc}")
                    statuses[key] = "holiday_mismatch"
                    continue
                raise
            paths = _write_partitioned(unified, out_dir)
            print(f"[OK] {d}: {len(unified)} rows -> {len(paths)} partition(s)")
            statuses[key] = f"ok:{len(unified)}"
        except Exception as exc:
            print(f"[ERR] {d}: {exc}")
            statuses[key] = f"error:{exc}"
    return statuses


def main(argv: list[str] | None = None) -> dict[str, str]:
    parser = argparse.ArgumentParser(description="NSE F&O Bhavcopy downloader (legacy + UDiFF)")
    parser.add_argument("--start", type=str, required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", type=str, required=True, help="YYYY-MM-DD")
    parser.add_argument("--symbols", type=str, default="NIFTY,BANKNIFTY")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--force", action="store_true", help="Re-download zips even if cached.")
    args = parser.parse_args(argv)

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    statuses = fetch_fo_bhavcopy_range(
        start=start,
        end=end,
        symbols=symbols,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        sleep_seconds=args.sleep,
        force=args.force,
    )
    ok = sum(1 for v in statuses.values() if str(v).startswith("ok"))
    print(f"DONE: {ok}/{len(statuses)} weekdays ok")
    return statuses


if __name__ == "__main__":
    main()
