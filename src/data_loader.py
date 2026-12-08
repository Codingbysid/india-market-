"""Load real NSE 15-minute bars from CSV or Parquet, then scrub the session."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data_scrub import ScrubReport, scrub_nse_ohlcv

_TIMESTAMP_ALIASES = ("datetime", "date", "time", "ts")


def load_nse_market_data(
    filepath: str | Path,
    session_start: str = "09:15",
    session_end: str = "15:30",
    allow_zero_volume_index: bool = False,
) -> tuple[pd.DataFrame, ScrubReport]:
    """Load OHLCV plus any option or futures columns, then apply the NSE scrubber.

    Recognized optional columns include ``oi`` / ``open_interest``, ``delta``,
    ``iv``, ``underlying_close`` / ``spot``, ``strike``, ``expiry``, ``dte``,
    and ``option_type``. Extra columns survive the scrub because dropped rows
    are removed before the frame is returned.
    """

    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Market data file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            raw = pd.read_parquet(path)
        except ImportError as exc:
            raise ImportError("Reading Parquet requires pyarrow or fastparquet.") from exc
    elif suffix in {".csv", ".txt"}:
        raw = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Use .csv or .parquet.")

    frame = raw.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if "timestamp" not in frame.columns:
        for alias in _TIMESTAMP_ALIASES:
            if alias in frame.columns:
                frame = frame.rename(columns={alias: "timestamp"})
                break
    if "oi" not in frame.columns and "open_interest" in frame.columns:
        frame = frame.rename(columns={"open_interest": "oi"})
    if "underlying_close" not in frame.columns and "spot" in frame.columns:
        frame = frame.rename(columns={"spot": "underlying_close"})

    cleaned, report = scrub_nse_ohlcv(
        frame,
        session_start=session_start,
        session_end=session_end,
        allow_zero_volume_index=allow_zero_volume_index,
    )
    return cleaned, report


def resample_nse_bars(df: pd.DataFrame, rule: str = "30min") -> pd.DataFrame:
    """Resample intraday IST OHLCV bars per trading day aligned to 09:15 IST."""

    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        return df.copy()

    work = df.copy()
    ts = pd.to_datetime(work["timestamp"], errors="raise")
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("Asia/Kolkata")
    else:
        ts = ts.dt.tz_convert("Asia/Kolkata")
    work["timestamp"] = ts
    work = work.sort_values("timestamp").reset_index(drop=True)

    agg_map: dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    for opt_col in ("oi", "open_interest", "delta", "iv", "underlying_close"):
        if opt_col in work.columns:
            agg_map[opt_col] = "last"

    parts: list[pd.DataFrame] = []
    if rule.strip().upper() in {"1D", "D"}:
        for day, day_df in work.groupby(work["timestamp"].dt.date, sort=True):
            row_data: dict[str, object] = {
                "timestamp": pd.Timestamp(f"{day} 09:15:00", tz="Asia/Kolkata")
            }
            for col, agg in agg_map.items():
                series = day_df[col]
                if agg == "first":
                    row_data[col] = series.iloc[0]
                elif agg == "last":
                    row_data[col] = series.iloc[-1]
                elif agg == "max":
                    row_data[col] = series.max()
                elif agg == "min":
                    row_data[col] = series.min()
                elif agg == "sum":
                    row_data[col] = series.sum()
            parts.append(pd.DataFrame([row_data]))
    else:
        for _, day_df in work.groupby(work["timestamp"].dt.date, sort=True):
            res = (
                day_df.set_index("timestamp")
                .resample(rule, origin="start_day", offset="15min", label="left", closed="left")
                .agg(agg_map)
                .dropna(subset=["open", "high", "low", "close"])
                .reset_index()
            )
            if not res.empty:
                parts.append(res)

    if not parts:
        return work.iloc[0:0].loc[:, ["timestamp", *agg_map.keys()]].copy()
    return pd.concat(parts, ignore_index=True)
