"""NSE intraday OHLCV scrubbing.

Drops duplicate timestamps, bars outside the IST cash session, and structurally
invalid prices or volumes. Large bar-to-bar jumps and contract changes are
flagged as gap or rollover anomalies so they can be reviewed before a backtest.
Exchange holidays are not calendared here; Saturday and Sunday bars are removed.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

REQUIRED_COLUMNS = frozenset({"timestamp", "open", "high", "low", "close", "volume"})


@dataclass(frozen=True)
class ScrubReport:
    """Row accounting for one scrub pass."""

    input_rows: int
    output_rows: int
    dropped_duplicates: int
    dropped_invalid_ohlc: int
    dropped_outside_session: int
    dropped_bad_timestamps: int
    gaps_flagged: int
    rollovers_flagged: int
    dropped_gaps: int
    quality_score: float


def scrub_nse_ohlcv(
    df: pd.DataFrame,
    session_start: str = "09:15",
    session_end: str = "15:30",
    allow_zero_volume_index: bool = False,
    gap_return_threshold: float = 0.05,
    drop_gaps: bool = False,
) -> tuple[pd.DataFrame, ScrubReport]:
    """Return a cleaned IST OHLCV frame and a data-quality report.

    Optional columns ``delta``, ``oi``, ``symbol``, and ``contract`` are kept.
    Negative open interest is treated as invalid. Delta is coerced to a number
    and left on the frame for position sizing; it is not a filter.

    ``gap_return_threshold`` flags absolute close-to-close returns above that
    fraction (default 5 percent, which is extreme for a 15-minute NIFTY bar).
    Flagged gaps stay in the frame unless ``drop_gaps`` is set.
    """

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if gap_return_threshold <= 0:
        raise ValueError("gap_return_threshold must be positive")

    input_rows = len(df)
    out = df.copy()

    ts = pd.to_datetime(out["timestamp"], errors="coerce")
    bad_ts = int(ts.isna().sum())
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("Asia/Kolkata")
    else:
        ts = ts.dt.tz_convert("Asia/Kolkata")
    out["timestamp"] = ts
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp")

    before_dedup = len(out)
    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    dropped_duplicates = before_dedup - len(out)

    clock = out["timestamp"].dt.time
    start_t = pd.to_datetime(session_start, format="%H:%M").time()
    end_t = pd.to_datetime(session_end, format="%H:%M").time()
    weekday = out["timestamp"].dt.day_of_week
    in_session = (clock >= start_t) & (clock <= end_t) & (weekday < 5)
    dropped_outside_session = int((~in_session).sum())
    out = out.loc[in_session].copy()

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "delta" in out.columns:
        out["delta"] = pd.to_numeric(out["delta"], errors="coerce")
    if "oi" in out.columns:
        out["oi"] = pd.to_numeric(out["oi"], errors="coerce")

    price_ok = (
        (out["open"] > 0)
        & (out["high"] > 0)
        & (out["low"] > 0)
        & (out["close"] > 0)
        & (out["high"] >= out[["open", "close", "low"]].max(axis=1))
        & (out["low"] <= out[["open", "close", "high"]].min(axis=1))
    )
    volume_ok = out["volume"] >= 0 if allow_zero_volume_index else out["volume"] > 0
    finite = out[["open", "high", "low", "close", "volume"]].notna().all(axis=1)
    if "oi" in out.columns:
        oi_ok = out["oi"].isna() | (out["oi"] >= 0)
    else:
        oi_ok = True
    valid = price_ok & volume_ok & finite & oi_ok
    dropped_invalid_ohlc = int((~valid).sum())
    out = out.loc[valid].copy()

    if out.empty:
        report = ScrubReport(
            input_rows=input_rows,
            output_rows=0,
            dropped_duplicates=dropped_duplicates,
            dropped_invalid_ohlc=dropped_invalid_ohlc,
            dropped_outside_session=dropped_outside_session,
            dropped_bad_timestamps=bad_ts,
            gaps_flagged=0,
            rollovers_flagged=0,
            dropped_gaps=0,
            quality_score=0.0,
        )
        return out.reset_index(drop=True), report

    returns = out["close"].pct_change().abs()
    gap_flag = returns > gap_return_threshold
    gap_flag.iloc[0] = False
    if "contract" in out.columns:
        rollover = out["contract"].astype("string").ne(out["contract"].astype("string").shift(1))
        rollover.iloc[0] = False
        rollover = rollover.fillna(False)
    else:
        rollover = pd.Series(False, index=out.index)

    out["gap_flag"] = gap_flag.to_numpy()
    out["rollover_flag"] = rollover.to_numpy()
    gaps_flagged = int(out["gap_flag"].sum())
    rollovers_flagged = int(out["rollover_flag"].sum())
    dropped_gaps = 0
    if drop_gaps:
        keep = ~out["gap_flag"]
        dropped_gaps = int((~keep).sum())
        out = out.loc[keep].copy()

    out = out.reset_index(drop=True)
    quality = (len(out) / input_rows) if input_rows else 0.0
    report = ScrubReport(
        input_rows=input_rows,
        output_rows=len(out),
        dropped_duplicates=dropped_duplicates,
        dropped_invalid_ohlc=dropped_invalid_ohlc,
        dropped_outside_session=dropped_outside_session,
        dropped_bad_timestamps=bad_ts,
        gaps_flagged=gaps_flagged,
        rollovers_flagged=rollovers_flagged,
        dropped_gaps=dropped_gaps,
        quality_score=round(quality, 6),
    )
    return out, report
