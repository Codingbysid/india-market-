#!/usr/bin/env python3
"""Audit March 2020 kurtosis / MaxDD spike in etf_risk_parity sleeves."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.etf_allocation import (  # noqa: E402
    CASH_SYMBOL,
    CASH_YIELD,
    EtfAllocConfig,
    RISK_PARITY_ASSETS,
    TRADING_DAYS,
    load_etf_panel,
    run_etf_backtest,
)
from src.metrics import compute_performance_metrics  # noqa: E402

CACHE = ROOT / "data" / "cache_etf"
ASSETS = list(RISK_PARITY_ASSETS)


def _load_raw(symbol: str) -> pd.DataFrame:
    path = CACHE / f"{symbol}_1d.parquet"
    df = pd.read_parquet(path)
    stamps = pd.to_datetime(df["timestamp"], errors="coerce")
    if getattr(stamps.dt, "tz", None) is None:
        stamps = stamps.dt.tz_localize("Asia/Kolkata")
    else:
        stamps = stamps.dt.tz_convert("Asia/Kolkata")
    out = df.copy()
    out["timestamp"] = stamps
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp")
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["ret"] = out["close"].pct_change()
    out["abs_ret"] = out["ret"].abs()
    out["symbol"] = symbol
    return out.reset_index(drop=True)


def _flag_bad_tick(row: pd.Series) -> str | None:
    """Heuristic: zero-volume extreme move, OHLC impossible, or isolated spike vs neighbors."""

    reasons: list[str] = []
    o, h, l, c, v = (row["open"], row["high"], row["low"], row["close"], row["volume"])
    if not all(np.isfinite(x) for x in (o, h, l, c)):
        return "non_finite_ohlc"
    if h < max(o, c) or l > min(o, c) or h < l:
        reasons.append("broken_ohlc")
    if abs(row["ret"]) >= 0.08 and (not np.isfinite(v) or v <= 0):
        reasons.append("zero_vol_extreme_move")
    if abs(row["ret"]) >= 0.15:
        reasons.append("ge_15pct_day")
    # Isolated spike: large move that mostly reverses next day (classic bad print).
    if abs(row.get("ret", np.nan)) >= 0.10 and abs(row.get("next_ret", np.nan)) >= 0.08:
        if np.sign(row["ret"]) != np.sign(row["next_ret"]):
            reasons.append("reversal_next_day")
    return "+".join(reasons) if reasons else None


def _portfolio_from_result(result: dict) -> pd.DataFrame:
    eq = result["equity_curve"].astype(float)
    out = pd.DataFrame({"timestamp": eq.index, "close": eq.values})
    out["ret"] = out["close"].pct_change()
    out["abs_ret"] = out["ret"].abs()
    out["symbol"] = "etf_risk_parity"
    out["open"] = out["close"]
    out["high"] = out["close"]
    out["low"] = out["close"]
    out["volume"] = np.nan
    return out


def _print_top10(frames: list[pd.DataFrame], title: str) -> pd.DataFrame:
    all_rows = pd.concat(frames, ignore_index=True)
    top = all_rows.dropna(subset=["abs_ret"]).nlargest(10, "abs_ret")
    cols = ["timestamp", "symbol", "ret", "open", "high", "low", "close", "volume"]
    print(f"\n=== {title} ===")
    print(top[cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    return top


def _scrub_panel(panel: dict[str, pd.DataFrame], drop_keys: set[tuple[str, pd.Timestamp]]) -> dict[str, pd.DataFrame]:
    out = {}
    for sym, df in panel.items():
        if sym == CASH_SYMBOL:
            out[sym] = df
            continue
        mask = []
        for _, row in df.iterrows():
            key = (sym, pd.Timestamp(row["timestamp"]))
            # Also match normalized date keys
            key2 = (sym, pd.Timestamp(row["timestamp"]).tz_convert("Asia/Kolkata").normalize())
            drop = key in drop_keys or key2 in drop_keys or (
                sym,
                pd.Timestamp(row["timestamp"]).normalize(),
            ) in drop_keys
            mask.append(not drop)
        cleaned = df.loc[mask].reset_index(drop=True)
        # Re-ffill is handled inside the backtest; dropping the bad print is enough.
        out[sym] = cleaned
    return out


def main() -> int:
    raw = {sym: _load_raw(sym) for sym in ASSETS}
    for sym, df in raw.items():
        df["next_ret"] = df["ret"].shift(-1)
        df["flag"] = df.apply(_flag_bad_tick, axis=1)

    panel = load_etf_panel(ASSETS + [CASH_SYMBOL], cache_dir=CACHE)
    base = run_etf_backtest(panel, EtfAllocConfig(strategy="risk_parity", capital=1_500_000.0))
    port = _portfolio_from_result(base)

    _print_top10(list(raw.values()) + [port], "Top 10 |abs daily returns| (ETFs + portfolio)")

    print("\n=== February 2020 – April 2020 detail ===")
    start = pd.Timestamp("2020-02-01", tz="Asia/Kolkata")
    end = pd.Timestamp("2020-04-30 23:59:59", tz="Asia/Kolkata")
    covid_rows = []
    for sym, df in raw.items():
        sub = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)].copy()
        sub = sub[sub["abs_ret"] >= 0.03].sort_values("abs_ret", ascending=False)
        covid_rows.append(sub)
    covid = pd.concat(covid_rows, ignore_index=True).sort_values("abs_ret", ascending=False)
    cols = ["timestamp", "symbol", "ret", "open", "high", "low", "close", "volume", "flag"]
    print(covid[cols].head(30).to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    # Portfolio path through COVID
    psub = port[(port["timestamp"] >= start) & (port["timestamp"] <= end)].copy()
    psub["dd"] = psub["close"] / psub["close"].cummax() - 1.0
    worst = psub.nsmallest(5, "ret")
    print("\nPortfolio worst 5 days (Feb–Apr 2020):")
    print(worst[["timestamp", "ret", "close", "dd"]].to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    # Identify confirmed bad ticks: zero-vol extreme OR broken OHLC (not merely large COVID moves).
    bad = []
    for sym, df in raw.items():
        for _, row in df.iterrows():
            flag = row.get("flag")
            if not isinstance(flag, str) or not flag:
                continue
            if "broken_ohlc" in flag or "zero_vol_extreme_move" in flag:
                # Require extreme move so we don't drop quiet zero-volume holidays incorrectly.
                if abs(row["ret"]) >= 0.08:
                    bad.append(row)

    print("\n=== Confirmed bad-tick candidates (zero-vol extreme / broken OHLC) ===")
    if not bad:
        print("None found. March 2020 kurtosis / ~15% MaxDD looks like a real COVID dislocation.")
        scrubbed = None
    else:
        bad_df = pd.DataFrame(bad)
        print(bad_df[cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
        drop_keys = {
            (str(r["symbol"]), pd.Timestamp(r["timestamp"]).tz_convert("Asia/Kolkata").normalize())
            for _, r in bad_df.iterrows()
        }
        scrubbed_panel = _scrub_panel(panel, drop_keys)
        scrubbed = run_etf_backtest(
            scrubbed_panel, EtfAllocConfig(strategy="risk_parity", capital=1_500_000.0)
        )

    def _summary(label: str, result: dict) -> None:
        m = result["metrics"]
        eq = result["equity_curve"].astype(float)
        rets = eq.pct_change().dropna()
        # Match metrics.py excess kurtosis (Fisher)
        kurt = float(rets.kurtosis()) if len(rets) else float("nan")
        print(
            f"{label}: ExcessSharpe={m['sharpe_ratio']:.4f} MaxDD={m['max_drawdown_pct']:.4f}% "
            f"Kurtosis={kurt:.4f} (metrics_kurtosis={m.get('kurtosis', float('nan'))}) "
            f"CAGR={m['cagr_pct']:.4f}%"
        )

    print("\n=== Metrics ===")
    _summary("baseline", base)
    if scrubbed is not None:
        _summary("scrubbed_bad_ticks", scrubbed)
        print(
            "Delta ExcessSharpe="
            f"{scrubbed['metrics']['sharpe_ratio'] - base['metrics']['sharpe_ratio']:+.4f} "
            "Delta MaxDD="
            f"{scrubbed['metrics']['max_drawdown_pct'] - base['metrics']['max_drawdown_pct']:+.4f}pp"
        )
    else:
        print("No scrub applied — baseline metrics stand.")

    # Explicit kurtosis of portfolio returns around COVID window for the reported 172.3 claim.
    full_rets = base["equity_curve"].astype(float).pct_change().dropna()
    print(f"\nFull-sample portfolio return kurtosis (Fisher): {float(full_rets.kurtosis()):.4f}")
    print(f"metrics.py kurtosis field: {base['metrics'].get('kurtosis')}")
    covid_rets = psub["ret"].dropna()
    if len(covid_rets) >= 5:
        print(f"Feb–Apr 2020 portfolio kurtosis (Fisher): {float(covid_rets.kurtosis()):.4f}")
        print(f"Feb–Apr 2020 worst day: {float(covid_rets.min()):.4%} on {psub.loc[covid_rets.idxmin(), 'timestamp']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
