"""Multi-day NSE pairs statistical arbitrage (market-neutral, futures cost model)."""

from __future__ import annotations

import argparse
import base64
import io
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .audit_log import HashChainedAuditLog
from .broker_data import _safe_symbol
from .compliance_risk import SebiGuardrails, estimate_indian_txn_costs
from .data_scrub import scrub_nse_ohlcv
from .etf_allocation import _fetch_kite_daily, _fetch_yahoo_daily, _try_kite
from .fetch_basket import resolve_kite_tokens
from .metrics import compute_performance_metrics

DEFAULT_CACHE_DIR = Path("data/cache_pairs")
DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (
    ("HDFCBANK", "ICICIBANK"),
    ("TCS", "INFY"),
    ("SBIN", "BANKBARODA"),
    ("AXISBANK", "KOTAKBANK"),
    ("BPCL", "HINDPETRO"),
)


@dataclass(frozen=True)
class PairsConfig:
    beta_window: int = 60
    z_window: int = 30
    entry_z: float = 2.0
    exit_z: float = 0.25
    stop_z: float = 3.5
    max_hold: int = 15
    min_corr: float = 0.55
    capital: float = 1_500_000.0
    slippage_bps: float = 3.0
    brokerage_per_order: float = 20.0
    segment: str = "stock_futures"

    def __post_init__(self) -> None:
        if self.beta_window < 10 or self.z_window < 5:
            raise ValueError("windows too small")
        if self.entry_z <= self.exit_z:
            raise ValueError("entry_z must exceed exit_z")
        if self.stop_z <= self.entry_z:
            raise ValueError("stop_z must exceed entry_z")
        if self.max_hold < 1:
            raise ValueError("max_hold must be >= 1")
        if self.capital <= 0:
            raise ValueError("capital must be positive")


def fetch_pairs_panel(
    symbols: list[str] | None = None,
    years: float = 5.0,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force: bool = False,
    sleep_seconds: float = 0.35,
) -> dict[str, str]:
    wanted = sorted({s.strip().upper() for pair in DEFAULT_PAIRS for s in pair})
    if symbols:
        wanted = [s.strip().upper() for s in symbols]
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    end = datetime.now()
    start = end - timedelta(days=int(years * 365.25))
    client = _try_kite()
    token_map = resolve_kite_tokens(client, wanted) if client is not None else {}
    statuses: dict[str, str] = {}
    for sym in wanted:
        path = out_dir / f"{_safe_symbol(sym)}_1d.parquet"
        if path.is_file() and not force:
            print(f"[SKIP] {sym}: {path}")
            statuses[sym] = "skipped"
            continue
        try:
            raw = pd.DataFrame()
            source = "yahoo"
            if client is not None and sym in token_map:
                raw = _fetch_kite_daily(client, token_map[sym], start, end, sleep_seconds=sleep_seconds)
                source = "kite"
            if raw.empty:
                raw = _fetch_yahoo_daily(sym, start, end)
                source = "yahoo"
            if raw.empty:
                statuses[sym] = "empty"
                print(f"[WARN] {sym}: empty")
                continue
            clean, report = scrub_nse_ohlcv(raw, allow_zero_volume_index=False, gap_return_threshold=0.20)
            clean.to_parquet(path, index=False)
            print(f"[OK] {sym}: {len(clean)} daily via {source} (q={report.quality_score:.2f})")
            statuses[sym] = f"ok:{source}"
        except Exception as exc:
            print(f"[ERR] {sym}: {exc}")
            statuses[sym] = f"error:{exc}"
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    return statuses


def load_pairs_panel(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for y, x in DEFAULT_PAIRS:
        for sym in (y, x):
            if sym in out:
                continue
            path = Path(cache_dir) / f"{_safe_symbol(sym)}_1d.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}; run fetch first")
            frame = pd.read_parquet(path)
            stamps = pd.to_datetime(frame["timestamp"], errors="coerce")
            if getattr(stamps.dt, "tz", None) is None:
                stamps = stamps.dt.tz_localize("Asia/Kolkata")
            else:
                stamps = stamps.dt.tz_convert("Asia/Kolkata")
            frame = frame.copy()
            frame["timestamp"] = stamps
            out[sym] = frame.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return out


def _aligned_pair_frames(
    panel: dict[str, pd.DataFrame], y: str, x: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    left = panel[y].set_index("timestamp")[["open", "close"]].astype(float)
    right = panel[x].set_index("timestamp")[["open", "close"]].astype(float)
    idx = left.index.intersection(right.index)
    return left.reindex(idx).dropna(), right.reindex(idx).dropna()


def compute_pair_signals(
    y_close: pd.Series,
    x_close: pd.Series,
    cfg: PairsConfig,
) -> pd.DataFrame:
    """Causal beta/z/corr; returned beta/z/corr columns are already shifted for use at ``t``."""

    y = y_close.astype(float)
    x = x_close.astype(float)
    log_y = np.log(y)
    log_x = np.log(x)

    beta = pd.Series(np.nan, index=y.index, dtype=float)
    for i in range(cfg.beta_window - 1, len(y)):
        xv = log_x.iloc[i - cfg.beta_window + 1 : i + 1].to_numpy()
        yv = log_y.iloc[i - cfg.beta_window + 1 : i + 1].to_numpy()
        var = float(np.var(xv))
        if var <= 0:
            continue
        beta.iloc[i] = float(np.cov(xv, yv, ddof=0)[0, 1] / var)

    spread = log_y - beta * log_x
    z_raw = pd.Series(np.nan, index=y.index, dtype=float)
    for i in range(cfg.z_window - 1, len(y)):
        if not np.isfinite(beta.iloc[i]):
            continue
        window = spread.iloc[i - cfg.z_window + 1 : i + 1]
        sd = float(window.std(ddof=0))
        if sd <= 1e-12:
            continue
        z_raw.iloc[i] = (float(spread.iloc[i]) - float(window.mean())) / sd

    corr = y.pct_change().rolling(cfg.beta_window, min_periods=cfg.beta_window).corr(x.pct_change())
    return pd.DataFrame(
        {
            "beta": beta.shift(1),
            "z": z_raw.shift(1),
            "corr": corr.shift(1),
            "y_close": y,
            "x_close": x,
        },
        index=y.index,
    )


def _apply_open_slip(raw: float, side: int, slip_bps: float) -> float:
    """side +1 = buy (pay up), -1 = sell (receive less)."""

    return float(raw * (1.0 + side * slip_bps / 10_000.0))


def _round_trip_leg_fees(
    buy_notional: float,
    sell_notional: float,
    guardrails: SebiGuardrails,
    slip_bps: float,
) -> float:
    fees = estimate_indian_txn_costs(buy_notional, sell_notional, guardrails)
    slip = (buy_notional + sell_notional) * (slip_bps / 10_000.0)
    return float(fees + slip)


def run_pair_backtest(
    y_bars: pd.DataFrame,
    x_bars: pd.DataFrame,
    cfg: PairsConfig,
    pair_capital: float,
) -> dict:
    """Dollar-neutral pair: each leg sized to ``pair_capital`` gross notional at entry."""

    y = y_bars["close"].astype(float)
    x = x_bars["close"].astype(float)
    y_open = y_bars["open"].astype(float)
    x_open = x_bars["open"].astype(float)
    signals = compute_pair_signals(y, x, cfg)

    guardrails = SebiGuardrails.for_instrument(
        cfg.segment,
        brokerage_per_order=cfg.brokerage_per_order,
        slippage_bps=0.0,
        lot_size=1,
    )

    cash = float(pair_capital)
    pos = 0  # +1 long Y / short X; -1 short Y / long X
    qty_y = 0.0
    qty_x = 0.0
    entry_y = entry_x = entry_z = entry_beta = 0.0
    entry_fees = 0.0
    entry_i = -1
    entry_ts = None
    trades: list[dict] = []
    equity_rows: list[dict] = []
    idx = list(signals.index)

    def _close_position(i: int, ts, z_now: float, reason: str) -> None:
        nonlocal cash, pos, qty_y, qty_x, entry_fees
        yo = float(y_open.iloc[i])
        xo = float(x_open.iloc[i])
        if pos > 0:
            y_fill = _apply_open_slip(yo, -1, cfg.slippage_bps)
            x_fill = _apply_open_slip(xo, +1, cfg.slippage_bps)
            exit_fees = _round_trip_leg_fees(abs(qty_x) * x_fill, abs(qty_y) * y_fill, guardrails, 0.0)
            exit_fees += (abs(qty_y) * y_fill + abs(qty_x) * x_fill) * (cfg.slippage_bps / 10_000.0)
            pnl_gross = (y_fill - entry_y) * qty_y + (entry_x - x_fill) * abs(qty_x)
        else:
            y_fill = _apply_open_slip(yo, +1, cfg.slippage_bps)
            x_fill = _apply_open_slip(xo, -1, cfg.slippage_bps)
            exit_fees = _round_trip_leg_fees(abs(qty_y) * y_fill, abs(qty_x) * x_fill, guardrails, 0.0)
            exit_fees += (abs(qty_y) * y_fill + abs(qty_x) * x_fill) * (cfg.slippage_bps / 10_000.0)
            pnl_gross = (entry_y - y_fill) * abs(qty_y) + (x_fill - entry_x) * qty_x
        pnl_net = float(pnl_gross) - float(exit_fees) - float(entry_fees)
        cash += pair_capital + pnl_net
        trades.append(
            {
                "entry_ts": entry_ts,
                "exit_ts": ts,
                "side": "long_spread" if pos > 0 else "short_spread",
                "entry_z": entry_z,
                "exit_z": float(z_now),
                "beta": float(entry_beta),
                "hold_days": i - entry_i,
                "exit_reason": reason,
                "pnl_inr": pnl_net,
                "fees_inr": float(exit_fees) + float(entry_fees),
                "qty_y": qty_y,
                "qty_x": qty_x,
                "entry_y": entry_y,
                "entry_x": entry_x,
                "exit_y": y_fill,
                "exit_x": x_fill,
            }
        )
        pos = 0
        qty_y = qty_x = 0.0
        entry_fees = 0.0

    for i, ts in enumerate(idx):
        row = signals.iloc[i]
        z = row["z"]
        beta = row["beta"]
        corr = row["corr"]
        yo = float(y_open.iloc[i])
        xo = float(x_open.iloc[i])
        yc = float(y.iloc[i])
        xc = float(x.iloc[i])

        if pos != 0 and np.isfinite(z):
            hold_days = i - entry_i
            reason = None
            if abs(float(z)) >= cfg.stop_z:
                reason = "stop_z"
            elif hold_days >= cfg.max_hold:
                reason = "max_hold"
            elif pos > 0 and float(z) >= -cfg.exit_z:
                reason = "mean_revert"
            elif pos < 0 and float(z) <= cfg.exit_z:
                reason = "mean_revert"
            if reason is not None:
                _close_position(i, ts, float(z), reason)

        if pos == 0 and np.isfinite(z) and np.isfinite(beta) and np.isfinite(corr):
            if float(corr) >= cfg.min_corr and yo > 0 and xo > 0 and float(beta) > 0:
                side = 0
                if float(z) >= cfg.entry_z:
                    side = -1
                elif float(z) <= -cfg.entry_z:
                    side = 1
                if side != 0:
                    if side > 0:
                        y_fill = _apply_open_slip(yo, +1, cfg.slippage_bps)
                        x_fill = _apply_open_slip(xo, -1, cfg.slippage_bps)
                        qty_y = pair_capital / y_fill
                        qty_x = -pair_capital / x_fill
                        entry_fees = _round_trip_leg_fees(qty_y * y_fill, abs(qty_x) * x_fill, guardrails, 0.0)
                    else:
                        y_fill = _apply_open_slip(yo, -1, cfg.slippage_bps)
                        x_fill = _apply_open_slip(xo, +1, cfg.slippage_bps)
                        qty_y = -pair_capital / y_fill
                        qty_x = pair_capital / x_fill
                        entry_fees = _round_trip_leg_fees(qty_x * x_fill, abs(qty_y) * y_fill, guardrails, 0.0)
                    entry_fees += (abs(qty_y) * y_fill + abs(qty_x) * x_fill) * (cfg.slippage_bps / 10_000.0)
                    cash -= pair_capital
                    cash -= entry_fees
                    entry_y, entry_x = y_fill, x_fill
                    entry_z = float(z)
                    entry_beta = float(beta)
                    entry_ts = ts
                    entry_i = i
                    pos = side

        if pos == 0:
            equity = cash
        else:
            if pos > 0:
                unreal = (yc - entry_y) * qty_y + (entry_x - xc) * abs(qty_x)
            else:
                unreal = (entry_y - yc) * abs(qty_y) + (xc - entry_x) * qty_x
            equity = cash + pair_capital + float(unreal)
        equity_rows.append({"timestamp": ts, "equity": equity})

    if pos != 0:
        z_now = float(signals.iloc[-1]["z"]) if np.isfinite(signals.iloc[-1]["z"]) else 0.0
        _close_position(len(idx) - 1, idx[-1], z_now, "session_end")
        equity_rows[-1]["equity"] = cash

    eq = pd.DataFrame(equity_rows)
    pnls = [float(t["pnl_inr"]) for t in trades]
    metrics = compute_performance_metrics(
        eq["equity"], pd.to_datetime(eq["timestamp"]), pnls, pair_capital, periods_per_year=252.0
    )
    holds = [t["hold_days"] for t in trades]
    metrics["avg_hold_days"] = round(float(np.mean(holds)), 3) if holds else 0.0
    metrics["total_fees_inr"] = round(sum(float(t["fees_inr"]) for t in trades), 2)
    return {
        "metrics": metrics,
        "trades": pd.DataFrame(trades),
        "equity_curve": pd.Series(eq["equity"].values, index=pd.to_datetime(eq["timestamp"])),
        "signals": signals,
    }


def run_pairs_portfolio(
    panel: dict[str, pd.DataFrame],
    cfg: PairsConfig | None = None,
    pairs: tuple[tuple[str, str], ...] = DEFAULT_PAIRS,
    audit_path: str | Path | None = None,
    nifty_close: pd.Series | None = None,
) -> dict:
    cfg = cfg or PairsConfig()
    n_pairs = len(pairs)
    pair_cap = cfg.capital / float(n_pairs)
    logger = HashChainedAuditLog(audit_path) if audit_path else None
    if logger is not None:
        logger.append("PARAMETERS_LOCKED", {"strategy": "pairs_statarb", "config": asdict(cfg)})

    per_pair: dict[str, dict] = {}
    curves = []
    all_trades = []
    for y, x in pairs:
        yf, xf = _aligned_pair_frames(panel, y, x)
        common = yf.index.intersection(xf.index)
        y_bars = yf.loc[common]
        x_bars = xf.loc[common]
        result = run_pair_backtest(y_bars, x_bars, cfg, pair_capital=pair_cap)
        key = f"{y}/{x}"
        per_pair[key] = result
        curves.append(result["equity_curve"].rename(key))
        tdf = result["trades"].copy()
        tdf["pair"] = key
        all_trades.append(tdf)
        if logger is not None:
            logger.append("PAIR_COMPLETE", {"pair": key, "metrics": result["metrics"]})

    combined = pd.concat(curves, axis=1).sort_index()
    for col in combined.columns:
        first = combined[col].first_valid_index()
        if first is not None:
            combined.loc[:first, col] = combined.loc[:first, col].fillna(pair_cap)
        combined[col] = combined[col].ffill().fillna(pair_cap)
    port_eq = combined.sum(axis=1)
    trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    pnls = trades_df["pnl_inr"].astype(float).tolist() if not trades_df.empty else []
    metrics = compute_performance_metrics(
        port_eq, pd.Series(port_eq.index), pnls, cfg.capital, periods_per_year=252.0
    )
    if not trades_df.empty:
        metrics["avg_hold_days"] = round(float(trades_df["hold_days"].mean()), 3)
        metrics["total_fees_inr"] = round(float(trades_df["fees_inr"].sum()), 2)
    else:
        metrics["avg_hold_days"] = 0.0
        metrics["total_fees_inr"] = 0.0

    nifty_corr = np.nan
    if nifty_close is not None and len(nifty_close) > 30:
        port_ret = port_eq.pct_change().dropna()
        n_ret = nifty_close.reindex(port_eq.index).pct_change().dropna()
        joined = pd.concat([port_ret, n_ret], axis=1, join="inner").dropna()
        if len(joined) > 30:
            nifty_corr = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
    metrics["nifty_corr"] = round(float(nifty_corr), 4) if np.isfinite(nifty_corr) else None

    gate = _pairs_gate(metrics)
    result = {
        "config": asdict(cfg),
        "metrics": metrics,
        "per_pair_metrics": {k: v["metrics"] for k, v in per_pair.items()},
        "trades": trades_df,
        "equity_curve": port_eq,
        "gate": gate,
    }
    if logger is not None:
        logger.append("BACKTEST_COMPLETE", {"metrics": metrics, "gate": gate})
    return result


def _pairs_gate(metrics: dict) -> dict:
    sharpe = float(metrics.get("sharpe_ratio", 0.0))
    max_dd = float(metrics.get("max_drawdown_pct", 100.0))
    pf = float(metrics.get("profit_factor", 0.0))
    hold = float(metrics.get("avg_hold_days", 0.0))
    corr = metrics.get("nifty_corr")
    corr_ok = corr is None or (np.isfinite(corr) and abs(float(corr)) < 0.20)
    hold_ok = 5.0 <= hold <= 12.0
    passed = sharpe > 1.20 and max_dd < 8.0 and pf > 1.35 and hold_ok and corr_ok
    return {
        "passed": passed,
        "sharpe_ok": sharpe > 1.20,
        "max_dd_ok": max_dd < 8.0,
        "profit_factor_ok": pf > 1.35,
        "hold_ok": hold_ok,
        "corr_ok": corr_ok,
        "thresholds": {
            "sharpe": 1.20,
            "max_dd_pct": 8.0,
            "profit_factor": 1.35,
            "avg_hold_days": [5, 12],
            "nifty_corr": 0.20,
        },
    }


def generate_pairs_report(result: dict, output_html: str | Path) -> Path:
    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eq = result["equity_curve"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(eq.index, eq.values, label="Pairs Portfolio")
    peak = eq.cummax()
    dd = (eq / peak.replace(0, np.nan) - 1.0) * 100.0
    axes[1].fill_between(eq.index, dd.fillna(0.0), 0.0, alpha=0.45)
    axes[0].set_title("NSE Pairs StatArb")
    axes[0].legend()
    axes[1].set_ylabel("Drawdown %")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(out_path.with_name(out_path.stem + "_equity.png"), dpi=130, bbox_inches="tight")
    fig.savefig(buf, dpi=130, bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    gate = result["gate"]
    kpi = pd.DataFrame({"Portfolio": result["metrics"]})
    per = pd.DataFrame(result["per_pair_metrics"]).T
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>NSE Pairs StatArb</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,sans-serif;margin:28px;color:#1f2937}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{border:1px solid #d1d5db;padding:6px 10px;text-align:right}}
th{{background:#f3f4f6}} img{{max-width:100%}}
.gate-pass{{color:#065f46;font-weight:600}}.gate-fail{{color:#991b1b;font-weight:600}}
</style></head><body>
<h1>Multi-Day NSE Pairs StatArb</h1>
<p>Market-neutral log-spread mean-reversion with 2026 stock-futures costs. Signals use t-1 beta/z; fills at open[t].</p>
<h2>Gate: <span class="{'gate-pass' if gate.get('passed') else 'gate-fail'}">{'PASS' if gate.get('passed') else 'FAIL'}</span></h2>
<pre>{gate}</pre>
<h2>Portfolio Metrics</h2>{kpi.to_html()}
<h2>Per-Pair Metrics</h2>{per.to_html()}
<h2>Equity</h2><img src="data:image/png;base64,{b64}"/>
</body></html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="NSE multi-day pairs statistical arbitrage")
    parser.add_argument("--years", type=float, default=5.0)
    parser.add_argument("--entry-z", type=float, default=2.0)
    parser.add_argument("--exit-z", type=float, default=0.25)
    parser.add_argument("--stop-z", type=float, default=3.5)
    parser.add_argument("--max-hold", type=int, default=15)
    parser.add_argument("--beta-window", type=int, default=60)
    parser.add_argument("--z-window", type=int, default=30)
    parser.add_argument("--capital", type=float, default=1_500_000.0)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--force-fetch", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--audit", type=Path, default=None)
    args = parser.parse_args(argv)

    symbols = sorted({s for p in DEFAULT_PAIRS for s in p})
    need = args.force_fetch or any(
        not (args.cache_dir / f"{_safe_symbol(s)}_1d.parquet").is_file() for s in symbols
    )
    if need:
        fetch_pairs_panel(years=args.years, cache_dir=args.cache_dir, force=args.force_fetch)

    panel = load_pairs_panel(args.cache_dir)
    cfg = PairsConfig(
        beta_window=args.beta_window,
        z_window=args.z_window,
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        stop_z=args.stop_z,
        max_hold=args.max_hold,
        capital=args.capital,
    )
    nifty = None
    bees = Path("data/cache_etf/NIFTYBEES_1d.parquet")
    if bees.is_file():
        df = pd.read_parquet(bees)
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        if getattr(ts.dt, "tz", None) is None:
            ts = ts.dt.tz_localize("Asia/Kolkata")
        nifty = pd.Series(df["close"].values, index=ts).sort_index()

    audit = args.audit or Path("logs") / "pairs_statarb_audit.jsonl"
    result = run_pairs_portfolio(panel, cfg=cfg, audit_path=audit, nifty_close=nifty)
    m, g = result["metrics"], result["gate"]
    print(
        f"PAIRS | trades={int(m['total_trades'])} CAGR={m['cagr_pct']:.2f}% Sharpe={m['sharpe_ratio']:.2f} "
        f"MaxDD={m['max_drawdown_pct']:.2f}% PF={m['profit_factor']:.2f} "
        f"AvgHold={m['avg_hold_days']:.1f}d NiftyCorr={m.get('nifty_corr')} "
        f"Fees={m['total_fees_inr']:.0f} | GATE={'PASS' if g['passed'] else 'FAIL'}"
    )
    if args.report is not None:
        print(f"Report -> {generate_pairs_report(result, args.report)}")
    return result


if __name__ == "__main__":
    main()
