"""NIFTY / BANKNIFTY futures Opening Range Breakout on 5-minute bars."""

from __future__ import annotations

import argparse
import base64
import io
import math
from dataclasses import asdict, dataclass
from datetime import time
from math import floor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .audit_log import HashChainedAuditLog
from .compliance_risk import SebiGuardrails, estimate_indian_txn_costs
from .fetch_intraday_5m import DEFAULT_CACHE_DIR
from .metrics import compute_performance_metrics

IST = "Asia/Kolkata"
SESSION_OPEN = time(9, 15)
EOD_FLAT = time(15, 15)
DEFAULT_LOT = {"NIFTY": 65, "BANKNIFTY": 30}
TICK_SIZE = 0.05  # NIFTY / BANKNIFTY index-futures tick


@dataclass(frozen=True)
class OrbConfig:
    or_minutes: int = 30
    min_or_pct: float = 0.002
    max_or_pct: float = 0.012
    last_entry: str = "13:30"
    stop_mult: float = 0.75
    target_mult: float = 2.0
    allow_short: bool = True
    lot_size: int = 65
    capital: float = 1_500_000.0
    risk_per_trade: float = 0.01
    max_leverage: float = 2.0
    slippage_ticks: int = 2
    tick_size: float = TICK_SIZE
    min_bars_per_day: int = 60
    segment: str = "index_futures"
    brokerage_per_order: float = 20.0

    def __post_init__(self) -> None:
        if self.or_minutes < 5 or self.or_minutes % 5 != 0:
            raise ValueError("or_minutes must be a positive multiple of 5")
        if self.min_or_pct < 0 or self.max_or_pct <= self.min_or_pct:
            raise ValueError("require 0 <= min_or_pct < max_or_pct")
        if self.stop_mult <= 0:
            raise ValueError("stop_mult must be positive")
        if self.target_mult < 0:
            raise ValueError("target_mult must be >= 0 (0 disables target)")
        if self.lot_size < 1:
            raise ValueError("lot_size must be >= 1")
        if self.capital <= 0 or self.risk_per_trade <= 0 or self.max_leverage <= 0:
            raise ValueError("capital, risk_per_trade, and max_leverage must be positive")
        if self.slippage_ticks < 0 or self.tick_size <= 0:
            raise ValueError("slippage_ticks >= 0 and tick_size > 0 required")
        if self.min_bars_per_day < 10:
            raise ValueError("min_bars_per_day too small for a valid session")


def _parse_hhmm(value: str) -> time:
    hour, minute = value.strip().split(":")
    return time(int(hour), int(minute))


def _ensure_ist(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    stamps = pd.to_datetime(out["timestamp"], errors="coerce")
    if getattr(stamps.dt, "tz", None) is None:
        stamps = stamps.dt.tz_localize(IST)
    else:
        stamps = stamps.dt.tz_convert(IST)
    out["timestamp"] = stamps
    return out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def load_5m_bars(symbol: str, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> pd.DataFrame:
    path = Path(cache_dir) / f"{symbol.strip().upper()}_5m.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing 5m cache at {path}. Run: python3 -m src.fetch_intraday_5m --years 3"
        )
    return _ensure_ist(pd.read_parquet(path))


def _slippage_points(cfg: OrbConfig) -> float:
    return float(cfg.slippage_ticks) * float(cfg.tick_size)


def _apply_entry_slip(raw: float, side: int, slip: float) -> float:
    # Long pays up; short sells down.
    return float(raw + side * slip)


def _apply_exit_slip(raw: float, side: int, slip: float) -> float:
    # Closing a long sells down; covering a short buys up.
    return float(raw - side * slip)


def _size_lots(entry: float, stop: float, equity: float, cfg: OrbConfig) -> int:
    risk_per_unit = abs(entry - stop) * cfg.lot_size
    if risk_per_unit <= 0 or equity <= 0:
        return 0
    risk_budget = equity * cfg.risk_per_trade
    by_risk = max(1, int(floor(risk_budget / risk_per_unit)))
    max_by_lev = max(1, int(floor((equity * cfg.max_leverage) / (entry * cfg.lot_size))))
    return int(max(1, min(by_risk, max_by_lev)))


def _round_trip_costs(
    side: int,
    entry_fill: float,
    exit_fill: float,
    qty: int,
    guardrails: SebiGuardrails,
) -> float:
    notional_entry = abs(entry_fill) * qty
    notional_exit = abs(exit_fill) * qty
    # Futures STT is sell-side: long exit is the sell; short entry is the sell.
    if side > 0:
        buy_value, sell_value = notional_entry, notional_exit
    else:
        buy_value, sell_value = notional_exit, notional_entry
    return float(estimate_indian_txn_costs(buy_value, sell_value, guardrails))


def _trade_pnl(
    side: int,
    entry_fill: float,
    exit_fill: float,
    lots: int,
    lot_size: int,
    guardrails: SebiGuardrails,
) -> tuple[float, float]:
    qty = lots * lot_size
    gross = side * (exit_fill - entry_fill) * qty
    fees = _round_trip_costs(side, entry_fill, exit_fill, qty, guardrails)
    return float(gross - fees), float(fees)


def _or_end_time(or_minutes: int) -> time:
    # Inclusive last OR bar start: 09:15 + or_minutes - 5m (e.g. 30m OR → 09:40).
    end_minutes = 9 * 60 + 15 + or_minutes - 5
    return time(end_minutes // 60, end_minutes % 60)


def run_orb_backtest(
    bars: pd.DataFrame,
    cfg: OrbConfig | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    """Zero-lookahead Opening Range Breakout on scrubbed 5m IST bars."""

    cfg = cfg or OrbConfig()
    frame = _ensure_ist(bars)
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"bars missing columns: {sorted(missing)}")

    guardrails = SebiGuardrails.for_instrument(
        cfg.segment,
        lot_size=cfg.lot_size,
        risk_per_trade=cfg.risk_per_trade,
        brokerage_per_order=cfg.brokerage_per_order,
        max_notional_exposure_inr=cfg.capital * cfg.max_leverage * 1.25,
        max_net_delta=float(cfg.lot_size * 50),
        slippage_bps=0.0,  # tick slippage applied explicitly on fills
    )
    slip = _slippage_points(cfg)
    or_end = _or_end_time(cfg.or_minutes)
    scan_start = time((9 * 60 + 15 + cfg.or_minutes) // 60, (9 * 60 + 15 + cfg.or_minutes) % 60)
    last_entry = _parse_hhmm(cfg.last_entry)

    logger = HashChainedAuditLog(audit_path) if audit_path else None
    if logger is not None:
        logger.append(
            "PARAMETERS_LOCKED",
            {"strategy": "intraday_orb", "config": asdict(cfg), "guardrails": asdict(guardrails)},
        )

    frame = frame.copy()
    frame["session_date"] = frame["timestamp"].dt.tz_convert(IST).dt.date
    equity = float(cfg.capital)
    trades: list[dict] = []
    daily_rows: list[dict] = []

    for session_date, day in frame.groupby("session_date", sort=True):
        day = day.reset_index(drop=True)
        day_pnl = 0.0
        day_fees = 0.0

        if len(day) < cfg.min_bars_per_day:
            daily_rows.append({"date": session_date, "equity": equity, "pnl": 0.0, "traded": False})
            continue

        clock = day["timestamp"].dt.time
        if clock.iloc[0] > SESSION_OPEN:
            daily_rows.append({"date": session_date, "equity": equity, "pnl": 0.0, "traded": False})
            continue

        or_mask = (clock >= SESSION_OPEN) & (clock <= or_end)
        or_bars = day.loc[or_mask]
        if len(or_bars) < max(2, cfg.or_minutes // 5):
            daily_rows.append({"date": session_date, "equity": equity, "pnl": 0.0, "traded": False})
            continue

        or_high = float(or_bars["high"].max())
        or_low = float(or_bars["low"].min())
        or_open = float(or_bars["open"].iloc[0])
        or_width = or_high - or_low
        if or_open <= 0 or or_width <= 0:
            daily_rows.append({"date": session_date, "equity": equity, "pnl": 0.0, "traded": False})
            continue
        or_pct = or_width / or_open
        if not (cfg.min_or_pct <= or_pct <= cfg.max_or_pct):
            daily_rows.append({"date": session_date, "equity": equity, "pnl": 0.0, "traded": False})
            continue

        # Indices into ``day`` for the scan window (signal bars).
        signal_idx = [
            i
            for i, t in enumerate(clock)
            if scan_start <= t <= last_entry
        ]
        traded_today = False
        position: dict | None = None

        for i in signal_idx:
            if traded_today or position is not None:
                break
            if i + 1 >= len(day):
                break
            close_i = float(day.at[i, "close"])
            side = 0
            if close_i > or_high:
                side = 1
            elif cfg.allow_short and close_i < or_low:
                side = -1
            if side == 0:
                continue

            entry_i = i + 1
            raw_entry = float(day.at[entry_i, "open"])
            entry_fill = _apply_entry_slip(raw_entry, side, slip)
            if side > 0:
                stop_price = max(or_low, entry_fill - cfg.stop_mult * or_width)
            else:
                stop_price = min(or_high, entry_fill + cfg.stop_mult * or_width)

            if abs(entry_fill - stop_price) <= 0:
                continue

            lots = _size_lots(entry_fill, stop_price, equity, cfg)
            if lots < 1:
                continue

            target_price: float | None = None
            if cfg.target_mult > 0:
                target_price = entry_fill + side * cfg.target_mult * or_width

            position = {
                "side": side,
                "entry_i": entry_i,
                "entry_ts": day.at[entry_i, "timestamp"],
                "entry_fill": entry_fill,
                "stop_price": float(stop_price),
                "target_price": target_price,
                "lots": lots,
                "or_high": or_high,
                "or_low": or_low,
                "or_width": or_width,
                "signal_i": i,
                "signal_close": close_i,
            }
            traded_today = True

            # Manage from bars AFTER the entry bar (j > entry_i), then EOD.
            exit_fill = None
            exit_ts = None
            exit_reason = None
            for j in range(entry_i + 1, len(day)):
                bar_t = clock.iloc[j]
                high_j = float(day.at[j, "high"])
                low_j = float(day.at[j, "low"])
                close_j = float(day.at[j, "close"])

                # Hard EOD flatten at 15:15 close (checked after stop/target on same bar).
                stop_hit = (side > 0 and low_j <= position["stop_price"]) or (
                    side < 0 and high_j >= position["stop_price"]
                )
                target_hit = False
                if target_price is not None:
                    target_hit = (side > 0 and high_j >= target_price) or (
                        side < 0 and low_j <= target_price
                    )

                if stop_hit:
                    # Conservative: if both stop and target tag the same bar, take the stop.
                    raw_exit = float(position["stop_price"])
                    exit_fill = _apply_exit_slip(raw_exit, side, slip)
                    exit_ts = day.at[j, "timestamp"]
                    exit_reason = "stop"
                    break
                if target_hit:
                    raw_exit = float(target_price)
                    exit_fill = _apply_exit_slip(raw_exit, side, slip)
                    exit_ts = day.at[j, "timestamp"]
                    exit_reason = "target"
                    break
                if bar_t >= EOD_FLAT:
                    raw_exit = close_j
                    exit_fill = _apply_exit_slip(raw_exit, side, slip)
                    exit_ts = day.at[j, "timestamp"]
                    exit_reason = "eod"
                    break

            if exit_fill is None:
                # No 15:15 bar found — flatten on last available bar close.
                j = len(day) - 1
                raw_exit = float(day.at[j, "close"])
                exit_fill = _apply_exit_slip(raw_exit, side, slip)
                exit_ts = day.at[j, "timestamp"]
                exit_reason = "session_end"

            net, fees = _trade_pnl(
                side,
                entry_fill,
                float(exit_fill),
                lots,
                cfg.lot_size,
                guardrails,
            )
            equity += net
            day_pnl += net
            day_fees += fees
            trade = {
                "date": session_date,
                "side": "long" if side > 0 else "short",
                "entry_ts": position["entry_ts"],
                "exit_ts": exit_ts,
                "entry_fill": entry_fill,
                "exit_fill": float(exit_fill),
                "stop_price": position["stop_price"],
                "target_price": target_price,
                "lots": lots,
                "qty": lots * cfg.lot_size,
                "or_high": or_high,
                "or_low": or_low,
                "or_width": or_width,
                "or_pct": or_pct,
                "signal_close": close_i,
                "exit_reason": exit_reason,
                "gross_points": side * (float(exit_fill) - entry_fill),
                "fees_inr": fees,
                "pnl_inr": net,
                "equity_after": equity,
            }
            trades.append(trade)
            if logger is not None:
                logger.append("TRADE_CLOSED", trade)
            position = None

        daily_rows.append(
            {
                "date": session_date,
                "equity": equity,
                "pnl": day_pnl,
                "fees": day_fees,
                "traded": traded_today,
            }
        )

    daily = pd.DataFrame(daily_rows)
    if daily.empty:
        raise ValueError("No session days in bars")
    equity_curve = daily["equity"].astype(float)
    # Daily timestamps at session date for metrics annualization.
    stamps = pd.to_datetime(pd.Series(daily["date"].astype(str))) + pd.Timedelta(hours=15, minutes=15)
    trade_pnls = [float(t["pnl_inr"]) for t in trades]
    metrics = compute_performance_metrics(
        equity_curve,
        stamps,
        trade_pnls,
        initial_capital=cfg.capital,
        periods_per_year=252.0,
    )

    wins = [p for p in trade_pnls if p > 0]
    losses = [p for p in trade_pnls if p < 0]
    metrics["avg_win_inr"] = round(float(np.mean(wins)), 4) if wins else 0.0
    metrics["avg_loss_inr"] = round(float(np.mean(losses)), 4) if losses else 0.0
    metrics["total_fees_inr"] = round(sum(float(t["fees_inr"]) for t in trades), 2)
    metrics["n_sessions"] = float(len(daily))
    metrics["n_traded_sessions"] = float(sum(1 for r in daily_rows if r.get("traded")))

    trades_df = pd.DataFrame(trades)
    result = {
        "config": asdict(cfg),
        "metrics": metrics,
        "trades": trades_df,
        "daily": daily,
        "equity_curve": pd.Series(equity_curve.values, index=pd.to_datetime(daily["date"])),
        "gate": _evaluate_gate(metrics),
    }
    if logger is not None:
        logger.append("BACKTEST_COMPLETE", {"metrics": metrics, "gate": result["gate"]})
    return result


def _evaluate_gate(metrics: dict) -> dict:
    sharpe = float(metrics.get("sharpe_ratio", 0.0))
    max_dd = float(metrics.get("max_drawdown_pct", 100.0))
    pf = float(metrics.get("profit_factor", 0.0))
    avg_win = float(metrics.get("avg_win_inr", 0.0))
    avg_loss = float(metrics.get("avg_loss_inr", 0.0))
    avg_loss_abs = abs(avg_loss)
    passed = (
        sharpe > 1.25
        and max_dd < 10.0
        and pf > 1.30
        and avg_win > avg_loss_abs
        and avg_win > 0
    )
    return {
        "passed": passed,
        "sharpe_ok": sharpe > 1.25,
        "max_dd_ok": max_dd < 10.0,
        "profit_factor_ok": pf > 1.30,
        "avg_win_gt_avg_loss": avg_win > avg_loss_abs and avg_win > 0,
        "thresholds": {
            "sharpe": 1.25,
            "max_dd_pct": 10.0,
            "profit_factor": 1.30,
        },
    }


def generate_orb_report(result: dict, output_html: str | Path) -> Path:
    """Write a self-contained HTML diagnostics report for an ORB run."""

    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    equity = result["equity_curve"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    if len(equity):
        axes[0].plot(equity.index, equity.values, label="ORB Equity")
        peak = equity.cummax()
        dd = (equity / peak.replace(0, np.nan) - 1.0) * 100.0
        axes[1].fill_between(equity.index, dd.fillna(0.0), 0.0, alpha=0.45, label="Drawdown %")
    axes[0].set_title("Intraday ORB Equity")
    axes[0].set_ylabel("Equity (INR)")
    axes[0].legend()
    axes[1].set_title("Underwater Drawdown")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].legend()
    fig.tight_layout()

    png_path = out_path.with_name(out_path.stem + "_equity.png")
    fig.savefig(png_path, format="png", bbox_inches="tight", dpi=130)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    equity_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    metrics = result["metrics"]
    gate = result["gate"]
    trades = result["trades"]
    kpi = pd.DataFrame({"ORB": metrics})
    recent = trades.tail(25) if isinstance(trades, pd.DataFrame) and not trades.empty else pd.DataFrame()
    gate_label = "PASS" if gate.get("passed") else "FAIL"
    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Intraday ORB Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 28px; color: #1f2937; }}
    h1, h2 {{ margin-top: 24px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 6px 10px; text-align: right; }}
    th {{ background: #f3f4f6; }}
    img {{ max-width: 100%; border: 1px solid #e5e7eb; padding: 6px; background: #fff; }}
    .gate-pass {{ color: #065f46; font-weight: 600; }}
    .gate-fail {{ color: #991b1b; font-weight: 600; }}
    p.note {{ color: #4b5563; max-width: 820px; }}
  </style>
</head>
<body>
  <h1>NIFTY Futures Intraday Opening Range Breakout</h1>
  <p class="note">Zero-lookahead 5m ORB: signal on bar close, fill next open, intrabar stop,
  hard flatten at 15:15 IST. Costs use index-futures STT (0.05% sell-side) + brokerage + tick slippage.</p>
  <h2>Gate: <span class="{'gate-pass' if gate.get('passed') else 'gate-fail'}">{gate_label}</span></h2>
  <pre>{gate}</pre>
  <h2>1. Summary Metrics</h2>
  {kpi.to_html()}
  <h2>2. Equity Curve and Drawdown</h2>
  <img src="data:image/png;base64,{equity_b64}" alt="ORB equity" />
  <h2>3. Recent Trades (Last 25)</h2>
  {recent.to_html(index=False) if not recent.empty else "<p>No trades.</p>"}
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Intraday 5m Opening Range Breakout backtest")
    parser.add_argument("--symbol", default="NIFTY", choices=("NIFTY", "BANKNIFTY"))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--or-minutes", type=int, default=30)
    parser.add_argument("--min-or-pct", type=float, default=0.002)
    parser.add_argument("--max-or-pct", type=float, default=0.012)
    parser.add_argument("--last-entry", default="13:30")
    parser.add_argument("--stop-mult", type=float, default=0.75)
    parser.add_argument("--target-mult", type=float, default=2.0, help="0 disables profit target")
    parser.add_argument("--allow-short", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lot-size", type=int, default=None)
    parser.add_argument("--capital", type=float, default=1_500_000.0)
    parser.add_argument("--risk-per-trade", type=float, default=0.01)
    parser.add_argument("--max-leverage", type=float, default=2.0)
    parser.add_argument("--slippage-ticks", type=int, default=2)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--audit", type=Path, default=None)
    args = parser.parse_args(argv)

    symbol = args.symbol.strip().upper()
    lot_size = args.lot_size if args.lot_size is not None else DEFAULT_LOT[symbol]
    cfg = OrbConfig(
        or_minutes=args.or_minutes,
        min_or_pct=args.min_or_pct,
        max_or_pct=args.max_or_pct,
        last_entry=args.last_entry,
        stop_mult=args.stop_mult,
        target_mult=args.target_mult,
        allow_short=bool(args.allow_short),
        lot_size=lot_size,
        capital=args.capital,
        risk_per_trade=args.risk_per_trade,
        max_leverage=args.max_leverage,
        slippage_ticks=args.slippage_ticks,
    )
    bars = load_5m_bars(symbol, cache_dir=args.cache_dir)
    audit = args.audit or Path("logs") / f"{symbol.lower()}_5m_orb_audit.jsonl"
    result = run_orb_backtest(bars, cfg=cfg, audit_path=audit)

    m = result["metrics"]
    g = result["gate"]
    print(
        f"{symbol} ORB ({cfg.or_minutes}m) | trades={int(m['total_trades'])} "
        f"CAGR={m['cagr_pct']:.2f}% Sharpe={m['sharpe_ratio']:.2f} "
        f"MaxDD={m['max_drawdown_pct']:.2f}% PF={m['profit_factor']:.2f} "
        f"WR={m['win_rate_pct']:.1f}% AvgW={m['avg_win_inr']:.0f} AvgL={m['avg_loss_inr']:.0f} "
        f"Fees={m['total_fees_inr']:.0f} | GATE={'PASS' if g['passed'] else 'FAIL'}"
    )
    if args.report is not None:
        path = generate_orb_report(result, args.report)
        print(f"Report -> {path}")
    return result


if __name__ == "__main__":
    main()
