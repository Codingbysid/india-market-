"""Intraday TWAP / Z-score mean-reversion on 5-minute index bars (volume-free)."""

from __future__ import annotations

import argparse
import base64
import io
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
from .intraday_orb import (
    DEFAULT_LOT,
    EOD_FLAT,
    IST,
    SESSION_OPEN,
    TICK_SIZE,
    _apply_entry_slip,
    _apply_exit_slip,
    _ensure_ist,
    _parse_hhmm,
    load_5m_bars,
)
from .metrics import compute_performance_metrics

OR_END = time(9, 40)  # 09:15..09:40 inclusive (30m opening range)


@dataclass(frozen=True)
class MrConfig:
    entry_z: float = 2.0
    stop_std: float = 1.5
    max_or_pct: float = 0.008
    start_time: str = "10:15"
    last_entry: str = "13:45"
    lot_size: int = 65
    capital: float = 1_500_000.0
    risk_per_trade: float = 0.01
    max_leverage: float = 2.0
    slippage_ticks: int = 2
    tick_size: float = TICK_SIZE
    min_bars_per_day: int = 60
    min_twap_bars: int = 6  # need a few bars before z-score is meaningful
    segment: str = "index_futures"
    brokerage_per_order: float = 20.0

    def __post_init__(self) -> None:
        if self.entry_z <= 0 or self.stop_std <= 0:
            raise ValueError("entry_z and stop_std must be positive")
        if self.max_or_pct <= 0:
            raise ValueError("max_or_pct must be positive")
        if self.lot_size < 1:
            raise ValueError("lot_size must be >= 1")
        if self.capital <= 0 or self.risk_per_trade <= 0 or self.max_leverage <= 0:
            raise ValueError("capital, risk_per_trade, and max_leverage must be positive")
        if self.slippage_ticks < 0 or self.tick_size <= 0:
            raise ValueError("slippage_ticks >= 0 and tick_size > 0 required")
        if self.min_bars_per_day < 10:
            raise ValueError("min_bars_per_day too small")


def compute_session_twap_features(day: pd.DataFrame) -> pd.DataFrame:
    """Expanding TWAP / std / z-score using bars ``0..i`` only (zero lookahead)."""

    out = day.copy()
    typical = (out["high"].astype(float) + out["low"].astype(float) + out["close"].astype(float)) / 3.0
    # Expanding mean/std over the session (causal).
    twap = typical.expanding(min_periods=1).mean()
    twap_std = typical.expanding(min_periods=2).std(ddof=0)
    twap_std = twap_std.fillna(0.0)
    z = pd.Series(np.nan, index=out.index, dtype=float)
    valid = twap_std > 1e-6
    z.loc[valid] = (out.loc[valid, "close"].astype(float) - twap.loc[valid]) / twap_std.loc[valid]
    out["typical"] = typical
    out["twap"] = twap
    out["twap_std"] = twap_std
    out["z_score"] = z
    return out


def _opening_range_pct(day: pd.DataFrame) -> float | None:
    clock = day["timestamp"].dt.time
    or_bars = day.loc[(clock >= SESSION_OPEN) & (clock <= OR_END)]
    if len(or_bars) < 2:
        return None
    or_high = float(or_bars["high"].max())
    or_low = float(or_bars["low"].min())
    or_open = float(or_bars["open"].iloc[0])
    if or_open <= 0 or or_high <= or_low:
        return None
    return (or_high - or_low) / or_open


def _size_lots(entry: float, stop: float, equity: float, cfg: MrConfig) -> int:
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


def _evaluate_gate(metrics: dict) -> dict:
    sharpe = float(metrics.get("sharpe_ratio", 0.0))
    max_dd = float(metrics.get("max_drawdown_pct", 100.0))
    pf = float(metrics.get("profit_factor", 0.0))
    passed = sharpe > 1.25 and max_dd < 10.0 and pf > 1.30
    return {
        "passed": passed,
        "sharpe_ok": sharpe > 1.25,
        "max_dd_ok": max_dd < 10.0,
        "profit_factor_ok": pf > 1.30,
        "thresholds": {"sharpe": 1.25, "max_dd_pct": 10.0, "profit_factor": 1.30},
    }


def run_mr_backtest(
    bars: pd.DataFrame,
    cfg: MrConfig | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    """Zero-lookahead session-TWAP mean-reversion on scrubbed 5m IST bars."""

    cfg = cfg or MrConfig()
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
        slippage_bps=0.0,
    )
    slip = float(cfg.slippage_ticks) * float(cfg.tick_size)
    start_t = _parse_hhmm(cfg.start_time)
    last_entry = _parse_hhmm(cfg.last_entry)

    logger = HashChainedAuditLog(audit_path) if audit_path else None
    if logger is not None:
        logger.append(
            "PARAMETERS_LOCKED",
            {"strategy": "intraday_twap_mr", "config": asdict(cfg), "guardrails": asdict(guardrails)},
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

        or_pct = _opening_range_pct(day)
        if or_pct is None or or_pct > cfg.max_or_pct:
            # Trend / news day filter — skip fading.
            daily_rows.append(
                {
                    "date": session_date,
                    "equity": equity,
                    "pnl": 0.0,
                    "traded": False,
                    "or_pct": or_pct,
                    "skipped": "or_filter",
                }
            )
            continue

        day = compute_session_twap_features(day)
        signal_idx = [i for i, t in enumerate(clock) if start_t <= t <= last_entry]
        traded_today = False

        for i in signal_idx:
            if traded_today:
                break
            if i + 1 >= len(day) or i + 1 < cfg.min_twap_bars:
                continue
            z_i = day.at[i, "z_score"]
            std_i = float(day.at[i, "twap_std"])
            twap_i = float(day.at[i, "twap"])
            if not np.isfinite(z_i) or std_i <= 1e-6:
                continue

            side = 0
            if float(z_i) >= cfg.entry_z:
                side = -1  # short fade of upside extension
            elif float(z_i) <= -cfg.entry_z:
                side = 1  # long fade of downside extension
            if side == 0:
                continue

            entry_i = i + 1
            raw_entry = float(day.at[entry_i, "open"])
            entry_fill = _apply_entry_slip(raw_entry, side, slip)
            if side > 0:
                stop_price = entry_fill - cfg.stop_std * std_i
            else:
                stop_price = entry_fill + cfg.stop_std * std_i
            if abs(entry_fill - stop_price) <= 0:
                continue

            lots = _size_lots(entry_fill, stop_price, equity, cfg)
            if lots < 1:
                continue

            traded_today = True
            exit_fill = None
            exit_ts = None
            exit_reason = None

            for j in range(entry_i + 1, len(day)):
                bar_t = clock.iloc[j]
                high_j = float(day.at[j, "high"])
                low_j = float(day.at[j, "low"])
                close_j = float(day.at[j, "close"])
                twap_j = float(day.at[j, "twap"])

                stop_hit = (side > 0 and low_j <= stop_price) or (side < 0 and high_j >= stop_price)
                # Live TWAP reversion: long covers when high reaches twap; short when low reaches twap.
                target_hit = (side > 0 and high_j >= twap_j) or (side < 0 and low_j <= twap_j)

                if stop_hit:
                    # Conservative: stop wins if both tag the same bar.
                    raw_exit = float(stop_price)
                    exit_fill = _apply_exit_slip(raw_exit, side, slip)
                    exit_ts = day.at[j, "timestamp"]
                    exit_reason = "stop"
                    break
                if target_hit:
                    raw_exit = float(twap_j)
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
                j = len(day) - 1
                raw_exit = float(day.at[j, "close"])
                exit_fill = _apply_exit_slip(raw_exit, side, slip)
                exit_ts = day.at[j, "timestamp"]
                exit_reason = "session_end"

            net, fees = _trade_pnl(side, entry_fill, float(exit_fill), lots, cfg.lot_size, guardrails)
            equity += net
            day_pnl += net
            day_fees += fees
            trade = {
                "date": session_date,
                "side": "long" if side > 0 else "short",
                "entry_ts": day.at[entry_i, "timestamp"],
                "exit_ts": exit_ts,
                "entry_fill": entry_fill,
                "exit_fill": float(exit_fill),
                "stop_price": float(stop_price),
                "signal_twap": twap_i,
                "signal_z": float(z_i),
                "signal_std": std_i,
                "or_pct": or_pct,
                "lots": lots,
                "qty": lots * cfg.lot_size,
                "exit_reason": exit_reason,
                "gross_points": side * (float(exit_fill) - entry_fill),
                "fees_inr": fees,
                "pnl_inr": net,
                "equity_after": equity,
            }
            trades.append(trade)
            if logger is not None:
                logger.append("TRADE_CLOSED", trade)

        daily_rows.append(
            {
                "date": session_date,
                "equity": equity,
                "pnl": day_pnl,
                "fees": day_fees,
                "traded": traded_today,
                "or_pct": or_pct,
            }
        )

    daily = pd.DataFrame(daily_rows)
    if daily.empty:
        raise ValueError("No session days in bars")
    equity_curve = daily["equity"].astype(float)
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

    result = {
        "config": asdict(cfg),
        "metrics": metrics,
        "trades": pd.DataFrame(trades),
        "daily": daily,
        "equity_curve": pd.Series(equity_curve.values, index=pd.to_datetime(daily["date"])),
        "gate": _evaluate_gate(metrics),
    }
    if logger is not None:
        logger.append("BACKTEST_COMPLETE", {"metrics": metrics, "gate": result["gate"]})
    return result


def generate_mr_report(result: dict, output_html: str | Path, title: str = "Intraday TWAP MR") -> Path:
    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    equity = result["equity_curve"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    if len(equity):
        axes[0].plot(equity.index, equity.values, label="TWAP MR Equity")
        peak = equity.cummax()
        dd = (equity / peak.replace(0, np.nan) - 1.0) * 100.0
        axes[1].fill_between(equity.index, dd.fillna(0.0), 0.0, alpha=0.45, label="Drawdown %")
    axes[0].set_title(title)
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
    kpi = pd.DataFrame({"TWAP_MR": metrics})
    recent = trades.tail(25) if isinstance(trades, pd.DataFrame) and not trades.empty else pd.DataFrame()
    gate_label = "PASS" if gate.get("passed") else "FAIL"
    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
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
  <h1>{title}</h1>
  <p class="note">Session TWAP + Z-score fades on calm opening-range days. Volume is unused
  (Kite spot 5m has volume=0). Stop checked before target; hard flatten at 15:15 IST.</p>
  <h2>Gate: <span class="{'gate-pass' if gate.get('passed') else 'gate-fail'}">{gate_label}</span></h2>
  <pre>{gate}</pre>
  <h2>1. Summary Metrics</h2>
  {kpi.to_html()}
  <h2>2. Equity Curve and Drawdown</h2>
  <img src="data:image/png;base64,{equity_b64}" alt="TWAP MR equity" />
  <h2>3. Recent Trades (Last 25)</h2>
  {recent.to_html(index=False) if not recent.empty else "<p>No trades.</p>"}
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Intraday 5m TWAP / Z-score mean-reversion backtest")
    parser.add_argument("--symbol", default="NIFTY", choices=("NIFTY", "BANKNIFTY"))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--entry-z", type=float, default=2.0)
    parser.add_argument("--stop-std", type=float, default=1.5)
    parser.add_argument("--max-or-pct", type=float, default=0.008)
    parser.add_argument("--start-time", default="10:15")
    parser.add_argument("--last-entry", default="13:45")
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
    cfg = MrConfig(
        entry_z=args.entry_z,
        stop_std=args.stop_std,
        max_or_pct=args.max_or_pct,
        start_time=args.start_time,
        last_entry=args.last_entry,
        lot_size=lot_size,
        capital=args.capital,
        risk_per_trade=args.risk_per_trade,
        max_leverage=args.max_leverage,
        slippage_ticks=args.slippage_ticks,
    )
    bars = load_5m_bars(symbol, cache_dir=args.cache_dir)
    audit = args.audit or Path("logs") / f"{symbol.lower()}_5m_twap_mr_audit.jsonl"
    result = run_mr_backtest(bars, cfg=cfg, audit_path=audit)

    m = result["metrics"]
    g = result["gate"]
    print(
        f"{symbol} TWAP-MR | trades={int(m['total_trades'])} "
        f"CAGR={m['cagr_pct']:.2f}% Sharpe={m['sharpe_ratio']:.2f} "
        f"MaxDD={m['max_drawdown_pct']:.2f}% PF={m['profit_factor']:.2f} "
        f"WR={m['win_rate_pct']:.1f}% AvgW={m['avg_win_inr']:.0f} AvgL={m['avg_loss_inr']:.0f} "
        f"Fees={m['total_fees_inr']:.0f} | GATE={'PASS' if g['passed'] else 'FAIL'}"
    )
    if args.report is not None:
        path = generate_mr_report(result, args.report, title=f"{symbol} Intraday TWAP Mean-Reversion")
        print(f"Report -> {path}")
    return result


if __name__ == "__main__":
    main()
