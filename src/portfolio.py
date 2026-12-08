"""Multi-symbol walk-forward portfolio runner and risk aggregator."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date
import glob
from pathlib import Path

import pandas as pd

from .compliance_risk import SebiGuardrails
from .data_loader import load_nse_market_data, resample_nse_bars
from .instruments import InstrumentSpec
from .metrics import compute_performance_metrics
from .swing_strategy import SwingConfig
from .walk_forward import SWING_DEMO_GRID, _fold_consistency, run_walk_forward


def align_and_combine_equities(
    equity_map: dict[str, pd.Series],
    initial_capital: float,
) -> pd.Series:
    """Align per-symbol OOS equity curves (indexed by timestamp) into one portfolio curve."""

    if not equity_map:
        return pd.Series(dtype=float)

    pnl_frames: dict[str, pd.Series] = {}
    for sym, eq in equity_map.items():
        if eq.empty:
            continue
        s = eq.copy()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        pnl_frames[sym] = s - float(s.iloc[0])

    if not pnl_frames:
        return pd.Series(dtype=float)
    combined = pd.DataFrame(pnl_frames).sort_index().ffill().fillna(0.0)
    return initial_capital + combined.sum(axis=1)


def apply_daily_loss_kill_switch(
    equity: pd.Series,
    max_daily_loss_inr: float | None,
) -> tuple[pd.Series, int]:
    """Clamp intraday portfolio losses once a trading day breaches ``-max_daily_loss_inr``."""

    if equity.empty or max_daily_loss_inr is None or max_daily_loss_inr <= 0:
        return equity.copy(), 0

    values = equity.to_numpy(dtype=float)
    index = equity.index
    out = values.copy()
    triggers = 0

    active_day: date | None = None
    day_anchor = values[0]
    day_locked = False
    locked_level = values[0]
    cumulative_offset = 0.0

    for i, ts in enumerate(index):
        day = pd.Timestamp(ts).date()
        adjusted = values[i] + cumulative_offset
        if day != active_day:
            active_day = day
            day_anchor = out[i - 1] if i > 0 else adjusted
            day_locked = False
            locked_level = day_anchor

        if day_locked:
            out[i] = locked_level
            cumulative_offset = locked_level - values[i]
        else:
            day_pnl = adjusted - day_anchor
            if day_pnl <= -abs(max_daily_loss_inr):
                locked_level = day_anchor - abs(max_daily_loss_inr)
                out[i] = locked_level
                cumulative_offset = locked_level - values[i]
                day_locked = True
                triggers += 1
            else:
                out[i] = adjusted

    return pd.Series(out, index=index, name=equity.name), triggers


def _default_windows(resample_rule: str | None, strategy: str) -> tuple[int, int, int, int]:
    if resample_rule == "1D":
        return 120, 5, 40, 40
    if strategy == "swing" and resample_rule == "60min":
        return 240, 14, 80, 80
    return 160, 16, 60, 60


def run_portfolio_walk_forward(
    filepaths: list[str | Path],
    initial_capital: float = 500_000.0,
    resample_rule: str | None = "60min",
    strategy: str = "swing",
    segment: str = "stock_futures",
    slippage_bps: float = 2.0,
    hold_overnight: bool = True,
    zero_cost: bool = False,
    portfolio_risk_pct: float | None = None,
    max_portfolio_daily_loss_inr: float | None = 25_000.0,
    train_bars: int | None = None,
    purge_bars: int | None = None,
    test_bars: int | None = None,
    step_bars: int | None = None,
    allow_short: bool = False,
) -> dict:
    """Run walk-forward independently per symbol and aggregate OOS portfolio metrics."""

    if not filepaths:
        raise ValueError("No market data files provided for portfolio run.")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")

    resolved_paths = sorted(Path(fp) for fp in filepaths)
    n_symbols = len(resolved_paths)
    slice_capital = initial_capital / n_symbols
    per_symbol_risk_pct = (portfolio_risk_pct / n_symbols) if portfolio_risk_pct is not None else None

    def_train, def_purge, def_test, def_step = _default_windows(resample_rule, strategy)
    eff_train = def_train if train_bars is None else train_bars
    eff_purge = def_purge if purge_bars is None else purge_bars
    eff_test = def_test if test_bars is None else test_bars
    eff_step = def_step if step_bars is None else step_bars

    tuned_equities: dict[str, pd.Series] = {}
    base_equities: dict[str, pd.Series] = {}
    bh_equities: dict[str, pd.Series] = {}
    tuned_trades: list[float] = []
    base_trades: list[float] = []
    bh_pnls: list[float] = []
    per_symbol_rows: list[dict[str, object]] = []
    fold_frames: list[pd.DataFrame] = []

    for path in resolved_paths:
        symbol = path.stem.split("_")[0]
        df, _ = load_nse_market_data(path)
        if resample_rule:
            df = resample_nse_bars(df, rule=resample_rule)

        instrument = InstrumentSpec(symbol=symbol, asset_type="EQUITY", lot_size=1, multiplier=1.0)
        guardrails = SebiGuardrails.for_instrument(segment, slippage_bps=slippage_bps)
        if per_symbol_risk_pct is not None:
            guardrails = replace(guardrails, max_net_delta=max(guardrails.max_net_delta, slice_capital * 0.1))

        report, folds_df = run_walk_forward(
            df,
            train_bars=eff_train,
            purge_bars=eff_purge,
            test_bars=eff_test,
            step_bars=eff_step,
            initial_capital=slice_capital,
            contracts=1,
            instrument=instrument,
            guardrails=guardrails,
            zero_cost=zero_cost,
            strategy=strategy,
            swing_cfg=SwingConfig(allow_short=allow_short),
            swing_grid=SWING_DEMO_GRID,
            hold_overnight=hold_overnight,
            risk_per_trade_pct=per_symbol_risk_pct,
        )
        if folds_df.empty:
            continue

        curves = report["equity_curves"]
        stamps = pd.DatetimeIndex(pd.to_datetime(curves["timestamp"]))
        tuned_eq = pd.Series(curves["tuned_oos"], index=stamps, name=symbol)
        base_eq = pd.Series(curves["baseline_oos"], index=stamps, name=symbol)
        bh_eq = pd.Series(curves["buy_hold_oos"], index=stamps, name=symbol)

        tuned_equities[symbol] = tuned_eq
        base_equities[symbol] = base_eq
        bh_equities[symbol] = bh_eq

        tuned_trades.extend(list(report.get("tuned_trade_pnls", [])))
        base_trades.extend(list(report.get("base_trade_pnls", [])))
        bh_pnls.append(float(bh_eq.iloc[-1] - bh_eq.iloc[0]))
        fold_frames.append(folds_df)

        per_symbol_rows.append(
            {
                "symbol": symbol,
                "tuned_net_pnl_inr": float(report["tuned_oos"]["net_profit_inr"]),
                "tuned_pf": float(report["tuned_oos"]["profit_factor"]),
                "tuned_trades": float(report["tuned_oos"]["total_trades"]),
                "baseline_net_pnl_inr": float(report["baseline_oos"]["net_profit_inr"]),
                "baseline_pf": float(report["baseline_oos"]["profit_factor"]),
                "baseline_trades": float(report["baseline_oos"]["total_trades"]),
            }
        )

    if not tuned_equities:
        raise ValueError("No walk-forward folds produced for the given files and window parameters.")

    raw_tuned = align_and_combine_equities(tuned_equities, initial_capital)
    raw_base = align_and_combine_equities(base_equities, initial_capital)
    port_bh = align_and_combine_equities(bh_equities, initial_capital)

    port_tuned, tuned_kill_triggers = apply_daily_loss_kill_switch(raw_tuned, max_portfolio_daily_loss_inr)
    port_base, base_kill_triggers = apply_daily_loss_kill_switch(raw_base, max_portfolio_daily_loss_inr)

    tuned_metrics = compute_performance_metrics(
        port_tuned.reset_index(drop=True),
        pd.Series(port_tuned.index),
        tuned_trades,
        initial_capital,
    )
    base_metrics = compute_performance_metrics(
        port_base.reset_index(drop=True),
        pd.Series(port_base.index),
        base_trades,
        initial_capital,
    )
    bh_metrics = compute_performance_metrics(
        port_bh.reset_index(drop=True),
        pd.Series(port_bh.index),
        bh_pnls,
        initial_capital,
    )

    agg_folds = (
        pd.concat(fold_frames, ignore_index=True)
        .groupby("fold", as_index=False)[
            ["tuned_oos_pnl_inr", "baseline_oos_pnl_inr", "tuned_trades", "baseline_trades"]
        ]
        .sum()
    )
    t_pos, t_top = _fold_consistency(
        agg_folds, "tuned_oos_pnl_inr", "tuned_trades", tuned_metrics["net_profit_inr"]
    )
    b_pos, b_top = _fold_consistency(
        agg_folds, "baseline_oos_pnl_inr", "baseline_trades", base_metrics["net_profit_inr"]
    )
    tuned_metrics["positive_folds_pct"] = t_pos
    tuned_metrics["top_fold_share_pct"] = t_top
    tuned_metrics["kill_switch_triggers"] = float(tuned_kill_triggers)
    base_metrics["positive_folds_pct"] = b_pos
    base_metrics["top_fold_share_pct"] = b_top
    base_metrics["kill_switch_triggers"] = float(base_kill_triggers)

    per_symbol_df = pd.DataFrame(per_symbol_rows)
    total_tuned_pnl = float(per_symbol_df["tuned_net_pnl_inr"].sum())
    total_base_pnl = float(per_symbol_df["baseline_net_pnl_inr"].sum())
    per_symbol_df["tuned_pnl_share_pct"] = (
        (per_symbol_df["tuned_net_pnl_inr"] / total_tuned_pnl * 100.0).round(2)
        if abs(total_tuned_pnl) > 1e-9
        else 0.0
    )
    per_symbol_df["baseline_pnl_share_pct"] = (
        (per_symbol_df["baseline_net_pnl_inr"] / total_base_pnl * 100.0).round(2)
        if abs(total_base_pnl) > 1e-9
        else 0.0
    )

    daily_rets = (
        pd.DataFrame(
            {
                sym: eq.resample("1D").last().dropna().pct_change()
                for sym, eq in base_equities.items()
            }
        )
        .corr()
        .round(3)
    )

    return {
        "portfolio_tuned_metrics": tuned_metrics,
        "portfolio_baseline_metrics": base_metrics,
        "portfolio_buy_hold_metrics": bh_metrics,
        "per_symbol": per_symbol_df,
        "correlation": daily_rets,
        "aggregated_folds": agg_folds,
        "curves": {"tuned": port_tuned, "baseline": port_base, "buy_hold": port_bh},
    }


def main(argv: list[str] | None = None) -> dict:
    """CLI entrypoint for multi-symbol walk-forward portfolio aggregation."""

    from .diagnostics import generate_portfolio_report

    parser = argparse.ArgumentParser(description="Multi-symbol walk-forward portfolio runner")
    parser.add_argument("--csv-glob", type=str, default=None, help="Glob pattern of CSV/Parquet files.")
    parser.add_argument("--csv", type=Path, nargs="*", default=None, help="Explicit list of CSV/Parquet files.")
    parser.add_argument("--resample", choices=("30min", "60min", "1D"), default="60min")
    parser.add_argument("--strategy", choices=("weapon", "vwap_mr", "swing"), default="swing")
    parser.add_argument("--hold-overnight", action="store_true")
    parser.add_argument("--allow-short", action="store_true")
    parser.add_argument(
        "--segment",
        choices=("equity_intraday", "equity_delivery", "stock_futures", "index_futures"),
        default="stock_futures",
    )
    parser.add_argument("--slippage-bps", type=float, default=2.0)
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--risk-pct", type=float, default=None)
    parser.add_argument("--max-daily-loss", type=float, default=25_000.0)
    parser.add_argument("--zero-cost", action="store_true")
    parser.add_argument("--report", type=Path, default=None, help="Write portfolio HTML report to this path.")
    args = parser.parse_args(argv)

    paths: list[Path] = []
    if args.csv:
        paths.extend(args.csv)
    if args.csv_glob:
        paths.extend(Path(p) for p in sorted(glob.glob(args.csv_glob)))
    if not paths:
        raise ValueError("Provide --csv or --csv-glob with at least one matching market data file.")

    result = run_portfolio_walk_forward(
        filepaths=paths,
        initial_capital=args.capital,
        resample_rule=args.resample,
        strategy=args.strategy,
        segment=args.segment,
        slippage_bps=args.slippage_bps,
        hold_overnight=args.hold_overnight,
        zero_cost=args.zero_cost,
        portfolio_risk_pct=args.risk_pct,
        max_portfolio_daily_loss_inr=args.max_daily_loss,
        allow_short=args.allow_short,
    )
    print("PORTFOLIO_TUNED:", result["portfolio_tuned_metrics"])
    print("PORTFOLIO_BASELINE:", result["portfolio_baseline_metrics"])
    print("PORTFOLIO_BUY_HOLD:", result["portfolio_buy_hold_metrics"])
    print("\nPER_SYMBOL:\n", result["per_symbol"].to_string(index=False))
    print("\nDAILY_RETURN_CORRELATION:\n", result["correlation"].to_string())
    if args.report is not None:
        written = generate_portfolio_report(result, args.report)
        print(f"report: {written}")
    return result


if __name__ == "__main__":
    main()
