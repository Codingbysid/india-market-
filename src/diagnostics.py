"""Self-contained HTML report for walk-forward out-of-sample results."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_KPI_ROWS = (
    "net_profit_inr",
    "cagr_pct",
    "calmar_ratio",
    "profit_factor",
    "max_drawdown_inr",
    "max_drawdown_pct",
    "win_rate_pct",
    "total_trades",
    "avg_daily_return_pct",
    "skewness",
    "kurtosis",
    "positive_folds_pct",
    "top_fold_share_pct",
)
_STABILITY_COLUMNS = (
    "fold",
    "rsi_long_min",
    "rsi_long_max",
    "rr_ratio",
    "volume_mult",
    "band_mult",
    "rsi_long_oversold",
    "stop_atr_mult",
    "rsi_pullback",
    "trail_atr_mult",
    "allowed_regimes",
    "tuned_oos_pnl_inr",
    "baseline_oos_pnl_inr",
    "lift_pnl_inr",
)


def generate_oos_report(
    report: dict,
    folds_df: pd.DataFrame,
    output_html: str | Path = "reports/oos_diagnostics.html",
) -> Path:
    """Write an HTML report and PNG charts for tuned OOS versus the fixed baseline.

    Equity curves are read from ``report['equity_curves']`` when ``run_walk_forward``
    attached them. Fold bars and the parameter table come from ``folds_df``.
    """

    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    equity_png = out_path.with_name(out_path.stem + "_equity.png")
    folds_png = out_path.with_name(out_path.stem + "_folds.png")

    tuned_label = str(report.get("oos_label", "Tuned + HMM OOS"))
    baseline_label = str(report.get("baseline_label", "Fixed Weapon Candle"))
    equity_b64 = _save_equity_figure(report.get("equity_curves"), equity_png, tuned_label, baseline_label)
    folds_b64 = _save_fold_figure(folds_df, folds_png, tuned_label, baseline_label)
    kpi = _kpi_table(report)
    lift = pd.DataFrame([report.get("lift", {})])
    stability = folds_df.loc[:, [column for column in _STABILITY_COLUMNS if column in folds_df.columns]]

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Walk-Forward OOS Diagnostics</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 28px; color: #1f2937; }}
    h1, h2 {{ margin-top: 24px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 6px 10px; text-align: right; }}
    th {{ background: #f3f4f6; }}
    img {{ max-width: 100%; border: 1px solid #e5e7eb; padding: 6px; background: #fff; }}
    p.note {{ color: #4b5563; max-width: 760px; }}
  </style>
</head>
<body>
  <h1>Walk-Forward OOS Diagnostic Report</h1>
  <p class="note">Tuned parameters, the HMM, and the LSTM (when the ensemble is on) are fit on each training window only.
  The baseline is the fixed weapon candle with no regime gate. Buy-and-hold is a long held across the same out-of-sample bars.
  Skewness and excess kurtosis describe the bar-return tails. A strategy that wins on one fold and flips its RSI bounds every window is not yet a candidate for paper trading.</p>
  <h2>1. Out-of-Sample Lift</h2>
  {lift.to_html(index=False)}
  <h2>2. Summary Metrics</h2>
  {kpi.to_html()}
  <h2>3. Stitched Equity and Drawdown</h2>
  <img src="data:image/png;base64,{equity_b64}" alt="OOS equity and drawdown" />
  <h2>4. Fold-by-Fold OOS PnL</h2>
  <img src="data:image/png;base64,{folds_b64}" alt="Fold OOS PnL" />
  <h2>5. Parameter Stability Across Folds</h2>
  {stability.to_html(index=False)}
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def _kpi_table(report: dict) -> pd.DataFrame:
    tuned = report.get("tuned_oos", {})
    baseline = report.get("baseline_oos", {})
    hold = report.get("buy_hold_oos", {})
    rows = [row for row in _KPI_ROWS if row in tuned or row in baseline or row in hold]
    baseline_label = str(report.get("baseline_label", "Fixed Weapon Candle"))
    columns = {
        str(report.get("oos_label", "Tuned + HMM OOS")): {row: tuned.get(row) for row in rows},
        baseline_label: {row: baseline.get(row) for row in rows},
    }
    if hold:
        columns["Buy and Hold"] = {row: hold.get(row) for row in rows}
    return pd.DataFrame(columns)


def _save_equity_figure(
    curves: dict | None,
    path: Path,
    tuned_label: str = "Tuned + HMM OOS",
    baseline_label: str = "Fixed Weapon Candle",
) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    if curves and curves.get("tuned_oos"):
        stamps = pd.to_datetime(pd.Series(curves["timestamp"]))
        tuned = pd.Series(curves["tuned_oos"], dtype=float)
        baseline = pd.Series(curves["baseline_oos"], dtype=float)
        axes[0].plot(stamps, tuned, label=tuned_label)
        axes[0].plot(stamps, baseline, label=baseline_label)
        axes[1].fill_between(stamps, _underwater(tuned), 0.0, alpha=0.45, label="Tuned drawdown")
        axes[1].plot(stamps, _underwater(baseline), label="Baseline drawdown")
        if curves.get("buy_hold_oos"):
            hold = pd.Series(curves["buy_hold_oos"], dtype=float)
            axes[0].plot(stamps, hold, label="Buy and Hold")
            axes[1].plot(stamps, _underwater(hold), label="Buy and Hold drawdown")
    axes[0].set_title("Stitched out-of-sample equity")
    axes[0].set_ylabel("Equity (INR)")
    axes[0].legend()
    axes[1].set_title("Underwater drawdown")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].legend()
    fig.tight_layout()
    return _store_figure(fig, path)


def _save_fold_figure(
    folds_df: pd.DataFrame,
    path: Path,
    tuned_label: str = "Tuned + HMM OOS",
    baseline_label: str = "Fixed Weapon Candle",
) -> str:
    fig, ax = plt.subplots(figsize=(9, 4))
    if not folds_df.empty and {"fold", "tuned_oos_pnl_inr", "baseline_oos_pnl_inr"}.issubset(folds_df.columns):
        positions = folds_df["fold"].to_numpy()
        width = 0.24 if "buy_hold_oos_pnl_inr" in folds_df.columns else 0.36
        offset = width if "buy_hold_oos_pnl_inr" in folds_df.columns else 0.18
        ax.bar(positions - offset, folds_df["tuned_oos_pnl_inr"], width=width, label=tuned_label)
        ax.bar(positions, folds_df["baseline_oos_pnl_inr"], width=width, label=baseline_label)
        if "buy_hold_oos_pnl_inr" in folds_df.columns:
            ax.bar(positions + offset, folds_df["buy_hold_oos_pnl_inr"], width=width, label="Buy and Hold")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Fold-by-fold out-of-sample net PnL")
    ax.set_xlabel("Walk-forward fold")
    ax.set_ylabel("Net PnL (INR)")
    ax.legend()
    fig.tight_layout()
    return _store_figure(fig, path)


def _underwater(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return ((equity / peak.replace(0, pd.NA)) - 1.0).fillna(0.0) * 100.0


def _store_figure(fig: plt.Figure, path: Path) -> str:
    fig.savefig(path, format="png", bbox_inches="tight", dpi=130)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def generate_portfolio_report(
    portfolio_result: dict,
    output_html: str | Path = "reports/portfolio_swing_60m.html",
) -> Path:
    """Write a self-contained HTML report for a multi-symbol walk-forward portfolio run."""

    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    equity_png = out_path.with_name(out_path.stem + "_equity.png")

    curves = portfolio_result.get("curves", {})
    tuned_curve = curves.get("tuned", pd.Series(dtype=float))
    base_curve = curves.get("baseline", pd.Series(dtype=float))
    bh_curve = curves.get("buy_hold", pd.Series(dtype=float))

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    if not tuned_curve.empty:
        axes[0].plot(tuned_curve.index, tuned_curve.values, label="Portfolio Tuned + HMM")
        axes[1].fill_between(
            tuned_curve.index, _underwater(tuned_curve), 0.0, alpha=0.45, label="Tuned + HMM drawdown"
        )
    if not base_curve.empty:
        axes[0].plot(base_curve.index, base_curve.values, label="Fixed Swing Basket")
        axes[1].plot(base_curve.index, _underwater(base_curve), label="Fixed Swing drawdown")
    if not bh_curve.empty:
        axes[0].plot(bh_curve.index, bh_curve.values, label="Equal-Weight Buy & Hold")
        axes[1].plot(bh_curve.index, _underwater(bh_curve), label="Buy & Hold drawdown")
    axes[0].set_title("Portfolio Stitched Out-of-Sample Equity")
    axes[0].set_ylabel("Equity (INR)")
    axes[0].legend()
    axes[1].set_title("Portfolio Underwater Drawdown")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].legend()
    fig.tight_layout()
    equity_b64 = _store_figure(fig, equity_png)

    tuned_m = portfolio_result.get("portfolio_tuned_metrics", {})
    base_m = portfolio_result.get("portfolio_baseline_metrics", {})
    bh_m = portfolio_result.get("portfolio_buy_hold_metrics", {})
    kpi_rows = (
        "net_profit_inr",
        "cagr_pct",
        "sharpe_ratio",
        "calmar_ratio",
        "profit_factor",
        "max_drawdown_inr",
        "max_drawdown_pct",
        "win_rate_pct",
        "total_trades",
        "positive_folds_pct",
        "top_fold_share_pct",
        "kill_switch_triggers",
    )
    kpi_df = pd.DataFrame(
        {
            "Portfolio Tuned + HMM": {r: tuned_m.get(r) for r in kpi_rows if r in tuned_m or r in base_m},
            "Fixed Swing Basket": {r: base_m.get(r) for r in kpi_rows if r in tuned_m or r in base_m},
            "Equal-Weight Buy & Hold": {r: bh_m.get(r) for r in kpi_rows if r in tuned_m or r in base_m},
        }
    )
    per_symbol_df = portfolio_result.get("per_symbol", pd.DataFrame())
    corr_df = portfolio_result.get("correlation", pd.DataFrame())

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Portfolio Walk-Forward OOS Diagnostics</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 28px; color: #1f2937; }}
    h1, h2 {{ margin-top: 24px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 6px 10px; text-align: right; }}
    th {{ background: #f3f4f6; }}
    img {{ max-width: 100%; border: 1px solid #e5e7eb; padding: 6px; background: #fff; }}
    p.note {{ color: #4b5563; max-width: 780px; }}
  </style>
</head>
<body>
  <h1>Multi-Symbol Portfolio Walk-Forward Report</h1>
  <p class="note">Equal-capital OOS portfolio aggregation across symbols on an aligned IST timeline.
  Diversification across uncorrelated names reduces single-fold concentration (<code>top_fold_share_pct</code>)
  relative to individual-stock trend runs.</p>
  <h2>1. Portfolio Summary Metrics</h2>
  {kpi_df.to_html()}
  <h2>2. Stitched Portfolio Equity and Drawdown</h2>
  <img src="data:image/png;base64,{equity_b64}" alt="Portfolio OOS equity and drawdown" />
  <h2>3. Per-Symbol Contribution</h2>
  {per_symbol_df.to_html(index=False)}
  <h2>4. Daily Return Correlation Matrix (Fixed Swing)</h2>
  {corr_df.to_html()}
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
