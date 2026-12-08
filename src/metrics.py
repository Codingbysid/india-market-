"""Performance statistics for an equity curve and a list of closed-trade P&Ls.

CAGR uses the timestamp span of the curve. Calmar is CAGR divided by the
maximum peak-to-trough drawdown in percent. Sharpe and Sortino are computed on
bar-to-bar equity returns and annualized from the median bar spacing (daily
curves use ``sqrt(252)``; NSE 15-minute curves use ``sqrt(252 * 25)``). A ratio
that is undefined because there is no loss, no drawdown, or no variance is
reported as 999.0 so callers can serialize it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

BARS_PER_YEAR = 252 * 25
TRADING_DAYS_PER_YEAR = 252.0
UNDEFINED = 999.0


def _finite_or_cap(value: float) -> float:
    if not math.isfinite(value):
        return UNDEFINED
    return float(value)


def _finite_or_zero(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return float(value)


def infer_periods_per_year(timestamps: pd.Series) -> float:
    """Annualization factor for bar returns from the median timestamp gap."""

    stamps = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True))
    if len(stamps) < 3:
        return float(TRADING_DAYS_PER_YEAR)
    deltas = stamps.diff().dt.total_seconds().dropna()
    if deltas.empty:
        return float(TRADING_DAYS_PER_YEAR)
    med = float(deltas.median())
    if not math.isfinite(med) or med <= 0:
        return float(TRADING_DAYS_PER_YEAR)
    # Sub-daily bars: NSE cash session is ~6.25 hours (25 x 15m).
    if med < 12 * 3600:
        bars_per_session = max(1.0, (6.25 * 3600.0) / med)
        return float(TRADING_DAYS_PER_YEAR * min(bars_per_session, 25.0))
    return float(TRADING_DAYS_PER_YEAR)


def compute_performance_metrics(
    equity_curve: pd.Series,
    timestamps: pd.Series,
    trade_pnls: list[float],
    initial_capital: float,
    periods_per_year: float | None = None,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """CAGR, Calmar, profit factor, drawdown, win rate, Sharpe, and Sortino.

    When ``risk_free_rate`` > 0 (annualized, e.g. 0.065), Sharpe/Sortino use
    excess bar returns over the compounded per-period risk-free rate.
    """

    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    if periods_per_year is not None and periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if risk_free_rate < 0:
        raise ValueError("risk_free_rate must be >= 0")

    equity = equity_curve.astype(float).reset_index(drop=True)
    stamps = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True))
    final_equity = float(equity.iloc[-1]) if len(equity) else initial_capital

    if len(stamps) >= 2:
        span_days = max((stamps.iloc[-1] - stamps.iloc[0]).total_seconds() / 86400.0, 1.0)
    else:
        span_days = 1.0
    years = span_days / 365.25
    if final_equity > 0:
        cagr = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    else:
        cagr = -100.0

    if len(equity):
        running_max = equity.cummax()
        drawdown_inr = running_max - equity
        drawdown_pct = (drawdown_inr / running_max.replace(0, np.nan)) * 100.0
        max_dd_inr = float(drawdown_inr.max())
        max_dd_pct = float(drawdown_pct.max()) if drawdown_pct.notna().any() else 0.0
    else:
        max_dd_inr = 0.0
        max_dd_pct = 0.0

    calmar = (cagr / max_dd_pct) if max_dd_pct > 0 else math.inf

    gross_profit = sum(pnl for pnl in trade_pnls if pnl > 0)
    gross_loss = abs(sum(pnl for pnl in trade_pnls if pnl < 0))
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = math.inf
    else:
        profit_factor = 0.0
    wins = sum(1 for pnl in trade_pnls if pnl > 0)
    win_rate = (wins / len(trade_pnls) * 100.0) if trade_pnls else 0.0
    average_trade = (sum(trade_pnls) / len(trade_pnls)) if trade_pnls else 0.0

    sharpe = 0.0
    sortino = 0.0
    skewness = 0.0
    kurtosis = 0.0
    avg_daily_return_pct = 0.0
    returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    ann_periods = float(periods_per_year) if periods_per_year is not None else infer_periods_per_year(stamps)
    period_rf = (1.0 + float(risk_free_rate)) ** (1.0 / ann_periods) - 1.0 if ann_periods > 0 else 0.0
    excess = returns - period_rf
    if len(equity) >= 3 and len(excess) >= 2 and float(excess.std(ddof=1)) > 0:
        scale = math.sqrt(ann_periods)
        sharpe = float(excess.mean() / excess.std(ddof=1) * scale)
        downside = excess[excess < 0]
        if len(downside) >= 2 and float(downside.std(ddof=1)) > 0:
            sortino = float(excess.mean() / downside.std(ddof=1) * scale)
    if len(returns) >= 3:
        skewness = _finite_or_zero(float(returns.skew()))
        kurtosis = _finite_or_zero(float(returns.kurtosis()))
    if len(equity) >= 2 and len(stamps) == len(equity):
        daily = equity.groupby(stamps.dt.date).last().pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        if len(daily):
            avg_daily_return_pct = _finite_or_zero(float(daily.mean() * 100.0))

    return {
        "initial_capital_inr": float(initial_capital),
        "final_equity_inr": round(final_equity, 2),
        "net_profit_inr": round(final_equity - initial_capital, 2),
        "cagr_pct": round(cagr, 4),
        "calmar_ratio": round(_finite_or_cap(calmar), 4),
        "profit_factor": round(_finite_or_cap(profit_factor), 4),
        "max_drawdown_inr": round(max_dd_inr, 2),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "total_trades": float(len(trade_pnls)),
        "win_rate_pct": round(win_rate, 4),
        "average_trade_inr": round(average_trade, 4),
        "sharpe_ratio": round(_finite_or_cap(sharpe), 4),
        "sortino_ratio": round(_finite_or_cap(sortino), 4),
        "avg_daily_return_pct": round(avg_daily_return_pct, 4),
        "skewness": round(skewness, 4),
        "kurtosis": round(kurtosis, 4),
        "risk_free_rate": float(risk_free_rate),
    }
