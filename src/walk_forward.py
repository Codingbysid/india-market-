"""Purged walk-forward search.

Each fold fits the HMM on the training bars only. A purge gap is left unused
between train and test. Indicator thresholds are chosen on the train fold,
then frozen for the unseen test bars. The same test bars are also run with the
untuned weapon-candle config and no regime gate, plus a buy-and-hold of those
bars. ``use_ensemble=True`` trains the causal LSTM once on the train slice and
replaces the tuned path with the majority-vote ensemble plus the HMM gate.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import pandas as pd

from .audit_log import HashChainedAuditLog, verify_audit_chain
from .backtest import run_backtest
from .compliance_risk import (
    SebiGuardrails,
    estimate_indian_txn_costs,
    guardrails_for_instrument,
    make_zero_cost_guardrails,
)
from .data_scrub import scrub_nse_ohlcv
from .ensemble import EnsembleConfig, compute_agent_votes
from .hmm_regime import HmmConfig, MarketRegimeHMM
from .instruments import InstrumentSpec
from .lstm_agent import LstmAgentConfig, LstmSignalAgent
from .metrics import compute_performance_metrics
from .strategy import ConfluenceConfig, generate_setups
from .swing_strategy import SwingConfig
from .vwap_mr_strategy import VwapMrConfig

ParamChoice = tuple[float, float, float, float, tuple[str, ...]]
VwapMrParamChoice = tuple[float, float, float, tuple[str, ...]]
SwingParamChoice = tuple[float, float, float, float, tuple[str, ...]]

INSTRUMENT_PRESETS: dict[str, InstrumentSpec] = {
    "nifty_fut": InstrumentSpec(
        symbol="NIFTY_FUT", asset_type="FUTURES", lot_size=75, multiplier=1.0, tick_size=0.05
    ),
    "banknifty_fut": InstrumentSpec(
        symbol="BANKNIFTY_FUT", asset_type="FUTURES", lot_size=30, multiplier=1.0, tick_size=0.05
    ),
}


def default_param_grid() -> list[ParamChoice]:
    """RSI bounds, reward multiple, volume multiple, and regime allow-list."""

    regimes = (
        ("TREND_DRIFT", "LOW_VOL_RANGE"),
        ("TREND_DRIFT",),
    )
    return list(product((40.0, 45.0, 50.0), (70.0, 75.0), (1.5, 2.0), (1.0, 1.2), regimes))


def default_vwap_mr_param_grid() -> list[VwapMrParamChoice]:
    """VWAP band multiple, oversold RSI, ATR stop multiple, and regime allow-list."""

    regimes = (
        ("LOW_VOL_RANGE", "TREND_DRIFT"),
        ("LOW_VOL_RANGE",),
    )
    return list(product((1.5, 2.0, 2.5), (30.0, 35.0), (1.5, 2.0), regimes))


def default_swing_param_grid() -> list[SwingParamChoice]:
    """Pullback RSI, ATR stop multiple, R:R ratio, ATR trail multiple, and regime allow-list."""

    regimes = (
        ("TREND_DRIFT", "LOW_VOL_RANGE"),
        ("TREND_DRIFT",),
    )
    return list(product((40.0, 45.0, 50.0), (1.5, 2.0), (2.0, 2.5, 3.0), (0.0, 2.0), regimes))


SWING_DEMO_GRID: list[SwingParamChoice] = [
    (40.0, 1.5, 2.0, 0.0, ("TREND_DRIFT", "LOW_VOL_RANGE")),
    (45.0, 1.5, 2.5, 2.0, ("TREND_DRIFT", "LOW_VOL_RANGE")),
    (45.0, 2.0, 2.5, 2.0, ("TREND_DRIFT", "LOW_VOL_RANGE")),
    (50.0, 1.5, 3.0, 2.5, ("TREND_DRIFT", "LOW_VOL_RANGE")),
    (45.0, 1.5, 2.5, 0.0, ("TREND_DRIFT",)),
    (45.0, 2.0, 3.0, 2.0, ("TREND_DRIFT",)),
    (50.0, 1.5, 2.5, 2.0, ("TREND_DRIFT",)),
    (40.0, 2.0, 2.0, 2.5, ("TREND_DRIFT",)),
]


def score_train_metrics(metrics: dict[str, float]) -> float:
    """Calmar plus a capped profit-factor bonus, minus drawdown. Tiny samples lose."""

    if metrics.get("total_trades", 0.0) < 3:
        return -1e9
    calmar = min(float(metrics["calmar_ratio"]), 25.0)
    profit_bonus = (min(float(metrics["profit_factor"]), 5.0) - 1.0) * 2.0
    drawdown_penalty = float(metrics["max_drawdown_pct"]) * 0.25
    return calmar + profit_bonus - drawdown_penalty


@dataclass(frozen=True)
class FoldSelection:
    config: ConfluenceConfig | VwapMrConfig | SwingConfig
    allowed_regimes: tuple[str, ...]
    train_score: float


def run_walk_forward(
    df: pd.DataFrame,
    train_bars: int = 240,
    purge_bars: int = 16,
    test_bars: int = 80,
    step_bars: int = 80,
    initial_capital: float = 100_000.0,
    contracts: int = 1,
    instrument: InstrumentSpec | None = None,
    base_cfg: ConfluenceConfig | None = None,
    hmm_cfg: HmmConfig | None = None,
    guardrails: SebiGuardrails | None = None,
    param_grid: list[ParamChoice] | None = None,
    mode: str = "rolling",
    audit_path: str | Path | None = None,
    qty: int | None = None,
    unit_delta: float = 0.05,
    use_ensemble: bool = False,
    lstm_cfg: LstmAgentConfig | None = None,
    ensemble_min_votes: int = 3,
    risk_per_trade_pct: float | None = None,
    zero_cost: bool = False,
    strategy: str = "weapon",
    vwap_mr_cfg: VwapMrConfig | None = None,
    vwap_mr_grid: list[VwapMrParamChoice] | None = None,
    order_execution: str = "market",
    swing_cfg: SwingConfig | None = None,
    swing_grid: list[SwingParamChoice] | None = None,
    hold_overnight: bool = False,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Return tuned OOS, baseline OOS, buy-and-hold, lift, and stability.

    ``mode="expanding"`` keeps every bar before the purge in the train set.
    ``mode="rolling"`` uses only the latest ``train_bars``. Inner train
    backtests do not write an audit file. Fold decisions are appended when
    ``audit_path`` is set.
    """

    if train_bars < 1 or test_bars < 1 or step_bars < 1 or purge_bars < 0:
        raise ValueError("bar counts must be positive and purge_bars must be >= 0")
    if mode not in {"rolling", "expanding"}:
        raise ValueError("mode must be rolling or expanding")
    if strategy not in {"weapon", "vwap_mr", "swing"}:
        raise ValueError("strategy must be 'weapon', 'vwap_mr', or 'swing'")

    clean, scrub_report = scrub_nse_ohlcv(df)
    base_cfg = base_cfg or ConfluenceConfig()
    base_mr_cfg = vwap_mr_cfg or VwapMrConfig()
    base_swing_cfg = swing_cfg or SwingConfig()
    hmm_cfg = hmm_cfg or HmmConfig()
    instrument = instrument or InstrumentSpec(symbol="NIFTY", asset_type="EQUITY", lot_size=1, multiplier=1.0)
    supplied_guardrails = guardrails is not None
    if guardrails is None:
        if instrument.asset_type != "EQUITY":
            guardrails = guardrails_for_instrument(instrument, max_lots=max(2, contracts))
            supplied_guardrails = True
        elif hold_overnight:
            guardrails = SebiGuardrails.for_instrument("equity_delivery")
            supplied_guardrails = True
        else:
            guardrails = SebiGuardrails()
    if zero_cost:
        guardrails = make_zero_cost_guardrails(guardrails)
        supplied_guardrails = True
    grid = list(param_grid) if param_grid is not None else default_param_grid()
    mr_grid = list(vwap_mr_grid) if vwap_mr_grid is not None else default_vwap_mr_param_grid()
    sw_grid = list(swing_grid) if swing_grid is not None else default_swing_param_grid()
    if strategy == "weapon" and not use_ensemble and not grid:
        raise ValueError("param_grid is empty")
    if strategy == "vwap_mr" and not mr_grid:
        raise ValueError("vwap_mr_grid is empty")
    if strategy == "swing" and not sw_grid:
        raise ValueError("swing_grid is empty")
    lstm_cfg = lstm_cfg or LstmAgentConfig()

    audit = HashChainedAuditLog(audit_path) if audit_path is not None else None
    if audit is not None:
        audit.append(
            "WALK_FORWARD_START",
            {
                "strategy": strategy,
                "hold_overnight": hold_overnight,
                "rows": len(clean),
                "train_bars": train_bars,
                "purge_bars": purge_bars,
                "test_bars": test_bars,
                "step_bars": step_bars,
                "mode": mode,
                "grid_size": (
                    len(mr_grid)
                    if strategy == "vwap_mr"
                    else (len(sw_grid) if strategy == "swing" else len(grid))
                ),
                "use_ensemble": use_ensemble,
                "risk_per_trade_pct": risk_per_trade_pct,
                "zero_cost": zero_cost,
                "scrub": scrub_report.__dict__,
                "symbol": instrument.symbol,
                "asset_type": instrument.asset_type,
            },
        )

    fold_rows: list[dict[str, object]] = []
    tuned_parts: list[pd.Series] = []
    base_parts: list[pd.Series] = []
    stamp_parts: list[pd.Series] = []
    tuned_trade_pnls: list[float] = []
    base_trade_pnls: list[float] = []
    hold_parts: list[pd.Series] = []
    hold_pnls: list[float] = []
    tuned_capital = initial_capital
    base_capital = initial_capital
    hold_capital = initial_capital

    fold_idx = 0
    for train_start, train_end, test_start, test_end in _fold_bounds(
        len(clean), train_bars, purge_bars, test_bars, step_bars, mode
    ):
        train_slice = clean.iloc[train_start:train_end].reset_index(drop=True)
        test_slice = clean.iloc[test_start:test_end].reset_index(drop=True)
        model = MarketRegimeHMM(hmm_cfg).fit(train_slice)
        train_regimes = model.predict_regimes(train_slice).reset_index(drop=True)
        test_regimes = model.predict_regimes(test_slice).reset_index(drop=True)
        ensemble_signals = None
        if strategy == "vwap_mr":
            selection = _select_vwap_mr_on_train(
                train_slice,
                train_regimes,
                mr_grid,
                base_mr_cfg,
                guardrails,
                instrument,
                contracts,
                initial_capital,
                supplied_guardrails,
                qty,
                unit_delta,
                risk_per_trade_pct,
                order_execution,
                hold_overnight,
            )
            tuned_metrics, tuned_out = run_backtest(
                test_slice,
                initial_capital=tuned_capital,
                qty=qty,
                unit_delta=unit_delta,
                contracts=contracts,
                instrument=instrument,
                guardrails=None if not supplied_guardrails else guardrails,
                regime_series=test_regimes,
                allowed_regimes=selection.allowed_regimes,
                audit_path=None,
                already_scrubbed=True,
                risk_per_trade_pct=risk_per_trade_pct,
                strategy="vwap_mr",
                vwap_mr_cfg=selection.config,  # type: ignore[arg-type]
                order_execution=order_execution,
                hold_overnight=hold_overnight,
            )
            base_metrics, base_out = run_backtest(
                test_slice,
                initial_capital=base_capital,
                qty=qty,
                unit_delta=unit_delta,
                contracts=contracts,
                instrument=instrument,
                guardrails=None if not supplied_guardrails else guardrails,
                regime_series=None,
                allowed_regimes=None,
                audit_path=None,
                already_scrubbed=True,
                risk_per_trade_pct=risk_per_trade_pct,
                strategy="vwap_mr",
                vwap_mr_cfg=base_mr_cfg,
                order_execution=order_execution,
                hold_overnight=hold_overnight,
            )
        elif strategy == "swing":
            train_warmup = clean.iloc[max(0, train_start - 60) : train_start].reset_index(drop=True)
            test_warmup = clean.iloc[max(0, test_start - 60) : test_start].reset_index(drop=True)
            selection = _select_swing_on_train(
                train_slice,
                train_regimes,
                sw_grid,
                base_swing_cfg,
                guardrails,
                instrument,
                contracts,
                initial_capital,
                supplied_guardrails,
                qty,
                unit_delta,
                risk_per_trade_pct,
                hold_overnight,
                train_warmup,
            )
            tuned_metrics, tuned_out = run_backtest(
                test_slice,
                initial_capital=tuned_capital,
                qty=qty,
                unit_delta=unit_delta,
                contracts=contracts,
                instrument=instrument,
                guardrails=None if not supplied_guardrails else guardrails,
                regime_series=test_regimes,
                allowed_regimes=selection.allowed_regimes,
                audit_path=None,
                already_scrubbed=True,
                risk_per_trade_pct=risk_per_trade_pct,
                strategy="swing",
                swing_cfg=selection.config,  # type: ignore[arg-type]
                hold_overnight=hold_overnight,
                warmup_df=test_warmup,
            )
            base_metrics, base_out = run_backtest(
                test_slice,
                initial_capital=base_capital,
                qty=qty,
                unit_delta=unit_delta,
                contracts=contracts,
                instrument=instrument,
                guardrails=None if not supplied_guardrails else guardrails,
                regime_series=None,
                allowed_regimes=None,
                audit_path=None,
                already_scrubbed=True,
                risk_per_trade_pct=risk_per_trade_pct,
                strategy="swing",
                swing_cfg=base_swing_cfg,
                hold_overnight=hold_overnight,
                warmup_df=test_warmup,
            )
        else:
            if use_ensemble:
                allowed = tuple(hmm_cfg.allowed_regimes or ())
                selection = FoldSelection(base_cfg, allowed, 0.0)
                agent = LstmSignalAgent(lstm_cfg).fit(train_slice)
                lstm_votes = agent.predict_votes(test_slice)
                featured = generate_setups(test_slice, base_cfg)
                voted = compute_agent_votes(
                    featured,
                    EnsembleConfig(
                        min_votes=ensemble_min_votes,
                        entry_start_time=base_cfg.entry_start_time,
                        entry_end_time=base_cfg.square_off_time,
                    ),
                    lstm_votes,
                )
                ensemble_signals = voted["ensemble_signal"]
            else:
                selection = _select_on_train(
                    train_slice,
                    train_regimes,
                    grid,
                    base_cfg,
                    guardrails,
                    instrument,
                    contracts,
                    initial_capital,
                    supplied_guardrails,
                    qty,
                    unit_delta,
                    risk_per_trade_pct,
                )
            tuned_metrics, tuned_out = run_backtest(
                test_slice,
                initial_capital=tuned_capital,
                qty=qty,
                unit_delta=unit_delta,
                contracts=contracts,
                instrument=instrument,
                cfg=selection.config,  # type: ignore[arg-type]
                guardrails=None if not supplied_guardrails else guardrails,
                regime_series=test_regimes,
                allowed_regimes=selection.allowed_regimes,
                audit_path=None,
                already_scrubbed=True,
                ensemble_signals=ensemble_signals,
                risk_per_trade_pct=risk_per_trade_pct,
            )
            base_metrics, base_out = run_backtest(
                test_slice,
                initial_capital=base_capital,
                qty=qty,
                unit_delta=unit_delta,
                contracts=contracts,
                instrument=instrument,
                cfg=base_cfg,
                guardrails=None if not supplied_guardrails else guardrails,
                regime_series=None,
                allowed_regimes=None,
                audit_path=None,
                already_scrubbed=True,
                risk_per_trade_pct=risk_per_trade_pct,
            )
        hold_equity = _buy_and_hold_equity(test_slice, hold_capital, instrument, contracts, guardrails)
        tuned_pnl = float(tuned_out["equity"].iloc[-1] - tuned_capital)
        base_pnl = float(base_out["equity"].iloc[-1] - base_capital)
        hold_pnl = float(hold_equity.iloc[-1] - hold_capital)
        tuned_capital = float(tuned_out["equity"].iloc[-1])
        base_capital = float(base_out["equity"].iloc[-1])
        hold_capital = float(hold_equity.iloc[-1])
        tuned_parts.append(tuned_out["equity"])
        base_parts.append(base_out["equity"])
        hold_parts.append(hold_equity)
        stamp_parts.append(test_slice["timestamp"])
        tuned_trade_pnls.extend(list(tuned_out.attrs.get("trade_pnls", [])))
        base_trade_pnls.extend(list(base_out.attrs.get("trade_pnls", [])))
        hold_pnls.append(hold_pnl)

        row: dict[str, object] = {
            "fold": fold_idx,
            "train_start": str(train_slice["timestamp"].iloc[0]),
            "train_end": str(train_slice["timestamp"].iloc[-1]),
            "purge_bars": purge_bars,
            "test_start": str(test_slice["timestamp"].iloc[0]),
            "test_end": str(test_slice["timestamp"].iloc[-1]),
            **(
                {
                    "band_mult": selection.config.band_mult,  # type: ignore[union-attr]
                    "rsi_long_oversold": selection.config.rsi_long_oversold,  # type: ignore[union-attr]
                    "stop_atr_mult": selection.config.stop_atr_mult,  # type: ignore[union-attr]
                }
                if strategy == "vwap_mr"
                else (
                    {
                        "rsi_pullback": selection.config.rsi_pullback,  # type: ignore[union-attr]
                        "stop_atr_mult": selection.config.stop_atr_mult,  # type: ignore[union-attr]
                        "rr_ratio": selection.config.rr_ratio,  # type: ignore[union-attr]
                        "trail_atr_mult": selection.config.trail_atr_mult,  # type: ignore[union-attr]
                    }
                    if strategy == "swing"
                    else {
                        "rsi_long_min": selection.config.rsi_long_min,  # type: ignore[union-attr]
                        "rsi_long_max": selection.config.rsi_long_max,  # type: ignore[union-attr]
                        "rr_ratio": selection.config.rr_ratio,  # type: ignore[union-attr]
                        "volume_mult": selection.config.volume_mult,  # type: ignore[union-attr]
                    }
                )
            ),
            "allowed_regimes": ",".join(selection.allowed_regimes),
            "train_score": round(selection.train_score, 4),
            "tuned_oos_pnl_inr": round(tuned_pnl, 2),
            "baseline_oos_pnl_inr": round(base_pnl, 2),
            "lift_pnl_inr": round(tuned_pnl - base_pnl, 2),
            "buy_hold_oos_pnl_inr": round(hold_pnl, 2),
            "tuned_pf": tuned_metrics["profit_factor"],
            "baseline_pf": base_metrics["profit_factor"],
            "tuned_trades": tuned_metrics["total_trades"],
            "baseline_trades": base_metrics["total_trades"],
        }
        fold_rows.append(row)
        if audit is not None:
            audit.append(
                "FOLD_OOS",
                {
                    **row,
                    "hmm_backend": model.backend_used,
                    "state_labels": {str(key): value for key, value in model.state_to_label.items()},
                },
            )
        fold_idx += 1

    folds = pd.DataFrame(fold_rows)
    if folds.empty:
        empty = {
            "tuned_oos": {},
            "baseline_oos": {},
            "lift": {"folds_evaluated": 0.0},
            "stability": {},
        }
        return empty, folds

    stamps = pd.concat(stamp_parts, ignore_index=True)
    tuned_summary = compute_performance_metrics(
        pd.concat(tuned_parts, ignore_index=True), stamps, tuned_trade_pnls, initial_capital
    )
    base_summary = compute_performance_metrics(
        pd.concat(base_parts, ignore_index=True), stamps, base_trade_pnls, initial_capital
    )
    hold_summary = compute_performance_metrics(
        pd.concat(hold_parts, ignore_index=True), stamps, hold_pnls, initial_capital
    )
    lift = {
        "net_profit_lift_inr": round(tuned_summary["net_profit_inr"] - base_summary["net_profit_inr"], 2),
        "cagr_lift_pct": round(tuned_summary["cagr_pct"] - base_summary["cagr_pct"], 4),
        "calmar_lift": round(tuned_summary["calmar_ratio"] - base_summary["calmar_ratio"], 4),
        "profit_factor_lift": round(tuned_summary["profit_factor"] - base_summary["profit_factor"], 4),
        "max_dd_reduction_pct": round(base_summary["max_drawdown_pct"] - tuned_summary["max_drawdown_pct"], 4),
        "folds_evaluated": float(len(folds)),
    }
    if strategy == "vwap_mr":
        stability = {
            "band_mult_unique": float(folds["band_mult"].nunique()),
            "rsi_long_oversold_unique": float(folds["rsi_long_oversold"].nunique()),
            "stop_atr_mult_unique": float(folds["stop_atr_mult"].nunique()),
            "allowed_regimes_unique": float(folds["allowed_regimes"].nunique()),
        }
        oos_label = "VWAP-MR + HMM OOS"
        baseline_label = "Fixed VWAP-MR"
    elif strategy == "swing":
        stability = {
            "rsi_pullback_unique": float(folds["rsi_pullback"].nunique()),
            "stop_atr_mult_unique": float(folds["stop_atr_mult"].nunique()),
            "rr_ratio_unique": float(folds["rr_ratio"].nunique()),
            "trail_atr_mult_unique": float(folds["trail_atr_mult"].nunique()),
            "allowed_regimes_unique": float(folds["allowed_regimes"].nunique()),
        }
        oos_label = "Swing + HMM OOS"
        baseline_label = "Fixed Swing"
    else:
        stability = {
            "rsi_long_min_unique": float(folds["rsi_long_min"].nunique()),
            "rsi_long_max_unique": float(folds["rsi_long_max"].nunique()),
            "rr_ratio_unique": float(folds["rr_ratio"].nunique()),
            "volume_mult_unique": float(folds["volume_mult"].nunique()),
            "allowed_regimes_unique": float(folds["allowed_regimes"].nunique()),
        }
        oos_label = "Ensemble + HMM OOS" if use_ensemble else "Tuned + HMM OOS"
        baseline_label = "Fixed Weapon Candle"
    tuned_summary["folds_evaluated"] = float(len(folds))
    tuned_pos_pct, tuned_top_pct = _fold_consistency(
        folds, "tuned_oos_pnl_inr", "tuned_trades", tuned_summary["net_profit_inr"]
    )
    base_pos_pct, base_top_pct = _fold_consistency(
        folds, "baseline_oos_pnl_inr", "baseline_trades", base_summary["net_profit_inr"]
    )
    tuned_summary["positive_folds_pct"] = tuned_pos_pct
    tuned_summary["top_fold_share_pct"] = tuned_top_pct
    base_summary["positive_folds_pct"] = base_pos_pct
    base_summary["top_fold_share_pct"] = base_top_pct
    tuned_equity = pd.concat(tuned_parts, ignore_index=True)
    baseline_equity = pd.concat(base_parts, ignore_index=True)
    hold_equity = pd.concat(hold_parts, ignore_index=True)
    report = {
        "tuned_oos": tuned_summary,
        "baseline_oos": base_summary,
        "buy_hold_oos": hold_summary,
        "lift": lift,
        "stability": stability,
        "oos_label": oos_label,
        "baseline_label": baseline_label,
        "tuned_trade_pnls": list(tuned_trade_pnls),
        "base_trade_pnls": list(base_trade_pnls),
        "equity_curves": {
            "timestamp": [pd.Timestamp(stamp).isoformat() for stamp in stamps],
            "tuned_oos": [float(value) for value in tuned_equity],
            "baseline_oos": [float(value) for value in baseline_equity],
            "buy_hold_oos": [float(value) for value in hold_equity],
        },
    }
    if audit is not None and audit_path is not None:
        audit.append("WALK_FORWARD_COMPLETE", {"lift": lift, "stability": stability})
        valid, count = verify_audit_chain(audit_path)
        report["lift"]["audit_chain_valid"] = float(valid)
        report["lift"]["audit_entries"] = float(count)
    return report, folds


def _fold_consistency(
    folds: pd.DataFrame,
    pnl_col: str,
    trades_col: str,
    total_net: float,
) -> tuple[float, float]:
    """Return (positive_folds_pct, top_fold_share_pct) across active OOS folds."""

    active = folds[folds[trades_col] >= 1]
    if active.empty:
        return 0.0, 0.0
    positive_folds_pct = round(float((active[pnl_col] > 0).mean() * 100.0), 2)
    top_fold_share_pct = round(float(active[pnl_col].max()) / total_net * 100.0, 2) if total_net > 0 else 0.0
    return positive_folds_pct, top_fold_share_pct


def _buy_and_hold_equity(
    df: pd.DataFrame,
    capital: float,
    instrument: InstrumentSpec,
    contracts: int,
    guardrails: SebiGuardrails,
) -> pd.Series:
    """Mark one long held from the first close to each later close of the window."""

    units = instrument.pnl_units(contracts)
    first = float(df["close"].iloc[0])
    last = float(df["close"].iloc[-1])
    equity = capital + (df["close"].astype(float).to_numpy() - first) * units
    fees = estimate_indian_txn_costs(abs(first * units), abs(last * units), guardrails)
    equity[-1] -= fees
    return pd.Series(equity, index=df.index, name="equity")


def _select_on_train(
    train_slice: pd.DataFrame,
    train_regimes: pd.Series,
    grid: list[ParamChoice],
    base_cfg: ConfluenceConfig,
    guardrails: SebiGuardrails,
    instrument: InstrumentSpec,
    contracts: int,
    initial_capital: float,
    supplied_guardrails: bool,
    qty: int | None,
    unit_delta: float,
    risk_per_trade_pct: float | None = None,
) -> FoldSelection:
    best_score = -1e18
    best_cfg = base_cfg
    best_allowed = grid[0][4]
    for rsi_min, rsi_max, reward, volume_mult, allowed in grid:
        if not (0 <= rsi_min < rsi_max <= 100) or reward <= 0 or volume_mult < 0:
            continue
        candidate = replace(
            base_cfg,
            rsi_long_min=rsi_min,
            rsi_long_max=rsi_max,
            rr_ratio=reward,
            volume_mult=volume_mult,
        )
        metrics, _ = run_backtest(
            train_slice,
            initial_capital=initial_capital,
            qty=qty,
            unit_delta=unit_delta,
            contracts=contracts,
            instrument=instrument,
            cfg=candidate,
            guardrails=None if not supplied_guardrails else guardrails,
            regime_series=train_regimes,
            allowed_regimes=allowed,
            audit_path=None,
            already_scrubbed=True,
            risk_per_trade_pct=risk_per_trade_pct,
        )
        score = score_train_metrics(metrics)
        if score > best_score:
            best_score = score
            best_cfg = candidate
            best_allowed = allowed
    return FoldSelection(best_cfg, best_allowed, best_score)


def _select_vwap_mr_on_train(
    train_slice: pd.DataFrame,
    train_regimes: pd.Series,
    grid: list[VwapMrParamChoice],
    base_cfg: VwapMrConfig,
    guardrails: SebiGuardrails,
    instrument: InstrumentSpec,
    contracts: int,
    initial_capital: float,
    supplied_guardrails: bool,
    qty: int | None,
    unit_delta: float,
    risk_per_trade_pct: float | None = None,
    order_execution: str = "market",
    hold_overnight: bool = False,
) -> FoldSelection:
    best_score = -1e18
    best_cfg = base_cfg
    best_allowed = grid[0][3]
    for band_mult, rsi_oversold, stop_atr_mult, allowed in grid:
        if band_mult <= 0 or not (0 <= rsi_oversold < 50) or stop_atr_mult <= 0:
            continue
        candidate = replace(
            base_cfg,
            band_mult=band_mult,
            rsi_long_oversold=rsi_oversold,
            rsi_short_overbought=100.0 - rsi_oversold,
            stop_atr_mult=stop_atr_mult,
        )
        metrics, _ = run_backtest(
            train_slice,
            initial_capital=initial_capital,
            qty=qty,
            unit_delta=unit_delta,
            contracts=contracts,
            instrument=instrument,
            guardrails=None if not supplied_guardrails else guardrails,
            regime_series=train_regimes,
            allowed_regimes=allowed,
            audit_path=None,
            already_scrubbed=True,
            risk_per_trade_pct=risk_per_trade_pct,
            strategy="vwap_mr",
            vwap_mr_cfg=candidate,
            order_execution=order_execution,
            hold_overnight=hold_overnight,
        )
        score = score_train_metrics(metrics)
        if score > best_score:
            best_score = score
            best_cfg = candidate
            best_allowed = allowed
    return FoldSelection(best_cfg, best_allowed, best_score)


def _select_swing_on_train(
    train_slice: pd.DataFrame,
    train_regimes: pd.Series,
    grid: list[SwingParamChoice],
    base_cfg: SwingConfig,
    guardrails: SebiGuardrails,
    instrument: InstrumentSpec,
    contracts: int,
    initial_capital: float,
    supplied_guardrails: bool,
    qty: int | None,
    unit_delta: float,
    risk_per_trade_pct: float | None = None,
    hold_overnight: bool = False,
    warmup_df: pd.DataFrame | None = None,
) -> FoldSelection:
    best_score = -1e18
    best_cfg = base_cfg
    best_allowed = grid[0][4]
    for rsi_pullback, stop_atr_mult, rr_ratio, trail_atr_mult, allowed in grid:
        if not (0 < rsi_pullback < 100) or stop_atr_mult <= 0 or rr_ratio <= 0 or trail_atr_mult < 0:
            continue
        candidate = replace(
            base_cfg,
            rsi_pullback=rsi_pullback,
            rsi_short_pullback=100.0 - rsi_pullback,
            stop_atr_mult=stop_atr_mult,
            rr_ratio=rr_ratio,
            trail_atr_mult=trail_atr_mult,
        )
        metrics, _ = run_backtest(
            train_slice,
            initial_capital=initial_capital,
            qty=qty,
            unit_delta=unit_delta,
            contracts=contracts,
            instrument=instrument,
            guardrails=None if not supplied_guardrails else guardrails,
            regime_series=train_regimes,
            allowed_regimes=allowed,
            audit_path=None,
            already_scrubbed=True,
            risk_per_trade_pct=risk_per_trade_pct,
            strategy="swing",
            swing_cfg=candidate,
            hold_overnight=hold_overnight,
            warmup_df=warmup_df,
        )
        score = score_train_metrics(metrics)
        if score > best_score:
            best_score = score
            best_cfg = candidate
            best_allowed = allowed
    return FoldSelection(best_cfg, best_allowed, best_score)


def _fold_bounds(
    n_rows: int,
    train_bars: int,
    purge_bars: int,
    test_bars: int,
    step_bars: int,
    mode: str,
):
    if mode == "rolling":
        start = 0
        while start + train_bars + purge_bars + test_bars <= n_rows:
            train_end = start + train_bars
            test_start = train_end + purge_bars
            yield start, train_end, test_start, test_start + test_bars
            start += step_bars
        return

    train_end = train_bars
    while train_end + purge_bars + test_bars <= n_rows:
        test_start = train_end + purge_bars
        yield 0, train_end, test_start, test_start + test_bars
        train_end += step_bars


def main(argv: list[str] | None = None) -> dict:
    """CLI demo. Pass ``--csv`` for scrubbed NSE bars and ``--report`` for the HTML diagnostic.

    The command uses a two-point grid so it finishes on a laptop. Call
    ``run_walk_forward`` without ``param_grid`` for the full RSI / R:R / volume search.
    """

    from .backtest import make_synthetic_nse_15m
    from .data_loader import load_nse_market_data, resample_nse_bars
    from .diagnostics import generate_oos_report

    parser = argparse.ArgumentParser(description="Purged walk-forward OOS comparison")
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="NSE 15-minute CSV or Parquet path. Synthetic bars if omitted.",
    )
    parser.add_argument(
        "--instrument",
        choices=("equity", "nifty_fut", "banknifty_fut"),
        default=None,
        help="Instrument preset for contract spec and SEBI guardrails.",
    )
    parser.add_argument(
        "--resample",
        choices=("30min", "60min", "1D"),
        default=None,
        help="Optional IST-aligned intraday or daily resampling rule.",
    )
    parser.add_argument(
        "--strategy",
        choices=("weapon", "vwap_mr", "swing"),
        default="weapon",
        help="Signal strategy to run and tune across walk-forward folds.",
    )
    parser.add_argument(
        "--execution",
        choices=("market", "limit"),
        default="market",
        help="Order execution mode (market or passive limit on entries/targets).",
    )
    parser.add_argument(
        "--hold-overnight",
        action="store_true",
        help="Disable the 15:15 IST intraday square-off and use delivery costs for equities.",
    )
    parser.add_argument(
        "--allow-short",
        action="store_true",
        help="Enable symmetric short pullback entries in swing strategy.",
    )
    parser.add_argument(
        "--segment",
        choices=("equity_intraday", "equity_delivery", "stock_futures", "index_futures"),
        default=None,
        help="Optional statutory cost preset override.",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=None,
        help="Optional slippage override in basis points (default 5.0).",
    )
    parser.add_argument(
        "--band-mult",
        type=float,
        default=None,
        help="Optional override for baseline VWAP-MR band_mult (e.g. 2.0 or 2.5).",
    )
    parser.add_argument("--report", type=Path, default=None, help="Write the HTML diagnostic to this path.")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--audit", type=Path, default=Path("logs/walk_forward_audit.jsonl"))
    parser.add_argument(
        "--use-ensemble",
        action="store_true",
        help="Train the causal LSTM each fold and trade the majority-vote ensemble plus the HMM gate.",
    )
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=None,
        help="Fraction of current equity risked at the stop, e.g. 0.005 for 0.5 percent.",
    )
    parser.add_argument(
        "--zero-cost",
        action="store_true",
        help="Zero slippage and fees so the run reports gross PnL.",
    )
    args = parser.parse_args(argv)

    if args.csv is not None:
        frame = load_nse_market_data(args.csv)[0]
    else:
        if args.resample == "1D":
            synthetic_bars = 5500
        elif args.resample == "60min":
            synthetic_bars = 2400 if args.strategy == "swing" else 1680
        elif args.resample == "30min":
            synthetic_bars = 840
        else:
            synthetic_bars = 420
        frame = make_synthetic_nse_15m(bars=synthetic_bars, seed=7)
    if args.resample is not None:
        frame = resample_nse_bars(frame, args.resample)

    if args.instrument in INSTRUMENT_PRESETS:
        instrument = INSTRUMENT_PRESETS[args.instrument]
        guardrails: SebiGuardrails | None = guardrails_for_instrument(instrument)
    elif args.instrument == "equity" or args.csv is not None:
        symbol = args.csv.stem if args.csv is not None else "EQUITY"
        instrument = InstrumentSpec(symbol=symbol, asset_type="EQUITY", lot_size=1, multiplier=1.0)
        guardrails = None
    else:
        instrument = INSTRUMENT_PRESETS["nifty_fut"]
        guardrails = guardrails_for_instrument(instrument)

    if args.segment is not None:
        slip_bps = 5.0 if args.slippage_bps is None else args.slippage_bps
        if instrument.asset_type != "EQUITY":
            guardrails = guardrails_for_instrument(instrument, segment=args.segment, slippage_bps=slip_bps)
        else:
            guardrails = SebiGuardrails.for_instrument(args.segment, slippage_bps=slip_bps)
    elif args.slippage_bps is not None:
        if guardrails is not None:
            guardrails = replace(guardrails, slippage_bps=args.slippage_bps)
        elif args.hold_overnight:
            guardrails = SebiGuardrails.for_instrument("equity_delivery", slippage_bps=args.slippage_bps)
        else:
            guardrails = SebiGuardrails(slippage_bps=args.slippage_bps)

    demo_grid = [
        (40.0, 70.0, 1.5, 1.0, ("TREND_DRIFT", "LOW_VOL_RANGE")),
        (40.0, 70.0, 2.0, 1.0, ("TREND_DRIFT", "LOW_VOL_RANGE")),
        (45.0, 75.0, 1.5, 1.2, ("TREND_DRIFT",)),
        (45.0, 75.0, 2.0, 1.2, ("TREND_DRIFT",)),
    ]
    vwap_mr_demo_grid = [
        (1.5, 30.0, 1.5, ("LOW_VOL_RANGE", "TREND_DRIFT")),
        (1.5, 35.0, 2.0, ("LOW_VOL_RANGE", "TREND_DRIFT")),
        (2.0, 30.0, 1.5, ("LOW_VOL_RANGE", "TREND_DRIFT")),
        (2.0, 35.0, 2.0, ("LOW_VOL_RANGE", "TREND_DRIFT")),
        (2.0, 35.0, 1.5, ("LOW_VOL_RANGE",)),
        (2.5, 30.0, 1.5, ("LOW_VOL_RANGE", "TREND_DRIFT")),
        (2.5, 35.0, 2.0, ("LOW_VOL_RANGE", "TREND_DRIFT")),
        (2.5, 35.0, 2.0, ("LOW_VOL_RANGE",)),
    ]
    if args.resample == "1D":
        train_bars, purge_bars, test_bars, step_bars = 120, 5, 40, 40
    elif args.strategy == "swing" and args.resample == "60min":
        train_bars, purge_bars, test_bars, step_bars = 240, 14, 80, 80
    else:
        train_bars, purge_bars, test_bars, step_bars = 160, 16, 60, 60

    vwap_mr_cfg = VwapMrConfig(band_mult=args.band_mult) if args.band_mult is not None else None
    swing_cfg = SwingConfig(allow_short=args.allow_short)
    report, folds = run_walk_forward(
        frame,
        train_bars=train_bars,
        purge_bars=purge_bars,
        test_bars=test_bars,
        step_bars=step_bars,
        initial_capital=args.capital,
        contracts=1,
        instrument=instrument,
        guardrails=guardrails,
        param_grid=demo_grid,
        audit_path=args.audit,
        use_ensemble=args.use_ensemble,
        risk_per_trade_pct=args.risk_pct,
        zero_cost=args.zero_cost,
        strategy=args.strategy,
        vwap_mr_cfg=vwap_mr_cfg,
        vwap_mr_grid=vwap_mr_demo_grid,
        order_execution=args.execution,
        swing_cfg=swing_cfg,
        swing_grid=SWING_DEMO_GRID,
        hold_overnight=args.hold_overnight,
    )
    print("TUNED_OOS:", report["tuned_oos"])
    print("BASELINE_OOS:", report["baseline_oos"])
    print("LIFT:", report["lift"])
    if not folds.empty:
        print(folds[["fold", "tuned_oos_pnl_inr", "baseline_oos_pnl_inr", "lift_pnl_inr"]].to_string(index=False))
    if args.report is not None:
        written = generate_oos_report(report, folds, args.report)
        print(f"report: {written}")
    return report


if __name__ == "__main__":
    main()
