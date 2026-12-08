"""Event-driven backtest for the Confluence Weapon strategy.

Bars are scrubbed, signals are computed, and a fill is attempted on the next
bar only. A long fills if that bar trades at or through the signal high; a
short fills on a break of the signal low. Exits use the signal-candle stop,
the R:R target, optional MACD histogram flip (when ``use_macd_exit`` is True),
and the 15:15 IST square-off.

P&L is futures-style: points times quantity, net of Indian transaction costs.
Notional is checked against the exposure cap and a margin rate; the account is
not required to fund the full contract value. Parameters are fingerprinted into
the audit log at the start of the run.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from math import floor
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .audit_log import HashChainedAuditLog, verify_audit_chain
from .compliance_risk import (
    SebiGuardrails,
    bind_risk_state,
    check_order_allowed,
    estimate_indian_txn_costs,
    make_zero_cost_guardrails,
    parameter_fingerprint,
    size_position,
)
from .data_loader import load_nse_market_data
from .data_scrub import scrub_nse_ohlcv
from .instruments import InstrumentSpec, resolve_observed_delta
from .metrics import compute_performance_metrics
from .strategy import ConfluenceConfig, generate_setups
from .swing_strategy import SwingConfig, generate_swing_setups
from .vwap_mr_strategy import VwapMrConfig, generate_vwap_mr_setups

SESSION_OPEN = "09:15"
SESSION_LAST_BAR = "15:15"


@dataclass
class OpenPosition:
    side: int
    qty: int
    entry_price: float
    stop_price: float
    target_price: float
    entry_time: datetime
    notional_inr: float
    net_delta: float
    trail_atr_mult: float | None = None


def make_synthetic_nse_15m(bars: int = 600, seed: int = 42) -> pd.DataFrame:
    """Deterministic 15-minute IST session bars for a smoke test.

    ``bars`` is the number of session bars requested. Overnight stamps are not
    generated. The path is a seeded drift so repeated runs match.
    """

    if bars < 1:
        raise ValueError("bars must be >= 1")
    rng = np.random.default_rng(seed)
    per_day = 25
    sessions: list[pd.Timestamp] = []
    cursor = pd.Timestamp("2024-04-15", tz="Asia/Kolkata")
    while len(sessions) < bars:
        if cursor.weekday() < 5:
            start = cursor.replace(hour=9, minute=15, second=0, microsecond=0)
            sessions.extend(list(pd.date_range(start, periods=per_day, freq="15min")))
        cursor += pd.Timedelta(days=1)
    stamps = sessions[:bars]

    drift = rng.normal(loc=0.4, scale=6.0, size=len(stamps))
    close = 22_500.0 + np.cumsum(drift)
    spread = np.abs(rng.normal(4.0, 1.5, size=len(stamps)))
    open_px = np.roll(close, 1)
    open_px[0] = 22_500.0
    high = np.maximum(open_px, close) + spread
    low = np.minimum(open_px, close) - spread
    volume = rng.integers(80_000, 250_000, size=len(stamps))

    frame = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": np.round(open_px, 2),
            "high": np.round(high, 2),
            "low": np.round(low, 2),
            "close": np.round(close, 2),
            "volume": volume,
            "underlying_close": np.round(close, 2),
            "delta": np.full(len(stamps), 1.0),
        }
    )
    return frame


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV and lowercase its column names."""

    frame = pd.read_csv(path)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    return frame


def walk_forward_windows(
    sessions: Sequence[date],
    train_sessions: int = 60,
    test_sessions: int = 20,
    step_sessions: int | None = None,
) -> list[tuple[list[date], list[date]]]:
    """Rolling train/test session windows.

    Test dates always sit strictly after that window's training dates.
    ``step_sessions`` defaults to the test length, so test windows do not overlap.
    Use the windows to evaluate a frozen config out of sample before changing
    indicator thresholds.
    """

    if train_sessions < 1 or test_sessions < 1:
        raise ValueError("train_sessions and test_sessions must be >= 1")
    step = test_sessions if step_sessions is None else step_sessions
    if step < 1:
        raise ValueError("step_sessions must be >= 1")
    ordered = list(sessions)
    windows: list[tuple[list[date], list[date]]] = []
    start = 0
    while start + train_sessions + test_sessions <= len(ordered):
        train = ordered[start : start + train_sessions]
        test = ordered[start + train_sessions : start + train_sessions + test_sessions]
        windows.append((train, test))
        start += step
    return windows


def _slippage_factor(guardrails: SebiGuardrails) -> float:
    return guardrails.slippage_bps / 10_000.0


def _long_raw_entry(row: pd.Series, level: float) -> float | None:
    if float(row["high"]) < level:
        return None
    if float(row["open"]) >= level:
        return float(row["open"])
    return level


def _short_raw_entry(row: pd.Series, level: float) -> float | None:
    if float(row["low"]) > level:
        return None
    if float(row["open"]) <= level:
        return float(row["open"])
    return level


def _exit_fill(
    row: pd.Series,
    position: OpenPosition,
    use_macd_exit: bool,
    exit_on: str,
) -> tuple[str, float] | None:
    open_px = float(row["open"])
    high_px = float(row["high"])
    low_px = float(row["low"])
    close_px = float(row["close"])
    square_off = bool(row["square_off_bar"])
    hist = float(row["macd_hist"]) if "macd_hist" in row.index and pd.notna(row["macd_hist"]) else 0.0

    if square_off:
        return "INTRADAY_SQUAREOFF", close_px

    if exit_on == "close":
        if position.side > 0:
            if close_px <= position.stop_price:
                return "STOP_LOSS", close_px
            if close_px >= position.target_price:
                return "TARGET_HIT", close_px
            if use_macd_exit and hist <= 0.0:
                return "MACD_HIST_EXIT", close_px
        else:
            if close_px >= position.stop_price:
                return "STOP_LOSS", close_px
            if close_px <= position.target_price:
                return "TARGET_HIT", close_px
            if use_macd_exit and hist >= 0.0:
                return "MACD_HIST_EXIT", close_px
        return None

    if position.side > 0:
        if open_px <= position.stop_price:
            return "STOP_LOSS", open_px
        if open_px >= position.target_price:
            return "TARGET_HIT", open_px
        if low_px <= position.stop_price:
            return "STOP_LOSS", position.stop_price
        if high_px >= position.target_price:
            return "TARGET_HIT", position.target_price
        if use_macd_exit and hist <= 0.0:
            return "MACD_HIST_EXIT", close_px
        return None

    if open_px >= position.stop_price:
        return "STOP_LOSS", open_px
    if open_px <= position.target_price:
        return "TARGET_HIT", open_px
    if high_px >= position.stop_price:
        return "STOP_LOSS", position.stop_price
    if low_px <= position.target_price:
        return "TARGET_HIT", position.target_price
    if use_macd_exit and hist >= 0.0:
        return "MACD_HIST_EXIT", close_px
    return None


def _apply_slippage(raw: float, side: int, opening: bool, slip: float) -> float:
    """Worsen the fill. Long buys higher and sells lower; short does the opposite."""

    if opening:
        return raw * (1.0 + slip) if side > 0 else raw * (1.0 - slip)
    return raw * (1.0 - slip) if side > 0 else raw * (1.0 + slip)


class _SilentAudit:
    """Drops events. Used by the walk-forward grid so train fits do not flood disk."""

    def append(self, event_type: str, payload: dict) -> dict:
        return {"event_type": event_type, "payload": payload}


def _widen_default_fo_caps(
    guardrails: SebiGuardrails,
    instrument: InstrumentSpec | None,
    contracts_hint: int,
) -> SebiGuardrails:
    """Let one default F&O lot pass the delta and notional checks.

    An explicit ``SebiGuardrails`` instance is never rewritten. The widened cap
    equals ``|default_delta| * lot_size * contracts``, which is the position
    delta of that many contracts. Callers who pass their own guardrails keep
    the tighter limit.
    """

    if instrument is None or instrument.asset_type == "EQUITY":
        return guardrails
    needed_delta = abs(instrument.default_delta) * instrument.lot_size * max(contracts_hint, 1)
    return replace(
        guardrails,
        max_net_delta=max(guardrails.max_net_delta, needed_delta),
        max_notional_exposure_inr=max(guardrails.max_notional_exposure_inr, 25_000_000.0),
    )


def _optional_float(row: pd.Series, column: str) -> float | None:
    if column in row.index and pd.notna(row[column]):
        return float(row[column])
    return None


def _regime_scale(
    regime_name: str,
    cfg: ConfluenceConfig | VwapMrConfig | SwingConfig,
    allowed: tuple[str, ...] | None,
) -> float | None:
    """Return a size multiplier, or None when the regime is not tradable."""

    if allowed is not None and regime_name not in allowed:
        return None
    return float(dict(cfg.regime_size_scales).get(regime_name, 1.0))


def compute_risk_based_contracts(
    equity_inr: float,
    entry_price: float,
    stop_price: float,
    unit_scale: float,
    risk_per_trade_pct: float | None,
    default_contracts: int,
) -> int:
    """Size contracts so a stop-out loses about ``risk_per_trade_pct`` of equity."""

    if risk_per_trade_pct is None or risk_per_trade_pct <= 0:
        return max(1, int(default_contracts))
    stop_dist = abs(entry_price - stop_price)
    risk_per_contract = stop_dist * unit_scale
    if risk_per_contract <= 0:
        return max(1, int(default_contracts))
    risk_budget = equity_inr * risk_per_trade_pct
    return max(1, int(risk_budget // risk_per_contract))


def _size_order(
    *,
    instrument: InstrumentSpec | None,
    fill_entry: float,
    stop: float,
    side: int,
    scale: float,
    qty: int | None,
    contracts: int | None,
    unit_delta: float,
    equity_now: float,
    guardrails: SebiGuardrails,
    row: pd.Series,
    risk_free_rate: float,
    risk_per_trade_pct: float | None = None,
) -> tuple[float, float, float]:
    """Return ``(pnl_units, notional_inr, signed_delta)``. Zero units means skip."""

    if instrument is None:
        override = qty
        if risk_per_trade_pct is not None and risk_per_trade_pct > 0:
            override = compute_risk_based_contracts(
                equity_now,
                fill_entry,
                stop,
                1.0,
                risk_per_trade_pct,
                qty if qty is not None else 1,
            )
        if override is not None and scale != 1.0:
            override = int(floor(override * scale))
        sized = size_position(
            entry=fill_entry,
            stop=stop,
            equity=equity_now,
            unit_delta=unit_delta * side,
            guardrails=guardrails,
            qty_override=override,
        )
        return float(sized.qty), sized.notional_inr, sized.net_delta

    observed = resolve_observed_delta(row, instrument, rate=risk_free_rate)
    underlying = _optional_float(row, "underlying_close")
    if underlying is None:
        underlying = _optional_float(row, "spot")
    default_count = contracts if contracts is not None else (qty if qty is not None else 1)
    if risk_per_trade_pct is not None and risk_per_trade_pct > 0:
        requested: int | None = compute_risk_based_contracts(
            equity_now,
            fill_entry,
            stop,
            instrument.pnl_units(1),
            risk_per_trade_pct,
            default_count if default_count is not None else 1,
        )
    else:
        requested = contracts if contracts is not None else qty
    per_notional = instrument.notional_inr(fill_entry, 1, underlying, observed)
    per_delta = abs(instrument.position_delta(1, observed))
    if requested is None:
        risk_per_contract = abs(fill_entry - stop) * instrument.pnl_units(1)
        if risk_per_contract <= 0 or per_notional <= 0:
            return 0.0, 0.0, 0.0
        by_risk = int(floor(equity_now * guardrails.risk_per_trade / risk_per_contract))
        by_notional = int(floor(guardrails.max_notional_exposure_inr / per_notional))
        by_delta = int(floor(guardrails.max_net_delta / per_delta)) if per_delta > 0 else by_notional
        count = max(0, min(by_risk, by_notional, by_delta))
        count = int(floor(count * scale))
    else:
        count = int(floor(int(requested) * scale))
        if per_notional > 0:
            by_notional = int(floor(guardrails.max_notional_exposure_inr / per_notional))
            count = min(count, by_notional)
        if per_delta > 0:
            by_delta = int(floor(guardrails.max_net_delta / per_delta))
            count = min(count, by_delta)
    if count <= 0:
        return 0.0, 0.0, 0.0
    notional = instrument.notional_inr(fill_entry, count, underlying, observed)
    signed_delta = side * instrument.position_delta(count, observed)
    return instrument.pnl_units(count), notional, signed_delta

def _apply_ensemble_signals(sig: pd.DataFrame, signals: pd.Series) -> pd.DataFrame:
    """Replace weapon-candle setup flags with a precomputed +1/0/-1 series.

    Entry, stop, and target levels stay on the bar that produced the signal,
    so the next-bar breakout engine is unchanged.
    """

    values = pd.Series(signals).reset_index(drop=True)
    if len(values) != len(sig):
        raise ValueError("ensemble_signals length must match the scrubbed bar count")
    out = sig.copy()
    out["setup_long"] = values.eq(1)
    out["setup_short"] = values.eq(-1)
    return out


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 100_000.0,
    qty: int | None = 25,
    unit_delta: float = 0.05,
    cfg: ConfluenceConfig | None = None,
    guardrails: SebiGuardrails | None = None,
    audit_path: str | Path | None = "logs/audit_trail.jsonl",
    contracts: int | None = None,
    instrument: InstrumentSpec | None = None,
    regime_series: pd.Series | None = None,
    allowed_regimes: tuple[str, ...] | None = None,
    already_scrubbed: bool = False,
    risk_free_rate: float = 0.07,
    ensemble_signals: pd.Series | None = None,
    risk_per_trade_pct: float | None = None,
    zero_cost: bool = False,
    strategy: str = "weapon",
    vwap_mr_cfg: VwapMrConfig | None = None,
    order_execution: str = "market",
    swing_cfg: SwingConfig | None = None,
    hold_overnight: bool = False,
    warmup_df: pd.DataFrame | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Scrub, signal, simulate, and return ``(metrics, bar frame)``.

    Without an ``InstrumentSpec``, ``qty`` is the P&L multiplier and
    ``unit_delta`` is the delta of one unit. Pass ``qty=None`` to size from
    ``risk_per_trade``. With an instrument, ``contracts`` is the contract count
    (falling back to ``qty``), P&L uses ``lot_size * multiplier``, and delta and
    notional come from the spec plus the bar's ``delta`` and ``underlying_close``.
    ``risk_per_trade_pct`` overrides fixed size so a stop-out risks that fraction
    of current equity. ``zero_cost`` zeros slippage and fees for a gross PnL check.
    ``regime_series`` gates entries when an allow-list is set. It does not
    rewrite volume, so VWAP and the volume average stay intact.

    Individual closed-trade PnLs are attached as ``frame.attrs['trade_pnls']``.
    """

    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    if risk_per_trade_pct is not None and risk_per_trade_pct < 0:
        raise ValueError("risk_per_trade_pct must be >= 0")
    if strategy not in {"weapon", "vwap_mr", "swing"}:
        raise ValueError("strategy must be 'weapon', 'vwap_mr', or 'swing'")
    if order_execution not in {"market", "limit"}:
        raise ValueError("order_execution must be 'market' or 'limit'")
    active_cfg: ConfluenceConfig | VwapMrConfig | SwingConfig
    if strategy == "vwap_mr":
        active_cfg = vwap_mr_cfg or VwapMrConfig()
        use_macd_exit = False
    elif strategy == "swing":
        active_cfg = swing_cfg or SwingConfig()
        use_macd_exit = False
    else:
        active_cfg = cfg or ConfluenceConfig()
        use_macd_exit = active_cfg.use_macd_exit
    supplied_guardrails = guardrails is not None
    if guardrails is None:
        if hold_overnight and (instrument is None or instrument.asset_type == "EQUITY"):
            guardrails = SebiGuardrails.for_instrument("equity_delivery")
        else:
            guardrails = SebiGuardrails()
    hint = contracts if contracts is not None else (qty if qty is not None else 1)
    if not supplied_guardrails:
        guardrails = _widen_default_fo_caps(guardrails, instrument, hint)
    if zero_cost:
        guardrails = make_zero_cost_guardrails(guardrails)
    state = bind_risk_state(guardrails)
    audit: HashChainedAuditLog | _SilentAudit
    audit = _SilentAudit() if audit_path is None else HashChainedAuditLog(audit_path)
    audit.append(
        "PARAMETERS_LOCKED",
        {
            "strategy": strategy,
            "order_execution": order_execution,
            "hold_overnight": hold_overnight,
            "strategy_id": guardrails.strategy_id,
            "guardrail_hash": parameter_fingerprint(guardrails),
            "config": asdict(active_cfg),
            "guardrails": asdict(guardrails),
            "qty": qty,
            "contracts": contracts,
            "unit_delta": unit_delta,
            "initial_capital": initial_capital,
            "symbol": None if instrument is None else instrument.symbol,
            "asset_type": None if instrument is None else instrument.asset_type,
        },
    )

    if already_scrubbed:
        clean = df.reset_index(drop=True).copy()
        audit.append("DATA_SCRUB_SKIPPED", {"rows": len(clean)})
    else:
        clean, scrub_report = scrub_nse_ohlcv(df)
        audit.append("DATA_SCRUB_COMPLETE", asdict(scrub_report))
    if clean.empty:
        raise ValueError("No rows left after NSE session scrub")

    if warmup_df is not None and not warmup_df.empty:
        if already_scrubbed:
            warm_clean = warmup_df.reset_index(drop=True).copy()
        else:
            warm_clean, _ = scrub_nse_ohlcv(warmup_df)
        setup_input = pd.concat([warm_clean, clean], ignore_index=True)
        warm_offset = len(warm_clean)
    else:
        setup_input = clean
        warm_offset = 0

    if strategy == "vwap_mr":
        sig = generate_vwap_mr_setups(setup_input, active_cfg)  # type: ignore[arg-type]
    elif strategy == "swing":
        sig = generate_swing_setups(setup_input, active_cfg)  # type: ignore[arg-type]
    else:
        sig = generate_setups(setup_input, active_cfg)  # type: ignore[arg-type]
    if warm_offset:
        sig = sig.iloc[warm_offset:].reset_index(drop=True)
    if hold_overnight:
        sig["square_off_bar"] = False
    if ensemble_signals is not None:
        sig = _apply_ensemble_signals(sig, ensemble_signals)
    if regime_series is not None:
        labels = [str(value) for value in regime_series]
        if len(labels) != len(sig):
            raise ValueError("regime_series length must match the scrubbed bar count")
        sig["hmm_regime"] = labels
    else:
        sig["hmm_regime"] = "UNFILTERED"
    slip = _slippage_factor(guardrails)
    realized = 0.0
    daily_pnl = 0.0
    active_day: date | None = None
    position: OpenPosition | None = None
    trade_pnls: list[float] = []
    equity_records: list[float] = []
    max_notional = 0.0
    max_abs_delta = 0.0

    for i in range(len(sig)):
        row = sig.iloc[i]
        ts = row["timestamp"]
        day = ts.date()
        if day != active_day:
            active_day = day
            daily_pnl = 0.0

        flat_at_open = position is None
        if position is not None:
            decision = _exit_fill(row, position, use_macd_exit, active_cfg.exit_on)
            if decision is not None:
                reason, raw_exit = decision
                exit_slip = (
                    0.0
                    if (strategy == "vwap_mr" and order_execution == "limit" and reason == "TARGET_HIT")
                    else slip
                )
                fill_exit = _apply_slippage(raw_exit, position.side, opening=False, slip=exit_slip)
                if instrument is not None:
                    fill_exit = instrument.round_to_tick(fill_exit)
                buy_value, sell_value = _round_turn_values(position, fill_exit)
                fees = estimate_indian_txn_costs(buy_value, sell_value, guardrails)
                gross = position.side * (fill_exit - position.entry_price) * position.qty
                net = gross - fees
                realized += net
                daily_pnl += net
                trade_pnls.append(net)
                audit.append(
                    "POSITION_CLOSED",
                    {
                        "timestamp": ts.isoformat(),
                        "side": "LONG" if position.side > 0 else "SHORT",
                        "reason": reason,
                        "exit_price": round(fill_exit, 4),
                        "fees_inr": round(fees, 4),
                        "net_pnl_inr": round(net, 4),
                        "qty": position.qty,
                    },
                )
                position = None

        if flat_at_open and i > 0 and not bool(row["square_off_bar"]):
            prev = sig.iloc[i - 1]
            same_session = prev["timestamp"].date() == day
            can_enter_session = same_session or hold_overnight
            side = 0
            if can_enter_session and bool(prev["setup_long"]):
                side = 1
            elif can_enter_session and bool(prev["setup_short"]):
                side = -1
            if side != 0:
                level = float(prev["long_entry"] if side > 0 else prev["short_entry"])
                stop = float(prev["long_stop"] if side > 0 else prev["short_stop"])
                target = float(prev["long_target"] if side > 0 else prev["short_target"])
                if strategy == "vwap_mr":
                    if order_execution == "limit":
                        limit_px = float(prev["entry_ref"])
                        if side > 0:
                            raw_entry = min(float(row["open"]), limit_px) if float(row["low"]) <= limit_px else None
                        else:
                            raw_entry = max(float(row["open"]), limit_px) if float(row["high"]) >= limit_px else None
                    else:
                        raw_entry = float(row["open"])
                elif strategy == "swing":
                    raw_entry = float(row["open"])
                else:
                    raw_entry = _long_raw_entry(row, level) if side > 0 else _short_raw_entry(row, level)
                if raw_entry is not None:
                    entry_slip = 0.0 if (strategy == "vwap_mr" and order_execution == "limit") else slip
                    fill_entry = _apply_slippage(raw_entry, side, opening=True, slip=entry_slip)
                    if strategy == "swing":
                        swing_active: SwingConfig = active_cfg  # type: ignore[assignment]
                        atr_val = float(prev["atr"]) if "atr" in prev.index and pd.notna(prev["atr"]) else 0.0
                        stop_dist = max(0.05, atr_val * swing_active.stop_atr_mult)
                        if side > 0:
                            stop = fill_entry - stop_dist
                            target = fill_entry + stop_dist * swing_active.rr_ratio
                        else:
                            stop = fill_entry + stop_dist
                            target = fill_entry - stop_dist * swing_active.rr_ratio
                    if instrument is not None:
                        fill_entry = instrument.round_to_tick(fill_entry)
                        stop = instrument.round_to_tick(stop)
                        target = instrument.round_to_tick(target)
                    if strategy in {"vwap_mr", "swing"}:
                        valid_geometry = (side > 0 and stop < fill_entry < target) or (
                            side < 0 and target < fill_entry < stop
                        )
                    else:
                        valid_geometry = (side > 0 and fill_entry > stop) or (side < 0 and fill_entry < stop)
                    regime_name = str(prev["hmm_regime"])
                    scale: float | None = 1.0
                    if regime_series is not None:
                        active_allowed = allowed_regimes if allowed_regimes is not None else active_cfg.allowed_regimes
                        scale = _regime_scale(regime_name, active_cfg, active_allowed)
                    if valid_geometry and (scale is None or scale <= 0):
                        audit.append(
                            "ORDER_BLOCKED",
                            {
                                "timestamp": ts.isoformat(),
                                "reason": "REGIME_FILTER",
                                "hmm_regime": regime_name,
                                "side": side,
                            },
                        )
                    elif valid_geometry and scale is not None:
                        equity_now = initial_capital + realized
                        pnl_units, notional, net_delta = _size_order(
                            instrument=instrument,
                            fill_entry=fill_entry,
                            stop=stop,
                            side=side,
                            scale=scale,
                            qty=qty,
                            contracts=contracts,
                            unit_delta=unit_delta,
                            equity_now=equity_now,
                            guardrails=guardrails,
                            row=row,
                            risk_free_rate=risk_free_rate,
                            risk_per_trade_pct=risk_per_trade_pct,
                        )
                        if pnl_units <= 0:
                            audit.append(
                                "ORDER_BLOCKED",
                                {"timestamp": ts.isoformat(), "reason": "ZERO_QTY", "side": side},
                            )
                        else:
                            allowed, why = check_order_allowed(
                                now=ts.to_pydatetime(),
                                notional_inr=notional,
                                order_delta=net_delta,
                                daily_pnl_inr=daily_pnl,
                                guardrails=guardrails,
                                state=state,
                                equity_inr=equity_now,
                            )
                            if not allowed:
                                audit.append(
                                    "ORDER_BLOCKED",
                                    {"timestamp": ts.isoformat(), "reason": why, "side": side},
                                )
                            else:
                                trail_mult = (
                                    active_cfg.trail_atr_mult
                                    if strategy == "swing"
                                    and active_cfg.trail_atr_mult  # type: ignore[union-attr]
                                    and active_cfg.trail_atr_mult > 0  # type: ignore[union-attr]
                                    else None
                                )
                                position = OpenPosition(
                                    side=side,
                                    qty=int(round(pnl_units)),
                                    entry_price=fill_entry,
                                    stop_price=stop,
                                    target_price=target,
                                    entry_time=ts.to_pydatetime(),
                                    notional_inr=notional,
                                    net_delta=net_delta,
                                    trail_atr_mult=trail_mult,
                                )
                                max_notional = max(max_notional, notional)
                                max_abs_delta = max(max_abs_delta, abs(net_delta))
                                audit.append(
                                    "ORDER_FILLED",
                                    {
                                        "timestamp": ts.isoformat(),
                                        "side": "LONG" if side > 0 else "SHORT",
                                        "entry_price": round(fill_entry, 4),
                                        "stop_price": round(stop, 4),
                                        "target_price": round(target, 4),
                                        "qty": position.qty,
                                        "notional_inr": round(notional, 2),
                                        "net_delta": round(net_delta, 6),
                                        "hmm_regime": regime_name,
                                    },
                                )

        if bool(row["setup_long"]) or bool(row["setup_short"]):
            audit.append(
                "SIGNAL",
                {
                    "timestamp": ts.isoformat(),
                    "setup_long": bool(row["setup_long"]),
                    "setup_short": bool(row["setup_short"]),
                },
            )

        if position is not None and position.trail_atr_mult and "atr" in row.index and pd.notna(row["atr"]):
            atr_now = float(row["atr"])
            if atr_now > 0:
                if position.side > 0:
                    candidate = float(row["high"]) - position.trail_atr_mult * atr_now
                    if instrument is not None:
                        candidate = instrument.round_to_tick(candidate)
                    position.stop_price = max(position.stop_price, candidate)
                else:
                    candidate = float(row["low"]) + position.trail_atr_mult * atr_now
                    if instrument is not None:
                        candidate = instrument.round_to_tick(candidate)
                    position.stop_price = min(position.stop_price, candidate)

        unrealized = 0.0
        if position is not None:
            unrealized = position.side * (float(row["close"]) - position.entry_price) * position.qty
        equity_records.append(initial_capital + realized + unrealized)

    if position is not None:
        last = sig.iloc[-1]
        raw_exit = float(last["close"])
        fill_exit = _apply_slippage(raw_exit, position.side, opening=False, slip=slip)
        if instrument is not None:
            fill_exit = instrument.round_to_tick(fill_exit)
        buy_value, sell_value = _round_turn_values(position, fill_exit)
        fees = estimate_indian_txn_costs(buy_value, sell_value, guardrails)
        gross = position.side * (fill_exit - position.entry_price) * position.qty
        net = gross - fees
        realized += net
        trade_pnls.append(net)
        equity_records[-1] = initial_capital + realized
        audit.append(
            "POSITION_CLOSED",
            {
                "timestamp": last["timestamp"].isoformat(),
                "side": "LONG" if position.side > 0 else "SHORT",
                "reason": "END_OF_DATA",
                "exit_price": round(fill_exit, 4),
                "fees_inr": round(fees, 4),
                "net_pnl_inr": round(net, 4),
                "qty": position.qty,
            },
        )

    sig = sig.copy()
    sig["equity"] = equity_records
    sig.attrs["trade_pnls"] = list(trade_pnls)
    metrics = compute_performance_metrics(
        sig["equity"], sig["timestamp"], trade_pnls, initial_capital
    )
    if audit_path is None:
        metrics["audit_chain_valid"] = 1.0
        metrics["audit_entries"] = 0.0
    else:
        chain_ok, chain_len = verify_audit_chain(audit_path)
        metrics["audit_chain_valid"] = float(chain_ok)
        metrics["audit_entries"] = float(chain_len)
    metrics["max_notional_inr"] = round(max_notional, 2)
    metrics["max_abs_delta"] = round(max_abs_delta, 6)
    metrics["signals_long"] = float(sig["setup_long"].sum())
    metrics["signals_short"] = float(sig["setup_short"].sum())
    audit.append("BACKTEST_COMPLETE", metrics)
    if audit_path is not None:
        chain_ok, chain_len = verify_audit_chain(audit_path)
        metrics["audit_chain_valid"] = float(chain_ok)
        metrics["audit_entries"] = float(chain_len)
    return metrics, sig


def _round_turn_values(position: OpenPosition, fill_exit: float) -> tuple[float, float]:
    entry_value = position.entry_price * position.qty
    exit_value = fill_exit * position.qty
    if position.side > 0:
        return entry_value, exit_value
    return exit_value, entry_value


def main(argv: list[str] | None = None) -> dict[str, float]:
    """CLI entry: ``python -m src.backtest`` or ``--csv path``."""

    parser = argparse.ArgumentParser(description="Confluence Weapon NSE backtest")
    parser.add_argument("--csv", type=Path, default=None, help="OHLCV CSV. Synthetic 15m bars if omitted.")
    parser.add_argument("--audit", type=Path, default=Path("logs/audit_trail.jsonl"))
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--qty", type=int, default=25, help="Fixed quantity. Use --auto-size to ignore this.")
    parser.add_argument("--auto-size", action="store_true", help="Size from stop distance and risk_per_trade.")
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
    parser.add_argument(
        "--strategy",
        choices=("weapon", "vwap_mr", "swing"),
        default="weapon",
        help="Signal strategy to run.",
    )
    parser.add_argument(
        "--execution",
        choices=("market", "limit"),
        default="market",
        help="Order execution mode for entries/targets (market or passive limit).",
    )
    parser.add_argument(
        "--hold-overnight",
        action="store_true",
        help="Disable the 15:15 IST intraday square-off and use delivery costs for equities.",
    )
    parser.add_argument("--unit-delta", type=float, default=0.05)
    parser.add_argument("--symbol-label", default="NIFTY")
    args = parser.parse_args(argv)

    frame = load_nse_market_data(args.csv)[0] if args.csv else make_synthetic_nse_15m()
    summary, _ = run_backtest(
        frame,
        initial_capital=args.capital,
        qty=None if args.auto_size else args.qty,
        unit_delta=args.unit_delta,
        audit_path=args.audit,
        risk_per_trade_pct=args.risk_pct,
        zero_cost=args.zero_cost,
        strategy=args.strategy,
        order_execution=args.execution,
        hold_overnight=args.hold_overnight,
    )
    print(f"symbol: {args.symbol_label}")
    for key, value in summary.items():
        print(f"{key}: {value}")
    return summary


if __name__ == "__main__":
    main()
