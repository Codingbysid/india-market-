"""SEBI-style risk checks and illustrative Indian transaction costs.

Rates are research defaults, not a filing. Confirm STT, exchange transaction
charges, stamp duty, and SEBI turnover fees against the current NSE and SEBI
circulars before any live order. Strategy parameters live on a frozen
dataclass. Order timestamps and daily counts live on a separate ``RiskState``
so a run cannot silently rewrite its limits.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from math import floor

from .instruments import InstrumentSpec


@dataclass(frozen=True)
class SebiGuardrails:
    """Deterministic limits and cost rates for one strategy version."""

    strategy_id: str = "CONFLUENCE_WEAPON_V1"
    max_orders_per_minute: int = 10
    max_orders_per_day: int = 40
    max_daily_loss_inr: float = 15_000.0
    max_notional_exposure_inr: float = 2_000_000.0
    max_net_delta: float = 2.0
    slippage_bps: float = 5.0
    stt_rate: float = 0.00025
    buy_stt_rate: float = 0.0
    exchange_txn_rate: float = 0.0000325
    sebi_fee_per_crore: float = 10.0
    stamp_duty_rate: float = 0.00003
    gst_rate: float = 0.18
    brokerage_per_order: float = 0.0
    margin_rate: float = 0.12
    risk_per_trade: float = 0.01
    lot_size: int = 1
    exercise_stt_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.max_orders_per_minute < 1 or self.max_orders_per_day < 1:
            raise ValueError("order limits must be >= 1")
        if self.max_daily_loss_inr <= 0 or self.max_notional_exposure_inr <= 0:
            raise ValueError("loss and notional caps must be positive")
        if self.max_net_delta <= 0:
            raise ValueError("max_net_delta must be positive")
        if self.margin_rate <= 0 or self.risk_per_trade <= 0:
            raise ValueError("margin_rate and risk_per_trade must be positive")
        if self.lot_size < 1:
            raise ValueError("lot_size must be >= 1")

    @classmethod
    def for_instrument(cls, instrument: str, **overrides: object) -> SebiGuardrails:
        """Build guardrails with a post-April 2026 STT preset.

        Sell-side STT: equity intraday 0.025 percent, futures 0.05 percent,
        options 0.15 percent of premium. Options also charge 0.15 percent STT
        on intrinsic value when ``exercise_intrinsic_inr`` is passed to the
        cost function. Exchange and stamp rates stay approximate.
        """

        key = instrument.strip().lower()
        presets: dict[str, dict[str, float]] = {
            "equity_intraday": {
                "stt_rate": 0.00025,
                "buy_stt_rate": 0.0,
                "exchange_txn_rate": 0.0000325,
                "stamp_duty_rate": 0.00003,
                "exercise_stt_rate": 0.0,
            },
            "equity_delivery": {
                "stt_rate": 0.001,
                "buy_stt_rate": 0.001,
                "exchange_txn_rate": 0.0000325,
                "stamp_duty_rate": 0.00015,
                "exercise_stt_rate": 0.0,
                "slippage_bps": 5.0,
            },
            "index_futures": {
                "stt_rate": 0.0005,
                "exchange_txn_rate": 0.000019,
                "stamp_duty_rate": 0.00002,
                "exercise_stt_rate": 0.0,
            },
            "stock_futures": {
                "stt_rate": 0.0005,
                "buy_stt_rate": 0.0,
                "exchange_txn_rate": 0.0000183,
                "stamp_duty_rate": 0.00002,
                "exercise_stt_rate": 0.0,
            },
            "index_options": {
                "stt_rate": 0.0015,
                "exchange_txn_rate": 0.0003503,
                "stamp_duty_rate": 0.00003,
                "exercise_stt_rate": 0.0015,
            },
            "stock_options": {
                "stt_rate": 0.0015,
                "exchange_txn_rate": 0.0003503,
                "stamp_duty_rate": 0.00003,
                "exercise_stt_rate": 0.0015,
            },
        }
        if key not in presets:
            known = ", ".join(sorted(presets))
            raise ValueError(f"Unknown instrument '{instrument}'. Known: {known}")
        payload: dict[str, object] = dict(presets[key])
        payload.update(overrides)
        return cls(**payload)  # type: ignore[arg-type]


def guardrails_for_instrument(
    instrument: InstrumentSpec,
    max_lots: int = 2,
    segment: str | None = None,
    max_daily_loss_inr: float = 25_000.0,
    slippage_bps: float = 5.0,
) -> SebiGuardrails:
    """Build SEBI guardrails with delta, notional, and STT rates scaled to the instrument."""

    if max_lots < 1:
        raise ValueError("max_lots must be >= 1")
    segment_map = {
        "FUTURES": "index_futures",
        "OPTION": "index_options",
        "EQUITY": "equity_intraday",
    }
    resolved_segment = segment if segment is not None else segment_map[instrument.asset_type]
    delta_cap = max(2.0, abs(instrument.default_delta) * instrument.lot_size * max_lots)
    notional_cap = 5_000_000.0 * max_lots if instrument.asset_type == "FUTURES" else 1_000_000.0 * max_lots
    return SebiGuardrails.for_instrument(
        resolved_segment,
        max_daily_loss_inr=max_daily_loss_inr,
        max_notional_exposure_inr=notional_cap,
        max_net_delta=delta_cap,
        slippage_bps=slippage_bps,
    )


def parameter_fingerprint(guardrails: SebiGuardrails) -> str:
    """SHA-256 of the canonical guardrail parameters."""

    canonical = json.dumps(asdict(guardrails), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_zero_cost_guardrails(guardrails: SebiGuardrails) -> SebiGuardrails:
    """Copy of ``guardrails`` with zero slippage and zero transaction fees for gross PnL checks."""

    return replace(
        guardrails,
        slippage_bps=0.0,
        stt_rate=0.0,
        buy_stt_rate=0.0,
        exchange_txn_rate=0.0,
        sebi_fee_per_crore=0.0,
        stamp_duty_rate=0.0,
        gst_rate=0.0,
        brokerage_per_order=0.0,
        exercise_stt_rate=0.0,
    )


@dataclass
class RiskState:
    """Mutable counters for one backtest or session. Parameters stay on the guardrails."""

    order_timestamps: list[datetime] = field(default_factory=list)
    orders_by_day: dict[str, int] = field(default_factory=dict)
    parameter_hash: str = ""


def bind_risk_state(guardrails: SebiGuardrails) -> RiskState:
    """Lock the guardrail fingerprint into a fresh counter state."""

    return RiskState(parameter_hash=parameter_fingerprint(guardrails))


def estimate_indian_txn_costs(
    buy_value: float,
    sell_value: float,
    guardrails: SebiGuardrails,
    exercise_intrinsic_inr: float = 0.0,
) -> float:
    """Statutory-style round-trip cost in INR, plus optional flat brokerage.

    STT is applied to the sell value (premium for options, contract value for
    futures). ``exercise_intrinsic_inr`` adds options exercise STT at
    ``exercise_stt_rate`` (0.15 percent on the April 2026 options preset).
    Stamp duty is applied to the buy value. GST is applied to exchange fees,
    the SEBI fee, and brokerage. Slippage is not included; fills apply it.
    """

    if buy_value < 0 or sell_value < 0 or exercise_intrinsic_inr < 0:
        raise ValueError("trade values must be non-negative")
    turnover = buy_value + sell_value
    stt = (
        buy_value * guardrails.buy_stt_rate
        + sell_value * guardrails.stt_rate
        + exercise_intrinsic_inr * guardrails.exercise_stt_rate
    )
    exchange = turnover * guardrails.exchange_txn_rate
    sebi = (turnover / 1e7) * guardrails.sebi_fee_per_crore
    stamp = buy_value * guardrails.stamp_duty_rate
    brokerage = guardrails.brokerage_per_order * 2.0
    gst = (exchange + sebi + brokerage) * guardrails.gst_rate
    return float(stt + exchange + sebi + stamp + gst + brokerage)


@dataclass(frozen=True)
class SizeResult:
    qty: int
    notional_inr: float
    net_delta: float
    risk_inr: float


def size_position(
    entry: float,
    stop: float,
    equity: float,
    unit_delta: float,
    guardrails: SebiGuardrails,
    qty_override: int | None = None,
) -> SizeResult:
    """Size by stop risk, then cap on notional, absolute delta, and lot size.

    ``unit_delta`` is the delta of one traded unit (about 1 for a future,
    between -1 and 1 for an option). ``qty_override`` skips the risk budget
    and still respects lot size; the compliance check can reject the result.
    """

    if entry <= 0 or equity <= 0:
        return SizeResult(0, 0.0, 0.0, 0.0)
    risk_per_unit = abs(entry - stop)
    if risk_per_unit <= 0:
        return SizeResult(0, 0.0, 0.0, 0.0)

    lot = guardrails.lot_size
    by_notional = int(floor(guardrails.max_notional_exposure_inr / entry / lot) * lot)
    if abs(unit_delta) > 0:
        by_delta = int(floor(guardrails.max_net_delta / abs(unit_delta) / lot) * lot)
    else:
        by_delta = by_notional

    if qty_override is None:
        budget = equity * guardrails.risk_per_trade
        by_risk = int(floor(budget / risk_per_unit / lot) * lot)
        qty = max(0, min(by_risk, by_notional, by_delta))
    else:
        if qty_override < 0:
            raise ValueError("qty_override must be >= 0")
        qty = int(floor(qty_override / lot) * lot)

    return SizeResult(
        qty=qty,
        notional_inr=float(entry * qty),
        net_delta=float(unit_delta * qty),
        risk_inr=float(risk_per_unit * qty),
    )


def check_order_allowed(
    now: datetime,
    notional_inr: float,
    order_delta: float,
    daily_pnl_inr: float,
    guardrails: SebiGuardrails,
    state: RiskState,
    equity_inr: float | None = None,
) -> tuple[bool, str]:
    """Approve or reject an order without changing guardrail parameters.

    A rejection does not consume the per-minute or per-day quota. The daily
    loss switch compares realized day P&L with the configured cap.
    """

    if state.parameter_hash != parameter_fingerprint(guardrails):
        return False, "PARAMETER_MUTATION_REJECTED"
    if daily_pnl_inr <= -abs(guardrails.max_daily_loss_inr):
        return False, "DAILY_LOSS_KILL_SWITCH_TRIGGERED"
    if notional_inr > guardrails.max_notional_exposure_inr:
        return False, "MAX_NOTIONAL_EXPOSURE_EXCEEDED"
    if abs(order_delta) > guardrails.max_net_delta:
        return False, "MAX_NET_DELTA_EXCEEDED"
    if equity_inr is not None and notional_inr * guardrails.margin_rate > equity_inr:
        return False, "MARGIN_INSUFFICIENT"

    day_key = now.date().isoformat()
    if state.orders_by_day.get(day_key, 0) >= guardrails.max_orders_per_day:
        return False, "MAX_ORDERS_PER_DAY_EXCEEDED"

    recent = [stamp for stamp in state.order_timestamps if (now - stamp).total_seconds() <= 60.0]
    state.order_timestamps = recent
    if len(state.order_timestamps) >= guardrails.max_orders_per_minute:
        return False, "ORDER_RATE_LIMIT_EXCEEDED"

    state.order_timestamps.append(now)
    state.orders_by_day[day_key] = state.orders_by_day.get(day_key, 0) + 1
    return True, "APPROVED"
