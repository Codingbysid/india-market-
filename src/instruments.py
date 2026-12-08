"""Contract specs and option delta for NSE equities, futures, and options.

Position delta is ``observed_delta * contracts * lot_size``. One NIFTY future
with lot size 75 therefore has delta 75, which is wider than the default
``max_net_delta`` of 2. Pass an explicit cap, or omit guardrails and let the
backtest widen the default cap to one lot when the instrument is F&O.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, log, sqrt

import pandas as pd


@dataclass(frozen=True)
class InstrumentSpec:
    """Tradable contract. Prices passed to the backtest are the contract's own OHLC."""

    symbol: str
    asset_type: str = "EQUITY"
    lot_size: int = 1
    multiplier: float = 1.0
    tick_size: float = 0.05
    default_delta: float = 1.0

    def __post_init__(self) -> None:
        kind = self.asset_type.upper()
        if kind not in {"EQUITY", "FUTURES", "OPTION"}:
            raise ValueError("asset_type must be EQUITY, FUTURES, or OPTION")
        object.__setattr__(self, "asset_type", kind)
        if self.lot_size < 1:
            raise ValueError("lot_size must be >= 1")
        if self.multiplier <= 0:
            raise ValueError("multiplier must be positive")
        if self.tick_size < 0:
            raise ValueError("tick_size must be >= 0")

    def round_to_tick(self, price: float) -> float:
        if self.tick_size <= 0:
            return float(price)
        steps = round(price / self.tick_size)
        return round(steps * self.tick_size, 10)

    def position_delta(self, contracts: int, observed_delta: float | None = None) -> float:
        delta = self.default_delta if observed_delta is None else observed_delta
        return float(delta) * int(contracts) * int(self.lot_size)

    def notional_inr(
        self,
        price: float,
        contracts: int,
        underlying_price: float | None = None,
        observed_delta: float | None = None,
    ) -> float:
        units = int(contracts) * int(self.lot_size) * float(self.multiplier)
        if self.asset_type == "FUTURES":
            return float(price) * units
        if self.asset_type == "OPTION":
            delta = abs(self.default_delta if observed_delta is None else observed_delta)
            reference = underlying_price if underlying_price is not None and underlying_price > 0 else price
            return float(reference) * delta * units
        return float(price) * int(contracts) * int(self.lot_size)

    def pnl_units(self, contracts: int) -> float:
        """Price-point multiplier that turns a premium or futures move into INR."""

        return float(contracts) * float(self.lot_size) * float(self.multiplier)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2.0 * 3.141592653589793)


def bs_call_delta(spot: float, strike: float, time_to_expiry_yrs: float, rate: float, iv: float) -> float:
    """Black-Scholes European call delta. Returns 0.5 when inputs cannot be priced."""

    if spot <= 0 or strike <= 0 or time_to_expiry_yrs <= 0 or iv <= 0:
        return 0.5
    d1 = (log(spot / strike) + (rate + 0.5 * iv * iv) * time_to_expiry_yrs) / (iv * sqrt(time_to_expiry_yrs))
    return _norm_cdf(d1)


def bs_put_delta(spot: float, strike: float, time_to_expiry_yrs: float, rate: float, iv: float) -> float:
    """European put delta, equal to call delta minus one."""

    return bs_call_delta(spot, strike, time_to_expiry_yrs, rate, iv) - 1.0


def bs_price(
    spot: float,
    strike: float,
    time_to_expiry_yrs: float,
    rate: float,
    iv: float,
    put: bool = False,
) -> float:
    """Black-Scholes premium. Put price uses put-call parity."""

    if spot <= 0 or strike <= 0 or time_to_expiry_yrs <= 0 or iv <= 0:
        return 0.0
    sqrt_t = sqrt(time_to_expiry_yrs)
    d1 = (log(spot / strike) + (rate + 0.5 * iv * iv) * time_to_expiry_yrs) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t
    discount = exp(-rate * time_to_expiry_yrs)
    call = spot * _norm_cdf(d1) - strike * discount * _norm_cdf(d2)
    if not put:
        return max(call, 0.0)
    put_price = call - spot + strike * discount
    return max(put_price, 0.0)


def implied_vol(
    premium: float,
    spot: float,
    strike: float,
    time_to_expiry_yrs: float,
    rate: float,
    put: bool = False,
) -> float | None:
    """Newton implied volatility. Returns None when the premium is outside no-arb bounds."""

    if premium <= 0 or spot <= 0 or strike <= 0 or time_to_expiry_yrs <= 0:
        return None
    discount = exp(-rate * time_to_expiry_yrs)
    intrinsic = max(spot - strike * discount, 0.0) if not put else max(strike * discount - spot, 0.0)
    upper = spot if not put else strike * discount
    if premium < intrinsic - 1e-8 or premium > upper + 1e-6:
        return None
    iv = 0.3
    for _ in range(40):
        price = bs_price(spot, strike, time_to_expiry_yrs, rate, iv, put=put)
        sqrt_t = sqrt(time_to_expiry_yrs)
        d1 = (log(spot / strike) + (rate + 0.5 * iv * iv) * time_to_expiry_yrs) / (iv * sqrt_t)
        vega = spot * _norm_pdf(d1) * sqrt_t
        if vega < 1e-8:
            break
        iv = max(1e-4, min(5.0, iv - (price - premium) / vega))
    priced = bs_price(spot, strike, time_to_expiry_yrs, rate, iv, put=put)
    if abs(priced - premium) > max(0.05, 0.02 * premium):
        return None
    return float(iv)


def _first_number(row: pd.Series, *names: str) -> float | None:
    for name in names:
        if name in row.index and pd.notna(row[name]):
            value = float(row[name])
            if value == value:
                return value
    return None


def _is_put(row: pd.Series) -> bool:
    for name in ("option_type", "right", "cp"):
        if name in row.index and pd.notna(row[name]):
            token = str(row[name]).strip().upper()
            return token in {"PE", "P", "PUT", "PUTT"}
    return False


def _year_fraction(row: pd.Series) -> float | None:
    if "dte" in row.index and pd.notna(row["dte"]):
        return max(float(row["dte"]), 0.0) / 365.0
    if "time_to_expiry" in row.index and pd.notna(row["time_to_expiry"]):
        return float(row["time_to_expiry"])
    if "expiry" not in row.index or pd.isna(row["expiry"]) or "timestamp" not in row.index:
        return None
    expiry = pd.Timestamp(row["expiry"])
    stamp = pd.Timestamp(row["timestamp"])
    if expiry.tzinfo is None and stamp.tzinfo is not None:
        expiry = expiry.tz_localize(stamp.tzinfo)
    elif expiry.tzinfo is not None and stamp.tzinfo is not None:
        expiry = expiry.tz_convert(stamp.tzinfo)
    seconds = (expiry - stamp).total_seconds()
    if seconds <= 0:
        return None
    return seconds / (365.25 * 86400.0)


def resolve_observed_delta(
    row: pd.Series,
    instrument: InstrumentSpec,
    rate: float = 0.07,
) -> float:
    """Use the bar's delta, else Black-Scholes from spot, strike, expiry, and IV or premium."""

    if "delta" in row.index and pd.notna(row["delta"]):
        return float(row["delta"])
    if instrument.asset_type != "OPTION":
        return float(instrument.default_delta)

    spot = _first_number(row, "underlying_close", "spot")
    strike = _first_number(row, "strike")
    year_fraction = _year_fraction(row)
    if spot is None or strike is None or year_fraction is None or year_fraction <= 0:
        return float(instrument.default_delta)

    put = _is_put(row)
    iv = _first_number(row, "iv")
    if iv is None or iv <= 0:
        premium = _first_number(row, "close")
        if premium is None:
            return float(instrument.default_delta)
        solved = implied_vol(premium, spot, strike, year_fraction, rate, put=put)
        if solved is None:
            return float(instrument.default_delta)
        iv = solved
    if put:
        return bs_put_delta(spot, strike, year_fraction, rate, iv)
    return bs_call_delta(spot, strike, year_fraction, rate, iv)
