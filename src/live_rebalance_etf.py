"""Monthly Zerodha/Kite rebalance for ``etf_risk_parity`` (dry-run by default)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from math import floor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .broker_data import KiteDataAdapter
from .etf_allocation import (
    RISK_PARITY_ASSETS,
    TRADING_DAYS,
    VOL_FLOOR,
    _fetch_kite_daily,
    _try_kite,
)
from .fetch_basket import resolve_kite_tokens

DEFAULT_SYMBOLS = tuple(RISK_PARITY_ASSETS)
DEFAULT_LOG = Path("logs") / "rebalance_history.jsonl"
IST = "Asia/Kolkata"


@dataclass(frozen=True)
class RebalanceConfig:
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS
    lookback_calendar_days: int = 150
    vol_lookback: int = 60
    vol_floor: float = VOL_FLOOR
    drift_buffer: float = 0.03
    max_spread_pct: float = 0.5  # percent points, e.g. 0.5 => 0.5%
    limit_cushion: float = 0.002  # 20 bps beyond bid/ask
    max_capital: float | None = None
    product: str = "CNC"
    exchange: str = "NSE"
    variety: str = "regular"
    dry_run: bool = True
    execute: bool = False
    yes: bool = False
    log_path: Path = field(default_factory=lambda: DEFAULT_LOG)


@dataclass
class LegPlan:
    symbol: str
    vol60: float
    current_weight: float
    target_weight: float
    current_qty: int
    target_qty: int
    delta_qty: int
    action: str  # HOLD / BUY / SELL
    ltp: float
    bid: float
    ask: float
    spread_pct: float
    est_value: float
    limit_price: float | None = None


class SpreadAbortError(RuntimeError):
    """Raised when a live leg's bid-ask spread exceeds the hard guard."""


def _completed_daily_end(now: datetime | None = None) -> datetime:
    """Last completed IST cash session date (never today's forming bar)."""

    now = now or datetime.now(tz=timezone.utc)
    ist = pd.Timestamp(now).tz_convert(IST)
    # Before/at open, yesterday is last complete; after open, still use yesterday
    # until the exchange daily bar is finalized post-close. Safest: always T-1.
    end_day = (ist.normalize() - pd.Timedelta(days=1)).to_pydatetime()
    return end_day.replace(tzinfo=None)


def fetch_completed_etf_closes(
    adapter: KiteDataAdapter,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    lookback_calendar_days: int = 90,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Daily closes through T-1 for risk-parity assets."""

    end = _completed_daily_end(now)
    start = end - timedelta(days=int(lookback_calendar_days))
    token_map = resolve_kite_tokens(adapter, list(symbols))
    cols: dict[str, pd.Series] = {}
    for sym in symbols:
        if sym not in token_map:
            raise RuntimeError(f"No Kite token for {sym}")
        frame = _fetch_kite_daily(adapter, token_map[sym], start, end, sleep_seconds=0.0)
        if frame.empty:
            raise RuntimeError(f"No daily bars for {sym}")
        s = frame.set_index("timestamp")["close"].astype(float).sort_index()
        # Drop any accidental same-day print at/after end boundary.
        end_ts = pd.Timestamp(end, tz=IST) + pd.Timedelta(hours=15, minutes=30)
        s = s[s.index <= end_ts]
        cols[sym] = s
    closes = pd.DataFrame(cols).sort_index().ffill().dropna(how="any")
    if len(closes) < 61:
        raise RuntimeError(f"Need ≥61 completed bars for vol_60; got {len(closes)}")
    return closes


def compute_inverse_vol_weights(
    closes: pd.DataFrame,
    vol_lookback: int = 60,
    vol_floor: float = VOL_FLOOR,
) -> tuple[pd.Series, pd.Series]:
    """Latest inverse-vol weights from completed bars through T-1.

    ``closes`` must already exclude today's forming bar, so the last rolling
    ``vol_60`` observation is the causal signal for the live rebalance day.
    """

    px = closes.astype(float)
    log_ret = np.log(px.replace(0, np.nan)).diff()
    vol = log_ret.rolling(vol_lookback, min_periods=vol_lookback).std() * np.sqrt(TRADING_DAYS)
    ready = vol.dropna(how="any")
    if ready.empty:
        raise RuntimeError("vol_60 not warm; fetch more completed history")
    v = ready.iloc[-1].astype(float)
    inv = {sym: 1.0 / max(float(v[sym]), float(vol_floor)) for sym in px.columns}
    total = sum(inv.values())
    weights = pd.Series({sym: inv[sym] / total for sym in px.columns}, dtype=float)
    return weights, v


def _qty_map_from_kite(kite: Any, symbols: tuple[str, ...]) -> dict[str, int]:
    """CNC sleeve qty from holdings; add open day positions if not already held."""

    wanted = {s.upper() for s in symbols}
    qty = {s: 0 for s in symbols}
    holdings = kite.holdings() or []
    held = set()
    for row in holdings:
        sym = str(row.get("tradingsymbol", "")).upper()
        if sym in wanted:
            qty[sym] = int(row.get("quantity", 0) or 0)
            held.add(sym)

    positions = kite.positions() or {}
    for row in positions.get("day", []) or []:
        sym = str(row.get("tradingsymbol", "")).upper()
        if sym in wanted and sym not in held:
            qty[sym] = int(row.get("quantity", 0) or 0)
    for row in positions.get("net", []) or []:
        sym = str(row.get("tradingsymbol", "")).upper()
        if sym in wanted and sym not in held:
            qty[sym] = max(qty.get(sym, 0), int(row.get("quantity", 0) or 0))
    return {s: int(qty.get(s, 0)) for s in symbols}


def _deployable_cash(kite: Any, max_capital: float | None) -> float:
    margins = kite.margins("equity") or {}
    available = (margins.get("available") or {}).get("live_balance")
    if available is None:
        available = (margins.get("available") or {}).get("cash", 0.0)
    cash = float(available or 0.0)
    if max_capital is not None:
        return float(min(cash, max_capital))
    return cash


def _quotes(kite: Any, symbols: tuple[str, ...]) -> dict[str, dict[str, float]]:
    keys = [f"NSE:{s}" for s in symbols]
    ltp_map = kite.ltp(keys) or {}
    quote_map = kite.quote(keys) or {}
    out: dict[str, dict[str, float]] = {}
    for sym in symbols:
        key = f"NSE:{sym}"
        ltp = float((ltp_map.get(key) or {}).get("last_price") or 0.0)
        q = quote_map.get(key) or {}
        depth = q.get("depth") or {}
        buy = (depth.get("buy") or [{}])[0]
        sell = (depth.get("sell") or [{}])[0]
        bid = float(buy.get("price") or q.get("lower_circuit_limit") or ltp or 0.0)
        ask = float(sell.get("price") or q.get("upper_circuit_limit") or ltp or 0.0)
        # Fallbacks if depth empty.
        if bid <= 0:
            bid = float(q.get("last_price") or ltp or 0.0)
        if ask <= 0:
            ask = float(q.get("last_price") or ltp or 0.0)
        if ltp <= 0:
            ltp = (bid + ask) / 2.0 if bid > 0 and ask > 0 else 0.0
        spread_pct = ((ask - bid) / ltp * 100.0) if ltp > 0 else float("inf")
        out[sym] = {"ltp": ltp, "bid": bid, "ask": ask, "spread_pct": float(spread_pct)}
    return out


def build_rebalance_plan(
    target_weights: pd.Series,
    vols: pd.Series,
    qty: dict[str, int],
    quotes: dict[str, dict[str, float]],
    deployable_cash: float,
    cfg: RebalanceConfig,
) -> tuple[list[LegPlan], float]:
    symbols = tuple(target_weights.index.astype(str))
    holdings_value = 0.0
    for sym in symbols:
        holdings_value += float(qty.get(sym, 0)) * float(quotes[sym]["ltp"])
    # When --max-capital caps the sleeve, include invested value but cap total sleeve.
    total_sleeve = holdings_value + float(deployable_cash)
    if cfg.max_capital is not None:
        # Sleeve equity = min(holdings+cash_cap, max_capital) but never below holdings.
        total_sleeve = min(max(holdings_value, float(cfg.max_capital)), holdings_value + float(deployable_cash))
        if holdings_value <= float(cfg.max_capital):
            total_sleeve = holdings_value + min(float(deployable_cash), float(cfg.max_capital) - holdings_value)
        else:
            total_sleeve = holdings_value  # already above cap; only allow sells

    current_w = {}
    for sym in symbols:
        ltp = float(quotes[sym]["ltp"])
        current_w[sym] = (float(qty.get(sym, 0)) * ltp / total_sleeve) if total_sleeve > 0 and ltp > 0 else 0.0

    legs: list[LegPlan] = []
    for sym in symbols:
        ltp = float(quotes[sym]["ltp"])
        bid = float(quotes[sym]["bid"])
        ask = float(quotes[sym]["ask"])
        spread = float(quotes[sym]["spread_pct"])
        tw = float(target_weights.get(sym, 0.0))
        cw = float(current_w.get(sym, 0.0))
        cur_q = int(qty.get(sym, 0))
        if abs(tw - cw) < float(cfg.drift_buffer):
            target_q = cur_q
            delta = 0
            action = "HOLD"
            limit = None
        else:
            target_q = int(floor((total_sleeve * tw) / ltp)) if ltp > 0 else cur_q
            delta = int(target_q - cur_q)
            if delta > 0:
                action = "BUY"
                limit = round(ask * (1.0 + cfg.limit_cushion), 2) if ask > 0 else None
            elif delta < 0:
                action = "SELL"
                limit = round(bid * (1.0 - cfg.limit_cushion), 2) if bid > 0 else None
            else:
                action = "HOLD"
                limit = None
        legs.append(
            LegPlan(
                symbol=sym,
                vol60=float(vols.get(sym, float("nan"))),
                current_weight=cw,
                target_weight=tw,
                current_qty=cur_q,
                target_qty=target_q,
                delta_qty=delta,
                action=action,
                ltp=ltp,
                bid=bid,
                ask=ask,
                spread_pct=spread,
                est_value=abs(delta) * ltp,
                limit_price=limit,
            )
        )

    # SELL first, then BUY; HOLDs last.
    order = {"SELL": 0, "BUY": 1, "HOLD": 2}
    legs.sort(key=lambda x: (order.get(x.action, 9), x.symbol))
    return legs, float(total_sleeve)


def plan_to_frame(legs: list[LegPlan]) -> pd.DataFrame:
    rows = []
    for leg in legs:
        rows.append(
            {
                "Symbol": leg.symbol,
                "Vol60": round(leg.vol60, 4),
                "Current Wt": round(leg.current_weight, 4),
                "Target Wt": round(leg.target_weight, 4),
                "Current Qty": leg.current_qty,
                "Target Qty": leg.target_qty,
                "Action": leg.action,
                "Delta Qty": leg.delta_qty,
                "Est. Value (INR)": round(leg.est_value, 2),
                "Bid/Ask Spread %": round(leg.spread_pct, 4),
                "Limit": leg.limit_price,
            }
        )
    return pd.DataFrame(rows)


def assert_spread_guards(legs: list[LegPlan], max_spread_pct: float) -> None:
    offenders = [
        leg
        for leg in legs
        if leg.action in {"BUY", "SELL"} and leg.spread_pct > float(max_spread_pct)
    ]
    if offenders:
        detail = ", ".join(f"{o.symbol}={o.spread_pct:.3f}%" for o in offenders)
        raise SpreadAbortError(
            f"Abort: bid-ask spread exceeds {max_spread_pct}% hard guard ({detail}). "
            "No orders placed."
        )


def place_limit_orders(
    kite: Any,
    legs: list[LegPlan],
    cfg: RebalanceConfig,
) -> list[dict[str, Any]]:
    assert_spread_guards(legs, cfg.max_spread_pct)
    placed: list[dict[str, Any]] = []
    for leg in legs:
        if leg.action not in {"BUY", "SELL"} or leg.delta_qty == 0:
            continue
        if leg.limit_price is None or leg.limit_price <= 0:
            raise RuntimeError(f"Missing limit price for {leg.symbol}")
        txn = "BUY" if leg.action == "BUY" else "SELL"
        txn = getattr(kite, f"TRANSACTION_TYPE_{txn}", txn)
        order_id = kite.place_order(
            variety=getattr(kite, "VARIETY_REGULAR", cfg.variety),
            exchange=getattr(kite, "EXCHANGE_NSE", cfg.exchange),
            tradingsymbol=leg.symbol,
            transaction_type=txn,
            quantity=abs(int(leg.delta_qty)),
            product=getattr(kite, "PRODUCT_CNC", cfg.product),
            order_type=getattr(kite, "ORDER_TYPE_LIMIT", "LIMIT"),
            price=float(leg.limit_price),
        )
        placed.append(
            {
                "symbol": leg.symbol,
                "action": leg.action,
                "quantity": abs(int(leg.delta_qty)),
                "price": float(leg.limit_price),
                "order_id": order_id,
            }
        )
    return placed


def append_rebalance_log(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, default=str) + "\n")


def confirm_execute(yes: bool) -> bool:
    if yes:
        return True
    try:
        typed = input('TYPE CONFIRM TO PLACE ORDERS: ').strip()
    except EOFError:
        return False
    return typed == "CONFIRM"


def run_rebalance(
    cfg: RebalanceConfig,
    adapter: KiteDataAdapter | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    if cfg.execute and cfg.dry_run:
        # Explicit execute wins only when dry-run disabled.
        pass
    dry = bool(cfg.dry_run) and not bool(cfg.execute)
    if not cfg.execute:
        dry = True

    adapter = adapter or _try_kite()
    if adapter is None:
        raise RuntimeError("Kite session unavailable. Set KITE_API_KEY / KITE_ACCESS_TOKEN.")

    closes = fetch_completed_etf_closes(
        adapter,
        symbols=cfg.symbols,
        lookback_calendar_days=cfg.lookback_calendar_days,
        now=now,
    )
    target_w, vols = compute_inverse_vol_weights(
        closes, vol_lookback=cfg.vol_lookback, vol_floor=cfg.vol_floor
    )
    kite = adapter.kite
    qty = _qty_map_from_kite(kite, cfg.symbols)
    cash = _deployable_cash(kite, cfg.max_capital)
    quotes = _quotes(kite, cfg.symbols)
    legs, sleeve = build_rebalance_plan(target_w, vols, qty, quotes, cash, cfg)
    table = plan_to_frame(legs)
    print(f"Sleeve value≈₹{sleeve:,.2f} | deployable_cash≈₹{cash:,.2f} | mode={'DRY-RUN' if dry else 'EXECUTE'}")
    print(table.to_string(index=False))

    result: dict[str, Any] = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "dry_run": dry,
        "sleeve_value": sleeve,
        "deployable_cash": cash,
        "target_weights": target_w.to_dict(),
        "vols": vols.to_dict(),
        "legs": [asdict(x) for x in legs],
        "orders": [],
    }

    if dry:
        append_rebalance_log(Path(cfg.log_path), result)
        return result

    assert_spread_guards(legs, cfg.max_spread_pct)
    if not confirm_execute(cfg.yes):
        result["aborted"] = "confirmation_failed"
        append_rebalance_log(Path(cfg.log_path), result)
        print("Aborted: confirmation not received.")
        return result

    orders = place_limit_orders(kite, legs, cfg)
    result["orders"] = orders
    append_rebalance_log(Path(cfg.log_path), result)
    print(f"Placed {len(orders)} limit order(s).")
    return result


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Monthly etf_risk_parity Kite rebalance (dry-run default)")
    parser.add_argument("--max-capital", type=float, default=None)
    parser.add_argument("--drift-buffer", type=float, default=0.03)
    parser.add_argument("--max-spread-pct", type=float, default=0.5)
    parser.add_argument("--vol-floor", type=float, default=VOL_FLOOR)
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--execute", action="store_true", help="Place live CNC LIMIT orders")
    parser.add_argument("--yes", action="store_true", help="Skip interactive CONFIRM (cron only)")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = parser.parse_args(argv)

    cfg = RebalanceConfig(
        max_capital=args.max_capital,
        drift_buffer=args.drift_buffer,
        max_spread_pct=args.max_spread_pct,
        vol_floor=args.vol_floor,
        dry_run=not bool(args.execute),
        execute=bool(args.execute),
        yes=bool(args.yes),
        log_path=args.log,
    )
    return run_rebalance(cfg)


if __name__ == "__main__":
    main()
