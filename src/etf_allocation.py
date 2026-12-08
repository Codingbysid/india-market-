"""Multi-asset Indian ETF allocation: dual momentum and risk parity (delivery costs)."""

from __future__ import annotations

import argparse
import base64
import io
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .audit_log import HashChainedAuditLog
from .broker_data import KiteDataAdapter, _normalize_ohlcv, _safe_symbol
from .data_scrub import scrub_nse_ohlcv
from .fetch_basket import resolve_kite_tokens
from .metrics import compute_performance_metrics

DEFAULT_CACHE_DIR = Path("data/cache_etf")
CASH_SYMBOL = "CASH_65"
CASH_YIELD = 0.065
TRADING_DAYS = 252.0

EQUITY_ETFS = ("NIFTYBEES", "JUNIORBEES", "MID150BEES")
GOLD_ETFS = ("GOLDBEES",)
DEBT_ETFS = ("LTGILTBEES",)
RISKY_DUAL = ("NIFTYBEES", "JUNIORBEES", "MID150BEES", "GOLDBEES")
# Real market sleeves only — never put zero-vol CASH_65 inside inverse-vol RP.
RISK_PARITY_ASSETS = ("NIFTYBEES", "GOLDBEES", "LTGILTBEES")
VOL_FLOOR = 0.04

# 2026 delivery-style ETF friction (rates as fractions).
# Equity ETF STT = 0.001% sell-side (rate 0.00001); gold/debt STT = 0.
EQUITY_STT_SELL = 0.00001
GOLD_DEBT_STT_SELL = 0.0
EXCHANGE_BUNDLE = 0.000035  # ~0.0035% exchange/SEBI/GST bundle approximation
STAMP_BUY = 0.00015  # 0.015%
SLIPPAGE_BPS = 5.0


@dataclass(frozen=True)
class EtfCostModel:
    equity_stt_sell: float = EQUITY_STT_SELL
    gold_debt_stt_sell: float = GOLD_DEBT_STT_SELL
    exchange_bundle: float = EXCHANGE_BUNDLE
    stamp_buy: float = STAMP_BUY
    slippage_bps: float = SLIPPAGE_BPS
    equity_symbols: tuple[str, ...] = EQUITY_ETFS
    gold_debt_symbols: tuple[str, ...] = GOLD_ETFS + DEBT_ETFS

    def stt_rate(self, symbol: str) -> float:
        key = symbol.strip().upper()
        if key == CASH_SYMBOL:
            return 0.0
        if key in self.equity_symbols:
            return self.equity_stt_sell
        if key in self.gold_debt_symbols:
            return self.gold_debt_stt_sell
        # Default to equity ETF treatment for unknown NSE equity ETFs.
        return self.equity_stt_sell

    def trade_cost(self, symbol: str, buy_notional: float, sell_notional: float) -> float:
        if symbol.strip().upper() == CASH_SYMBOL:
            return 0.0
        buy = max(0.0, float(buy_notional))
        sell = max(0.0, float(sell_notional))
        slip = (buy + sell) * (self.slippage_bps / 10_000.0)
        stt = sell * self.stt_rate(symbol)
        exchange = (buy + sell) * self.exchange_bundle
        stamp = buy * self.stamp_buy
        return float(slip + stt + exchange + stamp)


@dataclass(frozen=True)
class EtfAllocConfig:
    strategy: str = "risk_parity"
    top_k: int = 2
    rebalance: int = 21
    drift_buffer: float = 0.03
    mom_lookback: int = 126
    vol_lookback: int = 60
    vol_floor: float = VOL_FLOOR
    capital: float = 1_500_000.0
    cash_yield: float = CASH_YIELD
    costs: EtfCostModel = field(default_factory=EtfCostModel)

    def __post_init__(self) -> None:
        if self.strategy not in {"dual_mom", "risk_parity"}:
            raise ValueError("strategy must be dual_mom or risk_parity")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.rebalance < 1:
            raise ValueError("rebalance must be >= 1")
        if self.drift_buffer < 0:
            raise ValueError("drift_buffer must be >= 0")
        if self.vol_floor <= 0:
            raise ValueError("vol_floor must be positive")
        if self.capital <= 0:
            raise ValueError("capital must be positive")


def _try_kite() -> KiteDataAdapter | None:
    try:
        return KiteDataAdapter()
    except Exception:
        pass
    token_path = Path("/tmp/kite_access_token.json")
    if token_path.is_file():
        try:
            import json

            payload = json.loads(token_path.read_text())
            return KiteDataAdapter(
                api_key=str(payload.get("api_key") or ""),
                access_token=str(payload.get("access_token") or ""),
            )
        except Exception as exc:
            print(f"[INFO] Kite token file unusable ({exc}).")
            return None
    print("[INFO] Kite unavailable (no env credentials / token file).")
    return None


def _as_session_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Normalize daily bars to Asia/Kolkata session stamps at 09:15."""

    stamps = pd.DatetimeIndex(index)
    if stamps.tz is None:
        stamps = stamps.tz_localize("Asia/Kolkata")
    else:
        stamps = stamps.tz_convert("Asia/Kolkata")
    return stamps.normalize() + pd.Timedelta(hours=9, minutes=15)


def _daily_cash_series(index: pd.DatetimeIndex, yield_pa: float = CASH_YIELD) -> pd.Series:
    daily = (1.0 + yield_pa) ** (1.0 / TRADING_DAYS) - 1.0
    session = _as_session_index(index)
    levels = 1000.0 * np.cumprod(np.full(len(session), 1.0 + daily))
    return pd.Series(levels, index=session, name=CASH_SYMBOL)


def _fetch_yahoo_daily(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    import yfinance as yf

    ysym = f"{symbol.strip().upper()}.NS"
    raw = yf.download(
        ysym,
        start=start.strftime("%Y-%m-%d"),
        end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [str(c[0]).lower() for c in raw.columns]
    else:
        raw.columns = [str(c).lower() for c in raw.columns]
    frame = raw.reset_index()
    date_col = "date" if "date" in frame.columns else frame.columns[0]
    stamps = pd.to_datetime(frame[date_col], utc=True, errors="coerce")
    if getattr(stamps.dt, "tz", None) is None:
        stamps = stamps.dt.tz_localize("UTC")
    stamps = stamps.dt.tz_convert("Asia/Kolkata").dt.normalize() + pd.Timedelta(hours=9, minutes=15)
    out = pd.DataFrame(
        {
            "timestamp": stamps,
            "open": pd.to_numeric(frame.get("open"), errors="coerce"),
            "high": pd.to_numeric(frame.get("high"), errors="coerce"),
            "low": pd.to_numeric(frame.get("low"), errors="coerce"),
            "close": pd.to_numeric(frame.get("close"), errors="coerce"),
            "volume": pd.to_numeric(frame.get("volume"), errors="coerce").fillna(0.0),
        }
    )
    return out.dropna(subset=["timestamp", "open", "high", "low", "close"]).drop_duplicates("timestamp")


def _fetch_kite_daily(
    adapter: KiteDataAdapter,
    token: int,
    start: datetime,
    end: datetime,
    sleep_seconds: float = 0.35,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    cur = start
    chunk = timedelta(days=1800)
    while cur < end:
        nxt = min(cur + chunk, end)
        rows = adapter.kite.historical_data(
            instrument_token=token,
            from_date=cur,
            to_date=nxt,
            interval="day",
            continuous=False,
            oi=False,
        )
        if rows:
            frames.append(pd.DataFrame(rows))
        cur = nxt + timedelta(days=1)
        if sleep_seconds > 0 and cur < end:
            time.sleep(sleep_seconds)
    if not frames:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    frame = _normalize_ohlcv(pd.concat(frames, ignore_index=True))
    stamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    if getattr(stamps.dt, "tz", None) is None:
        stamps = stamps.dt.tz_localize("UTC")
    frame["timestamp"] = stamps.dt.tz_convert("Asia/Kolkata").dt.normalize() + pd.Timedelta(hours=9, minutes=15)
    return frame.dropna(subset=["timestamp"]).drop_duplicates("timestamp").sort_values("timestamp")


def fetch_etf_panel(
    symbols: list[str] | None = None,
    years: float = 7.0,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force: bool = False,
    sleep_seconds: float = 0.35,
) -> dict[str, str]:
    """Fetch/scrub daily ETF bars into ``data/cache_etf`` (Kite preferred, Yahoo fallback)."""

    wanted = [s.strip().upper() for s in (symbols or list(EQUITY_ETFS + GOLD_ETFS + DEBT_ETFS))]
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    end = datetime.now()
    start = end - timedelta(days=int(years * 365.25))
    client = _try_kite()
    token_map: dict[str, int] = {}
    if client is not None:
        token_map = resolve_kite_tokens(client, wanted)

    statuses: dict[str, str] = {}
    for sym in wanted:
        path = out_dir / f"{_safe_symbol(sym)}_1d.parquet"
        if path.is_file() and not force:
            print(f"[SKIP] {sym}: {path}")
            statuses[sym] = "skipped"
            continue
        try:
            raw = pd.DataFrame()
            source = "yahoo"
            if client is not None and sym in token_map:
                raw = _fetch_kite_daily(client, token_map[sym], start, end, sleep_seconds=sleep_seconds)
                source = "kite"
            if raw.empty:
                print(f"[WARN] {sym}: Kite empty/unavailable; trying Yahoo {sym}.NS")
                raw = _fetch_yahoo_daily(sym, start, end)
                source = "yahoo"
            if raw.empty:
                statuses[sym] = "empty"
                print(f"[WARN] {sym}: no bars")
                continue
            clean, report = scrub_nse_ohlcv(raw, allow_zero_volume_index=True, gap_return_threshold=0.15)
            clean.to_parquet(path, index=False)
            print(f"[OK] {sym}: {len(clean)} daily bars via {source} (q={report.quality_score:.2f})")
            statuses[sym] = f"ok:{source}"
        except Exception as exc:
            print(f"[ERR] {sym}: {exc}")
            statuses[sym] = f"error:{exc}"
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    return statuses


def load_etf_panel(
    symbols: list[str],
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    cash_yield: float = CASH_YIELD,
) -> dict[str, pd.DataFrame]:
    """Load cached ETF frames and synthesize ``CASH_65`` on the union calendar."""

    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        if sym == CASH_SYMBOL:
            continue
        path = Path(cache_dir) / f"{_safe_symbol(sym)}_1d.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing ETF cache {path}; run fetch first")
        frame = pd.read_parquet(path)
        stamps = pd.to_datetime(frame["timestamp"], errors="coerce")
        if getattr(stamps.dt, "tz", None) is None:
            stamps = stamps.dt.tz_localize("Asia/Kolkata")
        else:
            stamps = stamps.dt.tz_convert("Asia/Kolkata")
        frame = frame.copy()
        frame["timestamp"] = _as_session_index(stamps)
        frame = frame.dropna(subset=["timestamp"]).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        out[sym] = frame

    # Union of trading dates for cash accrual (session-aligned).
    all_dates = sorted({ts for df in out.values() for ts in df["timestamp"]})
    if not all_dates:
        raise ValueError("No ETF dates loaded")
    idx = _as_session_index(pd.DatetimeIndex(all_dates))
    cash_close = _daily_cash_series(idx, yield_pa=cash_yield)
    cash = pd.DataFrame(
        {
            "timestamp": cash_close.index,
            "open": cash_close.values,
            "high": cash_close.values,
            "low": cash_close.values,
            "close": cash_close.values,
            "volume": 0.0,
        }
    )
    out[CASH_SYMBOL] = cash
    return out


def _close_panel(panel: dict[str, pd.DataFrame], symbols: list[str]) -> pd.DataFrame:
    series = []
    for sym in symbols:
        s = panel[sym].set_index("timestamp")["close"].astype(float)
        s.index = _as_session_index(s.index)
        s = s[~s.index.duplicated(keep="last")]
        s.name = sym
        series.append(s)
    return pd.concat(series, axis=1, sort=True)


def _open_panel(panel: dict[str, pd.DataFrame], symbols: list[str]) -> pd.DataFrame:
    series = []
    for sym in symbols:
        s = panel[sym].set_index("timestamp")["open"].astype(float)
        s.index = _as_session_index(s.index)
        s = s[~s.index.duplicated(keep="last")]
        s.name = sym
        series.append(s)
    return pd.concat(series, axis=1, sort=True)


def compute_dual_mom_weights(
    closes: pd.DataFrame,
    cfg: EtfAllocConfig,
) -> pd.DataFrame:
    """Target weights on each date using strictly ``t-1`` momentum/vol (no lookahead)."""

    risky = [c for c in RISKY_DUAL if c in closes.columns]
    if CASH_SYMBOL not in closes.columns:
        raise ValueError("CASH_65 required in close panel")
    px = closes[risky + [CASH_SYMBOL]].astype(float)
    # Shifted inputs: signals at t use info through t-1.
    ret_126 = px[risky].pct_change(cfg.mom_lookback)
    cash_ret_126 = px[CASH_SYMBOL].pct_change(cfg.mom_lookback)
    log_ret = np.log(px[risky]).diff()
    vol_60 = log_ret.rolling(cfg.vol_lookback, min_periods=cfg.vol_lookback).std() * np.sqrt(TRADING_DAYS)

    ret_sig = ret_126.shift(1)
    cash_sig = cash_ret_126.shift(1)
    vol_sig = vol_60.shift(1)

    weights = pd.DataFrame(0.0, index=px.index, columns=list(px.columns))
    for ts in px.index:
        r = ret_sig.loc[ts]
        c = cash_sig.loc[ts]
        v = vol_sig.loc[ts]
        if not np.isfinite(c):
            weights.loc[ts, CASH_SYMBOL] = 1.0
            continue
        eligible = []
        for sym in risky:
            if not np.isfinite(r[sym]) or not np.isfinite(v[sym]) or v[sym] <= 0:
                continue
            if float(r[sym]) > float(c):
                eligible.append((sym, 1.0 / float(v[sym])))
        eligible.sort(key=lambda x: x[1], reverse=True)
        chosen = eligible[: cfg.top_k]
        if not chosen:
            weights.loc[ts, CASH_SYMBOL] = 1.0
            continue
        inv_sum = sum(w for _, w in chosen)
        risky_w = 0.0
        for sym, inv in chosen:
            w = inv / inv_sum
            weights.loc[ts, sym] = w
            risky_w += w
        # Unfilled slots (top_k not fully filled) go to cash.
        fill_frac = len(chosen) / float(cfg.top_k)
        # When fewer than top_k pass, scale chosen to fill_frac and rest cash.
        if fill_frac < 1.0:
            weights.loc[ts, [s for s, _ in chosen]] *= fill_frac
            weights.loc[ts, CASH_SYMBOL] = 1.0 - fill_frac
        else:
            weights.loc[ts, CASH_SYMBOL] = max(0.0, 1.0 - risky_w)
    return weights


def compute_risk_parity_weights(closes: pd.DataFrame, cfg: EtfAllocConfig) -> pd.DataFrame:
    """Inverse-vol weights over real ETFs only: ``1 / max(vol_60, vol_floor)`` (t-1)."""

    assets = [c for c in RISK_PARITY_ASSETS if c in closes.columns]
    if not assets:
        raise ValueError("No risk-parity assets available in close panel")
    px = closes[assets].astype(float)
    log_ret = np.log(px.replace(0, np.nan)).diff()
    vol = log_ret.rolling(cfg.vol_lookback, min_periods=cfg.vol_lookback).std() * np.sqrt(TRADING_DAYS)
    vol_sig = vol.shift(1)
    weights = pd.DataFrame(0.0, index=px.index, columns=assets)
    for ts in px.index:
        v = vol_sig.loc[ts]
        inv: dict[str, float] = {}
        for sym in assets:
            if not np.isfinite(v.get(sym, np.nan)):
                continue
            floored = max(float(v[sym]), float(cfg.vol_floor))
            inv[sym] = 1.0 / floored
        if not inv:
            # Equal-weight fallback until vols warm up.
            for sym in assets:
                weights.loc[ts, sym] = 1.0 / len(assets)
            continue
        total = sum(inv.values())
        for sym, w in inv.items():
            weights.loc[ts, sym] = w / total
    return weights


def _apply_drift_buffer(
    target: pd.Series,
    current: pd.Series,
    drift_buffer: float,
) -> pd.Series:
    """Only trade sleeves where |target - current| >= buffer; renormalize lightly."""

    out = current.copy().astype(float)
    for sym in target.index:
        t = float(target.get(sym, 0.0))
        c = float(current.get(sym, 0.0))
        if abs(t - c) >= drift_buffer:
            out[sym] = t
    s = float(out.sum())
    if s <= 0:
        n = max(len(out), 1)
        out[:] = 1.0 / n
        return out
    return out / s


def run_etf_backtest(
    panel: dict[str, pd.DataFrame],
    cfg: EtfAllocConfig | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    """Monthly (every ``rebalance`` days) ETF allocation with t-1 signals, open[t] fills."""

    cfg = cfg or EtfAllocConfig()
    logger: HashChainedAuditLog | None = None
    if audit_path is not None:
        logger = HashChainedAuditLog(audit_path)
        logger.append("PARAMETERS_LOCKED", {"strategy": "etf_allocation", "config": asdict(cfg)})
    return _run_etf_backtest_units(panel, cfg, logger=logger)


def _run_etf_backtest_units(
    panel: dict[str, pd.DataFrame],
    cfg: EtfAllocConfig,
    logger: HashChainedAuditLog | None = None,
) -> dict:
    if cfg.strategy == "dual_mom":
        # Dual-mom may park unfilled / failed-momentum slots in CASH_65.
        symbols = [s for s in list(RISKY_DUAL) + [CASH_SYMBOL] if s in panel]
        # Weight signals need CASH_65 in the close panel.
        signal_symbols = symbols
    else:
        symbols = [s for s in RISK_PARITY_ASSETS if s in panel]
        signal_symbols = symbols

    # Ensure NIFTYBEES present for aligned B&H even if not in RP set (it is).
    panel_symbols = sorted(set(signal_symbols) | {"NIFTYBEES"} | ({CASH_SYMBOL} if cfg.strategy == "dual_mom" else set()))
    closes_all = _close_panel(panel, [s for s in panel_symbols if s in panel])
    opens_all = _open_panel(panel, [s for s in panel_symbols if s in panel])
    aligned_idx = closes_all.dropna(how="all").index
    # Forward-fill per symbol so a single missing session (holiday mismatch) does not
    # zero-out that sleeve's MTM and create a fake one-day drawdown spike.
    closes_all = closes_all.reindex(aligned_idx).ffill()
    opens_all = opens_all.reindex(aligned_idx).ffill()
    closes = closes_all[symbols]
    opens = opens_all[symbols]

    target_w = (
        compute_dual_mom_weights(closes_all[[c for c in closes_all.columns if c in RISKY_DUAL or c == CASH_SYMBOL]], cfg)
        if cfg.strategy == "dual_mom"
        else compute_risk_parity_weights(closes, cfg)
    ).reindex(aligned_idx).fillna(0.0)

    equity = float(cfg.capital)
    holdings = pd.Series(0.0, index=symbols)
    current_w = pd.Series(0.0, index=symbols)
    fees_total = 0.0
    turnover_notional = 0.0
    equity_rows: list[dict] = []
    rebalance_rows: list[dict] = []
    days_since = cfg.rebalance  # force invest on first post-warmup day
    warmup = max(cfg.mom_lookback, cfg.vol_lookback) + 2
    active = False

    def _port_value(px_row: pd.Series, holds: pd.Series) -> float:
        total = 0.0
        for sym in symbols:
            px = float(px_row.get(sym, np.nan))
            if np.isfinite(px) and px > 0:
                total += float(holds.get(sym, 0.0)) * px
        return total

    def _rebalance(ts, open_px: pd.Series) -> None:
        nonlocal holdings, current_w, equity, fees_total, turnover_notional, days_since
        raw_target = target_w.loc[ts].reindex(symbols).fillna(0.0)
        for sym in symbols:
            if sym != CASH_SYMBOL and (not np.isfinite(open_px.get(sym, np.nan)) or float(open_px[sym]) <= 0):
                raw_target[sym] = 0.0
        if float(raw_target.sum()) <= 0:
            if CASH_SYMBOL in symbols:
                raw_target[CASH_SYMBOL] = 1.0
            else:
                raw_target[:] = 1.0 / max(len(symbols), 1)
        else:
            raw_target = raw_target / float(raw_target.sum())
        desired = _apply_drift_buffer(raw_target, current_w.reindex(symbols).fillna(0.0), cfg.drift_buffer)

        port_val = _port_value(open_px, holdings)
        if port_val <= 0:
            port_val = equity

        day_fees = 0.0
        day_turn = 0.0
        new_holdings = holdings.copy()
        for sym in symbols:
            if sym == CASH_SYMBOL:
                continue
            px = float(open_px.get(sym, np.nan))
            if not np.isfinite(px) or px <= 0:
                continue
            tgt_val = float(desired.get(sym, 0.0)) * port_val
            cur_val = float(holdings.get(sym, 0.0)) * px
            delta_val = tgt_val - cur_val
            if abs(delta_val) < 1.0:
                new_holdings[sym] = tgt_val / px
                continue
            fee = cfg.costs.trade_cost(sym, max(delta_val, 0.0), max(-delta_val, 0.0))
            day_fees += fee
            day_turn += abs(delta_val)
            new_holdings[sym] = tgt_val / px

        etf_val = 0.0
        for sym in symbols:
            if sym == CASH_SYMBOL:
                continue
            px = float(open_px.get(sym, np.nan))
            if np.isfinite(px) and px > 0:
                etf_val += float(new_holdings.get(sym, 0.0)) * px

        if CASH_SYMBOL in symbols:
            cash_px = float(open_px.get(CASH_SYMBOL, np.nan))
            cash_val = max(0.0, port_val - etf_val - day_fees)
            new_holdings[CASH_SYMBOL] = cash_val / cash_px if np.isfinite(cash_px) and cash_px > 0 else 0.0
            equity = etf_val + cash_val
        else:
            # No cash sleeve: pay fees by scaling ETF notionals down pro-rata.
            if etf_val > day_fees > 0:
                scale = (etf_val - day_fees) / etf_val
                for sym in symbols:
                    new_holdings[sym] = float(new_holdings.get(sym, 0.0)) * scale
                etf_val -= day_fees
            equity = etf_val

        holdings = new_holdings
        fees_total += day_fees
        turnover_notional += day_turn
        if equity > 0:
            for sym in symbols:
                px = float(open_px.get(sym, np.nan))
                current_w[sym] = (
                    (float(holdings.get(sym, 0.0)) * px / equity) if np.isfinite(px) and px > 0 else 0.0
                )
        row = {"timestamp": ts, "equity": equity, "fees": day_fees, "turnover": day_turn}
        row.update({f"w_{s}": float(current_w.get(s, 0.0)) for s in symbols})
        rebalance_rows.append(row)
        if logger is not None:
            logger.append("REBALANCE", row)
        days_since = 0

    for i, ts in enumerate(aligned_idx):
        open_px = opens.loc[ts]
        close_px = closes.loc[ts]

        if i < warmup:
            # Warm-up only: compute signals offline; do not mark portfolio equity yet.
            continue

        if not active:
            # First post-warmup session: deploy full capital into target weights.
            equity = float(cfg.capital)
            holdings[:] = 0.0
            current_w[:] = 0.0
            days_since = cfg.rebalance
            active = True

        if days_since >= cfg.rebalance:
            _rebalance(ts, open_px)
        else:
            days_since += 1

        equity = _port_value(close_px, holdings)
        equity_rows.append({"timestamp": ts, "equity": equity, "fees": fees_total})

    if not equity_rows:
        raise ValueError("No post-warmup equity rows; need longer history")

    eq_df = pd.DataFrame(equity_rows)
    equity_curve = eq_df["equity"].astype(float)
    stamps = pd.to_datetime(eq_df["timestamp"])
    start_ts = stamps.iloc[0]

    # Aligned B&H: buy NIFTYBEES on the exact first active post-warmup day.
    bh_curve = _buy_hold_benchmark(
        closes_all.loc[closes_all.index >= start_ts],
        "NIFTYBEES",
        cfg.capital,
        cfg.costs,
        start_ts=start_ts,
        opens=opens_all.loc[opens_all.index >= start_ts],
    )

    metrics = compute_performance_metrics(
        equity_curve,
        stamps,
        trade_pnls=[],
        initial_capital=cfg.capital,
        periods_per_year=TRADING_DAYS,
        risk_free_rate=cfg.cash_yield,
    )
    years = max((stamps.iloc[-1] - stamps.iloc[0]).total_seconds() / (365.25 * 86400.0), 1e-9)
    ann_turnover = (turnover_notional / cfg.capital) / years if years > 0 else 0.0
    fees_pct_yr = ((fees_total / cfg.capital) / years) * 100.0 if years > 0 else 0.0
    metrics["ann_turnover"] = round(float(ann_turnover), 4)
    metrics["total_fees_inr"] = round(float(fees_total), 2)
    metrics["fees_pct_per_year"] = round(float(fees_pct_yr), 4)
    metrics["n_rebalances"] = float(len(rebalance_rows))
    metrics["start_ts"] = str(start_ts)

    bh_metrics = compute_performance_metrics(
        bh_curve["equity"],
        bh_curve["timestamp"],
        [],
        cfg.capital,
        periods_per_year=TRADING_DAYS,
        risk_free_rate=cfg.cash_yield,
    )

    gate = _etf_gate(metrics, bh_metrics)
    result = {
        "config": asdict(cfg),
        "metrics": metrics,
        "benchmark_metrics": bh_metrics,
        "equity_curve": pd.Series(equity_curve.values, index=stamps),
        "benchmark_curve": pd.Series(bh_curve["equity"].values, index=pd.to_datetime(bh_curve["timestamp"])),
        "rebalances": pd.DataFrame(rebalance_rows),
        "target_weights": target_w,
        "gate": gate,
        "start_ts": start_ts,
    }
    if logger is not None:
        logger.append("BACKTEST_COMPLETE", {"metrics": metrics, "gate": gate})
    return result


def _buy_hold_benchmark(
    closes: pd.DataFrame,
    symbol: str,
    capital: float,
    costs: EtfCostModel,
    start_ts: pd.Timestamp | None = None,
    opens: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if symbol not in closes.columns:
        raise ValueError(f"{symbol} missing for benchmark")
    px = closes[symbol].dropna()
    if start_ts is not None:
        px = px.loc[px.index >= start_ts]
    if px.empty:
        raise ValueError("empty benchmark series")
    if opens is not None and symbol in opens.columns and start_ts in opens.index:
        entry = float(opens.loc[start_ts, symbol])
    else:
        entry = float(px.iloc[0])
    if not np.isfinite(entry) or entry <= 0:
        entry = float(px.iloc[0])
    buy_cost = costs.trade_cost(symbol, capital, 0.0)
    shares = (capital - buy_cost) / entry
    equity = shares * px.astype(float)
    return pd.DataFrame({"timestamp": px.index, "equity": equity.values})


def _etf_gate(metrics: dict, bh_metrics: dict) -> dict:
    sharpe = float(metrics.get("sharpe_ratio", 0.0))
    max_dd = float(metrics.get("max_drawdown_pct", 100.0))
    ann_to = float(metrics.get("ann_turnover", 99.0))
    fees_yr = float(metrics.get("fees_pct_per_year", 99.0))
    passed = sharpe > 1.35 and max_dd < 12.0 and ann_to < 3.0 and fees_yr < 0.25
    return {
        "passed": passed,
        "sharpe_ok": sharpe > 1.35,
        "max_dd_ok": max_dd < 12.0,
        "turnover_ok": ann_to < 3.0,
        "fees_ok": fees_yr < 0.25,
        "benchmark_sharpe": float(bh_metrics.get("sharpe_ratio", 0.0)),
        "benchmark_max_dd_pct": float(bh_metrics.get("max_drawdown_pct", 0.0)),
        "thresholds": {"sharpe": 1.35, "max_dd_pct": 12.0, "ann_turnover": 3.0, "fees_pct_per_year": 0.25},
    }


def generate_etf_report(result: dict, output_html: str | Path, title: str = "ETF Allocation") -> Path:
    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eq = result["equity_curve"]
    bh = result["benchmark_curve"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    if len(eq):
        axes[0].plot(eq.index, eq.values, label="Strategy")
        peak = eq.cummax()
        dd = (eq / peak.replace(0, np.nan) - 1.0) * 100.0
        axes[1].fill_between(eq.index, dd.fillna(0.0), 0.0, alpha=0.4, label="Strategy DD")
    if len(bh):
        axes[0].plot(bh.index, bh.values, label="NIFTYBEES B&H")
    axes[0].legend()
    axes[0].set_title(title)
    axes[0].set_ylabel("Equity (INR)")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].legend()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(out_path.with_name(out_path.stem + "_equity.png"), dpi=130, bbox_inches="tight")
    fig.savefig(buf, dpi=130, bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    gate = result["gate"]
    kpi = pd.DataFrame({"Strategy": result["metrics"], "NIFTYBEES_BH": result["benchmark_metrics"]})
    start = result.get("start_ts", "")
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>{title}</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,sans-serif;margin:28px;color:#1f2937}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{border:1px solid #d1d5db;padding:6px 10px;text-align:right}}
th{{background:#f3f4f6}} img{{max-width:100%}}
.gate-pass{{color:#065f46;font-weight:600}}.gate-fail{{color:#991b1b;font-weight:600}}
</style></head><body>
<h1>{title}</h1>
<p>Audited zero-lookahead monthly ETF allocation vs aligned NIFTYBEES buy &amp; hold
(both start post-warmup: <code>{start}</code>).
Sharpe is <b>excess-return</b> over 6.5% p.a. cash. Equity ETF STT 0.001% sell-side (rate 1e-5);
gold/debt 0%. Risk parity uses NIFTYBEES+GOLDBEES+LTGILTBEES with vol floor 4% (no zero-vol cash in 1/vol).</p>
<h2>Gate: <span class="{'gate-pass' if gate.get('passed') else 'gate-fail'}">{'PASS' if gate.get('passed') else 'FAIL'}</span></h2>
<pre>{gate}</pre>
<h2>Metrics (Excess Sharpe)</h2>{kpi.to_html()}
<h2>Equity</h2><img src="data:image/png;base64,{b64}"/>
</body></html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Indian multi-asset ETF allocation backtest")
    parser.add_argument("--strategy", choices=("dual_mom", "risk_parity"), default="risk_parity")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--rebalance", type=int, default=21)
    parser.add_argument("--drift-buffer", type=float, default=0.03)
    parser.add_argument("--years", type=float, default=7.0)
    parser.add_argument("--capital", type=float, default=1_500_000.0)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--fetch", action="store_true", help="Fetch/refresh ETF daily cache before run")
    parser.add_argument("--force-fetch", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--audit", type=Path, default=None)
    args = parser.parse_args(argv)

    symbols = list(EQUITY_ETFS + GOLD_ETFS + DEBT_ETFS)
    need_fetch = args.fetch or args.force_fetch or any(
        not (args.cache_dir / f"{_safe_symbol(s)}_1d.parquet").is_file() for s in symbols
    )
    if need_fetch:
        fetch_etf_panel(symbols=symbols, years=args.years, cache_dir=args.cache_dir, force=args.force_fetch)

    panel = load_etf_panel(symbols + [CASH_SYMBOL], cache_dir=args.cache_dir)
    cfg = EtfAllocConfig(
        strategy=args.strategy,
        top_k=args.top_k,
        rebalance=args.rebalance,
        drift_buffer=args.drift_buffer,
        capital=args.capital,
    )
    audit = args.audit or Path("logs") / f"etf_{args.strategy}_audit.jsonl"
    result = run_etf_backtest(panel, cfg=cfg, audit_path=audit)
    m, g, b = result["metrics"], result["gate"], result["benchmark_metrics"]
    print(
        f"ETF {args.strategy} | start={m.get('start_ts')} CAGR={m['cagr_pct']:.2f}% "
        f"ExcessSharpe={m['sharpe_ratio']:.2f} MaxDD={m['max_drawdown_pct']:.2f}% "
        f"AnnTO={m['ann_turnover']:.2f}x Fees/yr={m['fees_pct_per_year']:.3f}% | "
        f"BH ExcessSharpe={b['sharpe_ratio']:.2f} BH MaxDD={b['max_drawdown_pct']:.2f}% | "
        f"GATE={'PASS' if g['passed'] else 'FAIL'}"
    )
    if args.report is not None:
        path = generate_etf_report(result, args.report, title=f"ETF {args.strategy}")
        print(f"Report -> {path}")
    return result


if __name__ == "__main__":
    main()
