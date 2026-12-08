"""Tests for the multi-symbol portfolio walk-forward runner and report."""

from __future__ import annotations

import pandas as pd
import pytest

from src.backtest import make_synthetic_nse_15m
from src.diagnostics import generate_portfolio_report
from src.portfolio import (
    align_and_combine_equities,
    apply_daily_loss_kill_switch,
    main as portfolio_main,
    run_portfolio_walk_forward,
)


def test_align_and_combine_equities_handles_misaligned_timestamps() -> None:
    t1 = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-04-15 09:15", tz="Asia/Kolkata"),
            pd.Timestamp("2024-04-15 10:15", tz="Asia/Kolkata"),
            pd.Timestamp("2024-04-15 11:15", tz="Asia/Kolkata"),
        ]
    )
    t2 = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-04-15 09:15", tz="Asia/Kolkata"),
            pd.Timestamp("2024-04-15 12:15", tz="Asia/Kolkata"),
        ]
    )
    s1 = pd.Series([250_000.0, 250_100.0, 250_250.0], index=t1)
    s2 = pd.Series([250_000.0, 249_950.0], index=t2)

    combined = align_and_combine_equities({"SYM1": s1, "SYM2": s2}, initial_capital=500_000.0)
    assert len(combined) == 4
    assert combined.iloc[0] == pytest.approx(500_000.0)
    assert combined.iloc[1] == pytest.approx(500_100.0)
    assert combined.iloc[2] == pytest.approx(500_250.0)
    # At 12:15 SYM1 forward-fills +250, SYM2 has -50 -> 500,200.
    assert combined.iloc[3] == pytest.approx(500_200.0)


def test_apply_daily_loss_kill_switch_clamps_losses() -> None:
    stamps = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-04-15 09:15", tz="Asia/Kolkata"),
            pd.Timestamp("2024-04-15 10:15", tz="Asia/Kolkata"),
            pd.Timestamp("2024-04-15 11:15", tz="Asia/Kolkata"),
            pd.Timestamp("2024-04-16 09:15", tz="Asia/Kolkata"),
        ]
    )
    equity = pd.Series([100_000.0, 97_000.0, 95_000.0, 96_000.0], index=stamps)
    clamped, triggers = apply_daily_loss_kill_switch(equity, max_daily_loss_inr=2_000.0)
    assert triggers == 1
    assert clamped.iloc[0] == pytest.approx(100_000.0)
    assert clamped.iloc[1] == pytest.approx(98_000.0)
    assert clamped.iloc[2] == pytest.approx(98_000.0)
    # Next day recovers +1000 from raw 95k -> 96k => 98k + 1k = 99k.
    assert clamped.iloc[3] == pytest.approx(99_000.0)


def test_run_portfolio_walk_forward_and_cli_report(tmp_path) -> None:
    f1 = tmp_path / "SYM1_15m.csv"
    f2 = tmp_path / "SYM2_15m.csv"
    make_synthetic_nse_15m(bars=1800, seed=11).to_csv(f1, index=False)
    make_synthetic_nse_15m(bars=1800, seed=29).to_csv(f2, index=False)

    result = run_portfolio_walk_forward(
        filepaths=[f1, f2],
        initial_capital=500_000.0,
        resample_rule="60min",
        strategy="swing",
        segment="stock_futures",
        slippage_bps=2.0,
        hold_overnight=True,
        train_bars=240,
        purge_bars=14,
        test_bars=80,
        step_bars=80,
    )
    per_sym = result["per_symbol"]
    assert list(per_sym["symbol"]) == ["SYM1", "SYM2"]
    assert result["portfolio_tuned_metrics"]["net_profit_inr"] == pytest.approx(
        per_sym["tuned_net_pnl_inr"].sum(), abs=0.5
    )
    assert result["portfolio_baseline_metrics"]["net_profit_inr"] == pytest.approx(
        per_sym["baseline_net_pnl_inr"].sum(), abs=0.5
    )
    assert "positive_folds_pct" in result["portfolio_tuned_metrics"]
    assert "top_fold_share_pct" in result["portfolio_tuned_metrics"]

    corr = result["correlation"]
    assert corr.shape == (2, 2)
    assert corr.loc["SYM1", "SYM1"] == pytest.approx(1.0)
    assert corr.loc["SYM2", "SYM2"] == pytest.approx(1.0)

    report_path = tmp_path / "portfolio_report.html"
    written = generate_portfolio_report(result, report_path)
    assert written.exists()
    html = written.read_text(encoding="utf-8")
    assert "Portfolio Tuned + HMM" in html
    assert "Fixed Swing Basket" in html
    assert "Daily Return Correlation Matrix" in html

    cli_report = tmp_path / "cli_portfolio.html"
    cli_res = portfolio_main(
        [
            "--csv-glob",
            str(tmp_path / "*_15m.csv"),
            "--resample",
            "60min",
            "--hold-overnight",
            "--segment",
            "stock_futures",
            "--slippage-bps",
            "2.0",
            "--report",
            str(cli_report),
        ]
    )
    assert cli_report.exists()
    assert len(cli_res["per_symbol"]) == 2
