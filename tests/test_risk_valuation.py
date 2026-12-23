from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from tradeai_shared.risk_valuation import (
    EquityEvidence,
    PositionMark,
    VirtualPortfolio,
    assess_virtual_portfolio,
    evaluate_execution_risk_reward,
)


def fixtures():
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    portfolio = VirtualPortfolio(
        quote_currency="USDT",
        quote_balance_total=1000,
        pending_buy_quote=20,
        positions=(PositionMark("BTC/USDT", 0.1, 1000, now),),
        observed_at=now,
        liquidation_fee_rate=0.001,
    )
    evidence = EquityEvidence(
        daily_equity=1200,
        daily_boundary_utc=datetime(2026, 11, 30, 21, 0, tzinfo=timezone.utc),
        peak_equity=1300,
        account_start=now - timedelta(days=30),
        coverage_start=now - timedelta(days=30),
        coverage_end=now,
        continuous_history_verified=True,
        daily_baseline_verified=True,
    )
    return now, portfolio, evidence


def test_equity_and_exposure_include_cash_once_and_liquidation_fee():
    now, portfolio, evidence = fixtures()
    result = assess_virtual_portfolio(portfolio, evidence, now_utc=now)
    assert result.allowed
    assert result.equity_quote == 1099.9
    assert result.exposure_quote == 120
    assert abs(result.daily_loss_pct - (100.1 / 1200 * 100)) < 1e-8
    assert abs(result.drawdown_pct - (200.1 / 1300 * 100)) < 1e-8


def test_missing_history_never_sets_peak_to_current_equity():
    now, portfolio, evidence = fixtures()
    assert not assess_virtual_portfolio(portfolio, None, now_utc=now).allowed
    for changed in (
        replace(evidence, continuous_history_verified=False),
        replace(evidence, daily_baseline_verified=False),
        replace(evidence, daily_boundary_utc=now),
        replace(evidence, coverage_start=evidence.account_start + timedelta(seconds=1)),
        replace(evidence, coverage_end=now - timedelta(seconds=1)),
        replace(evidence, peak_equity=1000),
        replace(evidence, daily_equity=float("nan")),
    ):
        assert not assess_virtual_portfolio(portfolio, changed, now_utc=now).allowed


def test_unknown_stale_or_duplicated_market_data_block_risk_snapshot():
    now, portfolio, evidence = fixtures()
    mark = portfolio.positions[0]
    for changed in (
        replace(portfolio, quote_balance_total=float("nan")),
        replace(portfolio, pending_buy_quote=1001),
        replace(portfolio, observed_at=now + timedelta(seconds=1)),
        replace(portfolio, observed_at=now - timedelta(seconds=61)),
        replace(portfolio, positions=(replace(mark, observed_at=now - timedelta(seconds=61)),)),
        replace(portfolio, positions=(replace(mark, bid=float("nan")),)),
        replace(portfolio, positions=(mark, mark)),
        replace(portfolio, positions=(replace(mark, pair="BTC/USDT:USDT"),)),
    ):
        assert not assess_virtual_portfolio(changed, evidence, now_utc=now).allowed


def test_execution_rr_accounts_for_both_commissions_and_spread():
    levels = {"entry_price": 100, "stop_price": 99, "target_price": 102}
    assert evaluate_execution_risk_reward(**levels, fee_rate=0, spread_pct=0).allowed
    result = evaluate_execution_risk_reward(**levels, fee_rate=0.001, spread_pct=0.05)
    assert not result.allowed and result.ratio < 2
    assert evaluate_execution_risk_reward(entry_price=100, stop_price=99, target_price=104, fee_rate=0.001, spread_pct=0.05).allowed
    for changed in ({"entry_price": None}, {"stop_price": float("nan")}, {"target_price": 98}, {"fee_rate": -1}, {"spread_pct": None}):
        params = {**levels, "fee_rate": 0.001, "spread_pct": 0.05, **changed}
        assert not evaluate_execution_risk_reward(**params).allowed
