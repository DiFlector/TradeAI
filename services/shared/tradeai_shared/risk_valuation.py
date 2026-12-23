"""Расчёт риска из подтверждённых наблюдений виртуального портфеля.

Модуль не получает котировки и не создаёт начальный максимум: сборщик обязан
предоставить подтверждённые значения и доказательства непрерывности истории.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, time, timezone
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo


def _number(value: object, *, positive: bool = False) -> bool:
    return (
        isinstance(value, (int, float, Decimal))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def _utc(value: datetime) -> datetime | None:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        return None
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class PositionMark:
    pair: str
    amount: float
    bid: float
    observed_at: datetime


@dataclass(frozen=True)
class VirtualPortfolio:
    """Баланс quote включает свободные и зарезервированные средства один раз."""

    quote_currency: str
    quote_balance_total: float
    pending_buy_quote: float
    positions: tuple[PositionMark, ...]
    observed_at: datetime
    liquidation_fee_rate: float


@dataclass(frozen=True)
class EquityEvidence:
    """Подтверждённая стоимость на 00:00 МСК и непрерывный максимум за жизнь счёта."""

    daily_equity: float
    daily_boundary_utc: datetime
    peak_equity: float
    account_start: datetime
    coverage_start: datetime
    coverage_end: datetime
    continuous_history_verified: bool
    daily_baseline_verified: bool


@dataclass(frozen=True)
class PortfolioRisk:
    allowed: bool
    reasons: tuple[str, ...]
    equity_quote: float | None = None
    exposure_quote: float | None = None
    daily_loss_pct: float | None = None
    drawdown_pct: float | None = None


@dataclass(frozen=True)
class RiskRewardDecision:
    allowed: bool
    reason: str
    ratio: float | None = None


def evaluate_execution_risk_reward(
    *,
    entry_price: float | None,
    stop_price: float | None,
    target_price: float | None,
    fee_rate: float | None,
    spread_pct: float | None,
    minimum_ratio: float = 2.0,
) -> RiskRewardDecision:
    """Проверяет R:R фактического плана с комиссией на обе стороны и спредом.

    entry_price — исполнимая цена входа, уровни выхода — до учёта спреда;
    стоимость спреда учитывается один раз на выходе каждого сценария.
    """
    if (not _number(entry_price, positive=True) or not _number(stop_price, positive=True)
            or not _number(target_price, positive=True) or not _number(fee_rate)
            or fee_rate >= 1 or not _number(spread_pct) or spread_pct >= 100
            or not _number(minimum_ratio, positive=True)):
        return RiskRewardDecision(False, "Неизвестны или некорректны уровни, комиссия либо спред.")
    try:
        entry, stop, target = map(lambda value: Decimal(str(value)), (entry_price, stop_price, target_price))
        fee, spread = Decimal(str(fee_rate)), Decimal(str(spread_pct)) / 100
        if not stop < entry < target:
            return RiskRewardDecision(False, "Требуется stop < цена входа < take-profit.")
        risk = entry - stop + (entry + stop) * fee + stop * spread
        reward = target - entry - (entry + target) * fee - target * spread
        if risk <= 0 or reward <= 0:
            return RiskRewardDecision(False, "После издержек доходность цели неположительна.")
        ratio = reward / risk
        if not ratio.is_finite() or not math.isfinite(float(ratio)):
            return RiskRewardDecision(False, "Невозможно рассчитать R:R.")
        allowed = ratio >= Decimal(str(minimum_ratio))
        return RiskRewardDecision(allowed, "R:R пройден." if allowed else "R:R после издержек ниже порога.", float(ratio))
    except (InvalidOperation, ValueError, OverflowError):
        return RiskRewardDecision(False, "Невозможно рассчитать R:R.")


def assess_virtual_portfolio(
    portfolio: VirtualPortfolio,
    evidence: EquityEvidence | None,
    *,
    now_utc: datetime,
    max_age_seconds: int = 60,
) -> PortfolioRisk:
    """Вычисляет показатели без подстановки потерянной истории или цены покупки."""
    now, observed = _utc(now_utc), _utc(portfolio.observed_at)
    if (now is None or observed is None or not _number(max_age_seconds, positive=True)
            or observed > now or (now - observed).total_seconds() > max_age_seconds):
        return PortfolioRisk(False, ("Снимок виртуального портфеля неизвестен или устарел.",))
    if (not portfolio.quote_currency or not _number(portfolio.quote_balance_total)
            or not _number(portfolio.pending_buy_quote)
            or portfolio.pending_buy_quote > portfolio.quote_balance_total
            or not _number(portfolio.liquidation_fee_rate)
            or portfolio.liquidation_fee_rate >= 1):
        return PortfolioRisk(False, ("Баланс или комиссия портфеля неизвестны либо некорректны.",))

    seen: set[str] = set()
    market_value = Decimal("0")
    try:
        for position in portfolio.positions:
            parts = position.pair.split("/")
            timestamp = _utc(position.observed_at)
            if (len(parts) != 2 or not parts[0] or parts[1] != portfolio.quote_currency
                    or ":" in position.pair or parts[0] in seen
                    or not _number(position.amount, positive=True) or not _number(position.bid, positive=True)
                    or timestamp is None or timestamp > now
                    or (now - timestamp).total_seconds() > max_age_seconds):
                return PortfolioRisk(False, ("Оценка позиции неизвестна, устарела или дублируется.",))
            seen.add(parts[0])
            market_value += Decimal(str(position.amount)) * Decimal(str(position.bid))

        cash = Decimal(str(portfolio.quote_balance_total))
        pending = Decimal(str(portfolio.pending_buy_quote))
        fee = Decimal(str(portfolio.liquidation_fee_rate))
        equity = cash + market_value * (Decimal("1") - fee)
        exposure = market_value + pending
    except (InvalidOperation, ValueError, OverflowError):
        return PortfolioRisk(False, ("Невозможно рассчитать стоимость портфеля.",))
    if (not equity.is_finite() or equity <= 0 or not exposure.is_finite()
            or not math.isfinite(float(equity)) or not math.isfinite(float(exposure))):
        return PortfolioRisk(False, ("Стоимость портфеля некорректна.",))

    if evidence is None:
        return PortfolioRisk(False, ("Нет подтверждённой дневной базы и истории максимума.",), float(equity), float(exposure))
    start = _utc(evidence.account_start)
    coverage_start, coverage_end = _utc(evidence.coverage_start), _utc(evidence.coverage_end)
    boundary = _utc(evidence.daily_boundary_utc)
    msk_day = now.astimezone(ZoneInfo("Europe/Moscow")).date()
    expected_boundary = datetime.combine(msk_day, time.min, tzinfo=ZoneInfo("Europe/Moscow")).astimezone(timezone.utc)
    if (evidence.continuous_history_verified is not True or evidence.daily_baseline_verified is not True
            or not _number(evidence.daily_equity, positive=True) or not _number(evidence.peak_equity, positive=True)
            or boundary != expected_boundary or start is None or coverage_start is None or coverage_end is None
            or start > expected_boundary or coverage_start > start or coverage_end < observed or coverage_end > now
            or Decimal(str(evidence.peak_equity)) < equity):
        return PortfolioRisk(False, ("Дневная база или полная история максимума не подтверждены.",), float(equity), float(exposure))

    daily = Decimal(str(evidence.daily_equity))
    peak = Decimal(str(evidence.peak_equity))
    daily_loss = max(Decimal("0"), (daily - equity) * 100 / daily)
    drawdown = max(Decimal("0"), (peak - equity) * 100 / peak)
    return PortfolioRisk(True, (), float(equity), float(exposure), float(daily_loss), float(drawdown))
