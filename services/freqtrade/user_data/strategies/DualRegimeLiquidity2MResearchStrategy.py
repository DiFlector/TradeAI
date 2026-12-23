"""Изолированная исследовательская стратегия-наследник для проверки порога 24ч оборота >= 2M USDT."""
from __future__ import annotations

from DualRegimeLiquidityResearchStrategy import DualRegimeLiquidityResearchStrategy


class DualRegimeLiquidity2MResearchStrategy(DualRegimeLiquidityResearchStrategy):
    """Research-only: проверяет фильтр каузального 24ч оборота (6 закрытых 4h свечей >= 2M USDT) поверх DualRegimeBasketStrategy."""

    min_turnover_24h_usdt: float = 2_000_000.0
