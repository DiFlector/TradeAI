"""Единые действующие ограничения ликвидности для AI-входа dry-run.

Порог суточного оборота — внутренняя эвристика, а не требование Bybit.
Проверка сама по себе не подтверждает глубину стакана и исполнение.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_TURNOVER_USDT = 5_000_000.0
MAX_SPREAD_PCT = 0.35


@dataclass(frozen=True)
class LiquidityDecision:
    allowed: bool
    reason: str


def evaluate_ai_entry_liquidity(volume_24h_usdt: object, spread_pct: object) -> LiquidityDecision:
    if isinstance(volume_24h_usdt, bool) or isinstance(spread_pct, bool):
        return LiquidityDecision(False, "Оборот или спред неизвестны.")
    try:
        volume, spread = float(volume_24h_usdt), float(spread_pct)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return LiquidityDecision(False, "Оборот или спред неизвестны.")
    if not math.isfinite(volume) or volume < 0 or not math.isfinite(spread) or spread < 0:
        return LiquidityDecision(False, "Оборот или спред неизвестны.")
    if volume < MIN_TURNOVER_USDT:
        return LiquidityDecision(False, f"Оборот за 24 часа {volume:,.0f} USDT ниже порога {MIN_TURNOVER_USDT:,.0f} USDT.".replace(",", " "))
    if spread > MAX_SPREAD_PCT:
        return LiquidityDecision(False, f"Спред {spread:.3f}% выше порога {MAX_SPREAD_PCT:.2f}%.")
    return LiquidityDecision(True, "Оборот и спред соответствуют текущим ограничениям AI-входа.")
