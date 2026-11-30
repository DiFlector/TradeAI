from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class RiskLimits:
    allowed_pairs: frozenset[str] = frozenset({"BTC/USDT"})
    max_order_quote: float = 150.0
    max_total_exposure_quote: float = 300.0
    max_open_trades: int = 1
    max_daily_loss_pct: float = 3.0
    max_drawdown_pct: float = 10.0
    max_candle_age_seconds: int = 25 * 60
    max_model_age_seconds: int = 48 * 3600
    max_spread_pct: float = 0.5
    min_order_base_qty: float = 0.000001  # Bybit BTCUSDT minOrderQty
    min_order_quote: float = 5.0  # Bybit Spot minOrderAmt (USDT)
    tick_size: float = 0.1  # Bybit BTCUSDT tickSize
    lot_size: float = 0.000001  # Bybit BTCUSDT basePrecision


@dataclass(frozen=True)
class RiskSnapshot:
    pair: str
    order_quote: float
    order_price: float
    now_utc: datetime
    last_candle_ts: datetime | None
    model_updated_ts: datetime | None = None
    require_model_freshness: bool = False
    kill_switch_active: bool = False
    entries_enabled: bool = True
    open_trades_count: int = 0
    current_exposure_quote: float = 0.0
    daily_loss_pct: float = 0.0
    current_drawdown_pct: float = 0.0
    spread_pct: float = 0.0
    exchange_healthy: bool = True
    state_known: bool = True
    duplicate_signal: bool = False


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reasons: list[str] = field(default_factory=list)


def round_down_to_step(value: float, step: float) -> float:
    """Округляет цену или объём вниз до шага биржи (tickSz / lotSz)."""
    if step <= 0 or value <= 0:
        return 0.0
    steps = math.floor(value / step + 1e-12)
    decimals = max(0, -int(math.floor(math.log10(step))))
    return round(steps * step, decimals)


def evaluate_entry_risk(snapshot: RiskSnapshot, limits: RiskLimits) -> RiskDecision:
    """
    Fail-closed проверка всех риск-ограничений до входа (Этап 4 ROADMAP).
    Не отменяет защитные ордера и не закрывает открытые позиции — только блокирует новые входы.
    """
    reasons: list[str] = []

    if not snapshot.state_known:
        reasons.append("Неизвестное состояние системы/БД (fail-closed).")
    if not snapshot.exchange_healthy:
        reasons.append("API биржи недоступен или в деградированном состоянии.")
    if snapshot.kill_switch_active:
        reasons.append("Активен Kill Switch — новые входы заблокированы.")
    if not snapshot.entries_enabled:
        reasons.append("Новые входы отключены настройками оператора.")
    if snapshot.duplicate_signal:
        reasons.append("Обнаружен дублирующийся сигнал на той же свече.")

    if ":" in snapshot.pair or snapshot.pair not in limits.allowed_pairs:
        reasons.append(f"Пара {snapshot.pair!r} отсутствует в spot whitelist.")

    if snapshot.open_trades_count >= limits.max_open_trades:
        reasons.append(
            f"Достигнут лимит открытых позиций: {snapshot.open_trades_count}/{limits.max_open_trades}."
        )
    if snapshot.order_quote <= 0 or snapshot.order_quote > limits.max_order_quote:
        reasons.append(
            f"Размер ордера {snapshot.order_quote} USDT вне допустимого лимита (0, {limits.max_order_quote}]."
        )
    if snapshot.current_exposure_quote + snapshot.order_quote > limits.max_total_exposure_quote:
        reasons.append("Превышение лимита общей экспозиции.")
    if snapshot.daily_loss_pct >= limits.max_daily_loss_pct:
        reasons.append(
            f"Достигнут лимит дневного убытка: {snapshot.daily_loss_pct:.2f}% >= {limits.max_daily_loss_pct:.2f}%."
        )
    if snapshot.current_drawdown_pct >= limits.max_drawdown_pct:
        reasons.append(
            f"Достигнут лимит просадки: {snapshot.current_drawdown_pct:.2f}% >= {limits.max_drawdown_pct:.2f}%."
        )
    if snapshot.spread_pct > limits.max_spread_pct:
        reasons.append(
            f"Спред {snapshot.spread_pct:.3f}% превышает лимит {limits.max_spread_pct:.3f}%."
        )

    if snapshot.order_price <= 0:
        reasons.append("Некорректная цена ордера.")
    else:
        if snapshot.order_quote < limits.min_order_quote:
            reasons.append(
                f"Сумма ордера {snapshot.order_quote:.2f} USDT ниже минимальной minOrderAmt={limits.min_order_quote:.2f} USDT."
            )
        qty = round_down_to_step(snapshot.order_quote / snapshot.order_price, limits.lot_size)
        if qty < limits.min_order_base_qty:
            reasons.append(
                f"Объём ордера {qty} ниже минимального minOrderQty={limits.min_order_base_qty}."
            )

    now = snapshot.now_utc.astimezone(timezone.utc)
    if snapshot.last_candle_ts is None:
        reasons.append("Отсутствует временная метка последней свечи.")
    else:
        candle_age = (now - snapshot.last_candle_ts.astimezone(timezone.utc)).total_seconds()
        if candle_age > limits.max_candle_age_seconds:
            reasons.append(
                f"Устаревшие данные свечей: возраст {int(candle_age)}с > {limits.max_candle_age_seconds}с."
            )

    if snapshot.require_model_freshness:
        if snapshot.model_updated_ts is None:
            reasons.append("Отсутствует время последнего обучения модели.")
        else:
            model_age = (now - snapshot.model_updated_ts.astimezone(timezone.utc)).total_seconds()
            if model_age > limits.max_model_age_seconds:
                reasons.append(
                    f"Устаревшая модель: возраст {int(model_age)}с > {limits.max_model_age_seconds}с."
                )

    return RiskDecision(allowed=len(reasons) == 0, reasons=reasons)


@dataclass(frozen=True)
class ReconciliationResult:
    ok: bool
    discrepancies: list[str] = field(default_factory=list)


def reconcile_startup_state(
    *,
    local_open_pairs: set[str],
    exchange_open_pairs: set[str],
    local_quote_balance: float,
    exchange_quote_balance: float,
    balance_tolerance_quote: float = 1.0,
) -> ReconciliationResult:
    """Сверка позиций и баланса после перезапуска: при расхождении блокирует новые входы."""
    issues: list[str] = []
    if local_open_pairs != exchange_open_pairs:
        issues.append(
            f"Расхождение открытых позиций: локально={sorted(local_open_pairs)}, биржа={sorted(exchange_open_pairs)}."
        )
    diff = abs(local_quote_balance - exchange_quote_balance)
    if diff > balance_tolerance_quote:
        issues.append(
            f"Расхождение баланса quote: локально={local_quote_balance:.2f}, биржа={exchange_quote_balance:.2f}."
        )
    return ReconciliationResult(ok=len(issues) == 0, discrepancies=issues)


class OrderIdempotencyGuard:
    """Защита от повторной отправки ордера при тайм-ауте с учётом частичного исполнения."""

    def __init__(self) -> None:
        self._orders: dict[str, dict[str, float | str]] = {}

    def register_attempt(self, client_order_id: str, requested_qty: float) -> bool:
        """Возвращает True, если ордер новый; False — если попытка дублирует существующий ID."""
        if client_order_id in self._orders:
            return False
        self._orders[client_order_id] = {
            "status": "pending",
            "requested_qty": requested_qty,
            "filled_qty": 0.0,
        }
        return True

    def reconcile_exchange_order(
        self, client_order_id: str, *, status: str, filled_qty: float
    ) -> float:
        """Обновляет состояние по ответу биржи и возвращает оставшийся неисполненный объём."""
        rec = self._orders.setdefault(
            client_order_id,
            {"status": status, "requested_qty": filled_qty, "filled_qty": 0.0},
        )
        rec["status"] = status
        rec["filled_qty"] = max(float(rec["filled_qty"]), float(filled_qty))
        remaining = max(0.0, float(rec["requested_qty"]) - float(rec["filled_qty"]))
        return remaining
