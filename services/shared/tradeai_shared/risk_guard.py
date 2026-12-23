from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN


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
    max_instrument_age_seconds: int = 24 * 3600


@dataclass(frozen=True)
class InstrumentRules:
    """Биржевые ограничения конкретной пары и момент их получения (UTC)."""

    pair: str
    price_step: float
    amount_step: float
    min_amount: float
    min_notional: float
    observed_at: datetime


@dataclass(frozen=True)
class RiskSnapshot:
    pair: str
    order_quote: float
    order_price: float
    now_utc: datetime
    last_candle_ts: datetime | None
    model_updated_ts: datetime | None = None
    require_model_freshness: bool = False
    kill_switch_active: bool | None = None
    entries_enabled: bool | None = None
    open_trades_count: int | None = None
    current_exposure_quote: float | None = None
    daily_loss_pct: float | None = None
    current_drawdown_pct: float | None = None
    spread_pct: float | None = None
    exchange_healthy: bool | None = None
    state_known: bool | None = None
    duplicate_signal: bool | None = None
    order_amount: float | None = None
    instrument: InstrumentRules | None = None


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reasons: list[str] = field(default_factory=list)


def round_down_to_step(value: float, step: float) -> float:
    """Округляет цену или объём вниз до шага биржи (tickSz / lotSz)."""
    if not _is_finite_number(value) or not _is_finite_number(step) or step <= 0 or value <= 0:
        return 0.0
    try:
        value_decimal, step_decimal = Decimal(str(value)), Decimal(str(step))
        return float((value_decimal / step_decimal).to_integral_value(rounding=ROUND_DOWN) * step_decimal)
    except (InvalidOperation, ValueError, OverflowError):
        return 0.0


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool) and math.isfinite(value)


def _age_seconds(now: datetime, observed: datetime | None) -> float | None:
    if not isinstance(now, datetime) or not isinstance(observed, datetime):
        return None
    if now.utcoffset() is None or observed.utcoffset() is None:
        return None
    age = (now.astimezone(timezone.utc) - observed.astimezone(timezone.utc)).total_seconds()
    return age if age >= 0 else None


def evaluate_entry_risk(snapshot: RiskSnapshot, limits: RiskLimits) -> RiskDecision:
    """
    Fail-closed проверка всех риск-ограничений до входа (Этап 4 ROADMAP).
    Не отменяет защитные ордера и не закрывает открытые позиции — только блокирует новые входы.
    """
    reasons: list[str] = []

    if snapshot.state_known is not True:
        reasons.append("Неизвестное состояние системы/БД (fail-closed).")
    if snapshot.exchange_healthy is not True:
        reasons.append("API биржи недоступен или в деградированном состоянии.")
    if snapshot.kill_switch_active is not False:
        reasons.append("Активен Kill Switch — новые входы заблокированы.")
    if snapshot.entries_enabled is not True:
        reasons.append("Новые входы отключены настройками оператора.")
    if snapshot.duplicate_signal is not False:
        reasons.append("Обнаружен дублирующийся сигнал на той же свече.")

    if ":" in snapshot.pair or snapshot.pair not in limits.allowed_pairs:
        reasons.append(f"Пара {snapshot.pair!r} отсутствует в spot whitelist.")

    numeric_limits = {
        "max_order_quote": limits.max_order_quote,
        "max_total_exposure_quote": limits.max_total_exposure_quote,
        "max_open_trades": limits.max_open_trades,
        "max_daily_loss_pct": limits.max_daily_loss_pct,
        "max_drawdown_pct": limits.max_drawdown_pct,
        "max_candle_age_seconds": limits.max_candle_age_seconds,
        "max_model_age_seconds": limits.max_model_age_seconds,
        "max_spread_pct": limits.max_spread_pct,
        "max_instrument_age_seconds": limits.max_instrument_age_seconds,
    }
    if any(not _is_finite_number(value) or value <= 0 for value in numeric_limits.values()):
        reasons.append("Некорректные лимиты риска (fail-closed).")
        return RiskDecision(allowed=False, reasons=reasons)
    numeric_fields = {
        "число позиций": snapshot.open_trades_count,
        "экспозиция": snapshot.current_exposure_quote,
        "дневной убыток": snapshot.daily_loss_pct,
        "просадка": snapshot.current_drawdown_pct,
        "спред": snapshot.spread_pct,
        "объём ордера": snapshot.order_amount,
        "размер ордера": snapshot.order_quote,
        "цена ордера": snapshot.order_price,
    }
    invalid = [name for name, value in numeric_fields.items() if not _is_finite_number(value) or value < 0]
    if not isinstance(snapshot.open_trades_count, int) or isinstance(snapshot.open_trades_count, bool):
        invalid.append("число позиций")
    if invalid:
        reasons.append("Неизвестные или некорректные данные риска: " + ", ".join(dict.fromkeys(invalid)))
        return RiskDecision(allowed=False, reasons=reasons)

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

    if snapshot.order_price <= 0 or snapshot.order_amount <= 0:
        reasons.append("Некорректная цена ордера.")
    else:
        rules = snapshot.instrument
        if rules is None or rules.pair != snapshot.pair:
            reasons.append("Нет подтверждённых биржевых ограничений для пары.")
        elif any(not _is_finite_number(v) or v <= 0 for v in (rules.price_step, rules.amount_step, rules.min_amount, rules.min_notional)):
            reasons.append("Некорректные биржевые ограничения пары.")
        else:
            metadata_age = _age_seconds(snapshot.now_utc, rules.observed_at)
            if metadata_age is None or metadata_age > limits.max_instrument_age_seconds:
                reasons.append("Биржевые ограничения отсутствуют, устарели или датированы будущим.")
            try:
                price, amount = Decimal(str(snapshot.order_price)), Decimal(str(snapshot.order_amount))
                price_step, amount_step = Decimal(str(rules.price_step)), Decimal(str(rules.amount_step))
                quote = Decimal(str(snapshot.order_quote))
                if price % price_step != 0 or amount % amount_step != 0:
                    reasons.append("Цена или объём ордера не соответствует шагу пары.")
                if amount < Decimal(str(rules.min_amount)) or price * amount < Decimal(str(rules.min_notional)):
                    reasons.append("Объём или стоимость ордера ниже минимума пары.")
                if abs(quote - price * amount) > max(Decimal("0.00000001"), quote * Decimal("0.00000001")):
                    reasons.append("Стоимость ордера не соответствует цене и количеству.")
            except (InvalidOperation, ValueError, OverflowError):
                reasons.append("Не удалось проверить точность цены или количества.")

    candle_age = _age_seconds(snapshot.now_utc, snapshot.last_candle_ts)
    if candle_age is None or candle_age > limits.max_candle_age_seconds:
        reasons.append("Время закрытой свечи отсутствует, устарело или находится в будущем.")

    if snapshot.require_model_freshness:
        model_age = _age_seconds(snapshot.now_utc, snapshot.model_updated_ts)
        if model_age is None or model_age > limits.max_model_age_seconds:
            reasons.append("Время модели отсутствует, устарело или находится в будущем.")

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
    if not isinstance(local_open_pairs, set) or not isinstance(exchange_open_pairs, set):
        return ReconciliationResult(ok=False, discrepancies=["Отсутствуют данные позиций для сверки."])
    if any(not _is_finite_number(value) or value < 0 for value in (local_quote_balance, exchange_quote_balance, balance_tolerance_quote)):
        return ReconciliationResult(ok=False, discrepancies=["Отсутствуют или некорректны данные баланса для сверки."])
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
        if not isinstance(client_order_id, str) or not client_order_id.strip() or not _is_finite_number(requested_qty) or requested_qty <= 0:
            return False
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
        rec = self._orders.get(client_order_id)
        if rec is None:
            raise ValueError("Неизвестный идентификатор ордера: необходима сверка состояния.")
        if not isinstance(status, str) or not status.strip() or not _is_finite_number(filled_qty) or filled_qty < 0 or filled_qty > float(rec["requested_qty"]):
            raise ValueError("Некорректное состояние или объём исполнения ордера.")
        rec["status"] = status
        rec["filled_qty"] = max(float(rec["filled_qty"]), float(filled_qty))
        remaining = max(0.0, float(rec["requested_qty"]) - float(rec["filled_qty"]))
        return remaining
