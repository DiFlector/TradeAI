"""Каноническая сверка виртуальных данных Freqtrade без секретов и котировок.

Контракт используется сборщиком и стратегией. Любая неполнота вызывает ошибку;
совпадение отпечатка не является самостоятельным разрешением на сделку.
"""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence


def _number(value: Any, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or value is None:
        raise ValueError("Неизвестное числовое значение виртуального состояния")
    try:
        num = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("Некорректное числовое значение виртуального состояния") from None
    if not num.is_finite() or num < 0:
        raise ValueError("Некорректное числовое значение виртуального состояния")
    return "0" if num == 0 else format(num.normalize(), "f")


def _hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def canonical_risk_state(wallets: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]], trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Вход: /balance.currencies или wallet dict; trades — /status или Trade.to_json()."""
    if isinstance(wallets, Mapping):
        raw_wallets = [{**dict(v), "currency": k} for k, v in wallets.items()]
    elif isinstance(wallets, (list, tuple)):
        raw_wallets = wallets
    else:
        raise ValueError("Нет полного набора виртуальных балансов")
    if not isinstance(trades, (list, tuple)):
        raise ValueError("Нет полного набора виртуальных позиций")
    normalized_wallets: list[dict[str, Any]] = []
    seen_currencies: set[str] = set()
    for row in raw_wallets:
        currency = row.get("currency")
        if not isinstance(currency, str) or not currency or currency != currency.upper() or currency in seen_currencies:
            raise ValueError("Неизвестная или повторная валюта")
        seen_currencies.add(currency)
        free, used, total = (_number(row.get(k)) for k in ("free", "used", "balance"))
        if abs(Decimal(free) + Decimal(used) - Decimal(total)) > Decimal("0.00000001"):
            raise ValueError("Виртуальный баланс не согласован")
        # Freqtrade /balance не возвращает нулевые кошельки.
        if Decimal(free) == 0 and Decimal(total) == 0:
            continue
        normalized_wallets.append({"currency": currency, "free": free, "used": used, "balance": total})
    if not normalized_wallets:
        raise ValueError("Пустой виртуальный баланс")

    normalized_trades: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for trade in trades:
        tid, pair = trade.get("trade_id"), trade.get("pair")
        if type(tid) is not int or tid <= 0 or tid in seen_ids or not isinstance(pair, str) or ":" in pair or "/" not in pair:
            raise ValueError("Неизвестная или повторная виртуальная позиция")
        seen_ids.add(tid)
        if trade.get("is_open") is not True or trade.get("is_short") is not False or type(trade.get("has_open_orders")) is not bool:
            raise ValueError("Не подтверждена открытая spot-позиция")
        leverage = _number(trade.get("leverage"))
        if Decimal(leverage) != 1:
            raise ValueError("Плечо или неизвестная позиция недопустимы")
        raw_orders = trade.get("orders")
        if not isinstance(raw_orders, list):
            raise ValueError("Неизвестны виртуальные ордера")
        orders: list[dict[str, Any]] = []
        order_ids: set[str] = set()
        for order in raw_orders:
            order_id, side, is_open = order.get("order_id"), order.get("ft_order_side"), order.get("is_open")
            if not isinstance(order_id, str) or not order_id or order_id in order_ids or side not in ("buy", "sell", "stoploss") or type(is_open) is not bool:
                raise ValueError("Неизвестный или повторный виртуальный ордер")
            order_ids.add(order_id)
            orders.append({"id": order_id, "side": side, "open": is_open,
                           "amount": _number(order.get("amount")), "price": _number(order.get("safe_price")),
                           "remaining": _number(order.get("remaining"), optional=not is_open),
                           "filled": _number(order.get("filled"), optional=True)})
        actual_open = any(o["open"] and o["side"] != "stoploss" for o in orders)
        if actual_open != trade["has_open_orders"]:
            raise ValueError("Несогласованное состояние открытых ордеров")
        normalized_trades.append({"id": tid, "pair": pair, "amount": _number(trade.get("amount")),
                                  "leverage": leverage, "orders": sorted(orders, key=lambda x: x["id"])})
    return {"wallets": sorted(normalized_wallets, key=lambda x: x["currency"]),
            "trades": sorted(normalized_trades, key=lambda x: x["id"])}


def risk_state_fingerprint(wallets: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]], trades: Sequence[Mapping[str, Any]]) -> str:
    return _hash(canonical_risk_state(wallets, trades))


def risk_config_fingerprint(config: Mapping[str, Any], actual_whitelist: Sequence[str]) -> str:
    """Только значения, влияющие на режим и лимиты; credentials никогда не включаются."""
    exchange = config.get("exchange")
    if not isinstance(exchange, Mapping) or config.get("dry_run") is not True or config.get("trading_mode") != "spot" or exchange.get("name") != "bybit":
        raise ValueError("Режим Freqtrade не подтверждён")
    configured = exchange.get("pair_whitelist")
    if not isinstance(configured, list) or not isinstance(actual_whitelist, (list, tuple)) or not configured or len(configured) != len(set(configured)) or set(configured) != set(actual_whitelist):
        raise ValueError("Whitelist Freqtrade не подтверждён")
    if not all(isinstance(p, str) and "/" in p and ":" not in p for p in configured):
        raise ValueError("Некорректный whitelist")
    if config.get("stake_currency") != "USDT" or config.get("timeframe") != "4h":
        raise ValueError("Валюта или период Freqtrade не подтверждены")
    values = {k: _number(config.get(k)) for k in ("dry_run_wallet", "stake_amount", "fee", "max_open_trades", "tradable_balance_ratio")}
    if Decimal(values["dry_run_wallet"]) <= 0 or Decimal(values["stake_amount"]) <= 0 or Decimal(values["fee"]) >= 1 or Decimal(values["max_open_trades"]) < 1 or not 0 < Decimal(values["tradable_balance_ratio"]) <= 1:
        raise ValueError("Ограничения Freqtrade не подтверждены")
    return _hash({"dry_run": True, "mode": "spot", "exchange": "bybit", "pairs": sorted(configured),
                  "stake_currency": "USDT", "timeframe": "4h", **values})
