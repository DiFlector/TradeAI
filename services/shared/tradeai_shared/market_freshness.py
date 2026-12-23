from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

TIMEFRAMES = {"15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
TICKER_MAX_AGE = timedelta(minutes=20)


def _utc(value: Any) -> datetime | None:
    if not isinstance(value, datetime) or value.tzinfo is None:
        return None
    return value.astimezone(timezone.utc)


def snapshot_is_fresh(snapshot: Mapping[str, Any], now: datetime, timeframe: str) -> bool:
    """Проверяет доступность закрытой свечи и действительного рыночного тикера.

    Метки старых записей неизвестны и никогда не восстанавливаются по created_at.
    """
    now_utc = _utc(now)
    seconds = TIMEFRAMES.get(timeframe)
    close = _utc(snapshot.get("candle_close_at"))
    ticker = _utc(snapshot.get("ticker_at"))
    received = _utc(snapshot.get("ticker_received_at"))
    if not now_utc or not seconds or not close or not ticker or not received:
        return False
    if snapshot.get("timeframe") != timeframe or snapshot.get("data_quality_valid") is not True:
        return False
    if snapshot.get("price_source") != "bybit_ticker":
        return False
    expected_close = datetime.fromtimestamp(int(now_utc.timestamp()) // seconds * seconds, timezone.utc)
    if close != expected_close or ticker > received or received > now_utc:
        return False
    if now_utc - ticker > TICKER_MAX_AGE or now_utc - received > TICKER_MAX_AGE:
        return False
    try:
        price = float(snapshot["price"])
        spread = float(snapshot["spread_pct"])
        volume = float(snapshot["volume_24h_usdt"])
    except (KeyError, ValueError, TypeError):
        return False
    return all(map(math.isfinite, (price, spread, volume))) and price > 0 and spread >= 0 and volume > 0
