from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any

import httpx

from tradeai_backend.config import settings

BYBIT_INTERVAL_MAP: dict[str, str] = {
    "15m": "15",
    "1h": "60",
    "4h": "240",
    "1d": "D",
}

_CANDLES_CACHE: dict[tuple[str, str, int], tuple[float, dict[str, Any]]] = {}
_CANDLES_CACHE_TTL_SECS = 10.0
_PULSE_CACHE: dict[tuple[tuple[str, ...], str], tuple[float, dict[str, Any]]] = {}
_PULSE_CACHE_TTL_SECS = 15.0


def _ft_auth() -> tuple[str, str] | None:
    if settings.freqtrade_api_username and settings.freqtrade_api_password:
        return (settings.freqtrade_api_username, settings.freqtrade_api_password)
    return None


async def ping_freqtrade() -> dict[str, object]:
    """Read-only ping внутреннего REST API Freqtrade (только внутри Docker-сети)."""
    url = f"{settings.freqtrade_api_url.rstrip('/')}/api/v1/ping"
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                return {"status": "healthy", "details": resp.json()}
            return {"status": "degraded", "details": {"http_status": resp.status_code}}
    except Exception:
        return {
            "status": "offline",
            "details": {"note": "Контейнер freqtrade не запущен (профиль dry-run)"},
        }


async def fetch_freqtrade_open_trades() -> list[dict[str, Any]] | None:
    """Read-only получение открытых сделок с живыми котировками из Freqtrade /api/v1/status."""
    url = f"{settings.freqtrade_api_url.rstrip('/')}/api/v1/status"
    try:
        async with httpx.AsyncClient(timeout=2.5, auth=_ft_auth()) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, list) else None
    except Exception:
        pass
    return None


async def fetch_freqtrade_balance() -> dict[str, Any] | None:
    """Read-only получение виртуального баланса из Freqtrade /api/v1/balance."""
    url = f"{settings.freqtrade_api_url.rstrip('/')}/api/v1/balance"
    try:
        async with httpx.AsyncClient(timeout=2.5, auth=_ft_auth()) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, dict) else None
    except Exception:
        pass
    return None


async def fetch_bybit_candles(pair: str, timeframe: str, limit: int = 120) -> dict[str, Any]:
    """Read-only получение актуальных спотовых свечей Bybit через публичный API (без ключей)."""
    interval = BYBIT_INTERVAL_MAP.get(timeframe)
    if interval is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    safe_limit = max(20, min(limit, 300))
    cache_key = (pair, timeframe, safe_limit)
    now_mono = time.monotonic()
    cached = _CANDLES_CACHE.get(cache_key)
    if cached and (now_mono - cached[0]) < _CANDLES_CACHE_TTL_SECS:
        return cached[1]

    symbol = pair.replace("/", "")
    url = "https://api.bybit.com/v5/market/kline"
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(
            url,
            params={
                "category": "spot",
                "symbol": symbol,
                "interval": interval,
                "limit": str(safe_limit),
            },
        )
        resp.raise_for_status()
        payload = resp.json()

    if payload.get("retCode") not in (0, None):
        raise RuntimeError(f"Bybit API error: {payload.get('retCode')} {payload.get('retMsg')}")

    raw_rows = (payload.get("result") or {}).get("list") or []
    candles: list[dict[str, Any]] = []
    for row in raw_rows:
        if len(row) < 6:
            continue
        ts_ms = int(row[0])
        candles.append(
            {
                "time": ts_ms // 1000,
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
            }
        )
    candles.sort(key=lambda c: c["time"])

    last_price = candles[-1]["close"] if candles else None
    change_24h_pct: float | None = None
    if candles and last_price is not None:
        target_ts = candles[-1]["time"] - 86400
        ref = next((c for c in reversed(candles) if c["time"] <= target_ts), candles[0])
        if ref["close"] > 0:
            change_24h_pct = round(((last_price - ref["close"]) / ref["close"]) * 100.0, 2)

    result = {
        "pair": pair,
        "timeframe": timeframe,
        "last_price": last_price,
        "change_24h_pct": change_24h_pct,
        "candles": candles,
        "updated_at": datetime.now(timezone.utc),
    }
    _CANDLES_CACHE[cache_key] = (now_mono, result)
    return result


def compute_candle_momentum_score(
    candles: list[dict[str, Any]],
    *,
    window: int = 8,
    flat_threshold_pct: float = 0.001,
    max_score: int = 5,
) -> tuple[int, float | None]:
    """
    Накопительный импульс по последним `window` свечам с точкой 0 (нейтральный серый):
    - свеча вверх (> +0.10%) прибавляет +1 (сначала выводит красный в 0, затем копит зелёный);
    - свеча вниз (< -0.10%) вычитает -1 (сначала выводит зелёный в 0, затем копит красный);
    - свеча в пределах ±0.10% (флэт) не меняет цвет.
    Возвращает (momentum_score in [-max_score, +max_score], change_pct за окно).
    """
    if not candles:
        return 0, None
    recent = candles[-window:]
    score = 0
    for c in recent:
        op = float(c["open"])
        cl = float(c["close"])
        if op <= 0:
            continue
        ret = (cl - op) / op
        if ret > flat_threshold_pct:
            score = min(max_score, score + 1)
        elif ret < -flat_threshold_pct:
            score = max(-max_score, score - 1)

    first_open = float(recent[0]["open"])
    last_close = float(recent[-1]["close"])
    change_pct = round(((last_close - first_open) / first_open) * 100.0, 2) if first_open > 0 else None
    return score, change_pct


async def fetch_bybit_market_pulse(
    pairs: list[str], timeframe: str = "4h", window: int = 8
) -> dict[str, Any]:
    """Параллельно получает короткий срез свечей Bybit и считает накопительный импульс для всех пар."""
    interval = BYBIT_INTERVAL_MAP.get(timeframe)
    if interval is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    cache_key = (tuple(pairs), timeframe)
    now_mono = time.monotonic()
    cached = _PULSE_CACHE.get(cache_key)
    if cached and (now_mono - cached[0]) < _PULSE_CACHE_TTL_SECS:
        return cached[1]

    url = "https://api.bybit.com/v5/market/kline"

    async def _one(client: httpx.AsyncClient, pair: str) -> dict[str, Any]:
        try:
            resp = await client.get(
                url,
                params={
                    "category": "spot",
                    "symbol": pair.replace("/", ""),
                    "interval": interval,
                    "limit": str(window + 2),
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            raw_rows = (payload.get("result") or {}).get("list") or []
            candles = [
                {
                    "time": int(r[0]) // 1000,
                    "open": float(r[1]),
                    "close": float(r[4]),
                }
                for r in raw_rows
                if len(r) >= 5
            ]
            candles.sort(key=lambda c: c["time"])
            score, change_pct = compute_candle_momentum_score(candles, window=window)
            last_price = candles[-1]["close"] if candles else None
            return {
                "pair": pair,
                "last_price": last_price,
                "change_pct": change_pct,
                "momentum_score": score,
                "window_candles": window,
            }
        except Exception:
            return {
                "pair": pair,
                "last_price": None,
                "change_pct": None,
                "momentum_score": 0,
                "window_candles": window,
            }

    async with httpx.AsyncClient(timeout=5.0) as client:
        items = await asyncio.gather(*[_one(client, p) for p in pairs])

    result = {
        "timeframe": timeframe,
        "items": list(items),
        "updated_at": datetime.now(timezone.utc),
    }
    _PULSE_CACHE[cache_key] = (now_mono, result)
    return result
