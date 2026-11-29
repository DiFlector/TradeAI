from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import httpx

from tradeai_backend.config import settings

OKX_BAR_MAP: dict[str, str] = {
    "15m": "15m",
    "1h": "1H",
    "4h": "4H",
    "1d": "1Dutc",
}

_CANDLES_CACHE: dict[tuple[str, str, int], tuple[float, dict[str, Any]]] = {}
_CANDLES_CACHE_TTL_SECS = 10.0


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


async def fetch_okx_candles(pair: str, timeframe: str, limit: int = 120) -> dict[str, Any]:
    """Read-only получение актуальных спотовых свечей OKX через публичный API (без ключей)."""
    bar = OKX_BAR_MAP.get(timeframe)
    if bar is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    safe_limit = max(20, min(limit, 300))
    cache_key = (pair, timeframe, safe_limit)
    now_mono = time.monotonic()
    cached = _CANDLES_CACHE.get(cache_key)
    if cached and (now_mono - cached[0]) < _CANDLES_CACHE_TTL_SECS:
        return cached[1]

    inst_id = pair.replace("/", "-")
    url = "https://www.okx.com/api/v5/market/candles"
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(url, params={"instId": inst_id, "bar": bar, "limit": str(safe_limit)})
        resp.raise_for_status()
        payload = resp.json()

    raw_rows = payload.get("data") or []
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
