from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Coroutine
from datetime import datetime, timezone
from typing import Any, TypeVar

import httpx

from tradeai_backend.config import settings

logger = logging.getLogger(__name__)

BYBIT_INTERVAL_MAP: dict[str, str] = {
    "15m": "15",
    "1h": "60",
    "4h": "240",
    "1d": "D",
}

_CANDLES_CACHE: dict[tuple[str, str, int], tuple[float, dict[str, Any]]] = {}
_CANDLES_CACHE_TTL_SECS = 10.0
_CANDLES_STALE_MAX_AGE_SECS = 300.0

_PULSE_CACHE: dict[tuple[tuple[str, ...], str, int], tuple[float, float, dict[str, Any]]] = {}
_PULSE_CACHE_TTL_SECS = 15.0
_PULSE_STALE_MAX_AGE_SECS = 300.0
_PULSE_PARTIAL_RETRY_SECS = 5.0

_INSTRUMENTS_CACHE: tuple[float, dict[str, dict[str, float | None]]] | None = None
_INSTRUMENTS_CACHE_TTL_SECS = 1800.0

_BYBIT_MAX_CONCURRENCY = 8
_BYBIT_RETRY_STATUSES = {429, 500, 502, 503, 504}
_BYBIT_RETRY_EXCEPTIONS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.RemoteProtocolError,
)

_BYBIT_CLIENTS: dict[int, httpx.AsyncClient] = {}
_CANDLES_INFLIGHT: dict[tuple[str, str, int], asyncio.Task[dict[str, Any]]] = {}
_PULSE_INFLIGHT: dict[tuple[tuple[str, ...], str, int], asyncio.Task[dict[str, Any]]] = {}
_INSTRUMENTS_INFLIGHT: dict[int, asyncio.Task[dict[str, dict[str, float | None]]]] = {}

_K = TypeVar("_K")
_T = TypeVar("_T")


def _get_bybit_client() -> httpx.AsyncClient:
    """Возвращает переиспользуемый keep-alive AsyncClient, привязанный к текущему event loop."""
    loop_id = id(asyncio.get_running_loop())
    for dead_id in [k for k, c in _BYBIT_CLIENTS.items() if c.is_closed]:
        _BYBIT_CLIENTS.pop(dead_id, None)
    client = _BYBIT_CLIENTS.get(loop_id)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=6.0, read=10.0, write=6.0, pool=6.0),
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=12,
                keepalive_expiry=60.0,
            ),
            headers={"User-Agent": "TradeAI-Observability/0.1"},
        )
        _BYBIT_CLIENTS[loop_id] = client
    return client


async def close_http_clients() -> None:
    """Закрывает HTTP-клиенты текущего event loop при остановке приложения."""
    loop_id = id(asyncio.get_running_loop())
    client = _BYBIT_CLIENTS.pop(loop_id, None)
    if client is not None and not client.is_closed:
        try:
            await client.aclose()
        except Exception:
            pass
    for dead_id in [k for k, c in _BYBIT_CLIENTS.items() if c.is_closed]:
        _BYBIT_CLIENTS.pop(dead_id, None)


def reset_market_caches() -> None:
    """Сбрасывает кэши и таблицы single-flight задач (используется в unit-тестах)."""
    global _INSTRUMENTS_CACHE
    _CANDLES_CACHE.clear()
    _PULSE_CACHE.clear()
    _INSTRUMENTS_CACHE = None
    _CANDLES_INFLIGHT.clear()
    _PULSE_INFLIGHT.clear()
    _INSTRUMENTS_INFLIGHT.clear()


async def _run_singleflight(
    inflight_map: dict[_K, asyncio.Task[_T]],
    key: _K,
    loader: Callable[[], Coroutine[Any, Any, _T]],
) -> _T:
    """Дедуплицирует параллельные вызовы по ключу в рамках текущего event loop."""
    loop = asyncio.get_running_loop()
    task = inflight_map.get(key)
    if task is None or task.done() or task.get_loop() is not loop:

        async def _runner() -> _T:
            try:
                return await loader()
            finally:
                current = asyncio.current_task()
                if current is not None and inflight_map.get(key) is current:
                    inflight_map.pop(key, None)

        task = asyncio.create_task(_runner())
        # Помечаем исключение обработанным, если все ожидающие отменились раньше завершения.
        task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        inflight_map[key] = task
    return await asyncio.shield(task)


async def _bybit_get_json(
    url: str,
    params: dict[str, str],
    *,
    attempts: int = 2,
    retry_delay: float = 0.35,
) -> dict[str, Any]:
    """Выполняет GET-запрос к Bybit через keep-alive клиент с повтором при сетевых/5xx сбоях."""
    for attempt in range(attempts):
        try:
            client = _get_bybit_client()
            resp = await client.get(url, params=params)
            if resp.status_code in _BYBIT_RETRY_STATUSES and attempt + 1 < attempts:
                logger.warning(
                    "Bybit HTTP %s для %s (попытка %d/%d), повтор...",
                    resp.status_code,
                    url,
                    attempt + 1,
                    attempts,
                )
                await asyncio.sleep(retry_delay)
                continue
            resp.raise_for_status()
            return resp.json()
        except _BYBIT_RETRY_EXCEPTIONS as exc:
            if attempt + 1 < attempts:
                logger.warning(
                    "Сетевой сбой Bybit для %s (%s: %s, попытка %d/%d), повтор...",
                    url,
                    type(exc).__name__,
                    exc,
                    attempt + 1,
                    attempts,
                )
                await asyncio.sleep(retry_delay)
                continue
            raise
    raise RuntimeError(f"Exhausted attempts requesting {url}")


async def fetch_bybit_spot_instruments() -> dict[str, dict[str, float | None]]:
    """Read-only загрузка биржевых ограничений Bybit Spot (min_qty, min_notional, tick_size, step_size)."""
    if _INSTRUMENTS_CACHE is not None and (time.monotonic() - _INSTRUMENTS_CACHE[0]) < _INSTRUMENTS_CACHE_TTL_SECS:
        return _INSTRUMENTS_CACHE[1]

    loop_id = id(asyncio.get_running_loop())

    async def _load() -> dict[str, dict[str, float | None]]:
        global _INSTRUMENTS_CACHE
        url = "https://api.bybit.com/v5/market/instruments-info"
        try:
            payload = await _bybit_get_json(url, {"category": "spot"}, attempts=2)
            if payload.get("retCode") not in (0, None):
                raise RuntimeError(
                    f"Bybit API error: {payload.get('retCode')} {payload.get('retMsg')}"
                )
            rows = (payload.get("result") or {}).get("list") or []
            out: dict[str, dict[str, float | None]] = {}
            for row in rows:
                sym = str(row.get("symbol") or "")
                if not sym:
                    continue
                lot = row.get("lotSizeFilter") or {}
                price_f = row.get("priceFilter") or {}
                out[sym] = {
                    "min_qty": float(lot["minOrderQty"]) if lot.get("minOrderQty") else None,
                    "min_notional_usdt": float(lot["minOrderAmt"]) if lot.get("minOrderAmt") else None,
                    "step_size": float(lot["basePrecision"]) if lot.get("basePrecision") else None,
                    "tick_size": float(price_f["tickSize"]) if price_f.get("tickSize") else None,
                }
            _INSTRUMENTS_CACHE = (time.monotonic(), out)
            return out
        except Exception as exc:
            logger.warning("Ошибка загрузки instruments-info Bybit: %s: %s", type(exc).__name__, exc)
            return _INSTRUMENTS_CACHE[1] if _INSTRUMENTS_CACHE is not None else {}

    return await _run_singleflight(_INSTRUMENTS_INFLIGHT, loop_id, _load)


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
    cached = _CANDLES_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < _CANDLES_CACHE_TTL_SECS:
        return cached[1]

    symbol = pair.replace("/", "")
    url = "https://api.bybit.com/v5/market/kline"

    async def _load() -> dict[str, Any]:
        try:
            payload = await _bybit_get_json(
                url,
                {
                    "category": "spot",
                    "symbol": symbol,
                    "interval": interval,
                    "limit": str(safe_limit),
                },
                attempts=2,
            )
            if payload.get("retCode") not in (0, None):
                raise RuntimeError(
                    f"Bybit API error: {payload.get('retCode')} {payload.get('retMsg')}"
                )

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
                    change_24h_pct = round(
                        ((last_price - ref["close"]) / ref["close"]) * 100.0, 2
                    )

            result = {
                "pair": pair,
                "timeframe": timeframe,
                "last_price": last_price,
                "change_24h_pct": change_24h_pct,
                "candles": candles,
                "updated_at": datetime.now(timezone.utc),
            }
            _CANDLES_CACHE[cache_key] = (time.monotonic(), result)
            return result
        except Exception as exc:
            stale = _CANDLES_CACHE.get(cache_key)
            if stale and (time.monotonic() - stale[0]) < _CANDLES_STALE_MAX_AGE_SECS:
                logger.warning(
                    "Bybit candles fallback to cached data for %s (%s): %s: %s",
                    pair,
                    timeframe,
                    type(exc).__name__,
                    exc,
                )
                return stale[1]
            raise

    return await _run_singleflight(_CANDLES_INFLIGHT, cache_key, _load)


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

    cache_key = (tuple(pairs), timeframe, window)
    cached = _PULSE_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < cached[1]:
        return cached[2]

    url = "https://api.bybit.com/v5/market/kline"

    async def _load() -> dict[str, Any]:
        sem = asyncio.Semaphore(_BYBIT_MAX_CONCURRENCY)

        async def _one(pair: str) -> tuple[dict[str, Any], bool]:
            async with sem:
                try:
                    payload = await _bybit_get_json(
                        url,
                        {
                            "category": "spot",
                            "symbol": pair.replace("/", ""),
                            "interval": interval,
                            "limit": str(window + 2),
                        },
                        attempts=2,
                    )
                    if payload.get("retCode") not in (0, None):
                        raise RuntimeError(
                            f"Bybit API error: {payload.get('retCode')} {payload.get('retMsg')}"
                        )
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
                    ok = len(candles) > 0 and change_pct is not None
                    return (
                        {
                            "pair": pair,
                            "last_price": last_price,
                            "change_pct": change_pct,
                            "momentum_score": score,
                            "window_candles": window,
                        },
                        ok,
                    )
                except Exception:
                    return (
                        {
                            "pair": pair,
                            "last_price": None,
                            "change_pct": None,
                            "momentum_score": 0,
                            "window_candles": window,
                        },
                        False,
                    )

        raw_results = await asyncio.gather(*[_one(p) for p in pairs])

        prev_entry = _PULSE_CACHE.get(cache_key)
        prev_by_pair: dict[str, dict[str, Any]] = {}
        if prev_entry and (time.monotonic() - prev_entry[0]) < _PULSE_STALE_MAX_AGE_SECS:
            for prev_item in prev_entry[2].get("items") or []:
                p_name = prev_item.get("pair")
                if isinstance(p_name, str):
                    prev_by_pair[p_name] = prev_item

        merged_items: list[dict[str, Any]] = []
        for item, ok in raw_results:
            if not ok:
                prev_item = prev_by_pair.get(item["pair"])
                if prev_item is not None and (
                    prev_item.get("change_pct") is not None
                    or prev_item.get("last_price") is not None
                ):
                    merged_items.append(dict(prev_item))
                    continue
            merged_items.append(item)

        fresh_ok = sum(1 for _, ok in raw_results if ok)
        populated = sum(1 for it in merged_items if it.get("change_pct") is not None)

        result = {
            "timeframe": timeframe,
            "items": merged_items,
            "updated_at": datetime.now(timezone.utc),
        }

        if len(pairs) == 0 or fresh_ok == len(pairs):
            _PULSE_CACHE[cache_key] = (time.monotonic(), _PULSE_CACHE_TTL_SECS, result)
        elif fresh_ok > 0 or populated > 0:
            logger.warning(
                "Bybit market pulse partial/stale (%s): fresh=%d/%d, populated=%d/%d",
                timeframe,
                fresh_ok,
                len(pairs),
                populated,
                len(pairs),
            )
            _PULSE_CACHE[cache_key] = (time.monotonic(), _PULSE_PARTIAL_RETRY_SECS, result)
        else:
            logger.warning(
                "Bybit market pulse returned no data (%s, 0/%d); skipping cache.",
                timeframe,
                len(pairs),
            )

        return result

    return await _run_singleflight(_PULSE_INFLIGHT, cache_key, _load)
