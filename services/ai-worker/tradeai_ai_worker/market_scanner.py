from __future__ import annotations

import json
import logging
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from tradeai_ai_worker.ta_engine import TASnapshot, TIMEFRAME_MINUTES, compute_ta_snapshot
from tradeai_shared.analytics_schemas import ScannerResultItem
from tradeai_shared.entry_liquidity import MAX_SPREAD_PCT, MIN_TURNOVER_USDT

logger = logging.getLogger("tradeai.market_scanner")

BYBIT_INTERVAL_MAP: dict[str, str] = {
    "15m": "15",
    "1h": "60",
    "4h": "240",
    "1d": "D",
}

DEFAULT_CONFIG_PATH = "/configs/dry_run/freqtrade.config.json"


def load_whitelist_pairs(config_path: str | Path = DEFAULT_CONFIG_PATH) -> list[str]:
    """Читает явный whitelist спотовых пар из конфигурации Freqtrade."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Конфигурация Freqtrade не найдена: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    pairs = (data.get("exchange") or {}).get("pair_whitelist") or []
    result = [str(p).strip() for p in pairs if isinstance(p, str) and "/" in p and ":" not in p]
    if not result:
        raise ValueError(f"Список exchange.pair_whitelist пуст в {path}")
    return result


def _http_get_json(url: str, params: dict[str, str] | None = None, timeout: float = 6.0) -> dict[str, Any]:
    full_url = url
    if params:
        full_url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        full_url,
        headers={"User-Agent": "tradeAI-scanner/0.1", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if payload.get("retCode") not in (0, None):
        raise RuntimeError(f"Bybit API error: {payload.get('retCode')} {payload.get('retMsg')}")
    return payload


def fetch_bybit_spot_tickers(timeout: float = 6.0) -> dict[str, dict[str, Any]]:
    """Одним запросом получает 24h тикеры и top-of-book bid/ask для всех спотовых пар Bybit."""
    payload = _http_get_json(
        "https://api.bybit.com/v5/market/tickers",
        params={"category": "spot"},
        timeout=timeout,
    )
    received_at = datetime.now(timezone.utc)
    timestamp = _to_float(payload.get("time"))
    try:
        ticker_at = datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc) if timestamp else None
    except (ValueError, OverflowError, OSError):
        ticker_at = None
    rows = (payload.get("result") or {}).get("list") or []
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        sym = str(row.get("symbol") or "")
        if not sym:
            continue
        bid = _to_float(row.get("bid1Price"))
        ask = _to_float(row.get("ask1Price"))
        last = _to_float(row.get("lastPrice"))
        change_ratio = _to_float(row.get("price24hPcnt"))
        turnover_24h = _to_float(row.get("turnover24h"))
        spread_pct: float | None = None
        if bid and ask and bid > 0 and ask >= bid:
            mid = (bid + ask) / 2.0
            spread_pct = round(((ask - bid) / mid) * 100.0, 4)
        out[sym] = {
            "last_price": last,
            "change_24h_pct": round(change_ratio * 100.0, 2) if change_ratio is not None else None,
            "volume_24h_usdt": round(turnover_24h, 2) if turnover_24h is not None else None,
            "spread_pct": spread_pct,
            "ticker_at": ticker_at,
            "ticker_received_at": received_at,
        }
    return out


def fetch_bybit_spot_klines(
    pair: str,
    *,
    timeframe: str = "4h",
    limit: int = 220,
    timeout: float = 6.0,
) -> pd.DataFrame:
    """Загружает публичные спотовые свечи Bybit в DataFrame (UTC)."""
    interval = BYBIT_INTERVAL_MAP.get(timeframe)
    if interval is None:
        raise ValueError(f"Неподдерживаемый таймфрейм: {timeframe}")
    symbol = pair.replace("/", "")
    payload = _http_get_json(
        "https://api.bybit.com/v5/market/kline",
        params={
            "category": "spot",
            "symbol": symbol,
            "interval": interval,
            "limit": str(max(50, min(limit, 300))),
        },
        timeout=timeout,
    )
    raw_rows = (payload.get("result") or {}).get("list") or []
    records: list[dict[str, Any]] = []
    for row in raw_rows:
        if len(row) < 6:
            continue
        ts_ms = int(row[0])
        records.append(
            {
                "date": datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
            }
        )
    if not records:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    return pd.DataFrame(records).sort_values("date").reset_index(drop=True)


def _to_float(val: Any) -> float | None:
    if val in (None, ""):
        return None
    try:
        result = float(val)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def score_pair_snapshot(
    symbol: str,
    *,
    timeframe: str,
    ta: TASnapshot,
    ticker: dict[str, Any] | None = None,
    data_quality_valid: bool = False,
    market_context: dict[str, Any] | None = None,
) -> ScannerResultItem:
    """Детерминированный рейтинг 0..100 с человекочитаемыми причинами на русском."""
    ticker = ticker or {}
    indicators = dict(ta.indicators)
    if market_context:
        if market_context.get("btc_above_ema20") is not None:
            indicators["btc_above_ema20"] = 1.0 if bool(market_context["btc_above_ema20"]) else 0.0
        if market_context.get("mkt_above_ema20_pct") is not None:
            indicators["mkt_above_ema20_pct"] = round(float(market_context["mkt_above_ema20_pct"]), 1)
        if market_context.get("mkt_crash_selloff_pct") is not None:
            indicators["mkt_crash_selloff_pct"] = round(float(market_context["mkt_crash_selloff_pct"]), 1)

    score = 50.0
    tags: list[str] = []
    reasons: list[str] = []
    breakdown: list[dict[str, Any]] = [{"reason": "Базовое значение", "points": 50.0}]

    def add(points: float, reason: str) -> None:
        nonlocal score
        score += points
        reasons.append(reason)
        breakdown.append({"reason": reason, "points": points})

    trend = ta.trend_regime if ta.trend_regime != "unknown" else ta.market_regime
    high_volatility = ta.is_high_volatility or ta.market_regime == "high_volatility"
    if trend == "uptrend":
        tags.append("strong_trend")
        add(14.0, "Восходящий тренд (EMA20 > EMA50, ADX ≥ 20)")
    elif trend == "downtrend":
        add(-14.0, "Нисходящий тренд (EMA20 < EMA50, ADX ≥ 20)")

    phase = ta.market_phase
    if phase != "unknown":
        if phase == "rebound":
            tags.append("rebound")
            add(10.0, "Отскок и восстановление (цена выше EMA9/EMA20, MACD растёт)")
        elif phase == "support_test":
            tags.append("support_test")
            add(8.0, "Тест и удержание 20-свечной поддержки")
        elif phase == "pullback_in_uptrend":
            tags.append("pullback_uptrend")
            add(6.0, "Здоровый откат к EMA20 в восходящем тренде")
        elif phase == "squeeze":
            tags.append("squeeze")
            add(5.0, "Сжатие волатильности (BB Squeeze, подготовка импульса)")
        elif phase == "resistance_test":
            tags.append("resistance_test")
            add(-4.0, "Цена у 20-свечного сопротивления (риск отбоя)")
        elif phase == "capitulation":
            tags.append("capitulation")
            add(-10.0, "Капитуляция / панический слив на объёме")
        elif phase == "breakdown":
            tags.append("breakdown")
        elif phase == "accumulation":
            tags.append("accumulation")

    pd_stage = ta.post_drop_stage
    if pd_stage != "unknown":
        dist_ovh = _to_float(ta.levels.get("pd_dist_to_overhead_pct"))
        bvol = _to_float(indicators.get("pd_bounce_vol_ratio"))
        btc_above = _to_float(indicators.get("btc_above_ema20"))
        if pd_stage == "crash_selloff":
            tags.append("pd_crash_selloff")
            add(-8.0, "Пост-обвал: активный каскад продаж у 4д-дна (высокий риск пробоя ниже)")
        elif pd_stage == "failed_bounce_risk":
            tags.append("pd_failed_bounce")
            add(-10.0, "Пост-обвал: слом отскока от сопротивления (риск второй волны вниз)")
        elif pd_stage == "weak_relief_bounce":
            tags.append("pd_weak_bounce")
            if dist_ovh is not None and bvol is not None and dist_ovh <= 2.5 and bvol < 0.75:
                add(-6.0, "Пост-обвал: слабый отскок без объёма под потолком сопротивления")
            elif dist_ovh is not None and bvol is not None and bvol >= 1.0 and dist_ovh > 2.5:
                add(4.0, "Пост-обвал: отскок поддержан объёмом и запасом до потолка")
        elif pd_stage == "drop_resistance":
            tags.append("pd_drop_resistance")
            add(-3.0, "Пост-обвал: первичное торможение у дна (развилка открыта)")
        elif pd_stage == "base_higher_low":
            tags.append("pd_base_hl")
            if dist_ovh is not None and bvol is not None and bvol >= 1.0 and dist_ovh > 2.5:
                add(5.0, "Пост-обвал: база Higher Low поддержана объёмом и запасом до потолка")
            elif dist_ovh is not None and bvol is not None and bvol < 0.75 and dist_ovh <= 2.5:
                add(-3.0, "Пост-обвал: база Higher Low у потолка без подтверждения объёмом")
        elif pd_stage == "confirmed_recovery":
            tags.append("pd_recovery")
            if (
                dist_ovh is not None
                and bvol is not None
                and bvol >= 1.0
                and dist_ovh > 2.5
                and (btc_above is None or btc_above >= 0.5)
            ):
                add(6.0, "Пост-обвал: подтверждённое восстановление с объёмом и запасом хода")
            elif dist_ovh is not None and bvol is not None and dist_ovh <= 2.5 and bvol < 0.75:
                add(-2.0, "Пост-обвал: восстановление упирается в потолок на слабом объёме")

    if high_volatility:
        tags.append("high_volatility")
        add(-6.0, "Повышенная волатильность (ATR или полосы Bollinger)")

    if ta.signals.get("bullish_breakout"):
        tags.append("breakout")
        add(12.0, "Закрытие выше сопротивления последних 20 свечей")
    elif ta.signals.get("bearish_breakdown"):
        add(-12.0, "Закрытие ниже поддержки последних 20 свечей")

    if ta.signals.get("macd_bullish"):
        add(7.0, "Положительная гистограмма MACD растёт")

    if ta.signals.get("oversold"):
        tags.append("oversold")
        add(8.0, f"RSI в зоне перепроданности ({ta.indicators.get('rsi_14')})")
    elif ta.signals.get("overbought"):
        tags.append("overbought")
        add(-7.0, f"RSI в зоне перекупленности ({ta.indicators.get('rsi_14')})")

    if ta.signals.get("bullish_divergence"):
        tags.append("bullish_divergence")
        add(9.0, "Признаки бычьей дивергенции RSI")
    elif ta.signals.get("bearish_divergence"):
        tags.append("bearish_divergence")
        add(-9.0, "Признаки медвежьей дивергенции RSI")

    if ta.signals.get("volume_spike"):
        tags.append("volume_spike")
        if ta.signals.get("bullish_breakout") or ta.signals.get("above_vwap"):
            add(8.0, f"Всплеск объёма при пробое или закрытии выше VWAP (z-score {ta.indicators.get('volume_zscore')})")
        else:
            add(2.0, f"Всплеск объёма (z-score {ta.indicators.get('volume_zscore')})")

    if ta.signals.get("above_vwap"):
        add(4.0, "Последняя свеча закрылась выше 20-свечного VWAP")

    spread_pct = ticker.get("spread_pct")
    if spread_pct is not None and spread_pct > MAX_SPREAD_PCT:
        tags.append("wide_spread")
        add(-15.0, f"Повышенный спред ({spread_pct:.2f}% > {MAX_SPREAD_PCT:.2f}%)")

    vol_24h = ticker.get("volume_24h_usdt")
    if vol_24h is not None and vol_24h < MIN_TURNOVER_USDT:
        tags.append("low_liquidity")
        add(-12.0, f"Пониженный 24ч оборот (< {MIN_TURNOVER_USDT / 1_000_000:g} млн USDT)")

    if not reasons:
        reasons.append("Ни одно условие изменения рейтинга не сработало")

    clamped_score = round(max(0.0, min(100.0, score)), 1)
    if clamped_score != score:
        breakdown.append({"reason": "Ограничение диапазона 0–100", "points": round(clamped_score - score, 1)})
    price = ticker.get("last_price") or ta.close
    ticker_price = ticker.get("last_price")

    score_version = (
        "post_drop_v4"
        if pd_stage != "unknown"
        else ("market_phase_v3" if phase != "unknown" else "trend_and_volatility_v2")
    )

    return ScannerResultItem(
        symbol=symbol,
        timeframe=timeframe,
        price=float(price),
        change_24h_pct=ticker.get("change_24h_pct"),
        volume_24h_usdt=vol_24h,
        spread_pct=spread_pct,
        score=clamped_score,
        market_regime=ta.market_regime,
        trend_regime=trend if trend in ("uptrend", "downtrend", "sideways") else "unknown",
        market_phase=phase,
        post_drop_stage=pd_stage,
        is_high_volatility=high_volatility,
        score_breakdown=breakdown,
        score_version=score_version,
        tags=tags,
        reasons=reasons,
        indicators=indicators,
        levels=ta.levels,
        created_at=ta.candle_ts_utc,
        candle_close_at=ta.candle_ts_utc + timedelta(minutes=TIMEFRAME_MINUTES[timeframe]),
        ticker_at=ticker.get("ticker_at"),
        ticker_received_at=ticker.get("ticker_received_at"),
        price_source="bybit_ticker" if ticker_price and ticker_price > 0 else "closed_candle",
        data_quality_valid=data_quality_valid,
        candle_open_price=ta.candle_open_price,
        candle_high_price=ta.candle_high_price,
        candle_low_price=ta.candle_low_price,
        candle_close_price=ta.candle_close_price,
        candle_previous_close_price=ta.candle_previous_close_price,
    )


def closed_candles_quality(df: pd.DataFrame, *, timeframe: str, now_utc: datetime) -> bool:
    """Требует 200 последовательных валидных закрытых свечей без дублей."""
    minutes = TIMEFRAME_MINUTES.get(timeframe)
    if not minutes or df.empty:
        return False
    try:
        timestamps = pd.to_datetime(df["date"], utc=True)
        closed = df.loc[timestamps + pd.Timedelta(minutes=minutes) <= now_utc].copy()
        if len(closed) < 200:
            return False
        closed["date"] = pd.to_datetime(closed["date"], utc=True)
        closed = closed.sort_values("date").tail(200)
        if closed["date"].duplicated().any():
            return False
        if not (closed["date"].diff().iloc[1:] == pd.Timedelta(minutes=minutes)).all():
            return False
        prices = closed[["open", "high", "low", "close"]].astype(float)
        volume = closed["volume"].astype(float)
        if not prices.map(math.isfinite).all().all() or not volume.map(math.isfinite).all():
            return False
        if (prices <= 0).any().any() or (volume < 0).any():
            return False
        return bool(((prices["high"] >= prices[["open", "close", "low"]].max(axis=1)) &
                     (prices["low"] <= prices[["open", "close", "high"]].min(axis=1))).all())
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def claim_requested_scan_run(engine: Engine) -> tuple[int, str] | None:
    """Атомарно забирает самый ранний ручной запрос сканирования (status='requested')."""
    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                UPDATE app.scanner_runs
                SET status = 'running'
                WHERE id = (
                    SELECT id FROM app.scanner_runs
                    WHERE status = 'requested'
                    ORDER BY created_at ASC
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                )
                RETURNING id, timeframe
                """
            )
        ).first()
    if row is None:
        return None
    return int(row.id), str(row.timeframe)


def save_scan_results(
    engine: Engine,
    *,
    timeframe: str,
    duration_ms: int,
    items: list[ScannerResultItem],
    status: str = "completed",
    error_message: str = "",
    existing_run_id: int | None = None,
) -> int:
    """Сохраняет метаданные прогона и все результаты сканера в одной транзакции."""
    with engine.begin() as conn:
        if existing_run_id is not None:
            conn.execute(
                text(
                    """
                    UPDATE app.scanner_runs
                    SET pairs_scanned = :pairs_scanned,
                        duration_ms = :duration_ms,
                        status = :status,
                        error_message = :error_message,
                        created_at = NOW()
                    WHERE id = :run_id
                    """
                ),
                {
                    "run_id": existing_run_id,
                    "pairs_scanned": len(items),
                    "duration_ms": duration_ms,
                    "status": status,
                    "error_message": error_message,
                },
            )
            run_id = existing_run_id
        else:
            run_id = conn.execute(
                text(
                    """
                    INSERT INTO app.scanner_runs (exchange, timeframe, pairs_scanned, duration_ms, status, error_message)
                    VALUES ('bybit', :timeframe, :pairs_scanned, :duration_ms, :status, :error_message)
                    RETURNING id
                    """
                ),
                {
                    "timeframe": timeframe,
                    "pairs_scanned": len(items),
                    "duration_ms": duration_ms,
                    "status": status,
                    "error_message": error_message,
                },
            ).scalar_one()

        for item in items:
            conn.execute(
                text(
                    """
                    INSERT INTO app.scanner_results (
                        run_id, symbol, timeframe, price, change_24h_pct, volume_24h_usdt,
                        spread_pct, score, market_regime, tags, reasons, indicators, levels,
                        candle_close_at, ticker_at, ticker_received_at, price_source, data_quality_valid,
                        candle_open_price, candle_high_price, candle_low_price, candle_close_price, candle_previous_close_price,
                        score_breakdown, trend_regime, market_phase, post_drop_stage, is_high_volatility, score_version
                    )
                    VALUES (
                        :run_id, :symbol, :timeframe, :price, :change_24h_pct, :volume_24h_usdt,
                        :spread_pct, :score, :market_regime,
                        CAST(:tags AS jsonb), CAST(:reasons AS jsonb),
                        CAST(:indicators AS jsonb), CAST(:levels AS jsonb),
                        :candle_close_at, :ticker_at, :ticker_received_at, :price_source, :data_quality_valid,
                        :candle_open_price, :candle_high_price, :candle_low_price, :candle_close_price, :candle_previous_close_price,
                        CAST(:score_breakdown AS jsonb), :trend_regime, :market_phase, :post_drop_stage, :is_high_volatility, :score_version
                    )
                    """
                ),
                {
                    "run_id": run_id,
                    "symbol": item.symbol,
                    "timeframe": item.timeframe,
                    "price": item.price,
                    "change_24h_pct": item.change_24h_pct,
                    "volume_24h_usdt": item.volume_24h_usdt,
                    "spread_pct": item.spread_pct,
                    "score": item.score,
                    "market_regime": item.market_regime,
                    "tags": json.dumps(item.tags, ensure_ascii=False),
                    "reasons": json.dumps(item.reasons, ensure_ascii=False),
                    "indicators": json.dumps(item.indicators),
                    "levels": json.dumps(item.levels),
                    "candle_close_at": item.candle_close_at,
                    "ticker_at": item.ticker_at,
                    "ticker_received_at": item.ticker_received_at,
                    "price_source": item.price_source,
                    "data_quality_valid": item.data_quality_valid,
                    "candle_open_price": item.candle_open_price,
                    "candle_high_price": item.candle_high_price,
                    "candle_low_price": item.candle_low_price,
                    "candle_close_price": item.candle_close_price,
                    "candle_previous_close_price": item.candle_previous_close_price,
                    "score_breakdown": json.dumps(item.score_breakdown, ensure_ascii=False),
                    "trend_regime": item.trend_regime,
                    "market_phase": item.market_phase,
                    "post_drop_stage": item.post_drop_stage,
                    "is_high_volatility": item.is_high_volatility,
                    "score_version": item.score_version,
                },
            )
    return int(run_id)


def run_market_scan(
    engine: Engine,
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    timeframe: str = "4h",
    max_workers: int = 6,
    existing_run_id: int | None = None,
) -> tuple[int, list[ScannerResultItem]]:
    """Выполняет полный скан текущих пар whitelist Bybit Spot и сохраняет результаты в Postgres."""
    started = time.monotonic()
    now_utc = datetime.now(timezone.utc)
    pairs = load_whitelist_pairs(config_path)

    try:
        tickers = fetch_bybit_spot_tickers()
    except Exception as exc:
        logger.warning("Не удалось получить batch-тикеры Bybit (%s), продолжаю без тикеров.", type(exc).__name__)
        tickers = {}

    def _scan_one(pair: str) -> tuple[str, TASnapshot, dict[str, Any] | None, bool] | None:
        try:
            df = fetch_bybit_spot_klines(pair, timeframe=timeframe, limit=220)
            ta = compute_ta_snapshot(df, timeframe=timeframe, now_utc=now_utc)
            sym_key = pair.replace("/", "")
            valid = closed_candles_quality(df, timeframe=timeframe, now_utc=now_utc)
            return pair, ta, tickers.get(sym_key), valid
        except Exception as exc:
            logger.warning("Ошибка сканирования %s (%s): %s", pair, timeframe, exc)
            return None

    raw_scans: dict[str, tuple[TASnapshot, dict[str, Any] | None, bool]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_scan_one, p) for p in pairs]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                pair_name, ta_snap, tkr, is_valid = res
                raw_scans[pair_name] = (ta_snap, tkr, is_valid)

    market_context: dict[str, Any] = {}
    if raw_scans:
        total_n = len(raw_scans)
        above_cnt = 0
        selloff_cnt = 0
        for ta_snap, _, _ in raw_scans.values():
            e20 = _to_float(ta_snap.indicators.get("ema_20"))
            if e20 is not None and ta_snap.close > e20:
                above_cnt += 1
            if ta_snap.post_drop_stage == "crash_selloff":
                selloff_cnt += 1
        btc_pair = raw_scans.get("BTC/USDT")
        btc_above: bool | None = None
        if btc_pair is not None:
            btc_e20 = _to_float(btc_pair[0].indicators.get("ema_20"))
            if btc_e20 is not None:
                btc_above = bool(btc_pair[0].close > btc_e20)
        market_context = {
            "btc_above_ema20": btc_above,
            "mkt_above_ema20_pct": round((above_cnt / total_n) * 100.0, 1),
            "mkt_crash_selloff_pct": round((selloff_cnt / total_n) * 100.0, 1),
        }

    results: list[ScannerResultItem] = []
    for pair_name in pairs:
        scan_row = raw_scans.get(pair_name)
        if scan_row is None:
            continue
        ta_snap, tkr, is_valid = scan_row
        results.append(
            score_pair_snapshot(
                pair_name,
                timeframe=timeframe,
                ta=ta_snap,
                ticker=tkr,
                data_quality_valid=is_valid,
                market_context=market_context,
            )
        )

    results.sort(key=lambda r: r.score, reverse=True)
    duration_ms = int((time.monotonic() - started) * 1000)
    status = "completed" if results else "failed"
    err = "" if results else "Не удалось получить данные ни по одной паре."
    run_id = save_scan_results(
        engine,
        timeframe=timeframe,
        duration_ms=duration_ms,
        items=results,
        status=status,
        error_message=err,
        existing_run_id=existing_run_id,
    )
    logger.info(
        "Market Scanner run #%s завершён: tf=%s pairs=%s/%s duration=%sms top=%s",
        run_id,
        timeframe,
        len(results),
        len(pairs),
        duration_ms,
        f"{results[0].symbol}({results[0].score})" if results else "none",
    )
    return run_id, results
