from __future__ import annotations

from fastapi import APIRouter, Cookie, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.engine import Connection

from tradeai_backend.auth import SESSION_COOKIE_NAME, verify_session_token
from tradeai_backend.clients.freqtrade_ro import BYBIT_INTERVAL_MAP
from tradeai_backend.config import settings
from tradeai_backend.db import get_db_connection
from tradeai_shared.analytics_schemas import (
    ScannerLatestResponse,
    ScannerResultItem,
    ScannerRunItem,
)

router = APIRouter(prefix="/api/v1/scanner", tags=["scanner"])


def _require_operator(
    session_cookie: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
) -> str:
    operator = verify_session_token(session_cookie, settings.auth_session_secret)
    if not operator:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется авторизация оператора.",
        )
    return operator


def _normalize_symbol(raw_symbol: str) -> str:
    cleaned = raw_symbol.strip().upper().replace("-", "/")
    if "/" not in cleaned and cleaned.endswith("USDT") and len(cleaned) > 4:
        cleaned = f"{cleaned[:-4]}/USDT"
    return cleaned


@router.get("/latest", response_model=ScannerLatestResponse)
def get_scanner_latest(
    timeframe: str = "4h",
    conn: Connection = Depends(get_db_connection),
) -> ScannerLatestResponse:
    """Возвращает последний завершённый прогон Market Scanner по 20 парам."""
    if timeframe not in BYBIT_INTERVAL_MAP:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Неподдерживаемый таймфрейм: {timeframe}. Доступны: {', '.join(BYBIT_INTERVAL_MAP)}.",
        )

    run_row = conn.execute(
        text(
            """
            SELECT id, exchange, timeframe, pairs_scanned, duration_ms, status, error_message, created_at
            FROM app.scanner_runs
            WHERE timeframe = :timeframe AND status = 'completed'
            ORDER BY created_at DESC
            LIMIT 1
            """
        ),
        {"timeframe": timeframe},
    ).mappings().first()

    if run_row is None:
        return ScannerLatestResponse(run=None, items=[])

    item_rows = conn.execute(
        text(
            """
            SELECT id, run_id, symbol, timeframe, price, change_24h_pct, volume_24h_usdt,
                   spread_pct, score, market_regime, tags, reasons, indicators, levels, created_at,
                   candle_close_at, ticker_at, ticker_received_at, price_source, data_quality_valid,
                   candle_open_price, candle_high_price, candle_low_price, candle_close_price, candle_previous_close_price,
                   score_breakdown, trend_regime, market_phase, post_drop_stage, is_high_volatility, score_version
            FROM app.scanner_results
            WHERE run_id = :run_id
            ORDER BY score DESC, symbol ASC
            """
        ),
        {"run_id": run_row["id"]},
    ).mappings().all()

    return ScannerLatestResponse(
        run=ScannerRunItem(**dict(run_row)),
        items=[ScannerResultItem(**dict(r)) for r in item_rows],
    )


@router.get("/runs/{run_id}", response_model=ScannerLatestResponse)
def get_scanner_run(
    run_id: int,
    conn: Connection = Depends(get_db_connection),
) -> ScannerLatestResponse:
    """Статус и результаты конкретного запроса, а не случайного последнего прогона."""
    run_row = conn.execute(
        text(
            """SELECT id, exchange, timeframe, pairs_scanned, duration_ms, status,
                      error_message, created_at FROM app.scanner_runs WHERE id = :run_id"""
        ),
        {"run_id": run_id},
    ).mappings().first()
    if run_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Прогон сканера не найден.")
    item_rows = []
    if run_row["status"] == "completed":
        item_rows = conn.execute(
            text(
                """SELECT id, run_id, symbol, timeframe, price, change_24h_pct, volume_24h_usdt,
                          spread_pct, score, market_regime, tags, reasons, indicators, levels, created_at,
                          candle_close_at, ticker_at, ticker_received_at, price_source, data_quality_valid,
                          candle_open_price, candle_high_price, candle_low_price, candle_close_price, candle_previous_close_price,
                          score_breakdown, trend_regime, market_phase, post_drop_stage, is_high_volatility, score_version
                   FROM app.scanner_results WHERE run_id = :run_id ORDER BY score DESC, symbol ASC"""
            ),
            {"run_id": run_id},
        ).mappings().all()
    return ScannerLatestResponse(
        run=ScannerRunItem(**dict(run_row)),
        items=[ScannerResultItem(**dict(r)) for r in item_rows],
    )


@router.get("/symbol/{symbol:path}", response_model=ScannerResultItem)
def get_scanner_symbol(
    symbol: str,
    timeframe: str = "4h",
    conn: Connection = Depends(get_db_connection),
) -> ScannerResultItem:
    """Возвращает последнюю детализацию индикаторов и уровней по конкретной паре."""
    if timeframe not in BYBIT_INTERVAL_MAP:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Неподдерживаемый таймфрейм: {timeframe}. Доступны: {', '.join(BYBIT_INTERVAL_MAP)}.",
        )
    normalized = _normalize_symbol(symbol)
    row = conn.execute(
        text(
            """
            SELECT id, run_id, symbol, timeframe, price, change_24h_pct, volume_24h_usdt,
                   spread_pct, score, market_regime, tags, reasons, indicators, levels, created_at,
                   candle_close_at, ticker_at, ticker_received_at, price_source, data_quality_valid,
                   candle_open_price, candle_high_price, candle_low_price, candle_close_price, candle_previous_close_price,
                   score_breakdown, trend_regime, market_phase, post_drop_stage, is_high_volatility, score_version
            FROM app.scanner_results
            WHERE symbol = :symbol AND timeframe = :timeframe
            ORDER BY created_at DESC
            LIMIT 1
            """
        ),
        {"symbol": normalized, "timeframe": timeframe},
    ).mappings().first()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Нет результатов сканера для {normalized} ({timeframe}).",
        )
    return ScannerResultItem(**dict(row))


@router.post("/run", response_model=ScannerRunItem, status_code=status.HTTP_202_ACCEPTED)
def trigger_scanner_run(
    timeframe: str = "4h",
    _operator: str = Depends(_require_operator),
    conn: Connection = Depends(get_db_connection),
) -> ScannerRunItem:
    """Ставит внеплановый прогон Market Scanner в очередь для ai-worker (только оператор)."""
    if timeframe not in BYBIT_INTERVAL_MAP:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Неподдерживаемый таймфрейм: {timeframe}. Доступны: {', '.join(BYBIT_INTERVAL_MAP)}.",
        )
    row = conn.execute(
        text(
            """
            INSERT INTO app.scanner_runs (exchange, timeframe, pairs_scanned, duration_ms, status, error_message)
            VALUES ('bybit', :timeframe, 0, 0, 'requested', '')
            RETURNING id, exchange, timeframe, pairs_scanned, duration_ms, status, error_message, created_at
            """
        ),
        {"timeframe": timeframe},
    ).mappings().one()
    conn.commit()
    return ScannerRunItem(**dict(row))
