from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.engine import Connection

from tradeai_backend.clients.freqtrade_ro import ping_freqtrade
from tradeai_backend.config import settings
from tradeai_backend.db import check_db_health, get_db_connection, get_engine
from tradeai_shared.config_guard import (
    ConfigGuardError,
    SafetyReport,
    load_and_validate_config,
    redact_config,
)
from tradeai_shared.schemas import (
    DataQualityReportItem,
    ExperimentItem,
    RiskEventItem,
    ServiceHealthItem,
    SystemStatusResponse,
    TradeRecord,
)


def _load_safety_state() -> tuple[dict[str, Any], SafetyReport]:
    try:
        effective, report = load_and_validate_config(
            [settings.freqtrade_config_path],
            environment=settings.tradeai_env,
        )
        return redact_config(effective), report
    except ConfigGuardError as exc:
        return {}, SafetyReport(
            ok=False,
            environment=settings.tradeai_env,
            dry_run=False,
            trading_mode="unknown",
            exchange_name="unknown",
            pair_whitelist=[],
            live_keys_present=False,
            errors=[str(exc)],
        )


def _record_backend_heartbeat(report: SafetyReport) -> None:
    try:
        with get_engine().begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO app.service_heartbeats (service_name, status, version, mode, details, updated_at)
                    VALUES ('backend', :status, '0.1.0', :mode, CAST(:details AS jsonb), NOW())
                    ON CONFLICT (service_name)
                    DO UPDATE SET
                        status = EXCLUDED.status,
                        mode = EXCLUDED.mode,
                        details = EXCLUDED.details,
                        updated_at = NOW()
                    """
                ),
                {
                    "status": "healthy" if report.ok else "degraded",
                    "mode": report.environment,
                    "details": json.dumps({"read_only_api": True, "config_ok": report.ok}),
                },
            )
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _, report = _load_safety_state()
    _record_backend_heartbeat(report)
    yield


app = FastAPI(
    title="tradeAI Observability API (Read-Only)",
    version="0.1.0",
    root_path=settings.root_path,
    description=(
        "Локальный read-only API наблюдаемости для исследовательского спотового AI-трейдера OKX. "
        "Размещение, изменение и отмена ордеров в этом сервисе намеренно отсутствуют."
    ),
    lifespan=lifespan,
)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    db_ok = check_db_health()
    _, report = _load_safety_state()
    status = "ok" if (db_ok and report.ok) else "degraded"
    return {
        "status": status,
        "database": "ok" if db_ok else "error",
        "config_guard_ok": report.ok,
        "dry_run": report.dry_run,
        "trading_mode": report.trading_mode,
        "read_only_api": True,
    }


@app.get("/api/v1/system/status", response_model=SystemStatusResponse)
async def system_status(conn: Connection = Depends(get_db_connection)) -> SystemStatusResponse:
    redacted_cfg, report = _load_safety_state()
    db_ok = check_db_health()
    ft_ping = await ping_freqtrade()

    services: list[ServiceHealthItem] = [
        ServiceHealthItem(
            service_name="postgres",
            status="healthy" if db_ok else "error",
            mode=report.environment,
            details={"schemas": ["freqtrade (RO)", "app (RW)"]},
        ),
        ServiceHealthItem(
            service_name="backend",
            status="healthy" if report.ok else "degraded",
            mode=report.environment,
            details={"read_only_api": True, "config_errors": report.errors},
        ),
        ServiceHealthItem(
            service_name="freqtrade",
            status=str(ft_ping["status"]),
            mode=report.environment,
            details=dict(ft_ping.get("details", {})),
        ),
    ]

    kill_switch_active = False
    try:
        hb_rows = conn.execute(
            text(
                """
                SELECT service_name, status, version, mode, details, updated_at
                FROM app.service_heartbeats
                WHERE service_name NOT IN ('backend', 'postgres', 'freqtrade')
                ORDER BY service_name
                """
            )
        ).mappings()
        for row in hb_rows:
            services.append(ServiceHealthItem(**dict(row)))

        ks_row = conn.execute(
            text(
                """
                SELECT kill_switch_active
                FROM app.risk_events
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """
            )
        ).first()
        if ks_row is not None:
            kill_switch_active = bool(ks_row[0])
    except Exception:
        pass

    return SystemStatusResponse(
        status="ok" if (db_ok and report.ok) else "degraded",
        environment=report.environment,
        dry_run=report.dry_run,
        trading_mode=report.trading_mode,
        read_only_api=True,
        kill_switch_active=kill_switch_active,
        pair_whitelist=report.pair_whitelist,
        services=services,
        config_snapshot=redacted_cfg,
    )


@app.get("/api/v1/trades", response_model=list[TradeRecord])
def list_trades(limit: int = 50, conn: Connection = Depends(get_db_connection)) -> list[TradeRecord]:
    safe_limit = max(1, min(limit, 500))
    exists = conn.execute(text("SELECT to_regclass('freqtrade.trades')")).scalar()
    if exists is None:
        return []

    rows = conn.execute(
        text(
            """
            SELECT
                id,
                pair,
                is_open,
                amount,
                open_rate,
                close_rate,
                close_profit,
                close_profit_abs,
                stake_amount,
                strategy,
                open_date,
                close_date
            FROM freqtrade.trades
            ORDER BY id DESC
            LIMIT :limit
            """
        ),
        {"limit": safe_limit},
    ).mappings()
    return [TradeRecord(**dict(r)) for r in rows]


@app.get("/api/v1/data-quality", response_model=list[DataQualityReportItem])
def list_data_quality_reports(
    limit: int = 50, conn: Connection = Depends(get_db_connection)
) -> list[DataQualityReportItem]:
    safe_limit = max(1, min(limit, 200))
    rows = conn.execute(
        text(
            """
            SELECT
                id, exchange, pair, timeframe, dataset_path, sha256,
                row_count, start_ts, end_ts, missing_candles,
                duplicate_candles, invalid_ohlcv_rows, passed, details, created_at
            FROM app.data_quality_reports
            ORDER BY created_at DESC, id DESC
            LIMIT :limit
            """
        ),
        {"limit": safe_limit},
    ).mappings()
    return [DataQualityReportItem(**dict(r)) for r in rows]


@app.get("/api/v1/experiments", response_model=list[ExperimentItem])
def list_experiments(
    limit: int = 50, conn: Connection = Depends(get_db_connection)
) -> list[ExperimentItem]:
    safe_limit = max(1, min(limit, 200))
    rows = conn.execute(
        text(
            """
            SELECT
                id, run_id, name, stage, hypothesis, strategy_name, model_name,
                pair, timeframe, status, config_snapshot, metrics, limitations, created_at
            FROM app.experiments
            ORDER BY created_at DESC, id DESC
            LIMIT :limit
            """
        ),
        {"limit": safe_limit},
    ).mappings()
    return [ExperimentItem(**dict(r)) for r in rows]


@app.get("/api/v1/risk/status", response_model=list[RiskEventItem])
def list_risk_events(
    limit: int = 50, conn: Connection = Depends(get_db_connection)
) -> list[RiskEventItem]:
    safe_limit = max(1, min(limit, 200))
    rows = conn.execute(
        text(
            """
            SELECT id, event_type, severity, kill_switch_active, message, metadata, created_at
            FROM app.risk_events
            ORDER BY created_at DESC, id DESC
            LIMIT :limit
            """
        ),
        {"limit": safe_limit},
    ).mappings()
    return [RiskEventItem(**dict(r)) for r in rows]
