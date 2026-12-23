from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import Cookie, Depends, FastAPI, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.engine import Connection

from tradeai_backend.auth import (
    SESSION_COOKIE_NAME,
    SESSION_REMEMBER_TTL_SECONDS,
    SESSION_TTL_SECONDS,
    create_session_token,
    verify_password,
    verify_session_token,
)
from tradeai_backend.clients.freqtrade_ro import (
    BYBIT_INTERVAL_MAP,
    close_http_clients,
    fetch_bybit_candles,
    fetch_bybit_market_pulse,
    fetch_bybit_spot_instruments,
    fetch_freqtrade_balance,
    fetch_freqtrade_open_trades,
    ping_freqtrade,
)
from tradeai_backend.config import settings

logger = logging.getLogger(__name__)
from tradeai_backend.db import check_db_health, get_db_connection, get_engine
from tradeai_backend.routers.ai import router as ai_router
from tradeai_backend.routers.news import router as news_router
from tradeai_backend.routers.operator_logs import router as operator_logs_router
from tradeai_backend.routers.risk_admission import router as risk_admission_router
from tradeai_backend.routers.risk_context import router as risk_context_router
from tradeai_backend.routers.scanner import router as scanner_router
from tradeai_shared.config_guard import (
    ConfigGuardError,
    SafetyReport,
    load_and_validate_config,
    redact_config,
)
from tradeai_shared.schemas import (
    AuthStatusResponse,
    DataQualityReportItem,
    ExperimentItem,
    LiveTradeItem,
    LoginRequest,
    MarketCandlesResponse,
    MarketPulseResponse,
    PortfolioSummaryResponse,
    RiskEventItem,
    RuntimeSettingsResponse,
    RuntimeSettingsUpdate,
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
                    "details": json.dumps({"read_only_trading": True, "config_ok": report.ok}),
                },
            )
    except Exception:
        pass


def get_optional_operator(
    session_cookie: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
) -> str | None:
    return verify_session_token(session_cookie, settings.auth_session_secret)


def require_operator(operator: str | None = Depends(get_optional_operator)) -> str:
    if not operator:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется авторизация оператора.",
        )
    return operator


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _, report = _load_safety_state()
    _record_backend_heartbeat(report)
    collector_task: asyncio.Task[None] | None = None
    if not os.getenv("PYTEST_CURRENT_TEST") and os.getenv("ENABLE_RISK_COLLECTOR", "false").lower() in ("1", "true", "yes"):
        from tradeai_backend.risk_evidence_collector import run_collector

        collector_task = asyncio.create_task(run_collector())
    try:
        yield
    finally:
        if collector_task is not None:
            collector_task.cancel()
            try:
                await collector_task
            except asyncio.CancelledError:
                pass
        await close_http_clients()


app = FastAPI(
    title="TradeAI Observability & Dry-Run Control API",
    version="0.1.0",
    root_path=settings.root_path,
    description=(
        "API наблюдаемости и безопасных настроек dry-run контура для исследовательского AI-трейдера Bybit. "
        "Размещение, изменение и отмена реальных ордеров, а также включение live-режима намеренно отсутствуют."
    ),
    lifespan=lifespan,
)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH"],
    allow_headers=["*"],
)


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    db_ok = check_db_health()
    _, report = _load_safety_state()
    overall = "ok" if (db_ok and report.ok) else "degraded"
    return {
        "status": overall,
        "database": "ok" if db_ok else "error",
        "config_guard_ok": report.ok,
        "dry_run": report.dry_run,
        "trading_mode": report.trading_mode,
        "read_only_api": True,
    }


@app.post("/api/v1/auth/login", response_model=AuthStatusResponse)
def login(payload: LoginRequest, response: Response) -> AuthStatusResponse:
    if not settings.auth_password_hash or not settings.auth_session_secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Авторизация не настроена на сервере.",
        )

    username_ok = hmac.compare_digest(payload.username.strip(), settings.auth_username)
    password_ok = verify_password(payload.password, settings.auth_password_hash)
    if not (username_ok and password_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный логин или пароль.",
        )

    ttl = SESSION_REMEMBER_TTL_SECONDS if payload.remember_me else SESSION_TTL_SECONDS
    token = create_session_token(
        settings.auth_username,
        settings.auth_session_secret,
        ttl_seconds=ttl,
    )
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=ttl if payload.remember_me else None,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return AuthStatusResponse(authenticated=True, username=settings.auth_username)


@app.post("/api/v1/auth/logout", response_model=AuthStatusResponse)
def logout(response: Response) -> AuthStatusResponse:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return AuthStatusResponse(authenticated=False, username=None)


@app.get("/api/v1/auth/me", response_model=AuthStatusResponse)
def auth_me(operator: str | None = Depends(get_optional_operator)) -> AuthStatusResponse:
    return AuthStatusResponse(authenticated=operator is not None, username=operator)


@app.get("/api/v1/settings", response_model=RuntimeSettingsResponse)
def get_runtime_settings(
    conn: Connection = Depends(get_db_connection),
) -> RuntimeSettingsResponse:
    row = conn.execute(
        text(
            """
            SELECT
                kill_switch_active,
                dry_run_entries_enabled,
                max_open_trades,
                max_daily_loss_pct,
                max_drawdown_pct,
                auto_refresh_sec,
                ai_signal_mode,
                updated_by,
                updated_at
            FROM app.runtime_settings
            WHERE id = 1
            """
        )
    ).mappings().first()

    _require_complete_runtime_settings(row)

    return RuntimeSettingsResponse(
        **dict(row),
        dry_run=True,
        trading_mode="spot",
    )


def _require_complete_runtime_settings(row: Any) -> None:
    """При повреждении настроек ни один клиент не получает разрешающие значения по умолчанию."""
    valid = row is not None
    if valid:
        try:
            valid = (
                type(row["kill_switch_active"]) is bool
                and type(row["dry_run_entries_enabled"]) is bool
                and row["ai_signal_mode"] in ("off", "veto", "signal", "confluence", "hybrid")
                and type(row["max_open_trades"]) is int and 1 <= row["max_open_trades"] <= 20
                and type(row["auto_refresh_sec"]) is int and 5 <= row["auto_refresh_sec"] <= 300
                and math.isfinite(float(row["max_daily_loss_pct"])) and 0.5 <= float(row["max_daily_loss_pct"]) <= 20
                and math.isfinite(float(row["max_drawdown_pct"])) and 1 <= float(row["max_drawdown_pct"]) <= 50
            )
        except (KeyError, TypeError, ValueError):
            valid = False
    if not valid:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Настройки контура отсутствуют или повреждены; новые входы запрещены.")


@app.patch("/api/v1/settings", response_model=RuntimeSettingsResponse)
def update_runtime_settings(
    payload: RuntimeSettingsUpdate,
    operator: str = Depends(require_operator),
) -> RuntimeSettingsResponse:
    updates = payload.model_dump(exclude_none=True)
    with get_engine().begin() as conn:
        current = conn.execute(
            text(
                """
                SELECT
                    kill_switch_active,
                    dry_run_entries_enabled,
                    max_open_trades,
                    max_daily_loss_pct,
                    max_drawdown_pct,
                    auto_refresh_sec,
                    ai_signal_mode
                FROM app.runtime_settings
                WHERE id = 1 FOR UPDATE
                """
            )
        ).mappings().first()

        _require_complete_runtime_settings(current)
        base = dict(current)
        merged = {**base, **updates}

        # Если включён Kill Switch, новые виртуальные входы автоматически блокируются
        if merged["kill_switch_active"]:
            merged["dry_run_entries_enabled"] = False

        updated_row = conn.execute(
            text(
                """
                INSERT INTO app.runtime_settings (
                    id,
                    kill_switch_active,
                    dry_run_entries_enabled,
                    max_open_trades,
                    max_daily_loss_pct,
                    max_drawdown_pct,
                    auto_refresh_sec,
                    ai_signal_mode,
                    updated_by,
                    updated_at
                )
                VALUES (
                    1,
                    :kill_switch_active,
                    :dry_run_entries_enabled,
                    :max_open_trades,
                    :max_daily_loss_pct,
                    :max_drawdown_pct,
                    :auto_refresh_sec,
                    :ai_signal_mode,
                    :updated_by,
                    NOW()
                )
                ON CONFLICT (id)
                DO UPDATE SET
                    kill_switch_active = EXCLUDED.kill_switch_active,
                    dry_run_entries_enabled = EXCLUDED.dry_run_entries_enabled,
                    max_open_trades = EXCLUDED.max_open_trades,
                    max_daily_loss_pct = EXCLUDED.max_daily_loss_pct,
                    max_drawdown_pct = EXCLUDED.max_drawdown_pct,
                    auto_refresh_sec = EXCLUDED.auto_refresh_sec,
                    ai_signal_mode = EXCLUDED.ai_signal_mode,
                    updated_by = EXCLUDED.updated_by,
                    updated_at = NOW()
                RETURNING
                    kill_switch_active,
                    dry_run_entries_enabled,
                    max_open_trades,
                    max_daily_loss_pct,
                    max_drawdown_pct,
                    auto_refresh_sec,
                    ai_signal_mode,
                    updated_by,
                    updated_at
                """
            ),
            {**merged, "updated_by": operator},
        ).mappings().one()

        severity = "warning" if merged["kill_switch_active"] else "info"
        event_type = "kill_switch_toggled" if "kill_switch_active" in updates else "settings_updated"
        msg = (
            f"Оператор {operator} обновил настройки dry-run контура: "
            f"kill_switch={merged['kill_switch_active']}, "
            f"entries={merged['dry_run_entries_enabled']}, "
            f"max_open_trades={merged['max_open_trades']}, "
            f"max_daily_loss={merged['max_daily_loss_pct']}%, "
            f"max_dd={merged['max_drawdown_pct']}%."
        )
        conn.execute(
            text(
                """
                INSERT INTO app.risk_events (event_type, severity, kill_switch_active, message, metadata)
                VALUES (:event_type, :severity, :kill_switch_active, :message, CAST(:metadata AS jsonb))
                """
            ),
            {
                "event_type": event_type,
                "severity": severity,
                "kill_switch_active": merged["kill_switch_active"],
                "message": msg,
                "metadata": json.dumps({"operator": operator, "changes": updates}),
            },
        )

    return RuntimeSettingsResponse(
        **dict(updated_row),
        dry_run=True,
        trading_mode="spot",
    )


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
            details={"read_only_trading": True, "config_errors": report.errors},
        ),
        ServiceHealthItem(
            service_name="freqtrade",
            status=str(ft_ping["status"]),
            mode=report.environment,
            details=dict(ft_ping.get("details", {})),
        ),
    ]

    kill_switch_active: bool | None = None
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

        rs_row = conn.execute(
            text("SELECT kill_switch_active FROM app.runtime_settings WHERE id = 1")
        ).first()
        if rs_row is not None and type(rs_row[0]) is bool:
            kill_switch_active = rs_row[0]
    except Exception:
        pass

    return SystemStatusResponse(
        status="ok" if (db_ok and report.ok and kill_switch_active is not None) else "degraded",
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


@app.get("/api/v1/portfolio/summary", response_model=PortfolioSummaryResponse)
async def portfolio_summary(
    limit: int = 30, conn: Connection = Depends(get_db_connection)
) -> PortfolioSummaryResponse:
    """Read-only единая сводка виртуального баланса и сделок dry-run."""
    redacted_cfg, _ = _load_safety_state()
    stake_currency = str(redacted_cfg.get("stake_currency") or "USDT")
    starting_balance = float(redacted_cfg.get("dry_run_wallet") or 1000.0)
    max_open_trades = int(redacted_cfg.get("max_open_trades") or 10)

    max_daily_loss_pct = 3.0
    max_drawdown_pct = 10.0
    kill_switch_active = False
    try:
        rs_row = conn.execute(
            text(
                "SELECT max_open_trades, max_daily_loss_pct, max_drawdown_pct, kill_switch_active "
                "FROM app.runtime_settings WHERE id = 1"
            )
        ).first()
        if rs_row is not None:
            if rs_row[0] is not None:
                max_open_trades = int(rs_row[0])
            if rs_row[1] is not None:
                max_daily_loss_pct = float(rs_row[1])
            if rs_row[2] is not None:
                max_drawdown_pct = float(rs_row[2])
            kill_switch_active = bool(rs_row[3])
    except Exception:
        pass

    db_trades: list[dict[str, Any]] = []
    exists = conn.execute(text("SELECT to_regclass('freqtrade.trades')")).scalar()
    if exists is not None:
        rows = conn.execute(
            text(
                """
                SELECT
                    id, pair, is_open, amount, open_rate, close_rate,
                    close_profit, close_profit_abs, stake_amount, strategy,
                    open_date, close_date, stop_loss, fee_open
                FROM freqtrade.trades
                ORDER BY is_open DESC, id DESC
                LIMIT :limit
                """
            ),
            {"limit": max(1, min(limit, 200))},
        ).mappings()
        db_trades = [dict(r) for r in rows]

    ft_open_list, ft_balance, instruments_map = await asyncio.gather(
        fetch_freqtrade_open_trades(),
        fetch_freqtrade_balance(),
        fetch_bybit_spot_instruments(),
    )

    ft_open_by_id: dict[int, dict[str, Any]] = {}
    if ft_open_list:
        for item in ft_open_list:
            tid = item.get("trade_id")
            if isinstance(tid, int):
                ft_open_by_id[tid] = item

    live_trades: list[LiveTradeItem] = []
    closed_count = 0
    win_count = 0
    loss_count = 0
    realized_pnl_abs = 0.0
    unrealized_pnl_abs = 0.0
    in_trades_stake = 0.0
    in_trades_value = 0.0
    active_count = 0

    for row in db_trades:
        is_open = bool(row["is_open"])
        stake_amt = float(row["stake_amount"] or 0.0)
        cur_rate: float | None = None
        cur_profit_pct: float | None = None
        cur_profit_abs: float | None = None

        if is_open:
            active_count += 1
            in_trades_stake += stake_amt
            ft_live = ft_open_by_id.get(int(row["id"]))
            if ft_live:
                raw_rate = ft_live.get("current_rate")
                raw_ratio = ft_live.get("profit_ratio")
                raw_abs = ft_live.get("profit_abs")
                if raw_rate is not None:
                    cur_rate = float(raw_rate)
                if raw_ratio is not None:
                    cur_profit_pct = round(float(raw_ratio) * 100.0, 2)
                if raw_abs is not None:
                    cur_profit_abs = round(float(raw_abs), 4)
                    unrealized_pnl_abs += cur_profit_abs
            in_trades_value += stake_amt + (cur_profit_abs or 0.0)
        else:
            closed_count += 1
            cp_abs = float(row["close_profit_abs"] or 0.0)
            cp_ratio = row["close_profit"]
            realized_pnl_abs += cp_abs
            if (cp_ratio is not None and float(cp_ratio) > 0) or cp_abs > 0:
                win_count += 1
            else:
                loss_count += 1

        stop_loss_val = float(row["stop_loss"]) if row.get("stop_loss") is not None else None
        fee_open_val = float(row["fee_open"]) if row.get("fee_open") is not None else None
        if is_open and ft_open_by_id.get(int(row["id"])):
            ft_live = ft_open_by_id[int(row["id"])]
            if ft_live.get("stop_loss_abs") is not None:
                stop_loss_val = float(ft_live["stop_loss_abs"])
        open_rate_f = float(row["open_rate"] or 0.0)
        sl_pct = (
            round(((stop_loss_val - open_rate_f) / open_rate_f) * 100.0, 2)
            if (stop_loss_val is not None and open_rate_f > 0)
            else None
        )
        inst = instruments_map.get(str(row["pair"]).replace("/", ""), {})
        base_row = {k: v for k, v in row.items() if k not in ("stop_loss", "fee_open")}

        live_trades.append(
            LiveTradeItem(
                **base_row,
                current_rate=cur_rate,
                current_profit_pct=cur_profit_pct,
                current_profit_abs=cur_profit_abs,
                stop_loss=stop_loss_val,
                stop_loss_pct=sl_pct,
                fee_open=fee_open_val,
                min_qty=inst.get("min_qty"),
                min_notional_usdt=inst.get("min_notional_usdt"),
                tick_size=inst.get("tick_size"),
                step_size=inst.get("step_size"),
            )
        )

    # Приоритет — живой баланс из Freqtrade /api/v1/balance, иначе расчёт по БД
    free_balance = max(0.0, starting_balance + realized_pnl_abs - in_trades_stake)
    total_balance = free_balance + in_trades_value
    if ft_balance:
        currencies = ft_balance.get("currencies") or []
        stake_entry = next(
            (c for c in currencies if str(c.get("currency", "")).upper() == stake_currency.upper()),
            None,
        )
        if stake_entry is not None and stake_entry.get("free") is not None:
            free_balance = float(stake_entry["free"])
        if ft_balance.get("total") is not None:
            total_balance = float(ft_balance["total"])
            in_trades_value = max(0.0, total_balance - free_balance)

    if total_balance > 0:
        for lt in live_trades:
            if lt.is_open:
                pos_val = lt.stake_amount + (lt.current_profit_abs or 0.0)
                lt.portfolio_share_pct = round((pos_val / total_balance) * 100.0, 2)

    total_profit_abs = total_balance - starting_balance
    total_profit_pct = (
        (total_profit_abs / starting_balance) * 100.0 if starting_balance > 0 else 0.0
    )
    win_rate_pct = (
        round((win_count / closed_count) * 100.0, 1) if closed_count > 0 else None
    )

    return PortfolioSummaryResponse(
        stake_currency=stake_currency,
        starting_balance=round(starting_balance, 2),
        total_balance=round(total_balance, 2),
        free_balance=round(free_balance, 2),
        in_trades_balance=round(in_trades_value, 2),
        active_trades_count=active_count,
        max_open_trades=max_open_trades,
        closed_trades_count=closed_count,
        winning_trades_count=win_count,
        losing_trades_count=loss_count,
        win_rate_pct=win_rate_pct,
        total_profit_abs=round(total_profit_abs, 2),
        total_profit_pct=round(total_profit_pct, 2),
        max_daily_loss_pct=max_daily_loss_pct,
        max_drawdown_pct=max_drawdown_pct,
        kill_switch_active=kill_switch_active,
        trades=live_trades,
        updated_at=datetime.now(timezone.utc),
    )


def _sleeve_key_from_enter_tag(enter_tag: str | None) -> str:
    from tradeai_shared.sleeve_policy import sleeve_from_tag

    return sleeve_from_tag(enter_tag) or "s1_liq5m_softshock"


@app.get("/api/v1/portfolio/sleeves")
async def portfolio_sleeves(conn: Connection = Depends(get_db_connection)) -> dict[str, Any]:
    """Read-only отчёт по раздельным виртуальным бюджетам рукавов мульти-стратегии."""
    from tradeai_shared.sleeve_policy import SLEEVE_SPECS

    redacted_cfg, _ = _load_safety_state()
    total_wallet = float(redacted_cfg.get("dry_run_wallet") or 100.0)
    stats: dict[str, dict[str, Any]] = {
        spec.key: {
            "sleeve": spec.key,
            "title": spec.title,
            "description": spec.description,
            "allocated_budget_usdt": round(total_wallet * spec.weight, 2),
            "max_slots": spec.max_slots,
            "realized_pnl_usdt": 0.0,
            "in_trades_stake_usdt": 0.0,
            "equity_usdt": round(total_wallet * spec.weight, 2),
            "free_budget_usdt": round(total_wallet * spec.weight, 2),
            "open_trades": 0,
            "closed_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": None,
            "gross_win_usdt": 0.0,
            "gross_loss_usdt": 0.0,
            "profit_factor": None,
            "shadow_or_taken_signals_24h": 0,
        }
        for spec in SLEEVE_SPECS
    }

    if conn.execute(text("SELECT to_regclass('freqtrade.trades')")).scalar() is not None:
        rows = conn.execute(
            text(
                """
                SELECT enter_tag, is_open, stake_amount, close_profit_abs, close_profit
                FROM freqtrade.trades
                """
            )
        ).mappings()
        for r in rows:
            s_key = _sleeve_key_from_enter_tag(r["enter_tag"])
            item = stats[s_key]
            stake = float(r["stake_amount"] or 0.0)
            if r["is_open"]:
                item["open_trades"] += 1
                item["in_trades_stake_usdt"] += stake
            else:
                item["closed_trades"] += 1
                pnl = float(r["close_profit_abs"] or 0.0)
                item["realized_pnl_usdt"] += pnl
                if pnl > 0 or (r["close_profit"] is not None and float(r["close_profit"]) > 0):
                    item["wins"] += 1
                    item["gross_win_usdt"] += max(0.0, pnl)
                else:
                    item["losses"] += 1
                    item["gross_loss_usdt"] += abs(min(0.0, pnl))

    if conn.execute(text("SELECT to_regclass('freqtrade.strategy_sleeve_signals')")).scalar() is not None:
        sig_rows = conn.execute(
            text(
                """
                SELECT sleeve, COUNT(*)::int AS cnt
                FROM freqtrade.strategy_sleeve_signals
                WHERE created_at >= NOW() - INTERVAL '24 hours'
                GROUP BY sleeve
                """
            )
        ).mappings()
        for sr in sig_rows:
            if sr["sleeve"] in stats:
                stats[sr["sleeve"]]["shadow_or_taken_signals_24h"] = int(sr["cnt"])

    out = []
    for spec in SLEEVE_SPECS:
        it = stats[spec.key]
        equity = max(0.0, it["allocated_budget_usdt"] + it["realized_pnl_usdt"])
        free = max(0.0, equity - it["in_trades_stake_usdt"])
        closed = it["closed_trades"]
        gw, gl = it["gross_win_usdt"], it["gross_loss_usdt"]
        pf = round(gw / gl, 2) if gl > 1e-9 else (None if gw == 0 else 99.0)
        it["realized_pnl_usdt"] = round(it["realized_pnl_usdt"], 4)
        it["in_trades_stake_usdt"] = round(it["in_trades_stake_usdt"], 4)
        it["equity_usdt"] = round(equity, 4)
        it["free_budget_usdt"] = round(free, 4)
        it["win_rate_pct"] = round((it["wins"] / closed) * 100.0, 1) if closed > 0 else None
        it["profit_factor"] = pf
        it.pop("gross_win_usdt", None)
        it.pop("gross_loss_usdt", None)
        out.append(it)

    return {
        "total_wallet_usdt": round(total_wallet, 2),
        "sleeves": out,
        "updated_at": datetime.now(timezone.utc),
    }


@app.get("/api/v1/market/candles", response_model=MarketCandlesResponse)
async def market_candles(
    pair: str = "BTC/USDT",
    timeframe: str = "4h",
    limit: int = 120,
) -> MarketCandlesResponse:
    """Read-only получение актуальных спотовых свечей Bybit для пар из whitelist."""
    _, report = _load_safety_state()
    if pair not in report.pair_whitelist:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Пара {pair} не входит в разрешённый whitelist.",
        )
    if timeframe not in BYBIT_INTERVAL_MAP:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Неподдерживаемый таймфрейм: {timeframe}. Доступны: {', '.join(BYBIT_INTERVAL_MAP)}.",
        )
    try:
        data = await fetch_bybit_candles(pair=pair, timeframe=timeframe, limit=limit)
    except Exception as exc:
        logger.warning(
            "Ошибка получения свечей Bybit (%s, %s): %s: %s",
            pair,
            timeframe,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Не удалось получить свечи Bybit ({type(exc).__name__}).",
        ) from exc
    return MarketCandlesResponse(**data)


@app.get("/api/v1/market/pulse", response_model=MarketPulseResponse)
async def market_pulse(timeframe: str = "4h") -> MarketPulseResponse:
    """Read-only накопительный импульс и % изменения по всем парам whitelist."""
    _, report = _load_safety_state()
    if timeframe not in BYBIT_INTERVAL_MAP:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Неподдерживаемый таймфрейм: {timeframe}. Доступны: {', '.join(BYBIT_INTERVAL_MAP)}.",
        )
    data = await fetch_bybit_market_pulse(pairs=report.pair_whitelist, timeframe=timeframe)
    return MarketPulseResponse(**data)


app.include_router(scanner_router)
app.include_router(risk_admission_router)
app.include_router(risk_context_router)
app.include_router(news_router)
app.include_router(ai_router)
app.include_router(operator_logs_router)
