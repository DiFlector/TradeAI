from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.engine import Connection

from tradeai_backend.db import get_db_connection

router = APIRouter(prefix="/api/v1/risk", tags=["risk"])
logger = logging.getLogger(__name__)


class RiskEntryDecision(BaseModel):
    pair: str
    allowed: bool
    reasons: list[str]
    checked_at: datetime
    expires_at: datetime
    entry_tag: str | None = None
    risk_context_id: int | None = None


class RiskAdmissionResponse(BaseModel):
    # Глобальная готовность не является разрешением конкретного ордера.
    state: Literal["unknown", "blocked", "ready"] = "unknown"
    entry_allowed: Literal[False] = False
    risk_ready: bool = False
    context_id: int | None = None
    context_observed_at: datetime | None = None
    context_expires_at: datetime | None = None
    last_entry_decision: RiskEntryDecision | None = None
    operator_entries_enabled: bool | None = None
    kill_switch_active: bool | None = None
    ai_signal_mode: str | None = None
    reasons: list[str]
    reported_at: datetime


def _load_readiness_context(conn: Connection):
    # Импорт при вызове позволяет безопасно вернуть unknown в переходный
    # период, если сборщик или его миграция ещё недоступны.
    from tradeai_backend.routers.risk_context import load_current_risk_context
    return load_current_risk_context(conn)


def _last_entry_decision(conn: Connection, now: datetime) -> RiskEntryDecision | None:
    """Только фактическое решение Freqtrade, пока его срок не истёк."""
    try:
        # При недоступной таблице откатываем только savepoint, не портя
        # транзакцию чтения настроек и readiness.
        with conn.begin_nested():
            row = conn.execute(
                text("""SELECT pair, allowed, reasons, checked_at, expires_at, entry_tag, risk_context_id
                        FROM freqtrade.risk_entry_decisions
                        WHERE checked_at <= :now AND expires_at > :now
                        ORDER BY checked_at DESC, id DESC LIMIT 1"""),
                {"now": now},
            ).mappings().first()
        if row is None:
            return None
        item = dict(row)
        if type(item.get("allowed")) is not bool or not isinstance(item.get("reasons"), list):
            return None
        checked, expires = item.get("checked_at"), item.get("expires_at")
        if not isinstance(checked, datetime) or not isinstance(expires, datetime) or checked.utcoffset() is None or expires.utcoffset() is None or not checked <= now < expires:
            return None
        return RiskEntryDecision(**item)
    except Exception as exc:
        logger.debug("Решение Freqtrade недоступно (%s)", type(exc).__name__)
        return None


@router.get("/admission", response_model=RiskAdmissionResponse)
def risk_admission(conn: Connection = Depends(get_db_connection)) -> RiskAdmissionResponse:
    """Не выдаёт настройки оператора за фактическое решение Freqtrade о входе.

    Пока стратегия не публикует проверяемый свежий снимок риск-проверок,
    положительный допуск никогда не подтверждается этим API.
    """
    row = conn.execute(
        text(
            """SELECT kill_switch_active, dry_run_entries_enabled, ai_signal_mode
               FROM app.runtime_settings WHERE id = 1"""
        )
    ).mappings().first()
    now = datetime.now(timezone.utc)
    reasons = []
    kill = entries = mode = None
    if row is None:
        reasons.insert(0, "Настройки оператора недоступны.")
    else:
        kill = row["kill_switch_active"] if type(row["kill_switch_active"]) is bool else None
        entries = row["dry_run_entries_enabled"] if type(row["dry_run_entries_enabled"]) is bool else None
        mode = row["ai_signal_mode"] if row["ai_signal_mode"] in ("off", "veto", "signal", "confluence", "hybrid") else None
        if kill is True:
            reasons.insert(0, "Активен Kill Switch.")
        if entries is False:
            reasons.insert(0, "Оператор отключил виртуальные входы.")
        if kill is None or entries is None or mode is None:
            reasons.insert(0, "Настройки оператора неполны или некорректны.")
    context = None
    try:
        with conn.begin_nested():
            context = _load_readiness_context(conn)
    except Exception as exc:
        logger.debug("Риск-контекст недоступен (%s)", type(exc).__name__)
    if context is not None and hasattr(context, "model_dump"):
        context = context.model_dump()
    if not isinstance(context, dict):
        context = {}
    observed, expires = context.get("observed_at"), context.get("expires_at")
    context_id = context.get("id")
    valid_time = (
        isinstance(observed, datetime) and observed.utcoffset() is not None
        and isinstance(expires, datetime) and expires.utcoffset() is not None
        and observed <= now < expires and now - observed <= timedelta(seconds=60)
    )
    context_ready = (
        valid_time and type(context_id) is int and context_id > 0
        and context.get("environment") == "dry_run" and context.get("data_ready") is True
        and isinstance(context.get("state_fingerprint"), str) and bool(context["state_fingerprint"])
        and isinstance(context.get("config_fingerprint"), str) and bool(context["config_fingerprint"])
    )
    if not context_ready:
        reported_reasons = context.get("reasons")
        if isinstance(reported_reasons, list):
            reasons.extend(reason for reason in reported_reasons if isinstance(reason, str) and reason)
        if not reasons:
            reasons.append("Фактические риск-данные и исторический максимум портфеля не подтверждены.")
    risk_ready = bool(context_ready and kill is False and entries is True and mode is not None)
    state = "blocked" if kill is True or entries is False else "ready" if risk_ready else "unknown"
    return RiskAdmissionResponse(
        state=state,
        risk_ready=risk_ready,
        context_id=context_id if type(context_id) is int and context_id > 0 else None,
        context_observed_at=observed if isinstance(observed, datetime) and observed.utcoffset() is not None else None,
        context_expires_at=expires if isinstance(expires, datetime) and expires.utcoffset() is not None else None,
        last_entry_decision=_last_entry_decision(conn, now),
        operator_entries_enabled=entries,
        kill_switch_active=kill,
        ai_signal_mode=mode,
        reasons=reasons,
        reported_at=now,
    )
