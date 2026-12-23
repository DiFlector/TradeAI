from __future__ import annotations

import datetime as _dt
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from fastapi import APIRouter, Cookie, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.engine import Connection

from tradeai_backend.ai_chat_service import ChatTurnInProgressError, MODEL_ALIASES, create_chat_session, process_chat_turn
from tradeai_backend.auth import SESSION_COOKIE_NAME, verify_session_token
from tradeai_backend.clients.freqtrade_ro import BYBIT_INTERVAL_MAP
from tradeai_backend.config import settings
from tradeai_backend.db import get_db_connection, get_engine
from tradeai_backend.news_trade_risk import load_news_trade_risk
from tradeai_shared.ai_analysis_service import analyze_symbol
from tradeai_shared.ai_signal_gate import (
    AISignalGateDecision,
    AISignalGateInput,
    evaluate_ai_signal_gate,
)
from tradeai_shared.market_freshness import snapshot_is_fresh
from tradeai_shared.entry_liquidity import evaluate_ai_entry_liquidity
from tradeai_shared.analytics_schemas import (
    AIAnalysisRecord,
    AIChatMessageItem,
    AIChatSendRequest,
    AIChatSessionItem,
    AIWatchlistItem,
    LLMQuotaPolicy,
    LLMQuotaPolicyUpdate,
)
from tradeai_shared.llm_client import (
    LLMChatOnlyViolationError,
    LLMError,
    LLMNotConfiguredError,
    LLMQuotaExceededError,
    LLMRateLimitError,
    list_quota_decisions,
)

router = APIRouter(prefix="/api/v1/ai", tags=["ai"])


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


def _normalize_symbol(raw: str) -> str:
    cleaned = raw.strip().upper().replace("-", "/")
    if "/" not in cleaned and cleaned.endswith("USDT") and len(cleaned) > 4:
        cleaned = f"{cleaned[:-4]}/USDT"
    return cleaned


@router.get("/gate/{symbol:path}", response_model=AISignalGateDecision)
def evaluate_ai_gate_for_symbol(
    symbol: str,
    entry_type: Literal["technical", "ai"] = "technical",
    timeframe: Literal["4h"] = "4h",
    conn: Connection = Depends(get_db_connection),
) -> AISignalGateDecision:
    """Read-only оценка допуска входа по AI-сигналу (Режимы 2А veto / 2Б signal, fail-closed)."""
    normalized = _normalize_symbol(symbol)
    now_utc = datetime.now(timezone.utc)

    rs = conn.execute(
        text("SELECT ai_signal_mode FROM app.runtime_settings WHERE id = 1")
    ).first()
    if not rs or rs[0] not in ("off", "veto", "signal", "confluence", "hybrid"):
        return AISignalGateDecision(allowed=False, mode="veto", vetoed=True, reason="Fail-closed: режим AI неизвестен.")
    mode = str(rs[0])
    if mode == "off":
        return evaluate_ai_signal_gate(AISignalGateInput(symbol=normalized, mode="off", entry_type=entry_type, now_utc=now_utc))

    hb = conn.execute(
        text(
            "SELECT status, updated_at FROM app.service_heartbeats WHERE service_name = 'ai-worker'"
        )
    ).mappings().first()
    worker_healthy = bool(
        hb is not None
        and hb["status"] == "healthy"
        and hb["updated_at"] is not None
        and hb["updated_at"] <= now_utc
        and (now_utc - hb["updated_at"]) <= timedelta(minutes=3)
    )

    try:
        news_risk = load_news_trade_risk(conn, now_utc=now_utc)
    except Exception:
        return AISignalGateDecision(allowed=False, mode=mode, vetoed=True,
                                    reason="Fail-closed: оценка новостного риска Qwen недоступна.")
    if news_risk["state"] != "ready":
        return AISignalGateDecision(allowed=False, mode=mode, vetoed=True,
                                    reason=f"Fail-closed: {news_risk['reason']}.")
    news_block = news_risk["blocked"].get(normalized)
    if news_block:
        return AISignalGateDecision(allowed=False, mode=mode, vetoed=True,
            reason=f"Qwen-новости #{news_block['news_id']}: {news_block['reason']} ({news_block['title'][:100]}).")

    latest_ai = conn.execute(
        text(
            """
            SELECT a.id, a.action, a.confidence, a.risk_check_passed, a.expires_at,
                   a.created_at AS analysis_created_at, s.timeframe, s.price,
                   s.spread_pct, s.volume_24h_usdt, s.candle_close_at, s.ticker_at,
                   s.ticker_received_at, s.price_source, s.data_quality_valid
            FROM app.ai_analyses a
            LEFT JOIN app.scanner_results s ON s.id = a.source_snapshot_id
            WHERE a.symbol = :symbol AND a.timeframe = :timeframe AND a.created_at <= :now
            ORDER BY a.created_at DESC
            LIMIT 1
            """
        ),
        {"symbol": normalized, "timeframe": timeframe, "now": now_utc},
    ).mappings().first()

    if latest_ai is not None:
        analysis_at = latest_ai["analysis_created_at"]
        if mode in ("veto", "confluence") or (mode == "hybrid" and entry_type == "technical"):
            if not isinstance(analysis_at, _dt.datetime) or analysis_at.tzinfo is None or (now_utc - analysis_at.astimezone(timezone.utc)) > timedelta(hours=4):
                latest_ai = None
            elif not snapshot_is_fresh(latest_ai, analysis_at, timeframe):
                if mode == "veto":
                    return AISignalGateDecision(allowed=False, mode=mode, vetoed=True, analysis_id=latest_ai["id"], analysis_action=latest_ai["action"], reason="Fail-closed: данные AI-разбора недоступны или устарели.")
                latest_ai = None
        elif not snapshot_is_fresh(latest_ai, analysis_at, timeframe) or not snapshot_is_fresh(latest_ai, now_utc, timeframe):
            return AISignalGateDecision(allowed=False, mode=mode, vetoed=True, analysis_id=latest_ai["id"], analysis_action=latest_ai["action"], reason="Fail-closed: данные AI-разбора недоступны или устарели.")

    gate_in = AISignalGateInput(
        symbol=normalized,
        mode=mode,  # type: ignore[arg-type]
        entry_type=entry_type,
        now_utc=now_utc,
        ai_state_known=True,
        ai_worker_healthy=worker_healthy,
        has_high_negative_news=False,
        high_negative_news_title="",
        analysis_id=int(latest_ai["id"]) if latest_ai else None,
        analysis_action=latest_ai["action"] if latest_ai else None,
        analysis_confidence=float(latest_ai["confidence"]) if latest_ai else None,
        analysis_risk_check_passed=bool(latest_ai["risk_check_passed"]) if latest_ai else False,
        analysis_expires_at=latest_ai["expires_at"] if latest_ai else None,
    )
    decision = evaluate_ai_signal_gate(gate_in)
    if decision.allowed and (mode == "signal" or (mode == "hybrid" and entry_type == "ai")) and latest_ai is not None:
        liquidity = evaluate_ai_entry_liquidity(latest_ai["volume_24h_usdt"], latest_ai["spread_pct"])
        if not liquidity.allowed:
            decision.allowed = False
            decision.vetoed = True
            decision.signal_triggered = False
            decision.reason = f"AI-вход #{latest_ai['id']} отклонён: {liquidity.reason}"
    if decision.allowed and any(event["symbol"] == normalized for event in news_risk["positive_events"]):
        decision.reason += " Qwen отметил позитивное событие; остальные проверки обязательны."
    if latest_ai:
        decision.analysis_action = latest_ai["action"]
        decision.analysis_created_at = latest_ai["analysis_created_at"]
        decision.analysis_expires_at = latest_ai["expires_at"]
        decision.market_spread_pct = latest_ai["spread_pct"]
        decision.market_volume_24h_usdt = latest_ai["volume_24h_usdt"]
    return decision


@router.get("/analyses", response_model=list[AIAnalysisRecord])
def list_ai_analyses(
    symbol: str | None = None,
    action: str | None = None,
    limit: int = Query(default=30, ge=1, le=200),
    conn: Connection = Depends(get_db_connection),
) -> list[AIAnalysisRecord]:
    """История структурированных AI-разборов (read-only)."""
    if action is not None and action.upper() not in {"BUY", "SELL", "HOLD"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Недопустимое значение action. Доступны: BUY, SELL, HOLD.",
        )
    clauses = ["1=1"]
    params: dict[str, object] = {"limit": limit}
    if symbol:
        clauses.append("symbol = :symbol")
        params["symbol"] = _normalize_symbol(symbol)
    if action:
        clauses.append("action = :action")
        params["action"] = action.upper()

    rows = conn.execute(
        text(
            f"""
            SELECT id, symbol, timeframe, provider, model, trigger_source,
                   action, confidence, market_regime,
                   entry_price, watch_entry_min, watch_entry_max, watch_setup_type,
                   take_profit, stop_loss, invalidation_price,
                   time_horizon, risk_reward_ratio, reasoning,
                   bullish_factors, bearish_factors, invalidation_conditions,
                   risk_check_passed, risk_check_notes, used_web_search,
                   prompt_tokens, completion_tokens, expires_at, created_at
            FROM app.ai_analyses
            WHERE {' AND '.join(clauses)}
            ORDER BY created_at DESC
            LIMIT :limit
            """
        ),
        params,
    ).mappings().all()
    return [AIAnalysisRecord(**dict(r)) for r in rows]


@router.get("/entry-diagnostics")
def get_ai_entry_diagnostics(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=10000),
    conn: Connection = Depends(get_db_connection),
) -> list[dict[str, Any]]:
    """BUY и доказательства: снимок при анализе, текущий гейт и записи Freqtrade.

    Историческую проверку снимка нельзя выдавать за фактически записанный отказ.
    """
    now_utc = datetime.now(timezone.utc)
    rows = conn.execute(text("""
        SELECT a.id, a.symbol, a.timeframe, a.created_at, a.expires_at, a.confidence,
               a.risk_check_passed, a.risk_check_notes, a.source_snapshot_id,
               s.timeframe AS snapshot_timeframe, s.price, s.volume_24h_usdt, s.spread_pct,
               s.candle_close_at, s.ticker_at, s.ticker_received_at,
               s.price_source, s.data_quality_valid,
               latest.id AS latest_id, latest.action AS latest_action,
               d.allowed AS freqtrade_allowed, d.reasons AS freqtrade_reasons,
               d.checked_at AS freqtrade_checked_at,
               c.claimed_at, c.reconciliation_status,
               t.id AS trade_id, t.is_open AS trade_is_open
        FROM app.ai_analyses a
        LEFT JOIN app.scanner_results s ON s.id = a.source_snapshot_id
        LEFT JOIN LATERAL (
            SELECT id, action FROM app.ai_analyses
            WHERE symbol=a.symbol AND timeframe=a.timeframe AND created_at <= :now
            ORDER BY created_at DESC, id DESC LIMIT 1
        ) latest ON TRUE
        LEFT JOIN LATERAL (
            SELECT allowed, reasons, checked_at FROM freqtrade.risk_entry_decisions
            WHERE entry_tag = 'ai_' || a.id::text AND pair=a.symbol AND checked_at <= :now
            ORDER BY checked_at DESC, id DESC LIMIT 1
        ) d ON TRUE
        LEFT JOIN freqtrade.ai_signal_consumptions c ON c.analysis_id=a.id AND c.pair=a.symbol AND c.claimed_at <= :now
        LEFT JOIN LATERAL (
            SELECT id, is_open FROM freqtrade.trades
            WHERE enter_tag = 'ai_' || a.id::text AND pair=a.symbol
            ORDER BY id DESC LIMIT 1
        ) t ON TRUE
        WHERE a.action='BUY' AND a.created_at <= :now
        ORDER BY a.created_at DESC, a.id DESC LIMIT :limit OFFSET :offset
    """), {"limit": limit, "offset": offset, "now": now_utc}).mappings().all()
    results: list[dict[str, Any]] = []
    for row in rows:
        snapshot = {
            "timeframe": row["snapshot_timeframe"], "price": row["price"],
            "volume_24h_usdt": row["volume_24h_usdt"], "spread_pct": row["spread_pct"],
            "candle_close_at": row["candle_close_at"], "ticker_at": row["ticker_at"],
            "ticker_received_at": row["ticker_received_at"], "price_source": row["price_source"],
            "data_quality_valid": row["data_quality_valid"],
        }
        known = row["source_snapshot_id"] is not None and snapshot_is_fresh(snapshot, row["created_at"], row["timeframe"])
        liquidity = evaluate_ai_entry_liquidity(row["volume_24h_usdt"], row["spread_pct"]) if known else None
        current_gate = None
        if row["latest_id"] == row["id"]:
            current_gate = evaluate_ai_gate_for_symbol(row["symbol"], entry_type="ai", timeframe=row["timeframe"], conn=conn).model_dump()
        results.append({
            "analysis_id": row["id"], "symbol": row["symbol"], "created_at": row["created_at"],
            "expires_at": row["expires_at"], "confidence": row["confidence"],
            "risk_check_passed": row["risk_check_passed"],
            "risk_check_notes": row["risk_check_notes"] if isinstance(row["risk_check_notes"], list) else [],
            "snapshot": {"id": row["source_snapshot_id"], "verified_at_analysis": bool(known),
                         "volume_24h_usdt": row["volume_24h_usdt"], "spread_pct": row["spread_pct"],
                         "ticker_at": row["ticker_at"]},
            "liquidity_at_analysis": {"allowed": liquidity.allowed, "reason": liquidity.reason} if liquidity else None,
            "latest_analysis_id": row["latest_id"], "latest_action": row["latest_action"],
            "current_gate": current_gate,
            "freqtrade_risk_decision": {"allowed": row["freqtrade_allowed"],
                                        "reasons": row["freqtrade_reasons"] if isinstance(row["freqtrade_reasons"], list) else [],
                                        "checked_at": row["freqtrade_checked_at"]} if row["freqtrade_checked_at"] else None,
            "claim": {"claimed_at": row["claimed_at"], "status": row["reconciliation_status"]} if row["claimed_at"] else None,
            "trade": {"id": row["trade_id"], "is_open": row["trade_is_open"]} if row["trade_id"] else None,
        })
    return results


@router.get("/watchlist", response_model=list[AIWatchlistItem])
def list_ai_watchlist(
    status_filter: str = Query(default="watching", alias="status"),
    limit: int = Query(default=30, ge=1, le=100),
    conn: Connection = Depends(get_db_connection),
) -> list[AIWatchlistItem]:
    """Список пар в приоритетном Watchlist (ожидание целевой зоны / отмены по invalidation)."""
    allowed = {"watching", "triggered", "invalidated", "expired", "active", "all"}
    if status_filter not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Недопустимый статус watchlist: {status_filter}.",
        )
    where_sql = (
        "1=1" if status_filter == "all" else
        "(w.status='watching' OR (w.status='triggered' AND EXISTS (SELECT 1 FROM app.ai_recheck_events e WHERE e.event_type='watchlist' AND e.source_id=w.id AND e.status IN ('pending','running'))))"
        if status_filter == "active" else "w.status = :status"
    )
    params: dict[str, object] = {"limit": limit}
    if status_filter not in ("all", "active"):
        params["status"] = status_filter

    rows = conn.execute(
        text(
            f"""
            SELECT w.id, w.symbol, w.analysis_id, w.status, w.setup_type,
                   w.target_entry_min, w.target_entry_max, w.reference_price,
                   w.invalidation_price, w.upper_invalidation_price,
                   w.zone_touched_at, w.zone_touched_price,
                   w.reason, w.resolution_note,
                   w.expires_at, w.last_checked_at, w.resolved_at, w.created_at,
                   latest_sr.price AS current_price,
                   (SELECT e.status FROM app.ai_recheck_events e WHERE e.event_type='watchlist' AND e.source_id=w.id ORDER BY e.id DESC LIMIT 1) AS recheck_status
            FROM app.ai_watchlist w
            LEFT JOIN LATERAL (
                SELECT sr.price
                FROM app.scanner_results sr
                WHERE sr.symbol = w.symbol AND sr.timeframe = '4h'
                ORDER BY sr.created_at DESC
                LIMIT 1
            ) latest_sr ON TRUE
            WHERE {where_sql}
            ORDER BY w.created_at DESC
            LIMIT :limit
            """
        ),
        params,
    ).mappings().all()
    items: list[AIWatchlistItem] = []
    for r in rows:
        item_data = dict(r)
        cur = item_data.get("current_price")
        z_min = item_data.get("target_entry_min")
        z_max = item_data.get("target_entry_max")
        dist: float | None = None
        if cur is not None and cur > 0 and z_min is not None and z_max is not None:
            if cur < z_min:
                dist = round(((cur - z_min) / cur) * 100.0, 2)
            elif cur > z_max:
                dist = round(((cur - z_max) / cur) * 100.0, 2)
            else:
                dist = 0.0
        item_data["distance_to_zone_pct"] = dist
        items.append(AIWatchlistItem(**item_data))
    return items


@router.get("/quota")
def get_ai_quota_status(
    conn: Connection = Depends(get_db_connection),
) -> dict[str, Any]:
    """Возвращает текущее состояние лимитов RPM/TPM/RPD и резерва под автоанализ."""
    return {"items": list_quota_decisions(conn, category="chat")}


@router.patch("/quota/policy", response_model=LLMQuotaPolicy)
def update_ai_quota_policy(
    provider: str,
    model: str,
    payload: LLMQuotaPolicyUpdate,
    operator: str = Depends(_require_operator),
    conn: Connection = Depends(get_db_connection),
) -> LLMQuotaPolicy:
    """Обновляет лимиты и резерв под автоанализ для выбранной модели (только оператор)."""
    existing = conn.execute(
        text(
            """
            SELECT provider, model, enabled, chat_only, rpm_limit, tpm_limit, rpd_limit,
                   reserved_for_auto_rpd, reserved_for_auto_rpm, reset_timezone, cooldown_until
            FROM app.llm_quota_policies
            WHERE provider = :provider AND model = :model
            """
        ),
        {"provider": provider, "model": model},
    ).mappings().first()

    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Политика квот для {provider}/{model} не найдена.",
        )

    merged = dict(existing)
    for field_name, val in payload.model_dump(exclude_none=True).items():
        merged[field_name] = val

    try:
        validated = LLMQuotaPolicy(**merged)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    conn.execute(
        text(
            """
            UPDATE app.llm_quota_policies
            SET enabled = :enabled,
                rpm_limit = :rpm_limit,
                tpm_limit = :tpm_limit,
                rpd_limit = :rpd_limit,
                reserved_for_auto_rpd = :reserved_for_auto_rpd,
                reserved_for_auto_rpm = :reserved_for_auto_rpm,
                reset_timezone = :reset_timezone,
                updated_by = :updated_by,
                updated_at = NOW()
            WHERE provider = :provider AND model = :model
            """
        ),
        {
            "provider": validated.provider,
            "model": validated.model,
            "enabled": validated.enabled,
            "rpm_limit": validated.rpm_limit,
            "tpm_limit": validated.tpm_limit,
            "rpd_limit": validated.rpd_limit,
            "reserved_for_auto_rpd": validated.reserved_for_auto_rpd,
            "reserved_for_auto_rpm": validated.reserved_for_auto_rpm,
            "reset_timezone": validated.reset_timezone,
            "updated_by": operator,
        },
    )
    conn.commit()
    return validated


@router.post("/analyze/{symbol:path}", response_model=AIAnalysisRecord)
def run_manual_symbol_analysis(
    symbol: str,
    timeframe: str = "4h",
    model: str | None = None,
    use_web_search: bool = False,
    _operator: str = Depends(_require_operator),
) -> AIAnalysisRecord:
    """Запускает разовый AI-разбор пары из пула manual (не затрагивая резерв автоанализа)."""
    if timeframe not in BYBIT_INTERVAL_MAP:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Неподдерживаемый таймфрейм: {timeframe}.",
        )
    normalized = _normalize_symbol(symbol)
    try:
        return analyze_symbol(
            get_engine(),
            symbol=normalized,
            timeframe=timeframe,
            trigger_source="manual",
            category="manual",
            model=model,
            use_web_search=use_web_search,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except LLMNotConfiguredError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (LLMQuotaExceededError, LLMRateLimitError) as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except LLMChatOnlyViolationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


class CreateChatSessionRequest(BaseModel):
    title: str = Field(default="Новый диалог", min_length=1, max_length=120)
    provider: str | None = None
    model: str | None = None


class ChatSessionDetailResponse(BaseModel):
    session: AIChatSessionItem
    messages: list[AIChatMessageItem] = Field(default_factory=list)


class ChatTurnResponse(BaseModel):
    user_message: AIChatMessageItem
    assistant_message: AIChatMessageItem


@router.get("/chat/sessions", response_model=list[AIChatSessionItem])
def list_chat_sessions(
    limit: int = Query(default=25, ge=1, le=100),
    _operator: str = Depends(_require_operator),
    conn: Connection = Depends(get_db_connection),
) -> list[AIChatSessionItem]:
    rows = conn.execute(
        text(
            """
            SELECT s.id, s.title, s.provider, s.model, s.created_by, s.created_at, s.updated_at,
                   EXISTS (SELECT 1 FROM app.ai_chat_messages m WHERE m.session_id=s.id
                       AND m.role='user' AND m.context_summary->>'turn_status'='pending'
                       AND m.created_at >= NOW() - INTERVAL '15 minutes') AS pending
            FROM app.ai_chat_sessions s
            ORDER BY s.updated_at DESC, s.id DESC
            LIMIT :limit
            """
        ),
        {"limit": limit},
    ).mappings().all()
    return [AIChatSessionItem(**dict(r)) for r in rows]


@router.post("/chat/sessions", response_model=AIChatSessionItem, status_code=status.HTTP_201_CREATED)
def start_chat_session(
    payload: CreateChatSessionRequest | None = None,
    operator: str = Depends(_require_operator),
) -> AIChatSessionItem:
    req = payload or CreateChatSessionRequest()
    try:
        return create_chat_session(
            get_engine(),
            operator=operator,
            title=req.title,
            provider=req.provider,
            model=req.model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/chat/sessions/{session_id}", response_model=ChatSessionDetailResponse)
def get_chat_session(
    session_id: int,
    _operator: str = Depends(_require_operator),
    conn: Connection = Depends(get_db_connection),
) -> ChatSessionDetailResponse:
    sess = conn.execute(
        text(
            """
            SELECT s.id, s.title, s.provider, s.model, s.created_by, s.created_at, s.updated_at,
                   EXISTS (SELECT 1 FROM app.ai_chat_messages m WHERE m.session_id=s.id
                       AND m.role='user' AND m.context_summary->>'turn_status'='pending'
                       AND m.created_at >= NOW() - INTERVAL '15 minutes') AS pending
            FROM app.ai_chat_sessions s
            WHERE s.id = :sid
            """
        ),
        {"sid": session_id},
    ).mappings().first()
    if sess is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Сессия чата не найдена.")

    msgs = conn.execute(
        text(
            """
            SELECT id, session_id, role, command, provider, model, content,
                   used_web_search, prompt_tokens, completion_tokens, context_summary, created_at
            FROM app.ai_chat_messages
            WHERE session_id = :sid
            ORDER BY created_at ASC, id ASC
            """
        ),
        {"sid": session_id},
    ).mappings().all()
    messages = [AIChatMessageItem(**dict(m)) for m in msgs]
    for message in messages:
        if (message.role == "user" and message.context_summary.get("turn_status") == "pending"
                and message.created_at < datetime.now(timezone.utc) - timedelta(minutes=15)):
            message.context_summary["turn_status"] = "failed"
    return ChatSessionDetailResponse(
        session=AIChatSessionItem(**dict(sess)),
        messages=messages,
    )


@router.delete("/chat/sessions/{session_id}")
def delete_chat_session(
    session_id: int,
    _operator: str = Depends(_require_operator),
    conn: Connection = Depends(get_db_connection),
) -> dict[str, bool]:
    deleted_id = conn.execute(
        text("DELETE FROM app.ai_chat_sessions WHERE id = :sid RETURNING id"),
        {"sid": session_id},
    ).scalar_one_or_none()
    if deleted_id is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Сессия чата не найдена.")
    conn.commit()
    return {"deleted": True}


class ChatSessionModelUpdate(BaseModel):
    provider: Literal["gemini", "ollama"]
    model: str = Field(min_length=1, max_length=128)


@router.patch("/chat/sessions/{session_id}/model", response_model=AIChatSessionItem)
def update_chat_session_model(
    session_id: int,
    payload: ChatSessionModelUpdate,
    _operator: str = Depends(_require_operator),
    conn: Connection = Depends(get_db_connection),
) -> AIChatSessionItem:
    allowed = {pair for pair in MODEL_ALIASES.values() if pair[0] in {"gemini", "ollama"}}
    if (payload.provider, payload.model) not in allowed:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Недоступная модель чата.")
    row = conn.execute(
        text("""
            UPDATE app.ai_chat_sessions SET provider = :provider, model = :model, updated_at = NOW()
            WHERE id = :sid
            RETURNING id, title, provider, model, created_by, created_at, updated_at
        """),
        {"provider": payload.provider, "model": payload.model, "sid": session_id},
    ).mappings().first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Сессия чата не найдена.")
    conn.commit()
    return AIChatSessionItem(**dict(row))


@router.post("/chat/sessions/{session_id}/messages", response_model=ChatTurnResponse)
def send_chat_message(
    session_id: int,
    payload: AIChatSendRequest,
    _operator: str = Depends(_require_operator),
) -> ChatTurnResponse:
    try:
        user_msg, assistant_msg = process_chat_turn(
            get_engine(),
            session_id=session_id,
            user_content=payload.content,
            provider_override_name=payload.provider,
            model_override=payload.model,
            use_web_search=payload.use_web_search,
        )
        return ChatTurnResponse(user_message=user_msg, assistant_message=assistant_msg)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ChatTurnInProgressError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
