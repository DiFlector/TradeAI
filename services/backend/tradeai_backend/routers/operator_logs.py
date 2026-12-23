from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Cookie, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.engine import Connection

from tradeai_backend.auth import SESSION_COOKIE_NAME, verify_session_token
from tradeai_backend.config import settings
from tradeai_backend.db import get_db_connection

router = APIRouter(prefix="/api/v1/operator", tags=["operator"])
logger = logging.getLogger(__name__)

LogCategory = Literal["risk", "entry", "trade", "ai", "scanner", "watchlist", "news"]
LogSeverity = Literal["info", "warning", "error", "critical"]

_VALID_CATEGORIES: frozenset[str] = frozenset({"risk", "entry", "trade", "ai", "scanner", "watchlist", "news"})
_VALID_SEVERITIES: frozenset[str] = frozenset({"info", "warning", "error", "critical"})


class OperatorLogMessage(BaseModel):
    id: str
    timestamp: datetime
    category: LogCategory
    severity: LogSeverity
    important: bool = False
    source: str
    symbol: str | None = None
    title: str
    message: str
    tags: list[str] = Field(default_factory=list)


class OperatorLogsResponse(BaseModel):
    items: list[OperatorLogMessage] = Field(default_factory=list)
    total_available: int = 0
    important_count: int = 0
    counts_by_category: dict[str, int] = Field(default_factory=dict)
    updated_at: datetime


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


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_severity(raw: str | None) -> LogSeverity:
    val = (raw or "info").strip().lower()
    if val in _VALID_SEVERITIES:
        return val  # type: ignore[return-value]
    return "info"


def _safe_query_rows(conn: Connection, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        with conn.begin_nested():
            rows = conn.execute(text(sql), params).mappings().all()
            return [dict(r) for r in rows]
    except Exception as exc:
        logger.debug("Источник операторских логов временно недоступен (%s)", type(exc).__name__)
        return []


def _collect_risk_events(conn: Connection, per_source: int) -> list[OperatorLogMessage]:
    rows = _safe_query_rows(
        conn,
        """
        SELECT id, event_type, severity, kill_switch_active, message, metadata, created_at
        FROM app.risk_events
        ORDER BY created_at DESC, id DESC
        LIMIT :limit
        """,
        {"limit": per_source},
    )
    items: list[OperatorLogMessage] = []
    for row in rows:
        ts = _ensure_utc(row.get("created_at"))
        if ts is None:
            continue
        sev = _normalize_severity(row.get("severity"))
        ks = bool(row.get("kill_switch_active"))
        event_type = str(row.get("event_type") or "risk_event")
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        operator = str(meta.get("operator") or "").strip()
        tags = [event_type]
        if ks:
            tags.append("Kill Switch")
        if operator:
            tags.append(f"op:{operator}")
        important = ks or sev in ("warning", "error", "critical") or event_type == "kill_switch_toggled"
        title_map = {
            "kill_switch_toggled": "Переключение Kill Switch",
            "settings_updated": "Обновление настроек контура",
        }
        items.append(
            OperatorLogMessage(
                id=f"risk:{row['id']}",
                timestamp=ts,
                category="risk",
                severity="critical" if ks and sev == "info" else sev,
                important=important,
                source=operator or "risk-guard",
                title=title_map.get(event_type, f"Событие риска: {event_type}"),
                message=str(row.get("message") or ""),
                tags=tags,
            )
        )
    return items


def _collect_entry_decisions(conn: Connection, per_source: int) -> list[OperatorLogMessage]:
    rows = _safe_query_rows(
        conn,
        """
        SELECT id, pair, allowed, reasons, checked_at, entry_tag, risk_context_id
        FROM freqtrade.risk_entry_decisions
        ORDER BY checked_at DESC, id DESC
        LIMIT :limit
        """,
        {"limit": per_source},
    )
    items: list[OperatorLogMessage] = []
    for row in rows:
        ts = _ensure_utc(row.get("checked_at"))
        if ts is None:
            continue
        allowed = bool(row.get("allowed"))
        pair = str(row.get("pair") or "")
        reasons = row.get("reasons") if isinstance(row.get("reasons"), list) else []
        reason_text = "; ".join(str(r) for r in reasons if r) or ("Все проверки пройдены." if allowed else "Вход отклонён риск-фильтром.")
        tags = ["допуск" if allowed else "блокировка"]
        if row.get("entry_tag"):
            tags.append(str(row["entry_tag"]))
        items.append(
            OperatorLogMessage(
                id=f"entry:{row['id']}",
                timestamp=ts,
                category="entry",
                severity="info" if allowed else "warning",
                important=not allowed,
                source="freqtrade",
                symbol=pair or None,
                title=f"Проверка входа {pair}: {'разрешён' if allowed else 'отклонён'}",
                message=reason_text,
                tags=tags,
            )
        )
    return items


def _collect_trades(conn: Connection, per_source: int) -> list[OperatorLogMessage]:
    rows = _safe_query_rows(
        conn,
        """
        SELECT id, pair, is_open, amount, open_rate, close_rate,
               close_profit, close_profit_abs, stake_amount, strategy,
               open_date, close_date
        FROM freqtrade.trades
        ORDER BY COALESCE(close_date, open_date) DESC, id DESC
        LIMIT :limit
        """,
        {"limit": per_source},
    )
    items: list[OperatorLogMessage] = []
    for row in rows:
        pair = str(row.get("pair") or "")
        strategy = str(row.get("strategy") or "freqtrade")
        stake = float(row.get("stake_amount") or 0.0)
        open_rate = float(row.get("open_rate") or 0.0)
        is_open = bool(row.get("is_open"))
        open_ts = _ensure_utc(row.get("open_date"))
        close_ts = _ensure_utc(row.get("close_date"))

        if not is_open and close_ts is not None:
            profit_abs = float(row.get("close_profit_abs") or 0.0)
            profit_pct = float(row.get("close_profit") or 0.0) * 100.0
            close_rate = float(row.get("close_rate") or 0.0)
            sign = "+" if profit_abs >= 0 else ""
            items.append(
                OperatorLogMessage(
                    id=f"trade_close:{row['id']}",
                    timestamp=close_ts,
                    category="trade",
                    severity="warning" if profit_abs < 0 else "info",
                    important=True,
                    source="freqtrade",
                    symbol=pair or None,
                    title=f"Закрыта сделка #{row['id']} · {pair} ({sign}{profit_pct:.2f}%)",
                    message=(
                        f"Вход: {open_rate:g} → Выход: {close_rate:g} · "
                        f"PnL: {sign}{profit_abs:.2f} USDT · объём: {stake:.2f} USDT."
                    ),
                    tags=["dry-run", "закрыта", strategy],
                )
            )
        elif open_ts is not None:
            items.append(
                OperatorLogMessage(
                    id=f"trade_open:{row['id']}",
                    timestamp=open_ts,
                    category="trade",
                    severity="info",
                    important=True,
                    source="freqtrade",
                    symbol=pair or None,
                    title=f"Открыта сделка #{row['id']} · {pair}",
                    message=f"Цена входа: {open_rate:g} · ставка: {stake:.2f} USDT · стратегия: {strategy}.",
                    tags=["dry-run", "открыта", strategy],
                )
            )
    return items


def _collect_ai_analyses(conn: Connection, per_source: int) -> list[OperatorLogMessage]:
    rows = _safe_query_rows(
        conn,
        """
        SELECT id, symbol, timeframe, provider, model, trigger_source,
               action, confidence, market_regime, reasoning,
               risk_check_passed, created_at
        FROM app.ai_analyses
        ORDER BY created_at DESC, id DESC
        LIMIT :limit
        """,
        {"limit": per_source},
    )
    items: list[OperatorLogMessage] = []
    for row in rows:
        ts = _ensure_utc(row.get("created_at"))
        if ts is None:
            continue
        symbol = str(row.get("symbol") or "")
        action = str(row.get("action") or "HOLD").upper()
        conf = float(row.get("confidence") or 0.0)
        risk_ok = bool(row.get("risk_check_passed"))
        reasoning = str(row.get("reasoning") or "").strip()
        if len(reasoning) > 260:
            reasoning = reasoning[:257].rstrip() + "…"
        tags = [action, f"уверенность {round(conf * 100)}%" if conf <= 1.0 else f"уверенность {round(conf)}%", str(row.get("trigger_source") or "auto")]
        if not risk_ok:
            tags.append("risk-check fail")
        important = action in ("BUY", "SELL") or not risk_ok
        severity: LogSeverity = "warning" if not risk_ok else "info"
        items.append(
            OperatorLogMessage(
                id=f"ai:{row['id']}",
                timestamp=ts,
                category="ai",
                severity=severity,
                important=important,
                source=f"ai/{row.get('provider') or 'llm'}",
                symbol=symbol or None,
                title=f"AI-разбор {symbol} ({row.get('timeframe') or '4h'}): {action}",
                message=reasoning or f"Режим рынка: {row.get('market_regime') or '—'}.",
                tags=tags,
            )
        )
    return items


def _collect_scanner_runs(conn: Connection, per_source: int) -> list[OperatorLogMessage]:
    rows = _safe_query_rows(
        conn,
        """
        SELECT id, exchange, timeframe, pairs_scanned, duration_ms, status, error_message, created_at
        FROM app.scanner_runs
        ORDER BY created_at DESC, id DESC
        LIMIT :limit
        """,
        {"limit": per_source},
    )
    items: list[OperatorLogMessage] = []
    for row in rows:
        ts = _ensure_utc(row.get("created_at"))
        if ts is None:
            continue
        st = str(row.get("status") or "unknown")
        err = str(row.get("error_message") or "").strip()
        tf = str(row.get("timeframe") or "4h")
        pairs_cnt = int(row.get("pairs_scanned") or 0)
        dur_ms = int(row.get("duration_ms") or 0)
        failed = st in ("failed", "error") or bool(err)
        msg = err if err else f"Просканировано пар: {pairs_cnt} за {dur_ms / 1000.0:.1f}с (статус: {st})."
        items.append(
            OperatorLogMessage(
                id=f"scanner:{row['id']}",
                timestamp=ts,
                category="scanner",
                severity="error" if failed else "info",
                important=failed,
                source="ai-worker/scanner",
                title=f"Market Scanner #{row['id']} ({tf}): {st}",
                message=msg,
                tags=[tf, st],
            )
        )
    return items


def _collect_watchlist(conn: Connection, per_source: int) -> list[OperatorLogMessage]:
    rows = _safe_query_rows(
        conn,
        """
        SELECT id, symbol, status, setup_type, target_entry_min, target_entry_max,
               invalidation_price, upper_invalidation_price, zone_touched_at,
               reason, resolution_note, COALESCE(resolved_at, last_checked_at, created_at) AS event_at
        FROM app.ai_watchlist
        ORDER BY COALESCE(resolved_at, last_checked_at, created_at) DESC, id DESC
        LIMIT :limit
        """,
        {"limit": per_source},
    )
    items: list[OperatorLogMessage] = []
    for row in rows:
        ts = _ensure_utc(row.get("event_at"))
        if ts is None:
            continue
        symbol = str(row.get("symbol") or "")
        st = str(row.get("status") or "watching")
        setup_raw = str(row.get("setup_type") or "pullback")
        setup_ru = "пробой" if setup_raw == "breakout" else "откат"
        res_note = str(row.get("resolution_note") or "").strip()
        reason = str(row.get("reason") or "").strip()
        upper_inv = row.get("upper_invalidation_price")
        upper_txt = f", ↑ {upper_inv}" if upper_inv is not None else ""
        zone_desc = (
            f"Зона ({setup_ru}): {row.get('target_entry_min')}–{row.get('target_entry_max')} "
            f"(отмена ↓ {row.get('invalidation_price') or '—'}{upper_txt})."
        )
        msg_parts: list[str] = []
        if res_note:
            msg_parts.append(res_note + ".")
        if reason:
            msg_parts.append(reason)
        if not msg_parts:
            msg_parts.append(zone_desc)
        important = st in ("triggered", "invalidated")
        severity: LogSeverity = "warning" if st == "invalidated" else "info"
        tags = [st, setup_ru]
        if st == "watching" and row.get("zone_touched_at") is not None:
            tags.append("в зоне")
        items.append(
            OperatorLogMessage(
                id=f"watchlist:{row['id']}",
                timestamp=ts,
                category="watchlist",
                severity=severity,
                important=important,
                source="ai-worker/watchlist",
                symbol=symbol or None,
                title=f"Watchlist {symbol} ({setup_ru}): {st}",
                message=" ".join(msg_parts),
                tags=tags,
            )
        )
    return items


def _collect_important_news(conn: Connection, per_source: int) -> list[OperatorLogMessage]:
    rows = _safe_query_rows(
        conn,
        """
        SELECT n.id, n.source, n.title, n.summary, n.published_at,
               COALESCE(r.related_symbols,n.related_symbols) AS related_symbols,
               COALESCE(r.sentiment,n.sentiment) AS sentiment, COALESCE(r.impact,n.impact) AS impact
        FROM app.news_items_effective n LEFT JOIN app.news_rule_assessments r
          ON r.news_id=n.id AND r.rule_version='keywords_v2' AND r.assessed_at <= NOW()
        WHERE n.source != 'fear_and_greed'
          AND (COALESCE(r.impact,n.impact) = 'high' OR
              (COALESCE(r.sentiment,n.sentiment) = 'negative' AND COALESCE(r.impact,n.impact) = 'medium'))
        ORDER BY n.published_at DESC, n.id DESC
        LIMIT :limit
        """,
        {"limit": per_source},
    )
    items: list[OperatorLogMessage] = []
    for row in rows:
        ts = _ensure_utc(row.get("published_at"))
        if ts is None:
            continue
        impact = str(row.get("impact") or "medium")
        sentiment = str(row.get("sentiment") or "neutral")
        related = row.get("related_symbols") if isinstance(row.get("related_symbols"), list) else []
        symbol = str(related[0]) if related else None
        summary = str(row.get("summary") or "").strip()
        if len(summary) > 220:
            summary = summary[:217].rstrip() + "…"
        sev: LogSeverity = "warning" if (impact == "high" and sentiment == "negative") else "info"
        items.append(
            OperatorLogMessage(
                id=f"news:{row['id']}",
                timestamp=ts,
                category="news",
                severity=sev,
                important=(impact == "high"),
                source=f"news/{row.get('source') or 'feed'}",
                symbol=symbol,
                title=str(row.get("title") or "Новость рынка"),
                message=summary or "Значимое новостное событие.",
                tags=[f"impact:{impact}", sentiment],
            )
        )
    return items


@router.get("/logs", response_model=OperatorLogsResponse)
def get_operator_logs(
    limit: int = Query(default=120, ge=1, le=300),
    category: str | None = None,
    severity: str | None = None,
    important_only: bool = False,
    search: str | None = None,
    _operator: str = Depends(_require_operator),
    conn: Connection = Depends(get_db_connection),
) -> OperatorLogsResponse:
    """Агрегированная лента логов и событий системы для авторизованного оператора (read-only)."""
    if category is not None and category != "all" and category not in _VALID_CATEGORIES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Недопустимая категория: {category}.",
        )
    if severity is not None and severity != "all" and severity not in _VALID_SEVERITIES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Недопустимый уровень важности: {severity}.",
        )

    per_source = min(max(25, limit // 2), 100)
    all_items: list[OperatorLogMessage] = []
    all_items.extend(_collect_risk_events(conn, per_source))
    all_items.extend(_collect_entry_decisions(conn, per_source))
    all_items.extend(_collect_trades(conn, per_source))
    all_items.extend(_collect_ai_analyses(conn, per_source))
    all_items.extend(_collect_scanner_runs(conn, per_source))
    all_items.extend(_collect_watchlist(conn, per_source))
    all_items.extend(_collect_important_news(conn, per_source))

    all_items.sort(key=lambda item: (item.timestamp, item.id), reverse=True)

    counts_by_category: dict[str, int] = {cat: 0 for cat in _VALID_CATEGORIES}
    important_count = 0
    for item in all_items:
        counts_by_category[item.category] = counts_by_category.get(item.category, 0) + 1
        if item.important:
            important_count += 1

    filtered = all_items
    if category and category != "all":
        filtered = [item for item in filtered if item.category == category]
    if severity and severity != "all":
        filtered = [item for item in filtered if item.severity == severity]
    if important_only:
        filtered = [item for item in filtered if item.important]
    if search and search.strip():
        needle = search.strip().lower()
        filtered = [
            item
            for item in filtered
            if needle in item.title.lower()
            or needle in item.message.lower()
            or needle in item.source.lower()
            or (item.symbol and needle in item.symbol.lower())
            or any(needle in tag.lower() for tag in item.tags)
        ]

    return OperatorLogsResponse(
        items=filtered[:limit],
        total_available=len(all_items),
        important_count=important_count,
        counts_by_category=counts_by_category,
        updated_at=datetime.now(timezone.utc),
    )
