"""Текущая проверка Qwen-новостей для dry-run; не читает будущие цены."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection

from tradeai_shared.news_event_policy import (
    NEWS_EVENT_MODEL, NEWS_EVENT_VERSION, NewsEventAnalysis, evaluate_news_event,
    resolve_news_event_decisions, supports_virtual_exit,
)


DEFAULT_MAX_NEWS_RISK_ROWS = 2000


def _resolve_max_news_risk_rows() -> int:
    raw = os.getenv("NEWS_TRADE_RISK_MAX_ROWS", str(DEFAULT_MAX_NEWS_RISK_ROWS)).strip()
    try:
        return max(100, int(raw))
    except ValueError:
        return DEFAULT_MAX_NEWS_RISK_ROWS


def load_news_trade_risk(conn: Connection, *, now_utc: datetime) -> dict[str, Any]:
    if now_utc.tzinfo is None:
        raise ValueError("now_utc должен содержать часовой пояс")
    now = now_utc.astimezone(timezone.utc)
    try:
        news_interval = int(os.getenv("AI_NEWS_INTERVAL_SECS", "300"))
    except ValueError:
        news_interval = 0
    source_ttl = timedelta(seconds=min(max(news_interval * 3, 300), 1800))
    health = conn.execute(text("""
        SELECT reachable, checked_at, consecutive_errors FROM app.news_event_model_health WHERE model=:model
    """), {"model": NEWS_EVENT_MODEL}).mappings().first()
    source_count = conn.execute(text("""
        SELECT COUNT(*) FROM app.news_source_health
        WHERE source <> 'fear_and_greed' AND last_success_at BETWEEN :since AND :now
    """), {"since": now - source_ttl, "now": now}).scalar_one()
    health_time = health["checked_at"] if health else None
    model_ready = bool(health and health["reachable"] is True and isinstance(health_time, datetime)
                       and health_time.tzinfo is not None and now - timedelta(minutes=3) <= health_time <= now
                       and health["consecutive_errors"] < 3)
    state = "ready" if model_ready and source_count >= 2 and news_interval > 0 else "unavailable"
    global_reason = "" if state == "ready" else (
        "Qwen для новостей недоступна или проверка устарела" if not model_ready
        else "Сбор новостей отключён" if news_interval <= 0 else "Недостаточно свежих источников новостей")
    max_rows = _resolve_max_news_risk_rows()
    rows = conn.execute(text("""
        SELECT n.id, n.source, n.title, n.summary, n.url, n.published_at, n.created_at,
               n.publication_time_verified, n.publication_verified_at,
               COALESCE(r.related_symbols,n.related_symbols) AS symbols,
               a.status, a.payload, a.assessed_at, a.model, a.analysis_version
        FROM app.news_items_effective n
        LEFT JOIN app.news_rule_assessments r ON r.news_id=n.id AND r.rule_version='keywords_v2'
          AND r.assessed_at <= :now
        LEFT JOIN app.news_event_assessments a ON a.news_id=n.id AND a.analysis_version=:version
        WHERE n.source <> 'fear_and_greed' AND n.created_at <= :now
          AND ((n.publication_time_verified IS TRUE
                AND (n.publication_verified_at IS NULL OR n.publication_verified_at <= :now)
                AND n.published_at BETWEEN :since AND :now)
            OR ((n.publication_time_verified IS NOT TRUE OR n.publication_verified_at > :now)
                AND n.created_at BETWEEN :since AND :now))
          AND jsonb_typeof(COALESCE(r.related_symbols,n.related_symbols))='array'
          AND jsonb_array_length(COALESCE(r.related_symbols,n.related_symbols)) > 0
        ORDER BY COALESCE(n.published_at,n.created_at) DESC, n.id DESC LIMIT :limit_rows
    """), {"now": now, "since": now - timedelta(hours=6), "version": NEWS_EVENT_VERSION, "limit_rows": max_rows + 1}).mappings().all()
    if len(rows) > max_rows:
        state, global_reason = "unavailable", "Слишком много свежих новостей для полной проверки"
        rows = rows[:max_rows]

    blocked: dict[str, dict[str, Any]] = {}
    exits: list[dict[str, Any]] = []
    positives: list[dict[str, Any]] = []
    denials: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for row in rows:
        symbols = {str(s) for s in row["symbols"] if isinstance(s, str)}
        verified = bool(row["publication_time_verified"] and row["published_at"]
                        and (row["publication_verified_at"] is None or row["publication_verified_at"] <= now))
        assessed_at = row["assessed_at"]
        valid_time = bool(verified and isinstance(assessed_at, datetime) and assessed_at.tzinfo
                          and max(row["published_at"], row["created_at"]) <= assessed_at <= now)
        if row["status"] != "ready" or row["model"] != NEWS_EVENT_MODEL or not valid_time:
            for symbol in symbols:
                blocked.setdefault(symbol, {"news_id": row["id"], "title": row["title"],
                                            "reason": "Новость ожидает проверенного разбора Qwen"})
                unresolved.append({"symbol": symbol, "received_at": row["created_at"]})
            continue
        try:
            payload = row["payload"]
            model_output = payload["model_output"] if isinstance(payload, dict) else None
            if isinstance(model_output, dict) and model_output.get("events") == []:
                decisions = []
            else:
                analysis = NewsEventAnalysis.model_validate(model_output)
                decisions = resolve_news_event_decisions([
                    evaluate_news_event(event, title=row["title"], summary=row["summary"], allowed_symbols=symbols)
                    for event in analysis.events])
        except Exception:
            for symbol in symbols:
                blocked.setdefault(symbol, {"news_id": row["id"], "title": row["title"],
                                            "reason": "Ответ Qwen повреждён или не соответствует схеме"})
                unresolved.append({"symbol": symbol, "received_at": row["created_at"]})
            continue
        for decision in decisions:
            is_risk_uncertain = (
                decision.action == "uncertain"
                and decision.event not in ("etf_approval", "spot_listing", "investment")
            )
            if decision.action in ("negative_reported", "negative_possible") or is_risk_uncertain:
                blocked.setdefault(decision.symbol, {"news_id": row["id"], "title": row["title"],
                    "reason": decision.reason, "event": decision.event,
                    "evidence_quote": decision.evidence_quote, "assessed_at": assessed_at})
            if decision.action in ("negative_possible",) or is_risk_uncertain:
                unresolved.append({"symbol": decision.symbol, "received_at": row["created_at"]})
            common = {"symbol": decision.symbol, "news_id": row["id"], "source": row["source"],
                      "title": row["title"], "url": row["url"], "event": decision.event,
                      "evidence_quote": decision.evidence_quote, "reason": decision.reason,
                      "published_at": row["published_at"], "received_at": row["created_at"],
                      "assessed_at": assessed_at, "model": NEWS_EVENT_MODEL, "analysis_version": NEWS_EVENT_VERSION}
            if supports_virtual_exit(decision, title=row["title"], summary=row["summary"]):
                exits.append(common)
            elif decision.action == "positive":
                positives.append(common)
            elif decision.action == "denied":
                denials.append(common)
    # Сообщения об одном типе события по активу могут противоречить друг другу.
    # Это не доказывает, что речь об одном инциденте; при сомнении не инициируем выход.
    safe_exits = []
    for candidate in exits:
        contradiction = next((denial for denial in denials
            if denial["symbol"] == candidate["symbol"] and denial["event"] == candidate["event"]
            and denial["received_at"] >= candidate["received_at"]), None)
        newer_unknown = any(item["symbol"] == candidate["symbol"] and item["received_at"] >= candidate["received_at"]
                            for item in unresolved)
        if contradiction or newer_unknown:
            blocked[candidate["symbol"]] = {"news_id": candidate["news_id"], "title": candidate["title"],
                "reason": "Есть противоречащее сообщение; выход не подтверждён" if contradiction
                else "Более новая новость не разобрана; выход не подтверждён"}
        else:
            safe_exits.append(candidate)
    return {"state": state, "reason": global_reason, "evaluated_at": now,
            "expires_at": now + timedelta(seconds=45), "blocked": blocked,
            "exit_signals": safe_exits if state == "ready" else [], "positive_events": positives}
