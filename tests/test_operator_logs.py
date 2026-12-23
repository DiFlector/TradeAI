from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi.testclient import TestClient

from tradeai_backend.auth import SESSION_COOKIE_NAME, create_session_token
from tradeai_backend.config import settings
from tradeai_backend.db import get_db_connection
from tradeai_backend.main import app
from tradeai_backend.routers import operator_logs


class _DummyConn:
    pass


def test_operator_logs_requires_auth() -> None:
    app.dependency_overrides[get_db_connection] = lambda: _DummyConn()
    try:
        client = TestClient(app)
        resp = client.get("/api/v1/operator/logs")
        assert resp.status_code == 401
    finally:
        app.dependency_overrides.clear()


def test_operator_logs_aggregates_and_filters(monkeypatch: Any) -> None:
    now = datetime.now(timezone.utc)
    secret = "test_operator_logs_secret_123456"
    monkeypatch.setattr(settings, "auth_session_secret", secret)

    sample_risk = [
        operator_logs.OperatorLogMessage(
            id="risk:1",
            timestamp=now - timedelta(minutes=1),
            category="risk",
            severity="critical",
            important=True,
            source="diflector",
            title="Переключение Kill Switch",
            message="Активирован Kill Switch.",
            tags=["kill_switch_toggled", "Kill Switch"],
        )
    ]
    sample_ai = [
        operator_logs.OperatorLogMessage(
            id="ai:10",
            timestamp=now - timedelta(minutes=2),
            category="ai",
            severity="info",
            important=True,
            source="ai/gemini",
            symbol="BTC/USDT",
            title="AI-разбор BTC/USDT (4h): BUY",
            message="Сильный импульс выше поддержки.",
            tags=["BUY", "уверенность 80%"],
        )
    ]
    sample_scanner = [
        operator_logs.OperatorLogMessage(
            id="scanner:5",
            timestamp=now - timedelta(minutes=3),
            category="scanner",
            severity="info",
            important=False,
            source="ai-worker/scanner",
            title="Market Scanner #5 (4h): completed",
            message="Просканировано пар: 20.",
            tags=["4h", "completed"],
        )
    ]

    monkeypatch.setattr(operator_logs, "_collect_risk_events", lambda _c, _l: sample_risk)
    monkeypatch.setattr(operator_logs, "_collect_entry_decisions", lambda _c, _l: [])
    monkeypatch.setattr(operator_logs, "_collect_trades", lambda _c, _l: [])
    monkeypatch.setattr(operator_logs, "_collect_ai_analyses", lambda _c, _l: sample_ai)
    monkeypatch.setattr(operator_logs, "_collect_scanner_runs", lambda _c, _l: sample_scanner)
    monkeypatch.setattr(operator_logs, "_collect_watchlist", lambda _c, _l: [])
    monkeypatch.setattr(operator_logs, "_collect_important_news", lambda _c, _l: [])

    app.dependency_overrides[get_db_connection] = lambda: _DummyConn()
    try:
        token = create_session_token("diflector", secret)
        client = TestClient(app)
        client.cookies.set(SESSION_COOKIE_NAME, token)

        resp = client.get("/api/v1/operator/logs")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_available"] == 3
        assert body["important_count"] == 2
        assert [i["id"] for i in body["items"]] == ["risk:1", "ai:10", "scanner:5"]

        # Фильтр только важные
        imp_resp = client.get("/api/v1/operator/logs?important_only=true")
        assert imp_resp.status_code == 200
        assert [i["id"] for i in imp_resp.json()["items"]] == ["risk:1", "ai:10"]

        # Фильтр по категории и поиску
        ai_resp = client.get("/api/v1/operator/logs?category=ai&search=BTC")
        assert ai_resp.status_code == 200
        assert [i["id"] for i in ai_resp.json()["items"]] == ["ai:10"]

        # Невалидная категория -> 400
        bad_resp = client.get("/api/v1/operator/logs?category=unknown")
        assert bad_resp.status_code == 400
    finally:
        app.dependency_overrides.clear()
