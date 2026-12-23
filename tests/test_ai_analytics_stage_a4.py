from __future__ import annotations

from fastapi.testclient import TestClient
from unittest.mock import MagicMock
from datetime import datetime, timezone

from tradeai_backend.ai_chat_service import (
    HELP_TEXT,
    MODEL_ALIASES,
    _normalize_symbol,
)
from tradeai_backend.main import app
from tradeai_backend.db import get_db_connection
from tradeai_backend.routers.ai import _require_operator


def test_help_text_lists_all_slash_commands() -> None:
    expected = [
        "/help",
        "/limits",
        "/model",
        "/risk",
        "/portfolio",
        "/scan",
        "/news",
        "/analyze",
        "/web",
        "/clear",
    ]
    for cmd in expected:
        assert cmd in HELP_TEXT


def test_model_aliases_include_gemini_default_and_local_qwen() -> None:
    assert MODEL_ALIASES["gemini"][0] == "gemini"
    assert MODEL_ALIASES["gemini-lite"] == ("gemini", "gemini-3.5-flash-lite")
    assert MODEL_ALIASES["local"][0] == "ollama"
    assert MODEL_ALIASES["qwen"][0] == "ollama"


def test_normalize_symbol_handles_short_and_hyphen_forms() -> None:
    assert _normalize_symbol("btc") == "BTC/USDT"
    assert _normalize_symbol("sol-usdt") == "SOL/USDT"
    assert _normalize_symbol("ETH/USDT") == "ETH/USDT"


def test_chat_endpoints_require_operator_auth() -> None:
    client = TestClient(app)
    assert client.get("/api/v1/ai/chat/sessions").status_code == 401
    assert client.post("/api/v1/ai/chat/sessions", json={"title": "Test"}).status_code == 401
    assert client.get("/api/v1/ai/chat/sessions/1").status_code == 401
    assert client.delete("/api/v1/ai/chat/sessions/1").status_code == 401
    assert client.patch("/api/v1/ai/chat/sessions/1/model", json={"provider": "gemini", "model": "gemini-3.8-flash"}).status_code == 401
    assert (
        client.post("/api/v1/ai/chat/sessions/1/messages", json={"content": "/help"}).status_code
        == 401
    )


def test_delete_chat_session_commits_and_reports_missing() -> None:
    conn = MagicMock()
    app.dependency_overrides[_require_operator] = lambda: "operator"
    app.dependency_overrides[get_db_connection] = lambda: conn
    try:
        client = TestClient(app)
        conn.execute.return_value.scalar_one_or_none.return_value = 42
        response = client.delete("/api/v1/ai/chat/sessions/42")
        assert response.status_code == 200
        assert response.json() == {"deleted": True}
        assert conn.execute.call_args.args[1] == {"sid": 42}
        conn.commit.assert_called_once()

        conn.execute.return_value.scalar_one_or_none.return_value = None
        assert client.delete("/api/v1/ai/chat/sessions/99").status_code == 404
        conn.commit.assert_called_once()
    finally:
        app.dependency_overrides.pop(_require_operator, None)
        app.dependency_overrides.pop(get_db_connection, None)


def test_update_chat_model_validates_and_persists_selection() -> None:
    conn = MagicMock()
    now = datetime.now(timezone.utc)
    row = {"id": 42, "title": "Test", "provider": "ollama", "model": "qwen2.5:3b", "created_by": "operator", "created_at": now, "updated_at": now}
    conn.execute.return_value.mappings.return_value.first.return_value = row
    app.dependency_overrides[_require_operator] = lambda: "operator"
    app.dependency_overrides[get_db_connection] = lambda: conn
    try:
        client = TestClient(app)
        response = client.patch("/api/v1/ai/chat/sessions/42/model", json={"provider": "ollama", "model": "qwen2.5:3b"})
        assert response.status_code == 200
        assert response.json()["model"] == "qwen2.5:3b"
        assert conn.execute.call_args.args[1] == {"provider": "ollama", "model": "qwen2.5:3b", "sid": 42}
        conn.commit.assert_called_once()
        assert client.patch("/api/v1/ai/chat/sessions/42/model", json={"provider": "ollama", "model": "arbitrary"}).status_code == 400
        assert client.patch("/api/v1/ai/chat/sessions/42/model", json={"provider": "deepseek", "model": "deepseek-chat"}).status_code == 422
        conn.execute.return_value.mappings.return_value.first.return_value = None
        assert client.patch("/api/v1/ai/chat/sessions/99/model", json={"provider": "gemini", "model": "gemini-3.8-flash"}).status_code == 404
        conn.commit.assert_called_once()
    finally:
        app.dependency_overrides.pop(_require_operator, None)
        app.dependency_overrides.pop(get_db_connection, None)
