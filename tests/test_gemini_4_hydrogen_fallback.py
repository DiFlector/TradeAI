from __future__ import annotations

import io
import json
import urllib.error
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from tradeai_backend.ai_chat_service import HELP_TEXT, MODEL_ALIASES, format_limits_report
from tradeai_backend.db import get_db_connection, get_engine
from tradeai_backend.main import app
from tradeai_backend.routers.ai import _require_operator
from tradeai_shared import ai_analysis_service
from tradeai_shared.ai_analysis_service import parse_ai_analysis_json
from tradeai_shared.analytics_schemas import LLMQuotaPolicy, LLMQuotaUsageSnapshot
from tradeai_shared.llm_client import (
    GeminiProvider,
    LLMAnalysisOnlyViolationError,
    LLMMessage,
    LLMQuotaExceededError,
    LLMRateLimitError,
    LLMResponse,
    LLMUnavailableError,
    invoke_llm_with_quota,
    resolve_gemini_fallback_chain,
)
from tradeai_shared.quota_manager import evaluate_quota_request


class _FakeResult:
    def __init__(self, *, first_row: Any = None, one_row: Any = None, scalar: Any = None) -> None:
        self._first = first_row
        self._one = one_row
        self._scalar = scalar

    def mappings(self) -> _FakeResult:
        return self

    def first(self) -> Any:
        return self._first

    def one(self) -> Any:
        return self._one

    def scalar_one(self) -> Any:
        return self._scalar


class _InMemoryQuotaConn:
    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

    def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _FakeResult:
        sql = str(statement)
        p = params or {}

        if "pg_advisory_xact_lock" in sql:
            return _FakeResult()

        if "FROM app.llm_quota_policies" in sql:
            key = (p["provider"], p["model"])
            row = self._state["policies"].get(key)
            return _FakeResult(first_row=dict(row) if row is not None else None)

        if "AS total_rpd_used" in sql:
            logs = [
                r
                for r in self._state["logs"]
                if r["provider"] == p["provider"] and r["model"] == p["model"] and r["status"] != "blocked_by_reserve"
            ]
            return _FakeResult(
                one_row={
                    "total_rpd_used": len(logs),
                    "auto_rpd_used": sum(1 for r in logs if r["category"] == "auto"),
                    "interactive_rpd_used": sum(1 for r in logs if r["category"] in ("chat", "manual")),
                }
            )

        if "AS rpm_used" in sql:
            logs = [
                r
                for r in self._state["logs"]
                if r["provider"] == p["provider"] and r["model"] == p["model"] and r["status"] != "blocked_by_reserve"
            ]
            return _FakeResult(
                one_row={
                    "rpm_used": len(logs),
                    "tpm_used": sum(int(r.get("total_tokens", 0)) for r in logs),
                }
            )

        if "INSERT INTO app.llm_usage_logs" in sql:
            self._state["seq"] += 1
            rec_id = self._state["seq"]
            self._state["logs"].append(
                {
                    "id": rec_id,
                    "provider": p["provider"],
                    "model": p["model"],
                    "category": p["category"],
                    "symbol": p.get("symbol"),
                    "total_tokens": p.get("tokens", 0),
                    "status": "reserved",
                }
            )
            return _FakeResult(scalar=rec_id)

        if "UPDATE app.llm_usage_logs" in sql:
            for item in self._state["logs"]:
                if item["id"] == p["id"] and item["status"] == "reserved":
                    item["status"] = p["status"]
                    item["total_tokens"] = p["total"]
                    item["error_message"] = p["error"]
            return _FakeResult()

        if "UPDATE app.llm_quota_policies" in sql and "cooldown_until" in sql:
            key = (p["provider"], p["model"])
            self._state["cooldown_updates"].append((key, p["until"]))
            if key in self._state["policies"]:
                self._state["policies"][key]["cooldown_until"] = p["until"]
            return _FakeResult()

        raise AssertionError(f"Неожиданный SQL в тесте: {sql}")


class _InMemoryQuotaEngine:
    def __init__(self, policies: dict[tuple[str, str], dict[str, Any]] | None = None) -> None:
        default_policies = {
            ("gemini", "gemini-4-hydrogen"): {
                "provider": "gemini",
                "model": "gemini-4-hydrogen",
                "enabled": True,
                "chat_only": False,
                "rpm_limit": 5,
                "tpm_limit": 250000,
                "rpd_limit": 20,
                "reserved_for_auto_rpd": 20,
                "reserved_for_auto_rpm": 5,
                "reset_timezone": "America/Los_Angeles",
                "cooldown_until": None,
            },
            ("gemini", "gemini-3.8-flash"): {
                "provider": "gemini",
                "model": "gemini-3.8-flash",
                "enabled": True,
                "chat_only": False,
                "rpm_limit": 5,
                "tpm_limit": 250000,
                "rpd_limit": 20,
                "reserved_for_auto_rpd": 15,
                "reserved_for_auto_rpm": 2,
                "reset_timezone": "America/Los_Angeles",
                "cooldown_until": None,
            },
            ("gemini", "gemini-3.5-flash-lite"): {
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "enabled": True,
                "chat_only": False,
                "rpm_limit": 15,
                "tpm_limit": 250000,
                "rpd_limit": 500,
                "reserved_for_auto_rpd": 100,
                "reserved_for_auto_rpm": 3,
                "reset_timezone": "America/Los_Angeles",
                "cooldown_until": None,
            },
        }
        self.state: dict[str, Any] = {
            "policies": policies if policies is not None else default_policies,
            "logs": [],
            "seq": 0,
            "cooldown_updates": [],
        }

    @contextmanager
    def begin(self):
        yield _InMemoryQuotaConn(self.state)


def test_resolve_gemini_fallback_chain_defaults_and_deduplication(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_DAILY_GLOBAL_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)

    assert resolve_gemini_fallback_chain("gemini-4-hydrogen") == [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
    assert resolve_gemini_fallback_chain("gemini-3.8-flash") == ["gemini-3.5-flash-lite"]
    assert resolve_gemini_fallback_chain("gemini-3.5-flash-lite") == []

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    assert resolve_gemini_fallback_chain("gemini-4-hydrogen") == ["gemini-3.5-flash-lite"]
    assert resolve_gemini_fallback_chain("gemini-3.5-flash-lite") == []


def test_invoke_llm_three_tier_fallback_matrix() -> None:
    class ScriptedProvider:
        provider_name = "gemini"
        chat_only = False

        def __init__(self, outcomes: dict[str, list[Any]]) -> None:
            self.outcomes = outcomes
            self.calls: list[str] = []

        def generate(self, messages: list[LLMMessage], *, model: str, **kwargs: Any) -> LLMResponse:
            self.calls.append(model)
            action = self.outcomes[model].pop(0)
            if isinstance(action, Exception):
                raise action
            return action

    # 1. Успех на gemini-4-hydrogen — fallback не вызывается
    eng1 = _InMemoryQuotaEngine()
    prov1 = ScriptedProvider(
        {"gemini-4-hydrogen": [LLMResponse(text="ok-h", provider="gemini", model="gemini-4-hydrogen")]}
    )
    resp1 = invoke_llm_with_quota(
        eng1,  # type: ignore[arg-type]
        provider_name="gemini",
        model="gemini-4-hydrogen",
        category="auto",
        messages=[LLMMessage("user", "test")],
        max_retries=2,
        provider_override=prov1,
    )
    assert resp1.model == "gemini-4-hydrogen"
    assert prov1.calls == ["gemini-4-hydrogen"]

    # 2. Сбой 503 на Hydrogen -> переключение на 3.8-flash и cooldown на Hydrogen
    eng2 = _InMemoryQuotaEngine()
    prov2 = ScriptedProvider(
        {
            "gemini-4-hydrogen": [LLMUnavailableError("503", retryable=True), LLMUnavailableError("503", retryable=True)],
            "gemini-3.8-flash": [LLMResponse(text="ok-38", provider="gemini", model="gemini-3.8-flash")],
        }
    )
    resp2 = invoke_llm_with_quota(
        eng2,  # type: ignore[arg-type]
        provider_name="gemini",
        model="gemini-4-hydrogen",
        category="auto",
        messages=[LLMMessage("user", "test")],
        max_retries=2,
        provider_override=prov2,
    )
    assert resp2.model == "gemini-3.8-flash"
    assert prov2.calls == ["gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-3.8-flash"]
    assert any(k == ("gemini", "gemini-4-hydrogen") for k, _ in eng2.state["cooldown_updates"])

    # Второй вызов в том же цикле видит активный cooldown на Hydrogen и сразу уходит на 3.8-flash
    prov2.outcomes["gemini-3.8-flash"] = [LLMResponse(text="ok-38-second", provider="gemini", model="gemini-3.8-flash")]
    prov2.calls.clear()
    resp2b = invoke_llm_with_quota(
        eng2,  # type: ignore[arg-type]
        provider_name="gemini",
        model="gemini-4-hydrogen",
        category="auto",
        messages=[LLMMessage("user", "test")],
        max_retries=2,
        provider_override=prov2,
    )
    assert resp2b.model == "gemini-3.8-flash"
    assert prov2.calls == ["gemini-3.8-flash"]

    # 3. Non-retryable 404 на Hydrogen -> ровно 1 попытка и переключение на 3.8-flash
    eng3 = _InMemoryQuotaEngine()
    prov3 = ScriptedProvider(
        {
            "gemini-4-hydrogen": [LLMUnavailableError("404", retryable=False), LLMUnavailableError("unexpected", retryable=False)],
            "gemini-3.8-flash": [LLMResponse(text="ok-38", provider="gemini", model="gemini-3.8-flash")],
        }
    )
    resp3 = invoke_llm_with_quota(
        eng3,  # type: ignore[arg-type]
        provider_name="gemini",
        model="gemini-4-hydrogen",
        category="auto",
        messages=[LLMMessage("user", "test")],
        max_retries=3,
        provider_override=prov3,
    )
    assert resp3.model == "gemini-3.8-flash"
    assert prov3.calls == ["gemini-4-hydrogen", "gemini-3.8-flash"]

    # 4. Hydrogen (429) и 3.8-flash (503) падают -> переключение на 3.5-flash-lite
    eng4 = _InMemoryQuotaEngine()
    prov4 = ScriptedProvider(
        {
            "gemini-4-hydrogen": [LLMRateLimitError("429")],
            "gemini-3.8-flash": [LLMUnavailableError("503"), LLMUnavailableError("503")],
            "gemini-3.5-flash-lite": [LLMResponse(text="ok-lite", provider="gemini", model="gemini-3.5-flash-lite")],
        }
    )
    resp4 = invoke_llm_with_quota(
        eng4,  # type: ignore[arg-type]
        provider_name="gemini",
        model="gemini-4-hydrogen",
        category="auto",
        messages=[LLMMessage("user", "test")],
        max_retries=2,
        provider_override=prov4,
    )
    assert resp4.model == "gemini-3.5-flash-lite"
    assert prov4.calls == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]

    # 5. Когда квота Hydrogen исчерпана (0 осталось) — переход на 3.8-flash -> 3.5-flash-lite
    eng5 = _InMemoryQuotaEngine()
    eng5.state["policies"][("gemini", "gemini-4-hydrogen")]["cooldown_until"] = datetime(2099, 1, 1, tzinfo=timezone.utc)
    prov5 = ScriptedProvider(
        {
            "gemini-3.8-flash": [LLMRateLimitError("429")],
            "gemini-3.5-flash-lite": [LLMResponse(text="ok-lite", provider="gemini", model="gemini-3.5-flash-lite")],
        }
    )
    resp5 = invoke_llm_with_quota(
        eng5,  # type: ignore[arg-type]
        provider_name="gemini",
        model="gemini-4-hydrogen",
        category="auto",
        messages=[LLMMessage("user", "test")],
        max_retries=2,
        provider_override=prov5,
    )
    assert resp5.model == "gemini-3.5-flash-lite"
    assert prov5.calls == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

    # 6. Все 3 модели недоступны -> пробрасывается итоговое исключение
    eng6 = _InMemoryQuotaEngine()
    prov6 = ScriptedProvider(
        {
            "gemini-4-hydrogen": [LLMUnavailableError("503")],
            "gemini-3.8-flash": [LLMRateLimitError("429")],
            "gemini-3.5-flash-lite": [LLMUnavailableError("503-lite"), LLMUnavailableError("503-lite")],
        }
    )
    with pytest.raises(LLMUnavailableError, match="503-lite"):
        invoke_llm_with_quota(
            eng6,  # type: ignore[arg-type]
            provider_name="gemini",
            model="gemini-4-hydrogen",
            category="auto",
            messages=[LLMMessage("user", "test")],
            max_retries=1,
            provider_override=prov6,
        )


def test_gemini_provider_handles_thought_parts_tokens_404_and_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_HTTPS_PROXY", raising=False)
    monkeypatch.delenv("GEMINI_DAILY_TIMEOUT_SECS", raising=False)
    seen_timeouts: list[float] = []

    class FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    json_answer = json.dumps(
        {
            "symbol": "BTC/USDT",
            "timestamp": "2026-12-01T09:00:00Z",
            "action": "HOLD",
            "confidence": 0.61,
            "market_regime": "sideways",
            "reasoning": "Консолидация около поддержки.",
        },
        ensure_ascii=False,
    )
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "Внутренние рассуждения с {ложным json}"},
                        {"text": json_answer},
                    ]
                }
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 1200,
            "candidatesTokenCount": 180,
            "thoughtsTokenCount": 600,
            "totalTokenCount": 1980,
        },
    }

    def fake_urlopen(_req: Any, timeout: float = 30.0) -> FakeResp:
        seen_timeouts.append(timeout)
        return FakeResp(payload)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = GeminiProvider(api_key="fake-key")
    resp = provider.generate(
        [LLMMessage("user", "analyze")],
        model="gemini-4-hydrogen",
        json_mode=True,
    )
    assert seen_timeouts[-1] == 90.0
    assert resp.prompt_tokens == 1200
    assert resp.completion_tokens == 780
    parsed = parse_ai_analysis_json(resp.text, expected_symbol="BTC/USDT")
    assert parsed.action == "HOLD"

    provider.generate([LLMMessage("user", "ping")], model="gemini-3.8-flash")
    assert seen_timeouts[-1] == 30.0

    # HTTP 404 -> non-retryable LLMUnavailableError
    def fake_404(_req: Any, timeout: float = 30.0) -> Any:
        raise urllib.error.HTTPError(
            url="https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent?key=secret",
            code=404,
            msg="Not Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error": {"code": 404, "message": "Model not found"}}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_404)
    with pytest.raises(LLMUnavailableError) as err_404:
        provider.generate([LLMMessage("user", "ping")], model="gemini-4-hydrogen")
    assert err_404.value.retryable is False
    assert "secret" not in str(err_404.value)

    # TimeoutError -> retryable LLMUnavailableError
    def fake_timeout(_req: Any, timeout: float = 30.0) -> Any:
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", fake_timeout)
    with pytest.raises(LLMUnavailableError) as err_to:
        provider.generate([LLMMessage("user", "ping")], model="gemini-4-hydrogen")
    assert err_to.value.retryable is True

    # URLError(TimeoutError) -> retryable LLMUnavailableError
    def fake_url_timeout(_req: Any, timeout: float = 30.0) -> Any:
        raise urllib.error.URLError(TimeoutError("read operation timed out"))

    monkeypatch.setattr("urllib.request.urlopen", fake_url_timeout)
    with pytest.raises(LLMUnavailableError) as err_uto:
        provider.generate([LLMMessage("user", "ping")], model="gemini-4-hydrogen")
    assert err_uto.value.retryable is True


def test_hydrogen_blocked_from_chat_and_quota_reserved_for_auto() -> None:
    assert "gemini-4-hydrogen" not in MODEL_ALIASES
    assert all(mod != "gemini-4-hydrogen" for _, mod in MODEL_ALIASES.values())
    assert "hydrogen" not in HELP_TEXT.lower()

    with pytest.raises(LLMAnalysisOnlyViolationError):
        invoke_llm_with_quota(
            engine=None,  # type: ignore[arg-type]
            provider_name="gemini",
            model="gemini-4-hydrogen",
            category="chat",
            messages=[LLMMessage("user", "привет")],
            provider_override=GeminiProvider(api_key="test"),
        )

    policy = LLMQuotaPolicy(
        provider="gemini",
        model="gemini-4-hydrogen",
        rpm_limit=5,
        tpm_limit=250000,
        rpd_limit=20,
        reserved_for_auto_rpd=20,
        reserved_for_auto_rpm=5,
        reset_timezone="America/Los_Angeles",
    )
    usage = LLMQuotaUsageSnapshot()
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    assert evaluate_quota_request(policy, usage, category="chat", now_utc=now).allowed is False
    assert evaluate_quota_request(policy, usage, category="manual", now_utc=now).allowed is False
    assert evaluate_quota_request(policy, usage, category="auto", now_utc=now).allowed is True

    # Проверка эндпоинтов чата (POST session, PATCH model, POST message)
    conn = MagicMock()
    session_mapping = {"id": 7, "provider": "gemini", "model": "gemini-4-hydrogen"}
    conn.execute.return_value.mappings.return_value.first.return_value = session_mapping
    fake_engine = MagicMock()
    fake_engine.begin.return_value.__enter__.return_value = conn

    app.dependency_overrides[_require_operator] = lambda: "operator"
    app.dependency_overrides[get_db_connection] = lambda: conn
    import tradeai_backend.routers.ai as ai_router

    orig_get_engine = ai_router.get_engine
    ai_router.get_engine = lambda: fake_engine
    try:
        client = TestClient(app)
        res_create = client.post(
            "/api/v1/ai/chat/sessions",
            json={"title": "Test", "provider": "gemini", "model": "gemini-4-hydrogen"},
        )
        assert res_create.status_code == 400

        res_patch = client.patch(
            "/api/v1/ai/chat/sessions/7/model",
            json={"provider": "gemini", "model": "gemini-4-hydrogen"},
        )
        assert res_patch.status_code == 400

        res_msg_override = client.post(
            "/api/v1/ai/chat/sessions/7/messages",
            json={"content": "привет", "provider": "gemini", "model": "gemini-4-hydrogen"},
        )
        assert res_msg_override.status_code == 400

        res_msg_session = client.post(
            "/api/v1/ai/chat/sessions/7/messages",
            json={"content": "привет"},
        )
        assert res_msg_session.status_code == 400
    finally:
        ai_router.get_engine = orig_get_engine
        app.dependency_overrides.pop(_require_operator, None)
        app.dependency_overrides.pop(get_db_connection, None)


def test_format_limits_report_marks_hydrogen_as_auto_analysis_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "tradeai_backend.ai_chat_service.list_quota_decisions",
        lambda _conn, category="chat": [
            {
                "policy": {
                    "provider": "gemini",
                    "model": "gemini-4-hydrogen",
                    "chat_only": False,
                    "rpm_limit": 5,
                    "tpm_limit": 250000,
                    "rpd_limit": 20,
                    "reserved_for_auto_rpd": 20,
                    "reserved_for_auto_rpm": 5,
                },
                "usage": {
                    "interactive_rpd_used": 0,
                    "auto_rpd_used": 2,
                    "rpm_used": 0,
                    "tpm_used": 0,
                },
                "decision": {
                    "chat_rpd_limit": 0,
                    "chat_rpd_remaining": 0,
                    "auto_rpd_remaining": 18,
                    "next_reset_msk": "02.12.2026 11:00 МСК",
                },
            }
        ],
    )
    report = format_limits_report(MagicMock())
    assert "gemini/gemini-4-hydrogen" in report
    assert "только автоанализ, без чата" in report


def test_run_scheduled_auto_analysis_forwards_model_exclusively(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    watchlist_models: list[str | None] = []
    symbol_calls: list[tuple[str, str | None]] = []

    def fake_watchlist(engine: Any, *, timeframe: str = "4h", max_pairs: int = 3, model: str | None = None, fallback_models: Any = None) -> list[Any]:
        watchlist_models.append(model)
        return []

    def fake_analyze(engine: Any, *, symbol: str, model: str | None = None, **kwargs: Any) -> Any:
        symbol_calls.append((symbol, model))
        rec = MagicMock()
        rec.symbol = symbol
        return rec

    monkeypatch.setattr(ai_analysis_service, "run_watchlist_auto_analysis", fake_watchlist)
    monkeypatch.setattr(ai_analysis_service, "analyze_symbol", fake_analyze)
    monkeypatch.setattr(ai_analysis_service, "_auto_analysis_mode", lambda _conn: "off")

    fake_engine = MagicMock()
    conn = fake_engine.connect.return_value.__enter__.return_value
    now = datetime.now(timezone.utc)
    close = datetime.fromtimestamp(int(now.timestamp()) // 14400 * 14400, timezone.utc)
    snapshot = {"timeframe": "4h", "price": 100, "spread_pct": 0.1, "volume_24h_usdt": 1_000_000,
                "candle_close_at": close, "ticker_at": now - timedelta(seconds=2),
                "ticker_received_at": now - timedelta(seconds=1), "price_source": "bybit_ticker",
                "data_quality_valid": True}
    conn.execute.return_value.mappings.return_value.all.return_value = [
        {**snapshot, "symbol": "STALE/USDT", "data_quality_valid": False},
        {**snapshot, "symbol": "BTC/USDT"}, {**snapshot, "symbol": "ETH/USDT"},
    ]

    ai_analysis_service.run_scheduled_auto_analysis(
        fake_engine,
        timeframe="4h",
        max_pairs=5,
        model="gemini-4-hydrogen",
    )
    assert watchlist_models == ["gemini-4-hydrogen"]
    assert symbol_calls == [("BTC/USDT", "gemini-4-hydrogen"), ("ETH/USDT", "gemini-4-hydrogen")]

    watchlist_models.clear()
    symbol_calls.clear()
    ai_analysis_service.run_scheduled_auto_analysis(
        fake_engine,
        timeframe="4h",
        max_pairs=3,
    )
    assert watchlist_models == [None]
    assert symbol_calls == [("BTC/USDT", None), ("ETH/USDT", None)]


def test_migration_021_defines_hydrogen_quota_policy() -> None:
    candidates = [
        Path("/srv/tradeAI/infra/postgres/migrations/021_gemini_4_hydrogen_quota_policy.sql"),
        Path("/infra/postgres/migrations/021_gemini_4_hydrogen_quota_policy.sql"),
    ]
    migration_file = next((p for p in candidates if p.is_file()), None)
    if migration_file is None:
        pytest.skip("Каталог infra/postgres/migrations не смонтирован в тестовый контейнер.")
    sql = migration_file.read_text(encoding="utf-8")
    assert "gemini-4-hydrogen" in sql
    assert "5, 250000, 20, 20, 5" in sql
    assert "ON CONFLICT (provider, model) DO NOTHING" in sql
