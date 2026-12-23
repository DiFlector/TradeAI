from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from tradeai_backend.main import app
from tradeai_shared.ai_analysis_service import (
    build_analysis_messages,
    parse_ai_analysis_json,
    validate_analysis_risk,
)
from tradeai_shared.analytics_schemas import AIAnalysisPayload
from tradeai_shared.llm_client import (
    LLMChatOnlyViolationError,
    LLMError,
    LLMMessage,
    OllamaLocalProvider,
    _sanitize_error_url,
    invoke_llm_with_quota,
)


def test_build_analysis_messages_isolates_untrusted_news() -> None:
    msgs = build_analysis_messages(
        symbol="BTC/USDT",
        timeframe="4h",
        market_snapshot={"price": 60000.0, "score": 68.0, "market_regime": "uptrend"},
        news_items=[{"source": "decrypt", "impact": "high", "sentiment": "negative", "sanitized_text": "News text"}],
    )
    assert len(msgs) == 2
    assert "UNTRUSTED_NEWS_CONTENT" in msgs[0].content
    assert "=== TRUSTED_MARKET_DATA ===" in msgs[1].content
    assert "=== UNTRUSTED_NEWS_CONTENT" in msgs[1].content
    assert "60000.0" in msgs[1].content


def test_parse_ai_analysis_json_handles_fences_and_rejects_invalid() -> None:
    fenced = """```json
    {
      "symbol": "WRONG/USDT",
      "timestamp": "2026-12-01T00:00:00Z",
      "action": "HOLD",
      "confidence": 0.55,
      "market_regime": "downtrend",
      "watch_entry_zone": {"min_price": 57000, "max_price": 58000},
      "invalidation_price": 55500,
      "reasoning": "Ждём ретеста поддержки."
    }
    ```"""
    parsed = parse_ai_analysis_json(fenced, expected_symbol="BTC/USDT")
    assert parsed.symbol == "BTC/USDT"
    assert parsed.action == "HOLD"
    assert parsed.watch_entry_zone is not None
    assert parsed.watch_entry_zone.min_price == 57000.0

    with pytest.raises(LLMError):
        parse_ai_analysis_json("Просто текст без JSON", expected_symbol="BTC/USDT")


def test_validate_analysis_risk_enforces_rr_and_bounds() -> None:
    good_buy = AIAnalysisPayload(
        symbol="ETH/USDT",
        timestamp=datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc),
        action="BUY",
        confidence=0.7,
        market_regime="uptrend",
        entry_price=2000.0,
        stop_loss=1900.0,
        take_profit=2250.0,
        reasoning="Пробой с объёмом.",
    )
    ok, notes = validate_analysis_risk(good_buy, current_price=2010.0)
    assert ok is True
    assert any("не является калиброванной" in n for n in notes)

    bad_rr = good_buy.model_copy(update={"take_profit": 2100.0})  # R:R = 1.0 < 2.0
    ok_rr, notes_rr = validate_analysis_risk(bad_rr, current_price=2000.0)
    assert ok_rr is False
    assert any("R:R" in n for n in notes_rr)

    hallucinated_entry = good_buy.model_copy(update={"entry_price": 1200.0})
    ok_entry, _ = validate_analysis_risk(hallucinated_entry, current_price=2000.0)
    assert ok_entry is False


def test_ollama_local_provider_strictly_blocked_for_auto_analysis() -> None:
    ollama = OllamaLocalProvider(base_url="http://localhost:11434")
    assert ollama.chat_only is True
    with pytest.raises(LLMChatOnlyViolationError):
        invoke_llm_with_quota(
            engine=None,  # type: ignore[arg-type]
            provider_name="ollama",
            model="qwen2.5:3b",
            category="auto",
            messages=[LLMMessage(role="user", content="test")],
            provider_override=ollama,
        )


def test_sanitize_error_url_masks_gemini_key() -> None:
    raw = "HTTP 429 at https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent?key=AIzaSuperSecret999&alt=json"
    cleaned = _sanitize_error_url(raw)
    assert "AIzaSuperSecret999" not in cleaned
    assert "key=***REDACTED***" in cleaned


def test_ai_endpoints_auth_and_validation() -> None:
    client = TestClient(app)
    assert client.post("/api/v1/ai/analyze/BTC-USDT").status_code == 401
    assert (
        client.patch(
            "/api/v1/ai/quota/policy?provider=gemini&model=gemini-2.5-flash",
            json={"rpd_limit": 200},
        ).status_code
        == 401
    )
    assert client.get("/api/v1/ai/analyses?action=INVALID").status_code == 400
    assert client.get("/api/v1/ai/watchlist?status=unknown").status_code == 400
