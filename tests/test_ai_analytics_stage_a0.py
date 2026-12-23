from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from tradeai_shared.analytics_schemas import (
    AIAnalysisPayload,
    LLMQuotaPolicy,
    LLMQuotaUsageSnapshot,
    ScannerResultItem,
    WatchEntryZone,
)
from tradeai_shared.config_guard import redact_config
from tradeai_shared.quota_manager import (
    evaluate_quota_request,
    format_msk_datetime,
    get_quota_day_window,
)


def test_watch_entry_zone_rejects_inverted_bounds() -> None:
    with pytest.raises(ValidationError):
        WatchEntryZone(min_price=105.0, max_price=100.0)


def test_ai_analysis_payload_validates_structured_json() -> None:
    payload = AIAnalysisPayload(
        symbol="BTC/USDT",
        timestamp=datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc),
        action="HOLD",
        confidence=0.62,
        market_regime="downtrend",
        entry_price=88500.0,
        watch_entry_zone=WatchEntryZone(min_price=87800.0, max_price=88500.0),
        take_profit=93000.0,
        stop_loss=86200.0,
        invalidation_price=85500.0,
        time_horizon="4h-1d",
        risk_reward_ratio=2.1,
        reasoning="Цена снижается к зоне поддержки; ждём подтверждения отскока на закрытой свече.",
        bullish_factors=["Поддержка на 4h"],
        bearish_factors=["Слабый импульс"],
        invalidation_conditions=["Закрытие 4h ниже 85500"],
    )
    assert payload.action == "HOLD"
    assert payload.watch_entry_zone is not None
    assert payload.watch_entry_zone.min_price == 87800.0


def test_scanner_result_score_bounds() -> None:
    with pytest.raises(ValidationError):
        ScannerResultItem(symbol="BTC/USDT", price=90000.0, score=101.0)
    with pytest.raises(ValidationError):
        ScannerResultItem(symbol="BTC/USDT", price=90000.0, score=-1.0)


def test_quota_policy_rejects_reserve_greater_than_limit() -> None:
    with pytest.raises(ValidationError):
        LLMQuotaPolicy(
            provider="gemini",
            model="gemini-2.5-flash",
            rpd_limit=50,
            reserved_for_auto_rpd=51,
        )
    with pytest.raises(ValidationError):
        LLMQuotaPolicy(
            provider="gemini",
            model="gemini-2.5-flash",
            rpm_limit=5,
            reserved_for_auto_rpm=6,
        )


def test_quota_chat_cannot_consume_auto_analysis_reserve() -> None:
    policy = LLMQuotaPolicy(
        provider="gemini",
        model="gemini-2.5-flash",
        rpm_limit=10,
        tpm_limit=250000,
        rpd_limit=250,
        reserved_for_auto_rpd=40,
        reserved_for_auto_rpm=2,
        reset_timezone="America/Los_Angeles",
    )
    now = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)

    # Чат исчерпал все свои 210 RPD (250 - 40), автоанализ ещё не тратил резерв
    usage = LLMQuotaUsageSnapshot(
        total_rpd_used=210,
        auto_rpd_used=0,
        interactive_rpd_used=210,
        rpm_used=0,
        tpm_used=0,
    )

    chat_decision = evaluate_quota_request(policy, usage, category="chat", now_utc=now)
    assert chat_decision.allowed is False
    assert chat_decision.chat_rpd_limit == 210
    assert chat_decision.chat_rpd_remaining == 0
    assert chat_decision.auto_rpd_remaining == 40
    assert "зарезервирован под автоанализ" in chat_decision.reason
    assert "МСК" in chat_decision.next_reset_msk

    manual_decision = evaluate_quota_request(policy, usage, category="manual", now_utc=now)
    assert manual_decision.allowed is False

    # Автоанализ по-прежнему спокойно проходит и видит свои 40 запросов
    auto_decision = evaluate_quota_request(policy, usage, category="auto", now_utc=now)
    assert auto_decision.allowed is True
    assert auto_decision.auto_rpd_remaining == 40


def test_quota_rpm_reserve_blocks_chat_but_allows_auto() -> None:
    policy = LLMQuotaPolicy(
        provider="gemini",
        model="gemini-2.5-flash",
        rpm_limit=10,
        rpd_limit=250,
        reserved_for_auto_rpd=40,
        reserved_for_auto_rpm=2,
    )
    now = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)
    usage = LLMQuotaUsageSnapshot(
        total_rpd_used=10,
        auto_rpd_used=2,
        interactive_rpd_used=8,
        rpm_used=8,  # осталось 2 RPM — ровно резерв под автоанализ
        tpm_used=1000,
    )

    assert evaluate_quota_request(policy, usage, category="chat", now_utc=now).allowed is False
    assert evaluate_quota_request(policy, usage, category="auto", now_utc=now).allowed is True


def test_local_chat_only_model_blocked_for_auto_analysis() -> None:
    local_policy = LLMQuotaPolicy(
        provider="ollama",
        model="qwen2.5:3b",
        chat_only=True,
        rpm_limit=60,
        tpm_limit=1000000,
        rpd_limit=100000,
        reserved_for_auto_rpd=0,
        reserved_for_auto_rpm=0,
        reset_timezone="Europe/Moscow",
    )
    now = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)
    usage = LLMQuotaUsageSnapshot()

    assert evaluate_quota_request(local_policy, usage, category="chat", now_utc=now).allowed is True
    auto_decision = evaluate_quota_request(local_policy, usage, category="auto", now_utc=now)
    assert auto_decision.allowed is False
    assert "chat_only" in auto_decision.reason


def test_quota_cooldown_and_tpm_enforcement() -> None:
    now = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)
    policy = LLMQuotaPolicy(
        provider="gemini",
        model="gemini-2.5-flash",
        tpm_limit=10000,
        cooldown_until=now + timedelta(minutes=5),
    )
    decision = evaluate_quota_request(policy, LLMQuotaUsageSnapshot(), category="auto", now_utc=now)
    assert decision.allowed is False
    assert "cooldown" in decision.reason
    assert "МСК" in decision.reason

    policy_no_cd = policy.model_copy(update={"cooldown_until": None})
    tpm_decision = evaluate_quota_request(
        policy_no_cd,
        LLMQuotaUsageSnapshot(tpm_used=9500),
        category="auto",
        now_utc=now,
        estimated_tokens=1000,
    )
    assert tpm_decision.allowed is False
    assert "TPM" in tpm_decision.reason


def test_quota_day_window_converts_pst_midnight_to_msk() -> None:
    # 30 ноября — зимнее время в LA (PST = UTC-8), полночь LA = 08:00 UTC = 11:00 МСК
    now = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    start_utc, next_reset_utc, next_reset_msk = get_quota_day_window(
        now,
        reset_timezone="America/Los_Angeles",
    )
    assert start_utc == datetime(2026, 11, 30, 8, 0, tzinfo=timezone.utc)
    assert next_reset_utc == datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
    assert next_reset_msk == "01.12.2026 11:00 МСК"
    assert format_msk_datetime(now) == "30.11.2026 15:00 МСК"


def test_redact_config_masks_llm_and_telegram_secrets() -> None:
    raw = {
        "AI_DEFAULT_PROVIDER": "gemini",
        "GEMINI_MODEL": "gemini-2.5-flash",
        "GEMINI_API_KEY": "AIzaSySecretKey123",
        "DEEPSEEK_API_KEY": "sk-deepseek-secret",
        "TELEGRAM_BOT_TOKEN": "123456:ABC-DEF-secret",
        "CUSTOM_PROVIDER_API_KEY": "secret-custom",
        "OLLAMA_BASE_URL": "http://host.docker.internal:11434",
        "LOCAL_LLM_MODEL": "qwen2.5:3b",
        "nested": {"auth_session_secret": "hex-secret", "empty_token": ""},
    }
    redacted = redact_config(raw)
    assert redacted["GEMINI_API_KEY"] == "***REDACTED***"
    assert redacted["DEEPSEEK_API_KEY"] == "***REDACTED***"
    assert redacted["TELEGRAM_BOT_TOKEN"] == "***REDACTED***"
    assert redacted["CUSTOM_PROVIDER_API_KEY"] == "***REDACTED***"
    assert redacted["nested"]["auth_session_secret"] == "***REDACTED***"
    assert redacted["nested"]["empty_token"] == ""
    assert redacted["AI_DEFAULT_PROVIDER"] == "gemini"
    assert redacted["GEMINI_MODEL"] == "gemini-2.5-flash"
    assert redacted["LOCAL_LLM_MODEL"] == "qwen2.5:3b"


def test_migration_001_defines_all_stage_a0_tables() -> None:
    # Поддержка запуска как с хоста, так и из контейнера (если смонтировано)
    candidates = [
        Path("/srv/tradeAI/infra/postgres/migrations/001_ai_analytics_schema.sql"),
        Path("/infra/postgres/migrations/001_ai_analytics_schema.sql"),
    ]
    migration_file = next((p for p in candidates if p.is_file()), None)
    if migration_file is None:
        pytest.skip("Каталог infra/postgres/migrations не смонтирован в тестовый контейнер.")
    sql = migration_file.read_text(encoding="utf-8")
    expected_tables = [
        "app.scanner_runs",
        "app.scanner_results",
        "app.news_items",
        "app.ai_analyses",
        "app.ai_watchlist",
        "app.ai_chat_sessions",
        "app.ai_chat_messages",
        "app.llm_quota_policies",
        "app.llm_usage_logs",
        "app.notification_logs",
    ]
    for table in expected_tables:
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql
