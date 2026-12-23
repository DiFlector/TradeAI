from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from tradeai_ai_worker.telegram_notifier import (
    format_ai_signal_event,
    format_high_news_event,
    format_notification_text,
    format_scanner_setup_event,
    format_trade_close_event,
    format_trade_open_event,
    is_quiet_hours_msk,
    strip_secrets_from_notification,
    _send_telegram_http,
)
from tradeai_shared.analytics_schemas import NotificationEvent


def test_telegram_proxy_failure_does_not_fall_back_to_direct(monkeypatch) -> None:
    monkeypatch.setenv("TELEGRAM_HTTPS_PROXY", "http://gemini-proxy:7890")
    handler = Mock()
    opener = Mock()
    opener.open.side_effect = OSError("proxy unavailable")
    direct = Mock()
    monkeypatch.setattr("urllib.request.ProxyHandler", handler)
    monkeypatch.setattr("urllib.request.build_opener", Mock(return_value=opener))
    monkeypatch.setattr("urllib.request.urlopen", direct)

    with pytest.raises(OSError, match="proxy unavailable"):
        _send_telegram_http("test-token", "test-chat", "test")
    handler.assert_called_once_with({"https": "http://gemini-proxy:7890"})
    direct.assert_not_called()


def test_strip_secrets_from_notification_masks_all_tokens_and_keys() -> None:
    leaked = (
        "Alert bot=1234567890:AAHSecretBotTokenValue12345678901 "
        "google=AIzaSySuperSecretKeyValue123456 "
        "vertex=AQ.Ab8RN6SuperSecretKeyValue123456 "
        "deepseek=sk-1234567890abcdef123456 "
        "password=my_plain_pass"
    )
    cleaned = strip_secrets_from_notification(leaked)
    assert "AAHSecretBotToken" not in cleaned
    assert "AIzaSySuperSecret" not in cleaned
    assert "AQ.Ab8RN6SuperSecret" not in cleaned
    assert "sk-1234567890" not in cleaned
    assert "my_plain_pass" not in cleaned
    assert "***REDACTED***" in cleaned


def test_quiet_hours_msk_boundaries() -> None:
    # 20:30 UTC = 23:30 МСК -> тихие часы
    assert is_quiet_hours_msk(datetime(2026, 12, 1, 20, 30, tzinfo=timezone.utc)) is True
    # 03:00 UTC = 06:00 МСК -> тихие часы
    assert is_quiet_hours_msk(datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc)) is True
    # 06:00 UTC = 09:00 МСК -> активное время
    assert is_quiet_hours_msk(datetime(2026, 12, 1, 6, 0, tzinfo=timezone.utc)) is False
    # 18:00 UTC = 21:00 МСК -> активное время (ежедневная сводка)
    assert is_quiet_hours_msk(datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)) is False


def test_format_notification_text_adds_tag_and_msk_time() -> None:
    ev = NotificationEvent(
        category="trade",
        dedup_key="test:1",
        title="Открыта сделка #1 · BTC/USDT",
        body="Вход: 60000 | Объём: 50 USDT",
    )
    text_out = format_notification_text(ev, now_utc=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc))
    assert text_out.startswith("[СДЕЛКА] Открыта сделка #1")
    assert "01.12.2026 15:00 МСК" in text_out


def test_all_event_formatters_produce_compact_structured_cards() -> None:
    ev_open = format_trade_open_event(
        {"id": 10, "pair": "SOL/USDT", "open_rate": 72.5, "amount": 0.69, "stake_amount": 50.0, "stop_loss": 68.0, "strategy": "DualRegime"}
    )
    assert ev_open.category == "trade"
    assert "SOL/USDT" in ev_open.body

    ev_close = format_trade_close_event(
        {"id": 10, "pair": "SOL/USDT", "open_rate": 72.5, "close_rate": 76.0, "close_profit": 0.048, "close_profit_abs": 2.4, "exit_reason": "roi"}
    )
    assert "+2.40 USDT" in ev_close.body

    ev_news = format_high_news_event(
        {"dedup_hash": "abcdef1234567890abcdef1234567890", "source": "bybit_announcements", "title": "Bybit listing update", "sentiment": "positive", "related_symbols": ["BTC/USDT"]}
    )
    assert ev_news.category == "news"
    assert "BTC/USDT" in ev_news.body

    ev_scan = format_scanner_setup_event(
        {"symbol": "ETH/USDT", "score": 78.5, "market_regime": "uptrend", "price": 2100.0, "reasons": ["Пробой", "Объём"]}
    )
    assert ev_scan.category == "ai"
    assert "78.5/100" in ev_scan.body

    ev_ai = format_ai_signal_event(
        {"id": 5, "symbol": "BTC/USDT", "action": "BUY", "confidence": 0.72, "provider": "gemini", "model": "gemini-3.8-flash", "entry_price": 60000, "stop_loss": 58000, "take_profit": 65000, "risk_reward_ratio": 2.5, "risk_check_passed": True, "reasoning": "Сильный отскок."}
    )
    assert ev_ai.category == "ai"
    assert "ПРОЙДЕН" in ev_ai.body
