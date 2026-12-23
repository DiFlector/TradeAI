from __future__ import annotations

from datetime import datetime, timedelta, timezone

from tradeai_shared.ai_signal_gate import AISignalGateInput, evaluate_ai_signal_gate


def test_ai_gate_off_allows_technical_and_blocks_ai_entry() -> None:
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    tech = evaluate_ai_signal_gate(AISignalGateInput(symbol="BTC/USDT", mode="off", entry_type="technical", now_utc=now))
    assert tech.allowed is True

    ai_only = evaluate_ai_signal_gate(AISignalGateInput(symbol="BTC/USDT", mode="off", entry_type="ai", now_utc=now))
    assert ai_only.allowed is False


def test_ai_gate_veto_mode_allows_absent_or_valid_buy_and_blocks_hold_sell_bad_risk_or_news() -> None:
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    base = dict(
        symbol="SOL/USDT",
        mode="veto",
        entry_type="technical",
        now_utc=now,
        ai_state_known=True,
        ai_worker_healthy=True,
        analysis_id=10,
        analysis_action="BUY",
        analysis_confidence=0.75,
        analysis_risk_check_passed=True,
        analysis_expires_at=now + timedelta(hours=2),
    )

    # Свежий валидный BUY проходит
    assert evaluate_ai_signal_gate(AISignalGateInput(**base)).allowed is True

    # В режиме veto истёкший тикерный TTL у валидного BUY из текущего 4ч окна не ветирует техиндикатор
    expired_buy = evaluate_ai_signal_gate(
        AISignalGateInput(**{**base, "analysis_expires_at": now - timedelta(minutes=1)})
    )
    assert expired_buy.allowed is True and expired_buy.vetoed is False

    # Отсутствие разбора (например, пара вне Топ-3) при здоровом ai-worker и чистых новостях пропускает вход
    no_analysis = evaluate_ai_signal_gate(
        AISignalGateInput(
            symbol="DOGE/USDT",
            mode="veto",
            entry_type="technical",
            now_utc=now,
            ai_state_known=True,
            ai_worker_healthy=True,
        )
    )
    assert no_analysis.allowed is True and no_analysis.vetoed is False

    # В режиме veto запрещены AI-инициированные входы
    ai_entry_in_veto = evaluate_ai_signal_gate(AISignalGateInput(**{**base, "entry_type": "ai"}))
    assert ai_entry_in_veto.allowed is False and ai_entry_in_veto.vetoed is True

    # HOLD и SELL -> вето
    hold_dec = evaluate_ai_signal_gate(AISignalGateInput(**{**base, "analysis_action": "HOLD"}))
    assert hold_dec.allowed is False and hold_dec.vetoed is True
    sell_dec = evaluate_ai_signal_gate(AISignalGateInput(**{**base, "analysis_action": "SELL"}))
    assert sell_dec.allowed is False and sell_dec.vetoed is True

    # Проваленный risk_check -> вето
    bad_risk = evaluate_ai_signal_gate(AISignalGateInput(**{**base, "analysis_risk_check_passed": False}))
    assert bad_risk.allowed is False and bad_risk.vetoed is True

    # Критичная негативная новость -> вето даже без разбора или при BUY
    news_dec = evaluate_ai_signal_gate(
        AISignalGateInput(**{**base, "has_high_negative_news": True, "high_negative_news_title": "Exchange hack"})
    )
    assert news_dec.allowed is False and news_dec.vetoed is True

    # Упавший ai-worker или неизвестное состояние -> fail-closed
    down_dec = evaluate_ai_signal_gate(AISignalGateInput(**{**base, "ai_worker_healthy": False}))
    assert down_dec.allowed is False and down_dec.vetoed is True
    unknown_dec = evaluate_ai_signal_gate(AISignalGateInput(**{**base, "ai_state_known": False}))
    assert unknown_dec.allowed is False and unknown_dec.vetoed is True


def test_ai_gate_signal_mode_requires_fresh_valid_buy_confidence_and_risk_check() -> None:
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    base = dict(
        symbol="ETH/USDT",
        mode="signal",
        entry_type="ai",
        now_utc=now,
        ai_state_known=True,
        ai_worker_healthy=True,
        analysis_id=42,
        analysis_action="BUY",
        analysis_confidence=0.72,
        analysis_risk_check_passed=True,
        analysis_expires_at=now + timedelta(hours=3),
        min_confidence=0.60,
    )

    ok = evaluate_ai_signal_gate(AISignalGateInput(**base))
    assert ok.allowed is True and ok.signal_triggered is True

    # Отсутствие разбора -> строгий отказ
    missing = evaluate_ai_signal_gate(
        AISignalGateInput(
            symbol="ETH/USDT",
            mode="signal",
            entry_type="ai",
            now_utc=now,
            ai_state_known=True,
            ai_worker_healthy=True,
        )
    )
    assert missing.allowed is False and missing.vetoed is True

    # Просроченный TTL -> строгий отказ
    expired = evaluate_ai_signal_gate(
        AISignalGateInput(**{**base, "analysis_expires_at": now - timedelta(minutes=1)})
    )
    assert expired.allowed is False and expired.vetoed is True

    # Низкая уверенность -> отказ
    low_conf = evaluate_ai_signal_gate(AISignalGateInput(**{**base, "analysis_confidence": 0.45}))
    assert low_conf.allowed is False

    # Проваленный risk_check -> отказ
    bad_risk = evaluate_ai_signal_gate(AISignalGateInput(**{**base, "analysis_risk_check_passed": False}))
    assert bad_risk.allowed is False
