from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from tradeai_backend.routers import ai

NOW = datetime(2026, 12, 1, 12, 15, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def known_news_risk(monkeypatch):
    # Эти тесты изолированно проверяют свежесть прежнего Gemini-снимка.
    monkeypatch.setattr(ai, "load_news_trade_risk", lambda *_a, **_k: {
        "state": "ready", "blocked": {}, "positive_events": [], "reason": ""})


class FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


class Result:
    def __init__(self, value):
        self.value = value
    def first(self):
        return self.value
    def mappings(self):
        return self


class Connection:
    def __init__(self, *, mode="veto", fresh=True, analysis_age=timedelta(seconds=20), action="BUY",
                 volume=10_000_000.0, spread=0.01):
        now = NOW
        close = now.replace(hour=(now.hour // 4) * 4, minute=0, second=0, microsecond=0)
        analysis_created = now - analysis_age
        analysis_close = analysis_created.replace(
            hour=(analysis_created.hour // 4) * 4, minute=0, second=0, microsecond=0
        )
        ticker_at = analysis_created - timedelta(minutes=1 if fresh else 30)
        ticker_received = analysis_created - timedelta(seconds=10) if fresh else now - timedelta(seconds=30)
        self.rows = iter([
            (mode,) if mode is not None else None,
            {"status": "healthy", "updated_at": now - timedelta(seconds=1)},
            {"id": 1, "action": action, "confidence": 0.8, "risk_check_passed": True,
             "expires_at": now + timedelta(minutes=10), "analysis_created_at": analysis_created,
             "timeframe": "4h", "price": 60000.0, "spread_pct": spread, "volume_24h_usdt": volume,
             "candle_close_at": analysis_close if fresh else close, "ticker_at": ticker_at,
             "ticker_received_at": ticker_received, "price_source": "bybit_ticker", "data_quality_valid": True},
        ])
        self.queries = []
    def execute(self, query, parameters=None):
        self.queries.append((str(query), parameters))
        return Result(next(self.rows))


def test_gate_requires_fresh_provenance_and_exact_timeframe(monkeypatch):
    monkeypatch.setattr(ai, "datetime", FixedDatetime)
    conn = Connection()
    decision = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="technical", timeframe="4h", conn=conn)
    assert decision.allowed is True
    assert decision.analysis_id == 1 and decision.analysis_created_at is not None
    assert conn.queries[-1][1]["timeframe"] == "4h"
    stale_veto = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="technical", timeframe="4h", conn=Connection(mode="veto", fresh=False))
    assert stale_veto.allowed is False and "устарели" in stale_veto.reason
    stale_signal = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="ai", timeframe="4h", conn=Connection(mode="signal", fresh=False))
    assert stale_signal.allowed is False and "устарели" in stale_signal.reason


def test_veto_ignores_stale_analysis_older_than_4h_and_30m_ticker_expiry(monkeypatch):
    class FortyPastClose(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 1, 12, 40, tzinfo=timezone.utc)

    monkeypatch.setattr(ai, "datetime", FortyPastClose)

    # В veto разбор старше 4 часов (даже HOLD) игнорируется и не блокирует технический вход
    old_hold_conn = Connection(mode="veto", fresh=True, analysis_age=timedelta(hours=5), action="HOLD")
    old_hold_conn.rows = iter([
        ("veto",),
        {"status": "healthy", "updated_at": FortyPastClose.now() - timedelta(seconds=1)},
        {
            "id": 2, "action": "HOLD", "confidence": 0.7, "risk_check_passed": True,
            "expires_at": FortyPastClose.now() - timedelta(hours=1),
            "analysis_created_at": FortyPastClose.now() - timedelta(hours=5),
            "timeframe": "4h", "price": 0.1, "spread_pct": 0.02, "volume_24h_usdt": 10_000_000.0,
            "candle_close_at": datetime(2026, 12, 1, 4, 0, tzinfo=timezone.utc),
            "ticker_at": FortyPastClose.now() - timedelta(hours=5, minutes=1),
            "ticker_received_at": FortyPastClose.now() - timedelta(hours=5, seconds=10),
            "price_source": "bybit_ticker", "data_quality_valid": True,
        },
    ])
    res_old = ai.evaluate_ai_gate_for_symbol("DOGE-USDT", entry_type="technical", timeframe="4h", conn=old_hold_conn)
    assert res_old.allowed is True and res_old.vetoed is False and res_old.analysis_id is None

    # Разбор 30-минутной давности (валидный в 12:10 UTC): в veto проходит, в signal блокируется по 20м тикеру
    def make_30m_conn(mode_val):
        now_t = FortyPastClose.now()
        created = now_t - timedelta(minutes=30)  # 12:10 UTC
        c = Connection(mode=mode_val)
        c.rows = iter([
            (mode_val,),
            {"status": "healthy", "updated_at": now_t - timedelta(seconds=1)},
            {
                "id": 9, "action": "BUY", "confidence": 0.8, "risk_check_passed": True,
                "expires_at": now_t + timedelta(minutes=10),
                "analysis_created_at": created,
                "timeframe": "4h", "price": 60000.0, "spread_pct": 0.01, "volume_24h_usdt": 10_000_000.0,
                "candle_close_at": datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
                "ticker_at": created - timedelta(minutes=1),
                "ticker_received_at": created - timedelta(seconds=30),
                "price_source": "bybit_ticker", "data_quality_valid": True,
            },
        ])
        return c

    res_veto_30m = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="technical", timeframe="4h", conn=make_30m_conn("veto"))
    assert res_veto_30m.allowed is True and res_veto_30m.analysis_id == 9

    res_signal_30m = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="ai", timeframe="4h", conn=make_30m_conn("signal"))
    assert res_signal_30m.allowed is False and "устарели" in res_signal_30m.reason


def test_unknown_ai_mode_fails_closed(monkeypatch):
    monkeypatch.setattr(ai, "datetime", FixedDatetime)
    result = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="technical", timeframe="4h", conn=Connection(mode=None))
    assert result.allowed is False and result.vetoed


def test_qwen_news_unavailable_or_adverse_blocks_entries(monkeypatch):
    monkeypatch.setattr(ai, "datetime", FixedDatetime)
    monkeypatch.setattr(ai, "load_news_trade_risk", lambda *_a, **_k: {
        "state": "unavailable", "reason": "Qwen недоступна", "blocked": {}, "positive_events": []})
    unavailable = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="technical", timeframe="4h", conn=Connection())
    assert not unavailable.allowed and "Qwen недоступна" in unavailable.reason
    monkeypatch.setattr(ai, "load_news_trade_risk", lambda *_a, **_k: {
        "state": "ready", "reason": "", "positive_events": [],
        "blocked": {"BTC/USDT": {"news_id": 9, "title": "Bitcoin hack", "reason": "важный негатив"}}})
    blocked = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="technical", timeframe="4h", conn=Connection())
    assert not blocked.allowed and "Qwen-новости #9" in blocked.reason


def test_positive_qwen_news_never_bypasses_missing_ai_signal(monkeypatch):
    monkeypatch.setattr(ai, "datetime", FixedDatetime)
    monkeypatch.setattr(ai, "load_news_trade_risk", lambda *_a, **_k: {
        "state": "ready", "reason": "", "blocked": {}, "positive_events": [{"symbol": "BTC/USDT"}]})
    result = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="ai", timeframe="4h", conn=Connection(mode="signal", action="HOLD"))
    assert not result.allowed and "HOLD" in result.reason


def test_ai_gate_explains_same_liquidity_restrictions_as_strategy(monkeypatch):
    monkeypatch.setattr(ai, "datetime", FixedDatetime)
    low = ai.evaluate_ai_gate_for_symbol("OP-USDT", entry_type="ai", timeframe="4h",
                                        conn=Connection(mode="signal", volume=800_000))
    assert not low.allowed and low.vetoed and "800 000" in low.reason and "5 000 000" in low.reason
    assert low.analysis_action == "BUY"
    wide = ai.evaluate_ai_gate_for_symbol("OP-USDT", entry_type="ai", timeframe="4h",
                                         conn=Connection(mode="signal", spread=0.36))
    assert not wide.allowed and "Спред" in wide.reason
    good = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="ai", timeframe="4h",
                                         conn=Connection(mode="signal", volume=5_000_000, spread=0.35))
    assert good.allowed and good.signal_triggered


def test_hybrid_mode_separates_technical_confluence_and_strict_ai_sleeve(monkeypatch):
    class FortyPastClose(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 1, 12, 40, tzinfo=timezone.utc)

    monkeypatch.setattr(ai, "datetime", FortyPastClose)
    now_t = FortyPastClose.now()
    created_30m = now_t - timedelta(minutes=30)

    def make_30m_conn():
        c = Connection(mode="hybrid")
        c.rows = iter([
            ("hybrid",),
            {"status": "healthy", "updated_at": now_t - timedelta(seconds=1)},
            {
                "id": 9, "action": "BUY", "confidence": 0.8, "risk_check_passed": True,
                "expires_at": now_t + timedelta(minutes=10),
                "analysis_created_at": created_30m,
                "timeframe": "4h", "price": 60000.0, "spread_pct": 0.01, "volume_24h_usdt": 10_000_000.0,
                "candle_close_at": datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
                "ticker_at": created_30m - timedelta(minutes=1),
                "ticker_received_at": created_30m - timedelta(seconds=30),
                "price_source": "bybit_ticker", "data_quality_valid": True,
            },
        ])
        return c

    # Technical в hybrid работает как confluence (30-мин тикер в пределах 4h окна -> allowed=True, delta=+1)
    tech_res = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="technical", timeframe="4h", conn=make_30m_conn())
    assert tech_res.allowed is True and tech_res.mode == "hybrid" and tech_res.ai_score_delta == 1

    # AI в hybrid требует строгой 20-мин свежести тикера как signal -> устарел
    ai_stale = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="ai", timeframe="4h", conn=make_30m_conn())
    assert ai_stale.allowed is False and "устарели" in ai_stale.reason

    # Теперь проверяем свежий снимок в NOW
    monkeypatch.setattr(ai, "datetime", FixedDatetime)
    low_liq = ai.evaluate_ai_gate_for_symbol("OP-USDT", entry_type="ai", timeframe="4h",
                                            conn=Connection(mode="hybrid", volume=4_500_000, spread=0.05))
    assert not low_liq.allowed and "5 000 000" in low_liq.reason

    wide_spr = ai.evaluate_ai_gate_for_symbol("OP-USDT", entry_type="ai", timeframe="4h",
                                             conn=Connection(mode="hybrid", volume=10_000_000, spread=0.36))
    assert not wide_spr.allowed and "Спред" in wide_spr.reason

    valid_ai = ai.evaluate_ai_gate_for_symbol("BTC-USDT", entry_type="ai", timeframe="4h",
                                             conn=Connection(mode="hybrid", volume=10_000_000, spread=0.01))
    assert valid_ai.allowed is True and valid_ai.signal_triggered is True and valid_ai.mode == "hybrid"
