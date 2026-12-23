"""Проверка фактических и реконструированных причин только во временной БД."""
import os
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from tradeai_backend.routers import ai
from tradeai_shared.ai_signal_gate import AISignalGateDecision

pytestmark = [pytest.mark.integration, pytest.mark.skipif(
    not os.getenv("TRADEAI_TEST_DATABASE_NAME"), reason="нужна отдельная временная тестовая БД")]


def test_buy_diagnostics_distinguish_snapshot_checks_from_recorded_freqtrade(monkeypatch):
    name = os.environ["TRADEAI_TEST_DATABASE_NAME"]
    if not name.startswith("tradeai_news_test_"):
        raise RuntimeError("Запрещено запускать тест вне временной БД")
    engine = create_engine(make_url(os.environ["DATABASE_URL"]).set(database=name))
    now = datetime.now(timezone.utc)
    close = datetime.fromtimestamp(int(now.timestamp()) // 14400 * 14400, timezone.utc)
    with engine.begin() as conn:
        conn.execute(text("""INSERT INTO app.scanner_results
          (id,timeframe,price,spread_pct,volume_24h_usdt,candle_close_at,ticker_at,ticker_received_at,price_source,data_quality_valid)
          VALUES (501,'4h',1,0.04,800000,:close,:ticker,:received,'bybit_ticker',TRUE)"""),
          {"close": close, "ticker": now-timedelta(minutes=2), "received": now-timedelta(minutes=1, seconds=30)})
        conn.execute(text("""INSERT INTO app.ai_analyses
          (id,symbol,timeframe,action,confidence,risk_check_passed,risk_check_notes,created_at,expires_at,source_snapshot_id)
          VALUES (500,'OP/USDT','4h','BUY',0.7,TRUE,'[]'::jsonb,:created,:expires,501),
                 (501,'OP/USDT','4h','HOLD',0.7,TRUE,'[]'::jsonb,:newer,:expires,NULL),
                 (502,'BTC/USDT','4h','BUY',0.7,FALSE,'["R:R ниже порога"]'::jsonb,:created,:expires,NULL)"""),
          {"created": now-timedelta(minutes=1), "newer": now-timedelta(seconds=30), "expires": now+timedelta(minutes=10)})
        conn.execute(text("""INSERT INTO freqtrade.risk_entry_decisions
          (pair,checked_at,allowed,reasons,entry_tag) VALUES ('OP/USDT',:now,FALSE,'["лимит"]'::jsonb,'ai_500')"""), {"now": now})
    monkeypatch.setattr(ai, "evaluate_ai_gate_for_symbol", lambda *_a, **_kw: AISignalGateDecision(
        allowed=False, mode="signal", vetoed=True, reason="текущая проверка"))
    with engine.connect() as conn:
        rows = {r["analysis_id"]: r for r in ai.get_ai_entry_diagnostics(limit=50, offset=0, conn=conn)}
    op = rows[500]
    assert op["snapshot"]["verified_at_analysis"] is True
    assert op["liquidity_at_analysis"]["allowed"] is False and "800 000" in op["liquidity_at_analysis"]["reason"]
    assert op["latest_action"] == "HOLD" and op["current_gate"] is None
    assert op["freqtrade_risk_decision"]["allowed"] is False and op["freqtrade_risk_decision"]["reasons"] == ["лимит"]
    btc = rows[502]
    assert btc["liquidity_at_analysis"] is None and btc["freqtrade_risk_decision"] is None
    assert btc["current_gate"]["reason"] == "текущая проверка"
    engine.dispose()


def test_real_gate_uses_saved_snapshot_liquidity_in_isolated_db(monkeypatch):
    name = os.environ["TRADEAI_TEST_DATABASE_NAME"]
    if not name.startswith("tradeai_news_test_"):
        raise RuntimeError("Запрещено запускать тест вне временной БД")
    engine = create_engine(make_url(os.environ["DATABASE_URL"]).set(database=name))
    now = datetime.now(timezone.utc)
    close = datetime.fromtimestamp(int(now.timestamp()) // 14400 * 14400, timezone.utc)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO app.runtime_settings(id,ai_signal_mode) VALUES (1,'signal') ON CONFLICT(id) DO UPDATE SET ai_signal_mode='signal'"))
        conn.execute(text("""INSERT INTO app.service_heartbeats(service_name,status,updated_at)
          VALUES ('ai-worker','healthy',:now) ON CONFLICT(service_name) DO UPDATE SET status='healthy',updated_at=:now"""), {"now": now})
        conn.execute(text("""INSERT INTO app.scanner_results
          (id,timeframe,price,spread_pct,volume_24h_usdt,candle_close_at,ticker_at,ticker_received_at,price_source,data_quality_valid)
          VALUES (503,'4h',1,0.04,800000,:close,:ticker,:received,'bybit_ticker',TRUE)"""),
          {"close": close, "ticker": now-timedelta(seconds=10), "received": now-timedelta(seconds=5)})
        conn.execute(text("""INSERT INTO app.ai_analyses
          (id,symbol,timeframe,action,confidence,risk_check_passed,risk_check_notes,created_at,expires_at,source_snapshot_id)
          VALUES (503,'DOGE/USDT','4h','BUY',0.7,TRUE,'[]'::jsonb,:created,:expires,503)"""),
          {"created": now-timedelta(seconds=1), "expires": now+timedelta(minutes=10)})
    monkeypatch.setattr(ai, "load_news_trade_risk", lambda *_a, **_kw: {
        "state": "ready", "blocked": {}, "positive_events": [], "reason": ""})
    with engine.connect() as conn:
        result = ai.evaluate_ai_gate_for_symbol("DOGE/USDT", entry_type="ai", timeframe="4h", conn=conn)
    assert not result.allowed and result.analysis_id == 503 and result.analysis_action == "BUY"
    assert "800 000" in result.reason and "5 000 000" in result.reason
    engine.dispose()
