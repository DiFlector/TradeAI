"""Изолированная БД: Qwen может ограничить вход и предложить только виртуальный выход."""
import json
import os
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from tradeai_ai_worker import news_trade_events
from tradeai_backend.news_trade_risk import load_news_trade_risk
from tradeai_backend.routers.ai import evaluate_ai_gate_for_symbol
from tradeai_shared.news_event_policy import NEWS_EVENT_MODEL, NEWS_EVENT_VERSION, NewsEvent, NewsEventAnalysis

pytestmark = [pytest.mark.integration, pytest.mark.skipif(
    not os.getenv("TRADEAI_TEST_DATABASE_NAME"), reason="нужна отдельная временная тестовая БД")]


def isolated_engine():
    name = os.environ["TRADEAI_TEST_DATABASE_NAME"]
    if not name.startswith("tradeai_news_test_"):
        raise RuntimeError("Запрещено запускать тест вне временной БД")
    return create_engine(make_url(os.environ["DATABASE_URL"]).set(database=name))


def test_qwen_event_risk_freshness_and_fail_closed():
    engine = isolated_engine()
    title = "Exchange confirms XRP worth $400 million was stolen in a hack."
    event = NewsEvent(symbol="XRP/USDT", event="hack", claim="reported", relation="direct", importance="high",
                      evidence_quote=title, reason="Сообщено о взломе")
    with engine.begin() as conn:
        conn.execute(text("""
          INSERT INTO app.news_event_model_health(model,reachable,checked_at,consecutive_errors)
          VALUES (:model,TRUE,NOW(),0) ON CONFLICT(model) DO UPDATE
          SET reachable=TRUE,checked_at=NOW(),consecutive_errors=0
        """), {"model": NEWS_EVENT_MODEL})
        for source in ("independent-one", "independent-two"):
            conn.execute(text("""
              INSERT INTO app.news_source_health(source,status,last_attempt_at,last_success_at,item_count)
              VALUES (:source,'ok',NOW(),NOW(),1) ON CONFLICT(source) DO UPDATE
              SET status='ok',last_attempt_at=NOW(),last_success_at=NOW()
            """), {"source": source})
        conn.execute(text("""
          INSERT INTO app.news_items
            (id,dedup_hash,source,title,summary,published_at,publication_time_verified,related_symbols,
             sentiment,impact,reliability,created_at)
          VALUES (100,'event-risk-hack','test',:title,'',NOW()-INTERVAL '10 minutes',TRUE,
                  '["XRP/USDT"]'::jsonb,'neutral','low',0.8,NOW()-INTERVAL '9 minutes')
        """), {"title": title})
    with engine.connect() as conn:
        pending = load_news_trade_risk(conn, now_utc=datetime.now(timezone.utc))
        assert pending["state"] == "ready" and "XRP/USDT" in pending["blocked"] and not pending["exit_signals"]
    payload = {"model_output": NewsEventAnalysis(events=[event]).model_dump(), "decisions": []}
    with engine.begin() as conn:
        conn.execute(text("""
          INSERT INTO app.news_event_assessments(news_id,analysis_version,model,status,payload,assessed_at)
          VALUES (100,:version,:model,'ready',CAST(:payload AS jsonb),NOW())
        """), {"version": NEWS_EVENT_VERSION, "model": NEWS_EVENT_MODEL, "payload": json.dumps(payload)})
    with engine.connect() as conn:
        risk = load_news_trade_risk(conn, now_utc=datetime.now(timezone.utc))
        assert risk["blocked"]["XRP/USDT"]["news_id"] == 100
        assert next(s for s in risk["exit_signals"] if s["symbol"] == "XRP/USDT")["news_id"] == 100
        gate = evaluate_ai_gate_for_symbol("XRP/USDT", entry_type="technical", timeframe="4h", conn=conn)
        assert not gate.allowed and "Qwen-новости #100" in gate.reason
    with engine.begin() as conn:
        conn.execute(text("""
          INSERT INTO app.news_items
            (id,dedup_hash,source,title,summary,published_at,publication_time_verified,related_symbols,
             sentiment,impact,reliability,created_at)
          VALUES (102,'event-risk-unresolved','test','Update on XRP','',NOW()-INTERVAL '10 seconds',TRUE,
                  '["XRP/USDT"]'::jsonb,'neutral','low',0.8,NOW()-INTERVAL '5 seconds')
        """))
    with engine.connect() as conn:
        unresolved = load_news_trade_risk(conn, now_utc=datetime.now(timezone.utc))
        assert "не разобрана" in unresolved["blocked"]["XRP/USDT"]["reason"]
        assert not any(s["news_id"] == 100 for s in unresolved["exit_signals"])
    with engine.begin() as conn:
        conn.execute(text("""
          INSERT INTO app.news_event_assessments(news_id,analysis_version,model,status,payload,assessed_at)
          VALUES (102,:version,:model,'ready','{"model_output":{"events":[]}}'::jsonb,NOW())
        """), {"version": NEWS_EVENT_VERSION, "model": NEWS_EVENT_MODEL})
    denial_title = "Exchange says XRP hack reports are false."
    denial = NewsEvent(symbol="XRP/USDT", event="hack", claim="denied", relation="direct", importance="low",
                       evidence_quote=denial_title, reason="Сообщение о взломе отрицается")
    with engine.begin() as conn:
        conn.execute(text("""
          INSERT INTO app.news_items
            (id,dedup_hash,source,title,summary,published_at,publication_time_verified,related_symbols,
             sentiment,impact,reliability,created_at)
          VALUES (101,'event-risk-denial','test',:title,'',NOW()-INTERVAL '1 minute',TRUE,
                  '["XRP/USDT"]'::jsonb,'neutral','low',0.8,NOW()-INTERVAL '30 seconds')
        """), {"title": denial_title})
        conn.execute(text("""
          INSERT INTO app.news_event_assessments(news_id,analysis_version,model,status,payload,assessed_at)
          VALUES (101,:version,:model,'ready',CAST(:payload AS jsonb),NOW())
        """), {"version": NEWS_EVENT_VERSION, "model": NEWS_EVENT_MODEL,
                "payload": json.dumps({"model_output": NewsEventAnalysis(events=[denial]).model_dump()})})
    with engine.connect() as conn:
        conflicting = load_news_trade_risk(conn, now_utc=datetime.now(timezone.utc))
        assert "противоречащее" in conflicting["blocked"]["XRP/USDT"]["reason"]
        assert not any(s["news_id"] == 100 for s in conflicting["exit_signals"])
    with engine.begin() as conn:
        conn.execute(text("UPDATE app.news_event_assessments SET assessed_at=NOW()+INTERVAL '1 hour' WHERE news_id=100"))
    with engine.connect() as conn:
        future = load_news_trade_risk(conn, now_utc=datetime.now(timezone.utc))
        assert "XRP/USDT" in future["blocked"] and not any(s["news_id"] == 100 for s in future["exit_signals"])
    with engine.begin() as conn:
        conn.execute(text("UPDATE app.news_event_assessments SET assessed_at=NOW() WHERE news_id=100"))
        conn.execute(text("UPDATE app.news_event_model_health SET checked_at=NOW()-INTERVAL '4 minutes' WHERE model=:model"),
                     {"model": NEWS_EVENT_MODEL})
    with engine.connect() as conn:
        stale = load_news_trade_risk(conn, now_utc=datetime.now(timezone.utc))
        assert stale["state"] == "unavailable" and not stale["exit_signals"]
    engine.dispose()


def test_positive_qwen_event_queues_recheck_not_order(monkeypatch):
    engine = isolated_engine()
    title = "SEC approves a spot ETF for Litecoin."
    with engine.begin() as conn:
        conn.execute(text("""
          INSERT INTO app.news_items
            (id,dedup_hash,source,title,summary,published_at,publication_time_verified,related_symbols,
             sentiment,impact,reliability,created_at)
          VALUES (200,'event-risk-etf','test',:title,'',NOW(),TRUE,
                  '["LTC/USDT"]'::jsonb,'positive','high',0.8,NOW()-INTERVAL '30 seconds')
        """), {"title": title})
    answer = NewsEventAnalysis(events=[NewsEvent(symbol="LTC/USDT", event="etf_approval", claim="reported",
        relation="direct", importance="high", evidence_quote=title, reason="Одобрен ETF")])
    monkeypatch.setattr(news_trade_events, "load_whitelist_pairs", lambda *_: ["LTC/USDT", "XRP/USDT", "BTC/USDT", "BCH/USDT", "SOL/USDT"])
    monkeypatch.setattr(news_trade_events, "analyze_news_event_locally", lambda *_a, **_k: answer)
    assert news_trade_events.run_news_trade_event(engine, config_path="unused")
    with engine.connect() as conn:
        row = conn.execute(text("SELECT status FROM app.news_event_assessments WHERE news_id=200")).scalar_one()
        assert row == "ready"
        recheck = conn.execute(text("SELECT symbol FROM app.ai_recheck_events WHERE source_id=200")).scalar_one()
        assert recheck == "LTC/USDT"
        assert conn.execute(text("SELECT COUNT(*) FROM app.news_event_recheck_links WHERE symbol='LTC/USDT'")).scalar_one() == 1
    title_off = "SEC approves a spot ETF for XRP."
    with engine.begin() as conn:
        conn.execute(text("UPDATE app.runtime_settings SET ai_signal_mode='off' WHERE id=1"))
        conn.execute(text("""
          INSERT INTO app.news_items
            (id,dedup_hash,source,title,summary,published_at,publication_time_verified,related_symbols,
             sentiment,impact,reliability,created_at)
          VALUES (201,'event-risk-off','test',:title,'',NOW(),TRUE,
                  '["XRP/USDT"]'::jsonb,'positive','high',0.8,NOW())
        """), {"title": title_off})
    answer_off = NewsEventAnalysis(events=[NewsEvent(symbol="XRP/USDT", event="etf_approval", claim="reported",
        relation="direct", importance="high", evidence_quote=title_off, reason="Одобрен ETF")])
    monkeypatch.setattr(news_trade_events, "analyze_news_event_locally", lambda *_a, **_k: answer_off)
    assert news_trade_events.run_news_trade_event(engine, config_path="unused")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM app.ai_recheck_events WHERE source_id=201")).scalar_one() == 0
    engine.dispose()
