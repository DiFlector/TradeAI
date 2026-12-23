"""Интеграция без сети; разрешена только во временной БД tradeai_news_test_*."""
import os
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from tradeai_ai_worker import news_advisory
from tradeai_ai_worker.news_engine import _build_news_item, backfill_news_rule_assessments, save_news_items
from tradeai_backend.routers.news import get_news_sentiment_summary, list_news
from tradeai_backend.routers.ai import evaluate_ai_gate_for_symbol

pytestmark = [pytest.mark.integration, pytest.mark.skipif(
    not os.getenv("TRADEAI_TEST_DATABASE_NAME"), reason="нужна отдельная временная тестовая БД")]


def test_news_revision_advisory_and_future_prices_in_isolated_db(monkeypatch):
    monkeypatch.setattr("tradeai_backend.routers.ai.load_news_trade_risk", lambda *_a, **_k: {
        "state": "ready", "blocked": {}, "positive_events": [], "reason": ""})
    name = os.environ["TRADEAI_TEST_DATABASE_NAME"]
    if not name.startswith("tradeai_news_test_"):
        raise RuntimeError("Запрещено запускать тест вне временной БД")
    url = make_url(os.environ["DATABASE_URL"]).set(database=name)
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("""
          INSERT INTO app.news_items
            (id, dedup_hash, source, title, summary, url, published_at, publication_time_verified,
             related_symbols, sentiment, impact, reliability, recheck_triggered, metadata, created_at)
          VALUES (1, 'integration-test', 'test', 'Bitcoin Cash gains', 'Payments to bank accounts', '',
                  NOW()-INTERVAL '1 hour', TRUE, '["BTC/USDT","BCH/USDT"]'::jsonb,
                  'negative', 'high', 0.8, FALSE, '{}'::jsonb, NOW()-INTERVAL '50 minutes')
        """))
    assert backfill_news_rule_assessments(engine) == 1
    advisory = news_advisory.NewsAdvisory(
        sentiment="positive", impact="medium", significance=3, category="market",
        facts=["Bitcoin Cash упомянут"], assumptions=[], risks=["Неизвестны причины"],
        assets=[news_advisory.AssetHypothesis(symbol="BCH", direction="positive", relation="direct",
                strength=2, horizon="hours", explanation="Гипотеза", evidence_quote="Bitcoin Cash",
                mechanism="Событие может повысить интерес к активу")], explanation="Тестовая оценка")
    monkeypatch.setattr(news_advisory, "analyze_news_locally", lambda *a, **k: advisory)
    monkeypatch.setattr(news_advisory, "load_whitelist_pairs", lambda *_: ["BTC/USDT", "BCH/USDT"])
    assert news_advisory.run_news_advisory(engine, config_path="unused")
    with engine.begin() as conn:
        original = conn.execute(text("SELECT sentiment, impact, related_symbols FROM app.news_items WHERE id=1")).mappings().one()
        assert original["sentiment"] == "negative" and "BTC/USDT" in original["related_symbols"]
        rows = conn.execute(text("SELECT * FROM app.news_price_observations ORDER BY horizon_minutes")).mappings().all()
        assert len(rows) == 4 and all(r["analysis_at"] < r["anchor_close_at"] for r in rows)
        anchor = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=20)
        conn.execute(text("""UPDATE app.news_price_observations SET analysis_at=:analysis,
          anchor_close_at=:anchor, target_close_at=:anchor + horizon_minutes * INTERVAL '1 minute'"""),
          {"analysis": anchor - timedelta(minutes=1), "anchor": anchor})
        conn.execute(text("UPDATE app.news_advisory SET assessed_at=:analysis WHERE news_id=1"),
                     {"analysis": anchor - timedelta(minutes=1)})
    monkeypatch.setattr(news_advisory, "_minute_close", lambda _symbol, close_at, *, now_utc: 100.0 if close_at == anchor else 102.0)
    assert news_advisory.run_price_observations(engine) == 1
    with engine.connect() as conn:
        items = list_news(symbol="BCH/USDT", sentiment=None, impact=None, hours=48, limit=60, offset=0, conn=conn)
        summary = get_news_sentiment_summary(conn=conn)
        assert len(items) == 1 and items[0].related_symbols == ["BCH/USDT"]
        assert items[0].sentiment == "positive" and items[0].impact == "low"
        assert items[0].advisory_status == "ready" and items[0].advisory_payload["category"] == "market"
        assert items[0].advisory_version == news_advisory.ADVISORY_VERSION
        observed = [o for o in items[0].observations if o["horizon_minutes"] == 15][0]
        assert observed["change_pct"] == pytest.approx(2.0)
        assert summary.total_24h == 1
        assert next(v for v in summary.validation if v["horizon_minutes"] == 15)["matches"] == 1
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO app.runtime_settings (id, ai_signal_mode) VALUES (1, 'veto')"))
        conn.execute(text("INSERT INTO app.service_heartbeats (service_name, status, updated_at) VALUES ('ai-worker', 'healthy', NOW())"))
        # Историческая ошибочная привязка BCH -> BTC не создаёт вето по BTC после новой оценки.
        assert evaluate_ai_gate_for_symbol("BTC/USDT", entry_type="technical", timeframe="4h", conn=conn).allowed
        conn.execute(text("""
          INSERT INTO app.news_items
            (id, dedup_hash, source, title, summary, url, published_at, publication_time_verified,
             related_symbols, sentiment, impact, reliability, recheck_triggered, metadata, created_at)
          VALUES (2, 'integration-critical', 'test', 'Bitcoin exchange hack', '', '', NOW(), TRUE,
                  '["BTC/USDT"]'::jsonb, 'negative', 'high', 0.8, FALSE, '{}'::jsonb, NOW())
        """))
        # Пока новой оценки нет, первоначальное вето сохраняется: отсутствие данных не открывает вход.
        decision = evaluate_ai_gate_for_symbol("BTC/USDT", entry_type="technical", timeframe="4h", conn=conn)
        assert not decision.allowed and "новости" in decision.reason
        conn.execute(text("UPDATE app.news_advisory SET analysis_version='legacy' WHERE news_id=1"))
        conn.execute(text("""
          INSERT INTO app.news_items
            (id, dedup_hash, source, title, summary, url, published_at, publication_time_verified,
             related_symbols, sentiment, impact, reliability, recheck_triggered, metadata, created_at)
          VALUES (3, 'integration-older', 'test', 'Older event', '', '', NOW()-INTERVAL '2 hours', TRUE,
                  '[]'::jsonb, 'neutral', 'low', 0.8, FALSE, '{}'::jsonb, NOW()-INTERVAL '2 hours')
        """))
        conn.execute(text("""
          INSERT INTO app.news_advisory (news_id, status, model, analysis_version, payload, assessed_at)
          VALUES (3, 'ready', 'old', 'grounded_v3_ru',
                  '{"assets":[{"direction":"uncertain"}]}'::jsonb, NOW()-INTERVAL '1 hour')
        """))
    # При обновлении модели исходный результат и старые наблюдения сохраняются для аудита.
    assert news_advisory._claim_news(engine)["id"] == 2  # Более свежая необработанная новость.
    assert news_advisory._claim_news(engine)["id"] == 1  # Старая версия забирается по одной.
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM app.news_advisory_history WHERE news_id=1")).scalar_one() == 1
        assert conn.execute(text("SELECT COUNT(*) FROM app.news_price_observations WHERE news_id=1")).scalar_one() == 4
        assert conn.execute(text("SELECT status FROM app.news_advisory WHERE news_id=3")).scalar_one() == "ready"
        assert conn.execute(text("SELECT COUNT(*) FROM app.news_advisory_history WHERE news_id=3")).scalar_one() == 0
    with engine.begin() as conn:
        conn.execute(text("UPDATE app.news_advisory SET lease_until=NOW()-INTERVAL '1 second' WHERE news_id=1"))
    def failed_model(*_args, **_kwargs):
        raise ValueError("synthetic invalid response")
    monkeypatch.setattr(news_advisory, "analyze_news_locally", failed_model)
    assert not news_advisory.run_news_advisory(engine, config_path="unused")
    with engine.connect() as conn:
        error = conn.execute(text("SELECT status, next_retry_at, analysis_version FROM app.news_advisory WHERE news_id=1")).mappings().one()
        assert error["status"] == "error" and error["next_retry_at"] > datetime.now(timezone.utc)
        assert error["analysis_version"] == news_advisory.ADVISORY_VERSION
    assert news_advisory._claim_news(engine)["id"] == 3  # Ошибка текущей версии ещё на паузе.
    engine.dispose()


def test_bybit_publication_correction_keeps_original_and_applies_to_gate(monkeypatch):
    monkeypatch.setattr("tradeai_backend.routers.ai.load_news_trade_risk", lambda *_a, **_k: {
        "state": "ready", "blocked": {}, "positive_events": [], "reason": ""})
    name = os.environ["TRADEAI_TEST_DATABASE_NAME"]
    if not name.startswith("tradeai_news_test_"):
        raise RuntimeError("Запрещено запускать тест вне временной БД")
    engine = create_engine(make_url(os.environ["DATABASE_URL"]).set(database=name))
    original_at = datetime.now(timezone.utc) - timedelta(days=2)
    official_at = datetime.now(timezone.utc) - timedelta(minutes=10)
    item = _build_news_item(source="bybit_announcements", raw_title="Solana exchange hack",
        raw_summary="", url="https://example.test/sol-hack", published_at=official_at,
        reliability=0.95, metadata={"publication_time_source": "bybit.publishTime"})
    with engine.begin() as conn:
        conn.execute(text("""
          INSERT INTO app.news_items
            (id, dedup_hash, source, title, summary, url, published_at, publication_time_verified,
             related_symbols, sentiment, impact, reliability, recheck_triggered, metadata, created_at)
          VALUES (4, :hash, 'bybit_announcements', :title, '', :url, :old, TRUE,
                  '["SOL/USDT"]'::jsonb, 'negative', 'high', 0.95, FALSE, '{}'::jsonb, NOW())
        """), {"hash": item.dedup_hash, "title": item.title, "url": item.url, "old": original_at})
        conn.execute(text("""
          INSERT INTO app.news_publication_evidence (news_id, published_at, provenance, verified_at)
          VALUES (4, :future_version, 'bybit.publishTime', NOW()+INTERVAL '1 day')
        """), {"future_version": official_at - timedelta(minutes=1)})
        before = conn.execute(text("SELECT published_at, publication_time_verified FROM app.news_items_effective WHERE id=4")).mappings().one()
        assert before["published_at"] is None and not before["publication_time_verified"]
        unknown_time = evaluate_ai_gate_for_symbol("SOL/USDT", entry_type="technical", timeframe="4h", conn=conn)
        assert not unknown_time.allowed and "время публикации не подтверждено" in unknown_time.reason
    assert save_news_items(engine, [item]) == (0, 0)
    with engine.connect() as conn:
        raw = conn.execute(text("SELECT published_at FROM app.news_items WHERE id=4")).scalar_one()
        corrected = conn.execute(text("SELECT published_at, publication_time_verified, publication_verified_at FROM app.news_items_effective WHERE id=4")).mappings().one()
        assert raw == original_at and corrected["published_at"] == official_at
        assert corrected["publication_time_verified"] and corrected["publication_verified_at"] >= official_at
        assert not evaluate_ai_gate_for_symbol("SOL/USDT", entry_type="technical", timeframe="4h", conn=conn).allowed
    with engine.begin() as conn:
        conn.execute(text("""
          INSERT INTO app.news_advisory (news_id, status, model, analysis_version, payload, assessed_at)
          VALUES (4, 'ready', 'old', :version, '{}'::jsonb, NOW()-INTERVAL '2 minutes')
        """), {"version": news_advisory.ADVISORY_VERSION})
    with engine.connect() as conn:
        item = list_news(symbol="SOL/USDT", sentiment=None, impact=None, hours=48, limit=60, offset=0, conn=conn)[0]
        assert item.advisory_status is None  # Разбор раньше фактического получения не показывается.
    assert news_advisory._claim_news(engine)["id"] == 4
    engine.dispose()
