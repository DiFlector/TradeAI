from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from tradeai_shared import ai_analysis_service as service


@pytest.fixture
def watch_db(monkeypatch: pytest.MonkeyPatch):
    url = os.getenv("TRADEAI_WATCHLIST_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Требуется отдельная тестовая PostgreSQL БД")
    assert make_url(url).database.startswith("tradeai_test_watchlist_")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA app"))
        conn.execute(
            text(
                """
                CREATE TABLE app.ai_watchlist (
                    id int primary key,
                    symbol text,
                    status text,
                    setup_type text default 'pullback',
                    target_entry_min float,
                    target_entry_max float,
                    reference_price float,
                    invalidation_price float,
                    upper_invalidation_price float,
                    zone_touched_at timestamptz,
                    zone_touched_price float,
                    reason text default '',
                    resolution_note text default '',
                    expires_at timestamptz,
                    last_checked_at timestamptz,
                    resolved_at timestamptz,
                    created_at timestamptz
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE app.scanner_results (
                    symbol text, timeframe text, price float, indicators jsonb, created_at timestamptz,
                    candle_close_at timestamptz, ticker_at timestamptz, ticker_received_at timestamptz,
                    price_source text, data_quality_valid boolean,
                    volume_24h_usdt float, spread_pct float,
                    candle_open_price float, candle_high_price float, candle_low_price float,
                    candle_close_price float, candle_previous_close_price float
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE app.ai_analyses (
                    symbol text, timeframe text, trigger_source text,
                    watch_setup_type text, created_at timestamptz
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE app.ai_recheck_events (
                    id bigserial primary key, event_type text, source_id bigint, symbol text, timeframe text,
                    status text default 'pending', expires_at timestamptz, lease_token text, lease_until timestamptz,
                    attempts int default 0, created_at timestamptz default now(), updated_at timestamptz default now(),
                    unique(event_type,source_id,symbol,timeframe)
                )
                """
            )
        )
    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    yield engine
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA app CASCADE"))
    engine.dispose()


def seed(
    engine,
    *,
    price=100.0,
    status="watching",
    setup_type="pullback",
    target_min=99.0,
    target_max=101.0,
    invalidation=90.0,
    upper_invalidation=None,
    zone_touched_at=None,
    zone_touched_price=None,
    candle_open=98.0,
    candle_high=102.0,
    candle_low=97.0,
    candle_close=100.0,
    candle_prev_close=99.0,
    snapshot_age=0,
    expiry_hours=1,
    candle_offset_hours=0,
    created_at=None,
):
    now = datetime.now(timezone.utc)
    close = datetime.fromtimestamp(int(now.timestamp()) // 14400 * 14400, timezone.utc) + timedelta(hours=candle_offset_hours)
    created = created_at or (close - timedelta(minutes=1))
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO app.ai_watchlist (
                    id, symbol, status, setup_type, target_entry_min, target_entry_max,
                    reference_price, invalidation_price, upper_invalidation_price,
                    zone_touched_at, zone_touched_price, reason, resolution_note,
                    expires_at, last_checked_at, resolved_at, created_at
                )
                VALUES (
                    1, 'BTC/USDT', :status, :setup_type, :target_min, :target_max,
                    :ref_price, :invalidation, :upper_invalidation,
                    :touched_at, :touched_price, 'Тест Watchlist', '',
                    :expires, NULL, :resolved, :created
                )
                """
            ),
            {
                "status": status,
                "setup_type": setup_type,
                "target_min": target_min,
                "target_max": target_max,
                "ref_price": price,
                "invalidation": invalidation,
                "upper_invalidation": upper_invalidation,
                "touched_at": zone_touched_at,
                "touched_price": zone_touched_price,
                "expires": now + timedelta(hours=expiry_hours),
                "resolved": now - timedelta(minutes=1) if status == "triggered" else None,
                "created": created,
            },
        )
        conn.execute(
            text(
                """
                INSERT INTO app.scanner_results (
                    symbol, timeframe, price, indicators, created_at,
                    candle_close_at, ticker_at, ticker_received_at, price_source, data_quality_valid,
                    volume_24h_usdt, spread_pct, candle_open_price, candle_high_price,
                    candle_low_price, candle_close_price, candle_previous_close_price
                )
                VALUES (
                    'BTC/USDT', '4h', :price, CAST(:indicators AS jsonb), :created,
                    :close, :ticker, :ticker, 'bybit_ticker', true, 10000000, 0.001,
                    :c_open, :c_high, :c_low, :c_close, :c_prev
                )
                """
            ),
            {
                "price": price,
                "indicators": '{"macd_hist":1}',
                "created": now - timedelta(minutes=snapshot_age),
                "close": close,
                "ticker": now - timedelta(minutes=snapshot_age),
                "c_open": candle_open,
                "c_high": candle_high,
                "c_low": candle_low,
                "c_close": candle_close,
                "c_prev": candle_prev_close,
            },
        )
        if status == "triggered":
            conn.execute(
                text(
                    """
                    INSERT INTO app.ai_recheck_events(event_type,source_id,symbol,timeframe,expires_at)
                    VALUES('watchlist',1,'BTC/USDT','4h',:expires)
                    """
                ),
                {"expires": now + timedelta(hours=expiry_hours)},
            )


def state(engine):
    with engine.connect() as conn:
        return conn.execute(text("SELECT status FROM app.ai_watchlist WHERE id=1")).scalar_one()


@pytest.mark.integration
def test_trigger_retry_after_error_and_no_duplicate_after_success(watch_db, monkeypatch):
    seed(watch_db)
    attempts = []

    def fake_analyze(engine, **kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise RuntimeError("temporary failure")
        with engine.begin() as conn:
            conn.execute(
                text("INSERT INTO app.ai_analyses (symbol, timeframe, trigger_source, created_at) VALUES (:symbol, :timeframe, :source, NOW())"),
                {"symbol": kwargs["symbol"], "timeframe": kwargs["timeframe"], "source": kwargs["trigger_source"]},
            )
            conn.execute(
                text("UPDATE app.ai_recheck_events SET status='completed' WHERE id=:id AND lease_token=:token"),
                {"id": kwargs["recheck_event_id"], "token": kwargs["recheck_lease_token"]},
            )
        return SimpleNamespace(symbol=kwargs["symbol"])

    monkeypatch.setattr(service, "analyze_symbol", fake_analyze)
    assert service.run_watchlist_auto_analysis(watch_db) == []
    assert state(watch_db) == "triggered"
    assert len(service.run_watchlist_auto_analysis(watch_db)) == 1
    assert service.run_watchlist_auto_analysis(watch_db) == []
    assert len(attempts) == 2
    assert attempts[1]["trigger_source"] == "watchlist"


@pytest.mark.integration
@pytest.mark.parametrize(
    "status,price,upper_inv,age,expiry,expected",
    [
        ("watching", 100, None, 21, 1, "watching"),
        ("watching", 89, None, 0, 1, "invalidated"),
        ("watching", 106, 105, 0, 1, "invalidated"),
        ("watching", 100, None, 0, -1, "expired"),
        ("triggered", 89, None, 0, 1, "invalidated"),
        ("triggered", 106, 105, 0, 1, "invalidated"),
        ("triggered", 100, None, 21, 1, "triggered"),
        ("triggered", 100, None, 0, -1, "triggered"),
    ],
)
def test_invalid_stale_and_expired_scenarios_do_not_run(watch_db, monkeypatch, status, price, upper_inv, age, expiry, expected):
    seed(watch_db, price=price, status=status, upper_invalidation=upper_inv, snapshot_age=age, expiry_hours=expiry)
    monkeypatch.setattr(service, "analyze_symbol", lambda *a, **k: pytest.fail("Разбор не должен запускаться"))
    assert service.run_watchlist_auto_analysis(watch_db) == []
    assert state(watch_db) == expected


@pytest.mark.integration
def test_two_candle_touch_then_trigger_passes_watchlist_context(watch_db, monkeypatch):
    now = datetime.now(timezone.utc)
    close_curr = datetime.fromtimestamp(int(now.timestamp()) // 14400 * 14400, timezone.utc)
    close_prev = close_curr - timedelta(hours=4)
    check1_now = close_prev + timedelta(minutes=10)

    # 1. Красная свеча в прошлом слоте (close_prev) касается зоны 95..98 -> touch, статус остается watching
    seed(
        watch_db,
        price=97.5,
        target_min=95.0,
        target_max=98.0,
        invalidation=90.0,
        upper_invalidation=108.0,
        candle_open=100.0,
        candle_high=101.0,
        candle_low=96.0,
        candle_close=97.0,
        candle_prev_close=100.0,
        expiry_hours=24,
        candle_offset_hours=-4,
        created_at=close_prev - timedelta(minutes=10),
    )
    with watch_db.begin() as conn:
        conn.execute(
            text("UPDATE app.scanner_results SET ticker_at = :t, ticker_received_at = :t, created_at = :t"),
            {"t": check1_now},
        )
    summary1 = service.evaluate_active_watchlist(watch_db, now_utc=check1_now, timeframe="4h")
    assert summary1 == {"triggered": [], "invalidated": [], "expired": []}
    with watch_db.connect() as conn:
        touched = conn.execute(
            text("SELECT status, zone_touched_at, zone_touched_price FROM app.ai_watchlist WHERE id=1")
        ).mappings().one()
    assert touched["status"] == "watching"
    assert touched["zone_touched_at"] is not None
    assert touched["zone_touched_price"] == 96.0

    # 2. Текущая закрытая 4ч-свеча (close_curr) зелёная выше зоны -> trigger + передача watchlist_context
    tick_now = now - timedelta(seconds=5)
    with watch_db.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE app.scanner_results
                SET price = 99.5,
                    created_at = :tick,
                    ticker_at = :tick,
                    ticker_received_at = :tick,
                    candle_close_at = :close_curr,
                    candle_open_price = 97.0,
                    candle_high_price = 100.0,
                    candle_low_price = 96.8,
                    candle_close_price = 99.2,
                    candle_previous_close_price = 97.0
                WHERE symbol = 'BTC/USDT'
                """
            ),
            {"tick": tick_now, "close_curr": close_curr},
        )

    captured: list[dict] = []

    def fake_analyze(engine, **kwargs):
        captured.append(kwargs)
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE app.ai_recheck_events SET status='completed' WHERE id=:id AND lease_token=:token"),
                {"id": kwargs["recheck_event_id"], "token": kwargs["recheck_lease_token"]},
            )
        return SimpleNamespace(symbol=kwargs["symbol"])

    monkeypatch.setattr(service, "analyze_symbol", fake_analyze)
    res = service.run_watchlist_auto_analysis(watch_db)
    assert len(res) == 1
    assert state(watch_db) == "triggered"
    assert len(captured) == 1
    assert captured[0]["trigger_source"] == "watchlist"
    ctx = captured[0]["watchlist_context"]
    assert ctx["setup_type"] == "pullback"
    assert ctx["target_entry_min"] == 95.0
    assert ctx["target_entry_max"] == 98.0
    assert ctx["zone_touched_price"] == 96.0
    assert "Подтверждён отскок" in ctx["trigger_note"]
