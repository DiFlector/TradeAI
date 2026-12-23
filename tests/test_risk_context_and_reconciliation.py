from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import create_engine, text

from tradeai_shared.ai_signal_gate import AISignalGateInput, evaluate_ai_signal_gate
from tradeai_shared.entry_risk_evaluator import (
    evaluate_precomputed_entry_risk,
    reconcile_ai_signal_claims,
)
from tradeai_shared.risk_context_contract import risk_config_fingerprint, risk_state_fingerprint
from tradeai_shared.risk_valuation import (
    EquityEvidence,
    PositionMark,
    VirtualPortfolio,
    assess_virtual_portfolio,
)


def _sample_config(pairs: list[str] | None = None) -> dict[str, Any]:
    return {
        "dry_run": True,
        "trading_mode": "spot",
        "stake_currency": "USDT",
        "timeframe": "4h",
        "dry_run_wallet": 1000,
        "stake_amount": 50,
        "fee": 0.001,
        "max_open_trades": 20,
        "tradable_balance_ratio": 0.99,
        "exchange": {
            "name": "bybit",
            "pair_whitelist": pairs or ["BTC/USDT", "SOL/USDT", "DOGE/USDT"],
        },
    }


def _sample_wallets() -> dict[str, dict[str, float]]:
    return {"USDT": {"free": 1000.0, "used": 0.0, "balance": 1000.0}}


def _sample_runtime() -> dict[str, Any]:
    return {
        "kill_switch_active": False,
        "dry_run_entries_enabled": True,
        "max_open_trades": 20,
        "max_daily_loss_pct": 3.0,
        "max_drawdown_pct": 10.0,
        "ai_signal_mode": "veto",
    }


def _build_valid_context(
    *,
    now: datetime,
    wallets: Any,
    trades: list[dict[str, Any]],
    cfg: dict[str, Any],
    data_ready: bool = True,
    daily_loss_pct: float = 0.2,
    drawdown_pct: float = 1.0,
    exposure_quote: float = 0.0,
) -> dict[str, Any]:
    pairs = cfg["exchange"]["pair_whitelist"]
    return {
        "id": 42,
        "environment": "dry_run",
        "observed_at": (now - timedelta(seconds=10)).isoformat(),
        "expires_at": (now + timedelta(seconds=45)).isoformat(),
        "state_fingerprint": risk_state_fingerprint(wallets, trades),
        "config_fingerprint": risk_config_fingerprint(cfg, pairs),
        "data_ready": data_ready,
        "equity_quote": 997.85,
        "exposure_quote": exposure_quote,
        "daily_loss_pct": daily_loss_pct,
        "drawdown_pct": drawdown_pct,
        "reasons": [] if data_ready else ["Исторический максимум не подтверждён."],
        "instruments": {
            "BTC/USDT": {
                "pair": "BTC/USDT",
                "price_step": "0.1",
                "amount_step": "0.000001",
                "min_amount": "0.000048",
                "min_notional": "5",
                "observed_at": (now - timedelta(seconds=10)).isoformat(),
            },
            "SOL/USDT": {
                "pair": "SOL/USDT",
                "price_step": "0.01",
                "amount_step": "0.001",
                "min_amount": "0.01",
                "min_notional": "5",
                "observed_at": (now - timedelta(seconds=10)).isoformat(),
            },
            "DOGE/USDT": {
                "pair": "DOGE/USDT",
                "price_step": "0.00001",
                "amount_step": "0.1",
                "min_amount": "10",
                "min_notional": "5",
                "observed_at": (now - timedelta(seconds=10)).isoformat(),
            },
        },
        "spreads": {
            "BTC/USDT": {"spread_pct": 0.02, "observed_at": (now - timedelta(seconds=10)).isoformat()},
            "SOL/USDT": {"spread_pct": 0.05, "observed_at": (now - timedelta(seconds=10)).isoformat()},
            "DOGE/USDT": {"spread_pct": 0.08, "observed_at": (now - timedelta(seconds=10)).isoformat()},
        },
    }


def test_fresh_valid_context_and_decimal_precision_across_pairs() -> None:
    now = datetime(2026, 12, 1, 16, 10, tzinfo=timezone.utc)
    last_4h_close = datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc)
    cfg = _sample_config()
    wallets = _sample_wallets()
    trades: list[dict[str, Any]] = []
    ctx = _build_valid_context(now=now, wallets=wallets, trades=trades, cfg=cfg)

    # BTC/USDT (шаг 0.1, кол-во 0.001 -> 60 USDT)
    ok_btc, reasons_btc, ctx_id = evaluate_precomputed_entry_risk(
        pair="BTC/USDT", amount=0.001, rate=60000.0, now_utc=now,
        runtime_settings=_sample_runtime(), risk_context=ctx,
        local_wallets=wallets, local_trades=trades, local_config=cfg,
        actual_whitelist=cfg["exchange"]["pair_whitelist"],
        last_closed_candle_ts=last_4h_close,
    )
    assert ok_btc is True, reasons_btc
    assert ctx_id == 42

    # DOGE/USDT (шаг цены 0.00001, шаг объёма 0.1 -> 50 USDT)
    ok_doge, reasons_doge, _ = evaluate_precomputed_entry_risk(
        pair="DOGE/USDT", amount=500.0, rate=0.10000, now_utc=now,
        runtime_settings=_sample_runtime(), risk_context=ctx,
        local_wallets=wallets, local_trades=trades, local_config=cfg,
        actual_whitelist=cfg["exchange"]["pair_whitelist"],
        last_closed_candle_ts=last_4h_close,
    )
    assert ok_doge is True, reasons_doge

    # Нарушение шага цены для SOL/USDT (шаг 0.01, передаём 75.005)
    ok_bad_tick, reasons_bad_tick, _ = evaluate_precomputed_entry_risk(
        pair="SOL/USDT", amount=1.0, rate=75.005, now_utc=now,
        runtime_settings=_sample_runtime(), risk_context=ctx,
        local_wallets=wallets, local_trades=trades, local_config=cfg,
        actual_whitelist=cfg["exchange"]["pair_whitelist"],
        last_closed_candle_ts=last_4h_close,
    )
    assert ok_bad_tick is False
    assert any("шагу пары" in r for r in reasons_bad_tick)

    # Ниже min_notional (5 USDT)
    ok_min, reasons_min, _ = evaluate_precomputed_entry_risk(
        pair="SOL/USDT", amount=0.05, rate=75.0, now_utc=now,
        runtime_settings=_sample_runtime(), risk_context=ctx,
        local_wallets=wallets, local_trades=trades, local_config=cfg,
        actual_whitelist=cfg["exchange"]["pair_whitelist"],
        last_closed_candle_ts=last_4h_close,
    )
    assert ok_min is False
    assert any("ниже минимума" in r for r in reasons_min)


def test_stale_context_incomplete_history_limits_and_stale_4h_candle_block_entry() -> None:
    now = datetime(2026, 12, 1, 16, 10, tzinfo=timezone.utc)
    last_4h_close = datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc)
    cfg = _sample_config()
    wallets = _sample_wallets()
    trades: list[dict[str, Any]] = []

    # 1. Устаревший снимок (> 60s)
    stale_ctx = _build_valid_context(now=now - timedelta(seconds=90), wallets=wallets, trades=trades, cfg=cfg)
    ok, reasons, _ = evaluate_precomputed_entry_risk(
        pair="BTC/USDT", amount=0.001, rate=60000.0, now_utc=now,
        runtime_settings=_sample_runtime(), risk_context=stale_ctx,
        local_wallets=wallets, local_trades=trades, local_config=cfg,
        actual_whitelist=cfg["exchange"]["pair_whitelist"],
        last_closed_candle_ts=last_4h_close,
    )
    assert ok is False and any("устарел" in r for r in reasons)

    # 2. Неполная история (data_ready=False)
    unverified_ctx = _build_valid_context(now=now, wallets=wallets, trades=trades, cfg=cfg, data_ready=False)
    ok2, reasons2, _ = evaluate_precomputed_entry_risk(
        pair="BTC/USDT", amount=0.001, rate=60000.0, now_utc=now,
        runtime_settings=_sample_runtime(), risk_context=unverified_ctx,
        local_wallets=wallets, local_trades=trades, local_config=cfg,
        actual_whitelist=cfg["exchange"]["pair_whitelist"],
        last_closed_candle_ts=last_4h_close,
    )
    assert ok2 is False and any("максимум" in r for r in reasons2)

    # 3. Превышение дневного убытка и просадки
    loss_ctx = _build_valid_context(now=now, wallets=wallets, trades=trades, cfg=cfg, daily_loss_pct=3.5, drawdown_pct=11.0)
    ok3, reasons3, _ = evaluate_precomputed_entry_risk(
        pair="BTC/USDT", amount=0.001, rate=60000.0, now_utc=now,
        runtime_settings=_sample_runtime(), risk_context=loss_ctx,
        local_wallets=wallets, local_trades=trades, local_config=cfg,
        actual_whitelist=cfg["exchange"]["pair_whitelist"],
        last_closed_candle_ts=last_4h_close,
    )
    assert ok3 is False
    assert any("дневного убытка" in r for r in reasons3)
    assert any("просадки" in r for r in reasons3)

    # 4. Устаревшая 4ч свеча (старше 4ч 25м)
    fresh_ctx = _build_valid_context(now=now, wallets=wallets, trades=trades, cfg=cfg)
    ok4, reasons4, _ = evaluate_precomputed_entry_risk(
        pair="BTC/USDT", amount=0.001, rate=60000.0, now_utc=now,
        runtime_settings=_sample_runtime(), risk_context=fresh_ctx,
        local_wallets=wallets, local_trades=trades, local_config=cfg,
        actual_whitelist=cfg["exchange"]["pair_whitelist"],
        last_closed_candle_ts=now - timedelta(hours=5),
    )
    assert ok4 is False and any("свечи" in r for r in reasons4)

    # 5. Дубликат сигнала
    ok5, reasons5, _ = evaluate_precomputed_entry_risk(
        pair="BTC/USDT", amount=0.001, rate=60000.0, now_utc=now,
        runtime_settings=_sample_runtime(), risk_context=fresh_ctx,
        local_wallets=wallets, local_trades=trades, local_config=cfg,
        actual_whitelist=cfg["exchange"]["pair_whitelist"],
        last_closed_candle_ts=last_4h_close,
        duplicate_signal=True,
    )
    assert ok5 is False and any("дублирующийся" in r.lower() for r in reasons5)


def test_balance_and_partial_fill_fingerprint_mismatch_blocks_entry() -> None:
    now = datetime(2026, 12, 1, 16, 10, tzinfo=timezone.utc)
    last_4h_close = datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc)
    cfg = _sample_config()
    wallets_snap = {"USDT": {"free": 960.0, "used": 40.0, "balance": 1000.0}}
    trades_snap = [
        {
            "trade_id": 7, "pair": "SOL/USDT", "is_open": True, "is_short": False,
            "amount": 0.6, "leverage": 1, "has_open_orders": True,
            "orders": [{"order_id": "o-1", "ft_order_side": "buy", "is_open": True, "amount": 1.0, "remaining": 0.4, "filled": 0.6, "safe_price": 100.0}],
        }
    ]
    ctx = _build_valid_context(now=now, wallets=wallets_snap, trades=trades_snap, cfg=cfg)

    # Частичное исполнение изменило remaining с 0.4 на 0.2 -> отпечаток не совпадёт
    trades_mutated = [
        {
            **trades_snap[0],
            "amount": 0.8,
            "orders": [{"order_id": "o-1", "ft_order_side": "buy", "is_open": True, "amount": 1.0, "remaining": 0.2, "filled": 0.8, "safe_price": 100.0}],
        }
    ]
    ok, reasons, _ = evaluate_precomputed_entry_risk(
        pair="BTC/USDT", amount=0.001, rate=60000.0, now_utc=now,
        runtime_settings=_sample_runtime(), risk_context=ctx,
        local_wallets=wallets_snap, local_trades=trades_mutated, local_config=cfg,
        actual_whitelist=cfg["exchange"]["pair_whitelist"],
        last_closed_candle_ts=last_4h_close,
    )
    assert ok is False and any("Расхождение виртуального состояния" in r for r in reasons)


def test_msk_midnight_boundary_transition() -> None:
    # 01.12.2026 00:05 МСК = 30.11.2026 21:05 UTC -> дневная граница 30.11.2026 21:00 UTC
    after_midnight = datetime(2026, 11, 30, 21, 5, tzinfo=timezone.utc)
    portfolio = VirtualPortfolio(
        quote_currency="USDT", quote_balance_total=995.0, pending_buy_quote=0.0,
        positions=(), observed_at=after_midnight, liquidation_fee_rate=0.001,
    )
    # Вчерашняя дневная граница (29.11.2026 21:00 UTC) после 00:00 МСК должна отклоняться!
    yesterday_ev = EquityEvidence(
        daily_equity=1000.0,
        daily_boundary_utc=datetime(2026, 11, 29, 21, 0, tzinfo=timezone.utc),
        peak_equity=1000.0,
        account_start=datetime(2026, 11, 28, 0, 0, tzinfo=timezone.utc),
        coverage_start=datetime(2026, 11, 28, 0, 0, tzinfo=timezone.utc),
        coverage_end=after_midnight,
        continuous_history_verified=True,
        daily_baseline_verified=True,
    )
    res_old = assess_virtual_portfolio(portfolio, yesterday_ev, now_utc=after_midnight)
    assert res_old.allowed is False

    # Актуальная дневная граница 30.11.2026 21:00 UTC проходит
    today_ev = EquityEvidence(
        daily_equity=1000.0,
        daily_boundary_utc=datetime(2026, 11, 30, 21, 0, tzinfo=timezone.utc),
        peak_equity=1000.0,
        account_start=datetime(2026, 11, 28, 0, 0, tzinfo=timezone.utc),
        coverage_start=datetime(2026, 11, 28, 0, 0, tzinfo=timezone.utc),
        coverage_end=after_midnight,
        continuous_history_verified=True,
        daily_baseline_verified=True,
    )
    res_today = assess_virtual_portfolio(portfolio, today_ev, now_utc=after_midnight)
    assert res_today.allowed is True
    assert res_today.daily_loss_pct == 0.5


def test_ai_claim_reconciliation_after_restart_sqlite() -> None:
    eng = create_engine("sqlite:///:memory:")
    with eng.begin() as conn:
        conn.execute(text("ATTACH DATABASE ':memory:' AS freqtrade"))
        conn.execute(
            text(
                """
                CREATE TABLE freqtrade.ai_signal_consumptions (
                    analysis_id INTEGER PRIMARY KEY,
                    pair TEXT NOT NULL,
                    claimed_at TEXT NOT NULL,
                    reconciliation_status TEXT NOT NULL DEFAULT 'claimed',
                    trade_id INTEGER,
                    reconciled_at TEXT
                )
                """
            )
        )
        now = datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc)
        conn.execute(
            text(
                "INSERT INTO freqtrade.ai_signal_consumptions (analysis_id, pair, claimed_at) VALUES "
                "(101, 'BTC/USDT', :t1), (102, 'SOL/USDT', :t2), (103, 'ETH/USDT', :t3)"
            ),
            {
                "t1": (now - timedelta(minutes=5)).isoformat(),
                "t2": (now - timedelta(minutes=5)).isoformat(),
                "t3": (now - timedelta(seconds=30)).isoformat(),
            },
        )

    # После рестарта нашлась сделка #77 для ai_101, нет сделки для ai_102 (старше 2 мин -> unresolved), ai_103 свежая -> pending
    # В SQLite NOW() не поддерживается встроенно, поэтому проверяем обновление статуса через чистую функцию?
    # Используем обёртку на PostgreSQL-совместимом NOW() через sqlite create_function!
    raw_conn = eng.raw_connection()
    raw_conn.create_function("NOW", 0, lambda: datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc).isoformat())

    # Примечание: raw_connection() создаёт отдельное соединение в in-memory sqlite;
    # поэтому используем один StaticPool engine для проверки reconcile_ai_signal_claims!
    from sqlalchemy.pool import StaticPool

    eng2 = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    eng2.raw_connection().create_function("NOW", 0, lambda: now.isoformat())
    with eng2.begin() as conn:
        conn.execute(text("ATTACH DATABASE ':memory:' AS freqtrade"))
        conn.execute(
            text(
                """
                CREATE TABLE freqtrade.ai_signal_consumptions (
                    analysis_id INTEGER PRIMARY KEY,
                    pair TEXT NOT NULL,
                    claimed_at TEXT NOT NULL,
                    reconciliation_status TEXT NOT NULL DEFAULT 'claimed',
                    trade_id INTEGER,
                    reconciled_at TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                "INSERT INTO freqtrade.ai_signal_consumptions (analysis_id, pair, claimed_at) VALUES "
                "(101, 'BTC/USDT', :t1), (102, 'SOL/USDT', :t2), (103, 'ETH/USDT', :t3)"
            ),
            {
                "t1": (now - timedelta(minutes=5)).isoformat(),
                "t2": (now - timedelta(minutes=5)).isoformat(),
                "t3": (now - timedelta(seconds=30)).isoformat(),
            },
        )

    counts = reconcile_ai_signal_claims(
        eng2,
        trades_by_tag={"ai_101": 77},
        now_utc=now,
        unresolved_after_seconds=120,
    )
    assert counts == {"matched": 1, "unresolved": 1, "pending": 1}

    with eng2.connect() as conn:
        rows = {
            r[0]: (r[1], r[2])
            for r in conn.execute(
                text("SELECT analysis_id, reconciliation_status, trade_id FROM freqtrade.ai_signal_consumptions")
            ).all()
        }
    assert rows[101] == ("matched", 77)
    assert rows[102] == ("unresolved", None)
    assert rows[103] == ("claimed", None)


def test_both_ai_modes_end_to_end_gate_checks() -> None:
    now = datetime(2026, 12, 1, 16, 10, tzinfo=timezone.utc)
    # Режим 2А (veto): пропускает свежий BUY, блокирует неизвестное состояние
    veto_ok = evaluate_ai_signal_gate(
        AISignalGateInput(
            symbol="BTC/USDT", mode="veto", entry_type="technical", now_utc=now,
            ai_state_known=True, ai_worker_healthy=True, analysis_id=1,
            analysis_action="BUY", analysis_confidence=0.65, analysis_risk_check_passed=True,
            analysis_expires_at=now + timedelta(hours=2),
        )
    )
    assert veto_ok.allowed is True

    # Режим 2Б (signal): пропускает свежий BUY с confidence >= 0.60, блокирует при неизвестном состоянии
    sig_ok = evaluate_ai_signal_gate(
        AISignalGateInput(
            symbol="BTC/USDT", mode="signal", entry_type="ai", now_utc=now,
            ai_state_known=True, ai_worker_healthy=True, analysis_id=2,
            analysis_action="BUY", analysis_confidence=0.72, analysis_risk_check_passed=True,
            analysis_expires_at=now + timedelta(hours=2),
        )
    )
    assert sig_ok.allowed is True and sig_ok.signal_triggered is True

    sig_unknown = evaluate_ai_signal_gate(
        AISignalGateInput(
            symbol="BTC/USDT", mode="signal", entry_type="ai", now_utc=now,
            ai_state_known=False, ai_worker_healthy=True, analysis_id=2,
            analysis_action="BUY", analysis_confidence=0.72, analysis_risk_check_passed=True,
            analysis_expires_at=now + timedelta(hours=2),
        )
    )
    assert sig_unknown.allowed is False


def test_advance_verified_baseline_rollover_and_gap_block(tmp_path) -> None:
    """Подтверждённая база Bybit продлевается, обновляет peak и 00:00 МСК, но блокируется при разрыве с позицией."""
    from tradeai_backend.risk_evidence_collector import _advance_verified_baseline

    db_file = tmp_path / "baseline_continuity.db"
    eng = create_engine(f"sqlite:///{db_file}")
    with eng.begin() as conn:
        conn.execute(text(f"ATTACH DATABASE '{tmp_path / 'app.db'}' AS app"))
        conn.execute(
            text(
                """
                CREATE TABLE app.dry_run_equity_baselines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_scope TEXT NOT NULL,
                    daily_boundary_utc TEXT NOT NULL,
                    daily_equity REAL NOT NULL,
                    peak_equity REAL NOT NULL,
                    account_start TEXT NOT NULL,
                    coverage_start TEXT NOT NULL,
                    coverage_end TEXT NOT NULL,
                    daily_baseline_verified INTEGER NOT NULL,
                    continuous_history_verified INTEGER NOT NULL,
                    evidence TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
    from sqlalchemy import event

    @event.listens_for(eng, "connect")
    def _attach_app(dbapi_conn, _rec):
        dbapi_conn.execute(f"ATTACH DATABASE '{tmp_path / 'app.db'}' AS app")

    # Пустая таблица -> None (не самоинициализируется)
    t0 = datetime(2026, 12, 1, 20, 58, tzinfo=timezone.utc)
    assert _advance_verified_baseline(eng, observed=t0, current_equity=1000.0, has_open_exposure=False) is None

    # Оператор открыл новый период Bybit на 1000 USDT
    boundary_day1 = datetime(2026, 11, 30, 21, 0, tzinfo=timezone.utc)
    with eng.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO app.dry_run_equity_baselines (
                    account_scope, daily_boundary_utc, daily_equity, peak_equity,
                    account_start, coverage_start, coverage_end,
                    daily_baseline_verified, continuous_history_verified, evidence
                )
                VALUES (
                    'freqtrade_dry_run', :b, 1000.0, 1000.0, :b, :b, :cov, 1, 1, '{}'
                )
                """
            ),
            {"b": boundary_day1.isoformat(), "cov": t0.isoformat()},
        )

    # 1) Непрерывный шаг через 30с с ростом equity до 1015 -> peak обновлён
    t1 = t0 + timedelta(seconds=30)
    ev1 = _advance_verified_baseline(eng, observed=t1, current_equity=1015.0, has_open_exposure=True)
    assert ev1 is not None
    assert ev1.continuous_history_verified is True
    assert ev1.peak_equity == 1015.0
    assert ev1.daily_equity == 1000.0

    # 2) Переход через 00:00 МСК (21:00 UTC) -> новая дневная база 1010, peak сохранён 1015
    t2 = datetime(2026, 12, 1, 21, 0, 10, tzinfo=timezone.utc)
    ev2 = _advance_verified_baseline(eng, observed=t2, current_equity=1010.0, has_open_exposure=True)
    assert ev2 is not None
    assert ev2.daily_boundary_utc == datetime(2026, 12, 1, 21, 0, tzinfo=timezone.utc)
    assert ev2.daily_equity == 1010.0
    assert ev2.peak_equity == 1015.0

    # 3) Разрыв 10 минут при наличии открытой позиции -> блокировка (continuous_history_verified=False)
    t3 = t2 + timedelta(minutes=10)
    ev3 = _advance_verified_baseline(eng, observed=t3, current_equity=1005.0, has_open_exposure=True)
    assert ev3 is not None
    assert ev3.continuous_history_verified is False
