from __future__ import annotations

from datetime import datetime, timedelta, timezone

from tradeai_shared.risk_guard import (
    OrderIdempotencyGuard,
    InstrumentRules,
    RiskLimits,
    RiskSnapshot,
    evaluate_entry_risk,
    reconcile_startup_state,
    round_down_to_step,
)


def _healthy_snapshot() -> RiskSnapshot:
    now = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
    return RiskSnapshot(
        pair="BTC/USDT",
        order_quote=99.6,
        order_price=60000.0,
        now_utc=now,
        last_candle_ts=now - timedelta(minutes=15),
        model_updated_ts=now - timedelta(hours=2),
        require_model_freshness=True,
        kill_switch_active=False,
        entries_enabled=True,
        open_trades_count=0,
        current_exposure_quote=0.0,
        daily_loss_pct=0.0,
        current_drawdown_pct=0.0,
        spread_pct=0.1,
        exchange_healthy=True,
        state_known=True,
        duplicate_signal=False,
        order_amount=0.00166,
        instrument=InstrumentRules("BTC/USDT", 0.1, 0.000001, 0.000001, 5.0, now),
    )


def test_healthy_entry_is_allowed() -> None:
    dec = evaluate_entry_risk(_healthy_snapshot(), RiskLimits())
    assert dec.allowed is True
    assert dec.reasons == []


def test_kill_switch_and_unknown_state_block_entries() -> None:
    base = _healthy_snapshot()
    ks = RiskSnapshot(**{**base.__dict__, "kill_switch_active": True})
    assert evaluate_entry_risk(ks, RiskLimits()).allowed is False

    unknown = RiskSnapshot(**{**base.__dict__, "state_known": False})
    assert evaluate_entry_risk(unknown, RiskLimits()).allowed is False


def test_stale_candle_and_stale_model_block_entries() -> None:
    base = _healthy_snapshot()
    stale_candle = RiskSnapshot(
        **{**base.__dict__, "last_candle_ts": base.now_utc - timedelta(minutes=45)}
    )
    assert evaluate_entry_risk(stale_candle, RiskLimits()).allowed is False

    stale_model = RiskSnapshot(
        **{**base.__dict__, "model_updated_ts": base.now_utc - timedelta(hours=72)}
    )
    assert evaluate_entry_risk(stale_model, RiskLimits()).allowed is False


def test_limits_whitelist_spread_and_min_size_enforced() -> None:
    base = _healthy_snapshot()
    limits = RiskLimits()

    # Futures pair
    assert evaluate_entry_risk(RiskSnapshot(**{**base.__dict__, "pair": "BTC/USDT:USDT"}), limits).allowed is False
    # Daily loss exceeded
    assert evaluate_entry_risk(RiskSnapshot(**{**base.__dict__, "daily_loss_pct": 3.5}), limits).allowed is False
    # Drawdown exceeded
    assert evaluate_entry_risk(RiskSnapshot(**{**base.__dict__, "current_drawdown_pct": 12.0}), limits).allowed is False
    # Wide spread
    assert evaluate_entry_risk(RiskSnapshot(**{**base.__dict__, "spread_pct": 0.9}), limits).allowed is False
    # Below Bybit minOrderAmt (5 USDT) and minOrderQty (0.000001 BTC)
    assert evaluate_entry_risk(RiskSnapshot(**{**base.__dict__, "order_quote": 0.1}), limits).allowed is False
    assert evaluate_entry_risk(RiskSnapshot(**{**base.__dict__, "order_quote": 4.5}), limits).allowed is False
    # Precision rounding
    assert round_down_to_step(59365.37, 0.1) == 59365.3
    assert round_down_to_step(0.75, 0.25) == 0.75
    assert round_down_to_step(0.74, 0.25) == 0.5


def test_missing_nonfinite_future_and_wrong_market_are_blocked() -> None:
    base = _healthy_snapshot()
    for update in (
        {"daily_loss_pct": float("nan")},
        {"current_exposure_quote": float("inf")},
        {"spread_pct": None},
        {"last_candle_ts": base.now_utc + timedelta(seconds=1)},
        {"model_updated_ts": base.now_utc + timedelta(seconds=1)},
        {"state_known": None},
        {"instrument": None},
        {"order_amount": None},
        {"instrument": InstrumentRules("ETH/USDT", 0.1, 0.000001, 0.000001, 5.0, base.now_utc)},
        {"instrument": InstrumentRules("BTC/USDT", 0.1, 0.000001, 0.000001, 5.0, base.now_utc - timedelta(days=2))},
        {"instrument": InstrumentRules("BTC/USDT", 0.1, 0.000001, 0.000001, 5.0, base.now_utc + timedelta(seconds=1))},
        {"order_price": 60000.01},
        {"order_amount": 0.00166001},
    ):
        assert not evaluate_entry_risk(RiskSnapshot(**{**base.__dict__, **update}), RiskLimits()).allowed, update


def test_no_implicit_safe_defaults():
    now = datetime.now(timezone.utc)
    snapshot = RiskSnapshot(pair="BTC/USDT", order_quote=50, order_price=60000, now_utc=now, last_candle_ts=now)
    assert not evaluate_entry_risk(snapshot, RiskLimits()).allowed


def test_idempotency_partial_fill_and_startup_reconciliation() -> None:
    guard = OrderIdempotencyGuard()
    assert guard.register_attempt("ord-001", requested_qty=0.002) is True
    assert guard.register_attempt("ord-001", requested_qty=0.002) is False
    remaining = guard.reconcile_exchange_order("ord-001", status="partially_filled", filled_qty=0.0008)
    assert abs(remaining - 0.0012) < 1e-9

    ok_rec = reconcile_startup_state(
        local_open_pairs={"BTC/USDT"},
        exchange_open_pairs={"BTC/USDT"},
        local_quote_balance=900.0,
        exchange_quote_balance=900.2,
    )
    assert ok_rec.ok is True

    bad_rec = reconcile_startup_state(
        local_open_pairs=set(),
        exchange_open_pairs={"BTC/USDT"},
        local_quote_balance=1000.0,
        exchange_quote_balance=850.0,
    )
    assert bad_rec.ok is False
    assert len(bad_rec.discrepancies) == 2
