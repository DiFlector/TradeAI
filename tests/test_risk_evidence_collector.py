from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from tradeai_backend import risk_evidence_collector as collector


class FakeEngine:
    def __init__(self):
        self.saved = []

    @contextmanager
    def begin(self):
        yield self

    def execute(self, query, values):
        self.saved.append((str(query), values))
        return SimpleNamespace(first=lambda: (1,))


def data():
    cfg = {"dry_run": True, "trading_mode": "spot", "exchange": "bybit", "stake_currency": "USDT"}
    balance = {"currencies": [
        {"currency": "USDT", "free": 960, "used": 40, "balance": 1000},
        {"currency": "BTC", "free": 2, "used": 0, "balance": 2},
    ]}
    trade = {"trade_id": 1, "pair": "BTC/USDT", "is_open": True, "is_short": False,
             "amount": 2, "leverage": 1, "has_open_orders": True,
             "orders": [{"order_id": "test-1", "is_open": True, "ft_order_side": "buy",
                         "amount": 1, "remaining": 0.4, "safe_price": 100}]}
    return cfg, balance, [trade]


def run_collection(*, config_override=None, balance_override=None, trades_override=None, tick_age=0, mutate_second=False, engine_override=None):
    config, balance, trades = data()
    config = config_override or config
    balance = balance_override or balance
    trades = trades_override if trades_override is not None else trades
    calls = {"balance": 0, "public": 0}

    def handler(request):
        if request.url.host == "api.bybit.com":
            calls["public"] += 1
            assert "authorization" not in request.headers
            timestamp = int((datetime.now(timezone.utc) - timedelta(seconds=tick_age)).timestamp() * 1000)
            return httpx.Response(200, json={"retCode": 0, "time": timestamp,
                "result": {"list": [{"symbol": "BTCUSDT", "bid1Price": "100"}]}})
        assert request.url.host == "freqtrade"
        assert request.headers.get("authorization", "").startswith("Basic ")
        if request.url.path.endswith("/show_config"):
            return httpx.Response(200, json=config)
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json=trades)
        if request.url.path.endswith("/balance"):
            calls["balance"] += 1
            if mutate_second and calls["balance"] == 2:
                changed = json.loads(json.dumps(balance))
                changed["currencies"][0]["free"] -= 1
                changed["currencies"][0]["balance"] -= 1
                return httpx.Response(200, json=changed)
            return httpx.Response(200, json=balance)
        raise AssertionError(str(request.url))

    engine = engine_override or FakeEngine()
    mock_settings = SimpleNamespace(freqtrade_config_path="unused", tradeai_env="dry_run",
        freqtrade_api_url="http://freqtrade:8080", freqtrade_api_username="fake", freqtrade_api_password="fake")
    effective = {"stake_currency": "USDT", "fee": 0.001}
    report = SimpleNamespace(ok=True, dry_run=True, trading_mode="spot", exchange_name="bybit", pair_whitelist=["BTC/USDT"])

    async def execute():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with patch.object(collector, "settings", mock_settings), patch.object(collector, "load_and_validate_config", return_value=(effective, report)):
                try:
                    result = await collector.collect_risk_evidence(engine, client=client)
                    return result, engine, calls
                except collector.RiskEvidenceError as exc:
                    return exc, engine, calls

    return asyncio.run(execute())


def test_collector_persists_consistent_dry_run_snapshot_without_initializing_baseline():
    result, engine, calls = run_collection()
    assert not isinstance(result, Exception)
    assert result["equity_quote"] == 1199.8
    assert result["exposure_quote"] == 240
    assert result["baseline_verified"] is False
    assert calls == {"balance": 2, "public": 1}
    assert len(engine.saved) == 1
    assert "dry_run_equity_samples" in engine.saved[0][0]
    assert "baselines" not in engine.saved[0][0]


def test_collector_refuses_live_stale_unreconciled_and_changing_state():
    config, balance, trades = data()
    conditions = [
        {"config_override": {**config, "dry_run": False}},
        {"tick_age": 61},
        {"balance_override": {"currencies": [{"currency": "USDT", "free": 1000, "used": 0, "balance": 1000}]}},
        {"trades_override": [{**trades[0], "is_short": True}]},
        {"mutate_second": True},
    ]
    for condition in conditions:
        result, engine, _ = run_collection(**condition)
        assert isinstance(result, collector.RiskEvidenceError), condition
        assert engine.saved == [], condition


def test_open_stoploss_does_not_count_as_open_entry_or_exit_flag():
    trade = {"trade_id": 1, "pair": "BTC/USDT", "is_open": True, "is_short": False,
             "amount": 2, "leverage": 1, "has_open_orders": False,
             "orders": [{"order_id": "sl-1", "is_open": True, "ft_order_side": "stoploss",
                         "amount": 2, "remaining": 2, "safe_price": 90}]}
    positions, open_buy, pending, _ = collector._trades([trade], {"BTC/USDT"})
    assert positions["BTC"] == 2 and not open_buy and pending == 0
