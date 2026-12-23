from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from tradeai_shared import ai_analysis_service as service
from tradeai_shared.entry_liquidity import evaluate_ai_entry_liquidity


@pytest.mark.parametrize("volume,spread,allowed", [
    (5_000_000, 0.35, True), (4_999_999, 0.1, False), (10_000_000, 0.351, False),
    (None, 0.1, False), (10_000_000, float("nan"), False), (True, 0.1, False),
])
def test_liquidity_boundaries(volume, spread, allowed):
    assert evaluate_ai_entry_liquidity(volume, spread).allowed is allowed


def test_scheduled_signal_mode_analyzes_only_executable_liquidity(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(service, "run_watchlist_auto_analysis", lambda *_a, **_kw: [])
    monkeypatch.setattr(service, "_auto_analysis_mode", lambda _c: "signal")
    selected = []
    def analyze(_engine, *, symbol, **_kwargs):
        selected.append(symbol)
        return MagicMock(symbol=symbol)
    monkeypatch.setattr(service, "analyze_symbol", analyze)
    now = datetime.now(timezone.utc)
    close = datetime.fromtimestamp(int(now.timestamp()) // 14400 * 14400, timezone.utc)
    snap = {"timeframe": "4h", "price": 100, "spread_pct": 0.1, "volume_24h_usdt": 8_000_000,
            "candle_close_at": close, "ticker_at": now-timedelta(seconds=2),
            "ticker_received_at": now-timedelta(seconds=1), "price_source": "bybit_ticker", "data_quality_valid": True}
    engine = MagicMock()
    conn = engine.connect.return_value.__enter__.return_value
    conn.execute.return_value.mappings.return_value.all.return_value = [
        {**snap, "symbol": "OP/USDT", "volume_24h_usdt": 800_000},
        {**snap, "symbol": "BTC/USDT"}, {**snap, "symbol": "ETH/USDT", "spread_pct": 0.36},
    ]
    service.run_scheduled_auto_analysis(engine, max_pairs=3)
    assert selected == ["BTC/USDT"]


def test_auto_recheck_is_deferred_before_gemini_when_liquidity_fails(monkeypatch):
    monkeypatch.setattr(service, "_auto_analysis_mode", lambda _c: "signal")
    called = []
    monkeypatch.setattr(service, "invoke_llm_with_quota", lambda *_a, **_kw: called.append(True))
    now = datetime.now(timezone.utc)
    snap = {"timeframe": "4h", "price": 1, "spread_pct": 0.05, "volume_24h_usdt": 800_000,
            "candle_close_at": datetime.fromtimestamp(int(now.timestamp())//14400*14400, timezone.utc),
            "ticker_at": now-timedelta(seconds=2), "ticker_received_at": now-timedelta(seconds=1),
            "price_source": "bybit_ticker", "data_quality_valid": True}
    engine = MagicMock()
    engine.connect.return_value.__enter__.return_value.execute.return_value.mappings.return_value.first.return_value = snap
    with pytest.raises(ValueError, match="Автоанализ.*отложен"):
        service.analyze_symbol(engine, symbol="OP/USDT", category="auto", trigger_source="watchlist")
    assert not called
