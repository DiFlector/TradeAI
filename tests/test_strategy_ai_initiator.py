from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

pytest.importorskip("freqtrade")
strategy_path = Path("/freqtrade/user_data/strategies")
if not strategy_path.is_dir():
    strategy_path = Path(__file__).resolve().parents[1] / "services/freqtrade/user_data/strategies"
sys.path.insert(0, str(strategy_path))
from AIAssistedDualRegimeStrategy import AIAssistedDualRegimeStrategy  # noqa: E402
from freqtrade.enums import RunMode  # noqa: E402


def build_gate():
    now = datetime.now(timezone.utc)
    return {"allowed": True, "mode": "signal", "signal_triggered": True, "analysis_id": 12,
            "analysis_created_at": (now - timedelta(minutes=1)).isoformat(),
            "analysis_expires_at": (now + timedelta(minutes=10)).isoformat(),
            "market_spread_pct": 0.1, "market_volume_24h_usdt": 10_000_000}


def setup_strategy(gate):
    strategy = object.__new__(AIAssistedDualRegimeStrategy)
    strategy.dp = SimpleNamespace(runmode=RunMode.DRY_RUN)
    strategy._fetch_runtime_settings = lambda: {"ai_signal_mode": "signal"}
    strategy._fetch_ai_signal_gate = lambda *a, **k: gate
    return strategy


def frame():
    candle = pd.Timestamp.now(tz="UTC").floor("4h") - pd.Timedelta(hours=4)
    return pd.DataFrame({"date": [candle], "sweep_ctx": [0], "breadth_complete": [True],
                         "btc_1d_bull_200": [0], "sweep_breadth": [0],
                         "eff_breadth_req": [4], "atr_pct": [0.02], "donch_sig": [0]})


def test_ai_initiates_even_without_technical_signal_once():
    strategy = setup_strategy(build_gate())
    strategy._ai_signal_used = lambda *a: False
    result = strategy.populate_entry_trend(frame(), {"pair": "BTC/USDT"})
    assert result.iloc[-1]["enter_long"] == 1
    assert result.iloc[-1]["enter_tag"] == "ai_12"
    strategy._ai_signal_used = lambda *a: True
    result = strategy.populate_entry_trend(frame(), {"pair": "BTC/USDT"})
    assert result.iloc[-1]["enter_long"] == 0


@pytest.mark.parametrize("field,value", [("allowed", "false"), ("analysis_id", True), ("market_spread_pct", float("nan")), ("market_volume_24h_usdt", 1)])
def test_invalid_or_illiquid_ai_signal_fails_closed(field, value):
    gate = build_gate()
    gate[field] = value
    strategy = setup_strategy(gate)
    strategy._ai_signal_used = lambda *a: False
    result = strategy.populate_entry_trend(frame(), {"pair": "BTC/USDT"})
    assert result.iloc[-1]["enter_long"] == 0


def test_unknown_ai_mode_never_bypasses_gate():
    strategy = setup_strategy(build_gate())
    strategy._fetch_runtime_settings = lambda: {}
    with patch("DualRegimeBasketStrategy.DualRegimeBasketStrategy.confirm_trade_entry", return_value=True):
        assert not strategy.confirm_trade_entry("BTC/USDT", "limit", 0.001, 60000, "GTC", datetime.now(timezone.utc), "sweep_4h", "long")


def test_ai_confirm_rechecks_risk_signal_and_execution_plan():
    strategy = setup_strategy(build_gate())
    strategy._execution_rr_allowed = lambda *a: True
    strategy._ai_signal_used = lambda *a: False
    claimed = []
    strategy._claim_ai_signal = lambda pair, aid: not claimed.append((pair, aid))
    now = datetime.now(timezone.utc)
    with patch("DualRegimeBasketStrategy.DualRegimeBasketStrategy.confirm_trade_entry", return_value=True), patch("AIAssistedDualRegimeStrategy.Trade.get_trades_proxy", return_value=[]):
        assert strategy.confirm_trade_entry("BTC/USDT", "limit", 0.001, 60000, "GTC", now, "ai_12", "long")
        assert claimed == [("BTC/USDT", 12)]
        assert not strategy.confirm_trade_entry("BTC/USDT", "limit", 0.001, 60000, "GTC", now, "ai_13", "long")
        strategy._execution_rr_allowed = lambda *a: False
        assert not strategy.confirm_trade_entry("BTC/USDT", "limit", 0.001, 60000, "GTC", now, "ai_12", "long")


def test_ai_confirm_records_actual_late_refusal_not_only_base_risk():
    strategy = setup_strategy(build_gate())
    strategy._ai_signal_used = lambda *_: False
    strategy._execution_rr_allowed = lambda *_: False
    recorded = []
    strategy._record_entry_decision = lambda **kwargs: recorded.append(kwargs)
    with patch("DualRegimeBasketStrategy.DualRegimeBasketStrategy.confirm_trade_entry", return_value=True):
        assert not strategy.confirm_trade_entry("BTC/USDT", "limit", 0.001, 60000, "GTC",
                                                datetime.now(timezone.utc), "ai_12", "long")
    assert recorded[-1]["allowed"] is False
    assert "R:R" in recorded[-1]["reasons"][0] and recorded[-1]["entry_tag"] == "ai_12"


def test_early_gate_refusal_is_recorded_once_per_15_minutes():
    strategy = setup_strategy(build_gate())
    recorded = []
    strategy._record_entry_decision = lambda **kwargs: recorded.append(kwargs)
    now = datetime.now(timezone.utc)
    gate = {"analysis_id": 12, "analysis_action": "BUY"}
    strategy._record_ai_gate_rejection("BTC/USDT", gate, now, "Оборот ниже порога")
    strategy._record_ai_gate_rejection("BTC/USDT", gate, now + timedelta(minutes=1), "Оборот ниже порога")
    assert len(recorded) == 1 and recorded[0]["entry_tag"] == "ai_12" and not recorded[0]["allowed"]
    strategy._record_ai_gate_rejection("BTC/USDT", gate, now + timedelta(minutes=16), "Оборот ниже порога")
    assert len(recorded) == 2


def test_execution_rr_uses_current_orderbook_not_request_timestamp():
    strategy = setup_strategy(build_gate())
    strategy.config = {"fee": 0.001}
    data = frame()
    data["atr_pct"] = 0.02
    strategy.dp.get_analyzed_dataframe = lambda *_: (data, None)
    # Нормальный atr_pct=0.02, fee=0.001, узкий спред -> net R:R ~1.81 >= 1.65 -> True
    strategy.dp.orderbook = lambda *_: {"timestamp": int(datetime.now(timezone.utc).timestamp() * 1000), "bids": [[99.99, 2]], "asks": [[100, 2]]}
    assert strategy._execution_rr_allowed("BTC/USDT", 100, "sweep_4h", datetime.now(timezone.utc))
    # Низкая волатильность (аналог TRX/USDT: atr_pct=0.0098 -> net R:R ~1.21 < 1.65) -> False
    low_atr = frame()
    low_atr["atr_pct"] = 0.0098
    strategy.dp.get_analyzed_dataframe = lambda *_: (low_atr, None)
    assert not strategy._execution_rr_allowed("TRX/USDT", 100, "sweep_4h", datetime.now(timezone.utc))
    # Широкий спред (0.5%) при нормальном atr_pct=0.02 -> False
    strategy.dp.get_analyzed_dataframe = lambda *_: (data, None)
    strategy.dp.orderbook = lambda *_: {"timestamp": int(datetime.now(timezone.utc).timestamp() * 1000), "bids": [[99.5, 2]], "asks": [[100, 2]]}
    assert not strategy._execution_rr_allowed("BTC/USDT", 100, "sweep_4h", datetime.now(timezone.utc))
    # Устаревший стакан (-1 мин) -> False
    strategy.dp.orderbook = lambda *_: {"timestamp": int((datetime.now(timezone.utc) - timedelta(minutes=1)).timestamp() * 1000), "bids": [[99.99, 2]], "asks": [[100, 2]]}
    assert not strategy._execution_rr_allowed("BTC/USDT", 100, "sweep_4h", datetime.now(timezone.utc))


def test_ai_scan_does_not_poll_continuously_while_risk_unconfirmed():
    import io
    strategy = setup_strategy(build_gate())
    class Response(io.BytesIO):
        status = 200
    for payload, expected_only_new in (
        (b'{"state":"unknown","risk_ready":false,"entry_allowed":false,"kill_switch_active":false,"operator_entries_enabled":true}', True),
        (b'{"state":"blocked","risk_ready":false,"entry_allowed":false,"kill_switch_active":true,"operator_entries_enabled":false}', True),
        (b'{"state":"ready","risk_ready":true,"entry_allowed":false,"kill_switch_active":false,"operator_entries_enabled":true}', False),
        (b'{"state":"ready","risk_ready":true,"entry_allowed":false,"kill_switch_active":true,"operator_entries_enabled":true}', True),
    ):
        with patch("AIAssistedDualRegimeStrategy.urllib.request.urlopen", side_effect=lambda *_a, p=payload, **_k: Response(p)):
            strategy.bot_loop_start(datetime.now(timezone.utc))
            assert strategy.process_only_new_candles is expected_only_new


def test_signal_poll_interval_throttles_between_ticks():
    import io

    strategy = setup_strategy(build_gate())

    class Response(io.BytesIO):
        status = 200

    ready_payload = b'{"state":"ready","risk_ready":true,"entry_allowed":false,"kill_switch_active":false,"operator_entries_enabled":true}'
    blocked_payload = b'{"state":"blocked","risk_ready":false,"entry_allowed":false,"kill_switch_active":true,"operator_entries_enabled":false}'
    t0 = datetime(2026, 12, 1, 19, 0, tzinfo=timezone.utc)

    with patch("AIAssistedDualRegimeStrategy.urllib.request.urlopen", side_effect=lambda *_a, **_k: Response(ready_payload)):
        strategy.bot_loop_start(t0)
        assert strategy.process_only_new_candles is False

        strategy.bot_loop_start(t0 + timedelta(seconds=5))
        assert strategy.process_only_new_candles is True

        strategy.bot_loop_start(t0 + timedelta(seconds=31))
        assert strategy.process_only_new_candles is False

    with patch("AIAssistedDualRegimeStrategy.urllib.request.urlopen", side_effect=lambda *_a, **_k: Response(blocked_payload)):
        strategy.bot_loop_start(t0 + timedelta(seconds=35))
        assert strategy.process_only_new_candles is True
        assert strategy._last_signal_poll_at is None

    with patch("AIAssistedDualRegimeStrategy.urllib.request.urlopen", side_effect=lambda *_a, **_k: Response(ready_payload)):
        strategy.bot_loop_start(t0 + timedelta(seconds=36))
        assert strategy.process_only_new_candles is False


def test_indicator_cache_reuses_exact_closed_candles_and_invalidates_on_change():
    strategy = object.__new__(AIAssistedDualRegimeStrategy)
    dates = pd.date_range("2026-11-25", periods=40, freq="4h", tz="UTC")
    btc_df = pd.DataFrame({
        "date": dates, "open": 60000.0, "high": 60100.0, "low": 59900.0, "close": 60050.0, "volume": 100.0,
    })
    eth_df = pd.DataFrame({
        "date": dates, "open": 1700.0, "high": 1710.0, "low": 1690.0, "close": 1705.0, "volume": 500.0,
    })
    daily_dates = pd.date_range("2026-11-01", periods=30, freq="1D", tz="UTC")
    btc_1d = pd.DataFrame({
        "date": daily_dates, "open": 60000.0, "high": 60500.0, "low": 59500.0, "close": 60000.0, "volume": 1000.0,
    })

    state = {"4h": {"BTC/USDT": btc_df, "ETH/USDT": eth_df}, "1d": {"BTC/USDT": btc_1d}}

    class DP:
        runmode = RunMode.DRY_RUN

        def current_whitelist(self):
            return ["BTC/USDT", "ETH/USDT"]

        def get_pair_dataframe(self, pair, timeframe):
            return state[timeframe][pair]

    strategy.dp = DP()
    calls = 0

    def fake_super(self, df, meta):
        nonlocal calls
        calls += 1
        out = df.copy()
        out["marker"] = calls
        return out

    with patch("DualRegimeBasketStrategy.DualRegimeBasketStrategy.populate_indicators", autospec=True, side_effect=fake_super):
        res1 = strategy.populate_indicators(btc_df.copy(), {"pair": "BTC/USDT"})
        res1["marker"] = -1  # мутация копии не должна портить кэш
        res2 = strategy.populate_indicators(btc_df.copy(), {"pair": "BTC/USDT"})
        assert calls == 1
        assert (res2["marker"] == 1).all()

        # Изменилась дневная свеча BTC -> кэш инвалидируется
        btc_1d_next = pd.concat([btc_1d, pd.DataFrame({
            "date": [daily_dates[-1] + pd.Timedelta(days=1)],
            "open": [60000.0], "high": [61000.0], "low": [59800.0], "close": [60800.0], "volume": [1200.0],
        })], ignore_index=True)
        state["1d"]["BTC/USDT"] = btc_1d_next
        res3 = strategy.populate_indicators(btc_df.copy(), {"pair": "BTC/USDT"})
        assert calls == 2
        assert (res3["marker"] == 2).all()

        # Изменилась другая пара корзины (ETH/USDT) -> кэш инвалидируется
        eth_next = pd.concat([eth_df, pd.DataFrame({
            "date": [dates[-1] + pd.Timedelta(hours=4)],
            "open": [1705.0], "high": [1720.0], "low": [1700.0], "close": [1715.0], "volume": [600.0],
        })], ignore_index=True)
        state["4h"]["ETH/USDT"] = eth_next
        res4 = strategy.populate_indicators(btc_df.copy(), {"pair": "BTC/USDT"})
        assert calls == 3
        assert (res4["marker"] == 3).all()

        # Новая свеча в основном dataframe -> кэш инвалидируется
        btc_next = pd.concat([btc_df, pd.DataFrame({
            "date": [dates[-1] + pd.Timedelta(hours=4)],
            "open": [60050.0], "high": [60200.0], "low": [60000.0], "close": [60150.0], "volume": [150.0],
        })], ignore_index=True)
        state["4h"]["BTC/USDT"] = btc_next
        res5 = strategy.populate_indicators(btc_next.copy(), {"pair": "BTC/USDT"})
        assert calls == 4
        assert (res5["marker"] == 4).all()
