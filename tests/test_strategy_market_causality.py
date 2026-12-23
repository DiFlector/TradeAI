from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("freqtrade")
strategy_path = Path("/freqtrade/user_data/strategies")
if not strategy_path.is_dir():
    strategy_path = Path(__file__).resolve().parents[1] / "services/freqtrade/user_data/strategies"
sys.path.insert(0, str(strategy_path))
from DualRegimeBasketStrategy import DualRegimeBasketStrategy  # noqa: E402


def candles(periods=400, freq="4h"):
    dates = pd.date_range("2025-01-01", periods=periods, freq=freq, tz="UTC")
    prices = 100 + np.arange(periods) * 0.02 + np.sin(np.arange(periods) / 5)
    return pd.DataFrame({"date": dates, "open": prices, "high": prices + 2, "low": prices - 2, "close": prices + 0.3, "volume": np.full(periods, 100.0)})


class DataProvider:
    def __init__(self, data, daily):
        self.data, self.daily = data, daily

    def current_whitelist(self):
        return ["BTC/USDT", "ETH/USDT"]

    def get_pair_dataframe(self, pair, timeframe):
        return self.daily if timeframe == "1d" else self.data.get(pair)


def make_strategy(dp):
    result = object.__new__(DualRegimeBasketStrategy)
    result.dp = dp
    return result


def test_missing_btc_and_missing_basket_do_not_grant_entry():
    data = candles()
    strategy = make_strategy(DataProvider({"BTC/USDT": data}, None))
    result = strategy.populate_indicators(data.copy(), {"pair": "BTC/USDT"})
    assert result["btc_1d_bull_200"].isna().all()
    assert not result["breadth_complete"].any()
    result["sweep_ctx"] = 1
    result["sweep_breadth"] = 10
    result["donch_sig"] = 1
    result = strategy.populate_entry_trend(result, {"pair": "BTC/USDT"})
    assert not result.get("enter_long", pd.Series(dtype=float)).fillna(0).any()


def test_basket_coverage_detects_gaps_and_duplicate_candles():
    data = candles()
    other = data.drop(index=350).reset_index(drop=True)
    strategy = make_strategy(DataProvider({"BTC/USDT": data, "ETH/USDT": other}, None))
    result = strategy.populate_indicators(data.copy(), {"pair": "BTC/USDT"})
    assert not result.loc[350:370, "breadth_complete"].any()
    assert result.loc[380, "breadth_complete"]


def test_atr_uses_exact_closed_signal_candle_and_persists():
    data = candles(periods=100)
    data["atr_pct"] = np.arange(100) / 1000 + 0.01
    class Trade:
        open_date_utc = data.loc[90, "date"].to_pydatetime()
        stored = {}
        def get_custom_data(self, key):
            return self.stored.get(key)
        def set_custom_data(self, key, value):
            self.stored[key] = value
    trade = Trade()
    dp = SimpleNamespace(get_analyzed_dataframe=lambda *_: (data, None))
    strategy = make_strategy(dp)
    assert strategy._get_entry_atr_pct("BTC/USDT", trade) == data.loc[89, "atr_pct"]
    dp.get_analyzed_dataframe = lambda *_: (data.iloc[95:], None)
    assert strategy._get_entry_atr_pct("BTC/USDT", trade) == data.loc[89, "atr_pct"]
    trade.stored = {}
    assert strategy._get_entry_atr_pct("BTC/USDT", trade) is None


def test_full_basket_prefix_replay_cannot_see_future():
    data = candles()
    data["date"] = pd.date_range("2025-08-01", periods=len(data), freq="4h", tz="UTC")
    daily = candles(periods=400, freq="1D")
    pairs = ["BTC/USDT", "ETH/USDT"] + [f"ASSET{i}/USDT" for i in range(18)]
    class FullProvider(DataProvider):
        def current_whitelist(self):
            return pairs
    full = make_strategy(FullProvider({pair: data.copy() for pair in pairs}, daily.copy()))
    full_result = full.populate_entry_trend(full.populate_indicators(data.copy(), {"pair": pairs[0]}), {"pair": pairs[0]})
    prefix_data = data.iloc[:300].copy()
    # Будущее всех источников обрезается, но корзина и даты не меняются.
    end = prefix_data["date"].iloc[-1] + pd.Timedelta(hours=4)
    prefix_daily = daily.loc[daily["date"] + pd.Timedelta(days=1) <= end].copy()
    prefix = make_strategy(FullProvider({pair: prefix_data.copy() for pair in pairs}, prefix_daily))
    prefix_result = prefix.populate_entry_trend(prefix.populate_indicators(prefix_data.copy(), {"pair": pairs[0]}), {"pair": pairs[0]})
    cols = ["sweep_ctx", "sweep_breadth", "breadth_complete", "btc_1d_bull_200", "eff_breadth_req", "donch_sig", "atr_pct"]
    pd.testing.assert_frame_equal(full_result.iloc[:300][cols].reset_index(drop=True), prefix_result[cols].reset_index(drop=True))
    for column in ("enter_long", "enter_tag"):
        left = full_result.get(column, pd.Series(index=full_result.index, dtype=object)).iloc[:300].fillna(0).reset_index(drop=True)
        right = prefix_result.get(column, pd.Series(index=prefix_result.index, dtype=object)).fillna(0).reset_index(drop=True)
        pd.testing.assert_series_equal(left, right, check_dtype=False)
