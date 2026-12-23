from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("freqtrade")
strategy_path = Path("/freqtrade/user_data/strategies")
if not strategy_path.is_dir():
    strategy_path = Path(__file__).resolve().parents[1] / "services/freqtrade/user_data/strategies"
sys.path.insert(0, str(strategy_path))
from DualRegimeBasketStrategy import DualRegimeBasketStrategy  # noqa: E402

PAIRS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "LINK", "AVAX", "LTC", "SUI", "NEAR", "TRX", "OP", "UNI", "BNB", "DOT", "FIL", "BCH", "XLM", "ICP"]


@pytest.mark.integration
def test_real_development_history_prefix_causality_unchanged_basket():
    if os.getenv("TRADEAI_HISTORICAL_CAUSALITY") != "1":
        pytest.skip("Требуется локальная историческая выборка разработки")
    root = Path("/freqtrade/user_data/data/bybit")
    pairs = [f"{coin}/USDT" for coin in PAIRS]
    data = {}
    for coin, pair in zip(PAIRS, pairs):
        frame = pd.read_feather(root / f"{coin}_USDT-4h.feather")
        frame["date"] = pd.to_datetime(frame["date"], utc=True)
        data[pair] = frame.loc[(frame["date"] >= "2025-01-01") & (frame["date"] < "2026-08-01")].reset_index(drop=True)
        assert not data[pair].empty
    daily = pd.read_feather(root / "BTC_USDT-1d.feather")
    daily["date"] = pd.to_datetime(daily["date"], utc=True)
    daily = daily.loc[(daily["date"] >= "2024-01-01") & (daily["date"] < "2026-08-01")].reset_index(drop=True)

    class DP:
        def __init__(self, cutoff=None):
            self.cutoff = cutoff
        def current_whitelist(self):
            return pairs
        def get_pair_dataframe(self, pair, timeframe):
            df = daily if timeframe == "1d" else data[pair]
            if self.cutoff is None:
                return df.copy()
            duration = pd.Timedelta(days=1) if timeframe == "1d" else pd.Timedelta(hours=4)
            return df.loc[df["date"] + duration <= self.cutoff].copy()

    def strategy(dp):
        obj = object.__new__(DualRegimeBasketStrategy)
        obj.dp = dp
        return obj

    fields = ["atr_pct", "sweep_ctx", "sweep_breadth", "breadth_complete", "btc_1d_bull_200", "eff_breadth_req", "donch_sig"]
    cutoffs = [pd.Timestamp(value, tz="UTC") for value in ("2026-02-01", "2026-04-01", "2026-06-01", "2026-07-01")]
    for pair in pairs:
        full_strategy = strategy(DP())
        full = full_strategy.populate_entry_trend(full_strategy.populate_indicators(data[pair].copy(), {"pair": pair}), {"pair": pair})
        for cutoff in cutoffs:
            prefix_data = data[pair].loc[data[pair]["date"] + pd.Timedelta(hours=4) <= cutoff].copy()
            prefix_strategy = strategy(DP(cutoff))
            prefix = prefix_strategy.populate_entry_trend(prefix_strategy.populate_indicators(prefix_data.copy(), {"pair": pair}), {"pair": pair})
            expected = full.loc[full["date"].isin(prefix_data["date"])].copy()
            pd.testing.assert_frame_equal(expected[fields].reset_index(drop=True), prefix[fields].reset_index(drop=True), check_dtype=False)
            for col in ("enter_long", "enter_tag"):
                left = expected.get(col, pd.Series(index=expected.index, dtype=object)).fillna(0).reset_index(drop=True)
                right = prefix.get(col, pd.Series(index=prefix.index, dtype=object)).fillna(0).reset_index(drop=True)
                pd.testing.assert_series_equal(left, right, check_dtype=False)
