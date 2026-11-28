from __future__ import annotations

import numpy as np
import pandas as pd

from tradeai_ai_worker.basket_research import (
    build_donchian_weights,
    build_momentum_rotation_weights,
    simulate_spot_weights_portfolio,
)


def _make_panel(n: int = 120) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(123)
    idx = pd.date_range("2025-01-01", periods=n, freq="1D", tz="UTC")
    cols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    close = pd.DataFrame(
        {c: 100.0 * np.exp(np.cumsum(rng.normal(0.002, 0.03, size=n))) for c in cols},
        index=idx,
    )
    high = close * 1.02
    low = close * 0.98
    return close, high, low


def test_donchian_and_momentum_weights_are_strictly_causal() -> None:
    close, high, low = _make_panel(120)
    cutoff = 80

    w_d1 = build_donchian_weights(close, high, low, entry_window=20, exit_window=10)
    w_m1 = build_momentum_rotation_weights(close, lookback=20, ema_filter=30, top_k=2, rebalance_every=3)

    close_b = close.copy()
    high_b = high.copy()
    low_b = low.copy()
    close_b.iloc[cutoff + 1 :] *= 3.0
    high_b.iloc[cutoff + 1 :] *= 3.0
    low_b.iloc[cutoff + 1 :] *= 3.0

    w_d2 = build_donchian_weights(close_b, high_b, low_b, entry_window=20, exit_window=10)
    w_m2 = build_momentum_rotation_weights(close_b, lookback=20, ema_filter=30, top_k=2, rebalance_every=3)

    pd.testing.assert_frame_equal(w_d1.iloc[: cutoff + 1], w_d2.iloc[: cutoff + 1])
    pd.testing.assert_frame_equal(w_m1.iloc[: cutoff + 1], w_m2.iloc[: cutoff + 1])


def test_portfolio_simulation_enforces_spot_bounds_and_fees() -> None:
    idx = pd.date_range("2025-01-01", periods=5, freq="1D", tz="UTC")
    close = pd.DataFrame({"A": [100.0, 100.0, 100.0, 100.0, 100.0]}, index=idx)
    # Попытка передать вес > 1.0 должна быть ограничена 1.0 (spot)
    weights = pd.DataFrame({"A": [2.0, 0.0, 2.0, 0.0, 0.0]}, index=idx)
    res = simulate_spot_weights_portfolio(close, weights, fee_per_side=0.001, slippage_per_side=0.0)
    # Цена плоская, 4 переключения по 1.0 -> 4 * 0.1% = -0.4%
    assert res["trades"] == 4
    assert res["net_return_pct"] < -0.35
    assert res["net_return_pct"] > -0.45
