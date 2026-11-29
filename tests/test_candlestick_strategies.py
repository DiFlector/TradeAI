from __future__ import annotations

import numpy as np
import pandas as pd

from tradeai_ai_worker.candlestick_strategies import (
    CANDLESTICK_PATTERNS,
    compute_context_filter,
    simulate_atr_barrier_trades,
)


def _make_ohlcv(n: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    dates = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n)))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.015, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.015, size=n))
    volume = rng.uniform(100.0, 1000.0, size=n)
    return pd.DataFrame(
        {"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


def test_all_12_candlestick_patterns_and_context_filter_are_strictly_causal() -> None:
    df_a = _make_ohlcv(160)
    cutoff = 100
    df_b = df_a.copy()
    df_b.loc[cutoff + 1 :, ["open", "high", "low", "close", "volume"]] *= 2.5

    ctx_a = compute_context_filter(df_a).iloc[: cutoff + 1]
    ctx_b = compute_context_filter(df_b).iloc[: cutoff + 1]
    pd.testing.assert_series_equal(ctx_a, ctx_b)

    for name, fn in CANDLESTICK_PATTERNS.items():
        sig_a = fn(df_a).iloc[: cutoff + 1]
        sig_b = fn(df_b).iloc[: cutoff + 1]
        pd.testing.assert_series_equal(sig_a, sig_b, obj=name)


def test_atr_barrier_simulation_respects_sl_and_fees() -> None:
    df = _make_ohlcv(80)
    sig = pd.Series(False, index=df.index)
    sig.iloc[30] = True
    rets_base = simulate_atr_barrier_trades(df, sig, fee_per_side=0.001, slippage_per_side=0.0)
    rets_stress = simulate_atr_barrier_trades(df, sig, fee_per_side=0.001, slippage_per_side=0.001)
    assert len(rets_base) == 1
    assert rets_stress[0] < rets_base[0]
