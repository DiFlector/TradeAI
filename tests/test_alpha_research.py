from __future__ import annotations

import numpy as np
import pandas as pd

from tradeai_ai_worker.alpha_research import (
    ALPHA_FEATURE_COLUMNS,
    build_regime_and_cross_features,
    build_triple_barrier_labels,
    simulate_barrier_signals,
)


def _make_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    rng = np.random.default_rng(7)
    n4h = 400
    d4h = pd.date_range("2025-01-01T00:00:00Z", periods=n4h, freq="4h", tz="UTC")
    btc_close = 60000.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=n4h)))
    btc_4h = pd.DataFrame(
        {
            "date": d4h,
            "open": btc_close,
            "high": btc_close * 1.01,
            "low": btc_close * 0.99,
            "close": btc_close,
            "volume": rng.uniform(100, 500, size=n4h),
        }
    )
    eth_close = 3000.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, size=n4h)))
    eth_4h = pd.DataFrame({"date": d4h, "close": eth_close})

    d1d = pd.date_range("2025-01-01T00:00:00Z", periods=70, freq="1d", tz="UTC")
    btc_1d = pd.DataFrame({"date": d1d, "close": 60000.0 * np.exp(np.cumsum(rng.normal(0.002, 0.02, size=70)))})

    funding = [
        {"fundingTime": str(int(ts.timestamp() * 1000)), "fundingRate": str(0.0001 * ((i % 5) - 2))}
        for i, ts in enumerate(pd.date_range("2025-01-01T00:00:00Z", periods=200, freq="8h", tz="UTC"))
    ]
    return btc_4h, eth_4h, btc_1d, funding


def test_cross_regime_and_funding_features_are_strictly_causal() -> None:
    """Изменение будущих 4h, 1d свечей и funding rate не должно менять признаки на прошлых шагах."""
    btc_4h, eth_4h, btc_1d, funding = _make_frames()
    cutoff_idx = 250
    cutoff_ts = btc_4h["date"].iloc[cutoff_idx]

    f_a = build_regime_and_cross_features(btc_4h, eth_4h, btc_1d, funding)

    btc_4h_b = btc_4h.copy()
    btc_4h_b.loc[cutoff_idx + 1 :, ["open", "high", "low", "close", "volume"]] *= 2.0
    eth_4h_b = eth_4h.copy()
    eth_4h_b.loc[cutoff_idx + 1 :, "close"] *= 2.0
    btc_1d_b = btc_1d.copy()
    # Изменяем дневные свечи, которые ещё НЕ закрылись к cutoff_ts (date + 1d > cutoff_ts)
    btc_1d_b.loc[btc_1d_b["date"] + pd.Timedelta(days=1) > cutoff_ts, "close"] *= 3.0
    funding_b = [
        {**r, "fundingRate": "0.05"} if int(r["fundingTime"]) > int(cutoff_ts.timestamp() * 1000) else r
        for r in funding
    ]

    f_b = build_regime_and_cross_features(btc_4h_b, eth_4h_b, btc_1d_b, funding_b)
    pd.testing.assert_frame_equal(
        f_a.iloc[: cutoff_idx + 1][ALPHA_FEATURE_COLUMNS],
        f_b.iloc[: cutoff_idx + 1][ALPHA_FEATURE_COLUMNS],
    )


def test_triple_barrier_labels_conservative_sl_priority() -> None:
    df = pd.DataFrame(
        {
            "close": [100.0, 100.0, 100.0, 100.0],
            "high": [100.0, 105.0, 100.0, 100.0],  # +5% (TP)
            "low": [100.0, 95.0, 100.0, 100.0],    # -5% (SL) на той же свече!
        }
    )
    lbl = build_triple_barrier_labels(df, tp_pct=0.03, sl_pct=0.015, max_hold=2, fee_per_side=0.001)
    # Консервативно должен сработать SL (y_tb == 0)
    assert lbl["y_tb"].iloc[0] == 0.0
    assert lbl["tb_ret"].iloc[0] < 0

    sim = simulate_barrier_signals(
        signals=np.array([True, False, False, False]),
        tb_ret=lbl["tb_ret"].to_numpy(),
        tb_hold=lbl["tb_hold"].to_numpy(),
        extra_slippage_per_side=0.0005,
    )
    assert sim["trades"] == 1
    assert sim["net_return_pct"] < 0
