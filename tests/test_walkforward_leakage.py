from __future__ import annotations

import numpy as np
import pandas as pd

from tradeai_ai_worker.walkforward import (
    FEATURE_COLUMNS,
    build_causal_features,
    compute_prob_metrics,
    generate_purged_walk_forward_folds,
    simulate_horizon_trades,
)


def _make_synthetic_ohlcv(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01T00:00:00Z", periods=n, freq="15min", tz="UTC")
    close = 50000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n)))
    high = close * (1.0 + rng.uniform(0.0, 0.002, size=n))
    low = close * (1.0 - rng.uniform(0.0, 0.002, size=n))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    volume = rng.uniform(5.0, 50.0, size=n)
    return pd.DataFrame(
        {"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


def test_features_are_strictly_causal_no_lookahead() -> None:
    """Изменение будущих свечей (t > 120) не должно менять ни один признак на шагах <= 120."""
    df_a = _make_synthetic_ohlcv(200)
    df_b = df_a.copy()
    df_b.loc[121:, ["open", "high", "low", "close", "volume"]] *= 1.5

    feats_a = build_causal_features(df_a).iloc[:121]
    feats_b = build_causal_features(df_b).iloc[:121]

    pd.testing.assert_frame_equal(feats_a[FEATURE_COLUMNS], feats_b[FEATURE_COLUMNS])


def test_purged_walk_forward_respects_purge_and_chronology() -> None:
    folds = generate_purged_walk_forward_folds(
        n_samples=1000,
        train_size=400,
        test_size=100,
        step_size=100,
        purge_candles=8,
        embargo_candles=4,
    )
    assert len(folds) >= 4
    for fold in folds:
        assert fold.train_start < fold.train_end
        assert fold.test_start - fold.train_end == 8
        assert fold.test_end <= 1000
    for prev, curr in zip(folds, folds[1:]):
        assert curr.train_start > prev.train_start
        assert curr.test_start > prev.test_start


def test_prob_metrics_and_trade_simulation_basics() -> None:
    y_true = np.array([1.0, 0.0, 1.0, 0.0])
    y_prob = np.array([0.8, 0.2, 0.7, 0.3])
    pm = compute_prob_metrics(y_true, y_prob)
    assert pm["brier_score"] < pm["baseline_brier"]
    assert pm["log_loss"] < pm["baseline_log_loss"]

    sim = simulate_horizon_trades(
        probs=y_prob,
        fwd_returns=np.array([0.01, -0.01, 0.01, -0.01]),
        prob_threshold=0.6,
        horizon_candles=2,
        fee_per_side=0.001,
    )
    assert sim["trades"] == 2
    assert sim["net_return_pct"] > 0
