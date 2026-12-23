"""Тест строгой каузальности (prefix-invariance) модуля bear_recovery_study.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/work") if Path("/work/services").is_dir() else Path(__file__).resolve().parents[1]
for rel in ("services/shared", "services/ai-worker"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from tradeai_ai_worker.bear_recovery_study import (
    HYPOTHESIS_SPECS,
    audit_bear_recovery_causality,
    build_enriched_bundle,
)


def _synthetic_pair_4h(dates: pd.DatetimeIndex, seed: int, *, crash_at: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    closes = np.full(n, 100.0, dtype=float)
    vols = rng.uniform(40_000.0, 90_000.0, size=n)
    for i in range(1, n):
        drift = 0.002
        if crash_at <= i < crash_at + 6:
            drift = -0.035
            vols[i] = 160_000.0
        elif crash_at + 8 <= i < crash_at + 20:
            drift = 0.015
            vols[i] = 180_000.0
        else:
            drift += float(rng.normal(0.0, 0.008))
        closes[i] = max(10.0, closes[i - 1] * (1.0 + drift))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.002, 0.012, size=n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.002, 0.012, size=n))
    return pd.DataFrame(
        {
            "date": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


class BearRecoveryCausalityTests(unittest.TestCase):
    def test_prefix_invariance_zero_diffs_synthetic(self) -> None:
        dates_4h = pd.date_range("2025-11-01 00:00:00+00:00", periods=320, freq="4h", tz="UTC")
        dates_1d = pd.date_range("2025-01-01 00:00:00+00:00", periods=400, freq="1D", tz="UTC")

        # Делаем BTC 1d ниже EMA200 к моменту 4h данных
        btc_1d_close = np.linspace(120.0, 70.0, len(dates_1d))
        btc_1d = pd.DataFrame(
            {
                "date": dates_1d,
                "open": btc_1d_close,
                "high": btc_1d_close * 1.01,
                "low": btc_1d_close * 0.99,
                "close": btc_1d_close,
                "volume": 500_000.0,
            }
        )

        fng_dates = pd.date_range("2025-10-01 00:00:00+00:00", periods=100, freq="1D", tz="UTC")
        fng_df = pd.DataFrame(
            {
                "date": fng_dates,
                "value": 25.0,
                "fng_value": 25.0,
                "fng_ma3": 25.0,
                "fng_ma7": 25.0,
                "fng_delta_1d": 0.0,
                "fng_delta_3d": 0.0,
                "fng_delta_7d": 0.0,
                "avail_date_1d": fng_dates + pd.Timedelta(days=1),
                "avail_date_1h": fng_dates + pd.Timedelta(hours=1),
            }
        )

        pairs = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT"]
        raw_4h = {p: _synthetic_pair_4h(dates_4h, seed=10 + idx) for idx, p in enumerate(pairs)}
        cutoffs = (
            pd.Timestamp("2025-12-01 00:00:00+00:00"),
            pd.Timestamp("2025-12-10 12:00:00+00:00"),
        )

        audit = audit_bear_recovery_causality(raw_4h, btc_1d, fng_df, cutoffs=cutoffs)
        self.assertTrue(audit["passed"], msg=f"Causality audit failed: {audit}")
        self.assertEqual(audit["total_diffs"], 0)

        # Проверяем, что все 7 столбцов гипотез присутствуют и имеют тип bool
        bundle = build_enriched_bundle(raw_4h, btc_1d, fng_df)
        for spec in HYPOTHESIS_SPECS:
            self.assertIn(spec.key, bundle["BTC/USDT"].columns)
            self.assertTrue(pd.api.types.is_bool_dtype(bundle["BTC/USDT"][spec.key]))


if __name__ == "__main__":
    unittest.main()
