from __future__ import annotations

import pandas as pd

from tradeai_ai_worker.data_quality import evaluate_ohlcv_dataframe


def _make_valid_df() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01T00:00:00Z", periods=5, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "date": dates,
            "open": [100.0, 101.0, 102.0, 101.5, 103.0],
            "high": [102.0, 103.0, 104.0, 103.5, 105.0],
            "low": [99.0, 100.0, 101.0, 100.5, 102.0],
            "close": [101.0, 102.0, 101.5, 103.0, 104.0],
            "volume": [10.0, 12.0, 8.5, 15.0, 9.0],
        }
    )


def test_valid_ohlcv_passes() -> None:
    res = evaluate_ohlcv_dataframe(_make_valid_df(), timeframe_minutes=15)
    assert res.passed is True
    assert res.row_count == 5
    assert res.missing_candles == 0
    assert res.duplicate_candles == 0
    assert res.invalid_ohlcv_rows == 0


def test_detects_missing_and_duplicate_candles() -> None:
    df = _make_valid_df()
    # Удаляем индекс 2 (пропуск 15m) и дублируем индекс 0
    broken = pd.concat([df.iloc[[0, 0, 1, 3, 4]]], ignore_index=True)
    res = evaluate_ohlcv_dataframe(broken, timeframe_minutes=15)
    assert res.passed is False
    assert res.missing_candles == 1
    assert res.duplicate_candles == 1


def test_detects_invalid_prices_and_negative_volume() -> None:
    df = _make_valid_df()
    df.loc[1, "high"] = 50.0  # high < low
    df.loc[2, "volume"] = -1.0
    res = evaluate_ohlcv_dataframe(df, timeframe_minutes=15)
    assert res.passed is False
    assert res.invalid_ohlcv_rows == 2
