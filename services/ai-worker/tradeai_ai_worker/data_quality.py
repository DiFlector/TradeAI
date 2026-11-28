from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class DataQualityResult:
    row_count: int
    start_ts: datetime | None
    end_ts: datetime | None
    missing_candles: int
    duplicate_candles: int
    invalid_ohlcv_rows: int
    non_monotonic_timestamps: int
    passed: bool
    details: dict[str, Any]


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_ohlcv_dataframe(
    df: pd.DataFrame,
    *,
    timeframe_minutes: int = 15,
) -> DataQualityResult:
    """
    Проверяет качество OHLCV-свечей (Этап 1 ROADMAP):
    - наличие обязательных колонок (date, open, high, low, close, volume);
    - UTC временные метки и монотонность сортировки;
    - дубликаты и пропуски по сетке таймфрейма;
    - нулевые/отрицательные цены, отрицательный объём, нарушение high >= max(open, close) >= low.
    """
    required_cols = {"date", "open", "high", "low", "close", "volume"}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        return DataQualityResult(
            row_count=len(df),
            start_ts=None,
            end_ts=None,
            missing_candles=0,
            duplicate_candles=0,
            invalid_ohlcv_rows=len(df),
            non_monotonic_timestamps=0,
            passed=False,
            details={"error": f"Отсутствуют колонки: {missing_cols}"},
        )

    if df.empty:
        return DataQualityResult(
            row_count=0,
            start_ts=None,
            end_ts=None,
            missing_candles=0,
            duplicate_candles=0,
            invalid_ohlcv_rows=0,
            non_monotonic_timestamps=0,
            passed=False,
            details={"error": "Пустой датасет"},
        )

    ts = pd.to_datetime(df["date"], utc=True, errors="coerce")
    invalid_ts = int(ts.isna().sum())
    valid_ts = ts.dropna()

    non_monotonic = int((valid_ts.diff().dropna() < pd.Timedelta(0)).sum())
    duplicate_candles = int(valid_ts.duplicated().sum())

    sorted_unique = valid_ts.drop_duplicates().sort_values()
    if len(sorted_unique) >= 2:
        step = pd.Timedelta(minutes=timeframe_minutes)
        expected_steps = int((sorted_unique.iloc[-1] - sorted_unique.iloc[0]) // step) + 1
        missing_candles = max(0, expected_steps - len(sorted_unique))
    else:
        missing_candles = 0

    price_cols = ["open", "high", "low", "close"]
    prices = df[price_cols].apply(pd.to_numeric, errors="coerce")
    volume = pd.to_numeric(df["volume"], errors="coerce")

    invalid_mask = (
        prices.isna().any(axis=1)
        | volume.isna()
        | (prices <= 0).any(axis=1)
        | (volume < 0)
        | (prices["high"] < prices[["open", "close", "low"]].max(axis=1))
        | (prices["low"] > prices[["open", "close", "high"]].min(axis=1))
        | ts.isna()
    )
    invalid_ohlcv_rows = int(invalid_mask.sum())

    start_ts = sorted_unique.iloc[0].to_pydatetime().astimezone(timezone.utc) if not sorted_unique.empty else None
    end_ts = sorted_unique.iloc[-1].to_pydatetime().astimezone(timezone.utc) if not sorted_unique.empty else None

    passed = (
        invalid_ts == 0
        and non_monotonic == 0
        and duplicate_candles == 0
        and missing_candles == 0
        and invalid_ohlcv_rows == 0
    )

    return DataQualityResult(
        row_count=len(df),
        start_ts=start_ts,
        end_ts=end_ts,
        missing_candles=missing_candles,
        duplicate_candles=duplicate_candles,
        invalid_ohlcv_rows=invalid_ohlcv_rows,
        non_monotonic_timestamps=non_monotonic,
        passed=passed,
        details={
            "timeframe_minutes": timeframe_minutes,
            "invalid_timestamps": invalid_ts,
            "non_monotonic_timestamps": non_monotonic,
        },
    )
