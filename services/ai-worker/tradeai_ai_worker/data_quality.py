from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine


def load_ohlcv_file(path: Path) -> pd.DataFrame:
    """Загружает OHLCV-файл форматов feather / parquet / json / csv."""
    suffix = path.suffix.lower()
    if suffix == ".feather":
        return pd.read_feather(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw and isinstance(raw[0], list):
            df = pd.DataFrame(raw, columns=["date", "open", "high", "low", "close", "volume"])
            df["date"] = pd.to_datetime(df["date"], unit="ms", utc=True)
            return df
        return pd.DataFrame(raw)
    raise ValueError(f"Неподдерживаемый формат OHLCV файла: {path.suffix}")


def save_data_quality_report(
    engine: Engine,
    *,
    exchange: str,
    pair: str,
    timeframe: str,
    dataset_path: Path,
    result: DataQualityResult,
) -> int:
    """Сохраняет отчёт качества OHLCV в таблицу app.data_quality_reports."""
    sha256 = compute_file_sha256(dataset_path)
    with engine.begin() as conn:
        report_id = conn.execute(
            text(
                """
                INSERT INTO app.data_quality_reports (
                    exchange, pair, timeframe, dataset_path, sha256,
                    row_count, start_ts, end_ts, missing_candles,
                    duplicate_candles, invalid_ohlcv_rows, passed, details
                )
                VALUES (
                    :exchange, :pair, :timeframe, :dataset_path, :sha256,
                    :row_count, :start_ts, :end_ts, :missing_candles,
                    :duplicate_candles, :invalid_ohlcv_rows, :passed, CAST(:details AS jsonb)
                )
                RETURNING id
                """
            ),
            {
                "exchange": exchange,
                "pair": pair,
                "timeframe": timeframe,
                "dataset_path": str(dataset_path),
                "sha256": sha256,
                "row_count": result.row_count,
                "start_ts": result.start_ts,
                "end_ts": result.end_ts,
                "missing_candles": result.missing_candles,
                "duplicate_candles": result.duplicate_candles,
                "invalid_ohlcv_rows": result.invalid_ohlcv_rows,
                "passed": result.passed,
                "details": json.dumps(result.details),
            },
        ).scalar_one()
    return int(report_id)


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
