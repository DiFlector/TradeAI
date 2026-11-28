from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ServiceHealthItem(BaseModel):
    service_name: str
    status: str
    version: str = "0.1.0"
    mode: str = "dry_run"
    updated_at: datetime | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class SystemStatusResponse(BaseModel):
    status: str
    environment: str
    dry_run: bool
    trading_mode: str
    read_only_api: bool = True
    kill_switch_active: bool = False
    pair_whitelist: list[str] = Field(default_factory=list)
    services: list[ServiceHealthItem] = Field(default_factory=list)
    config_snapshot: dict[str, Any] = Field(default_factory=dict)


class TradeRecord(BaseModel):
    id: int
    pair: str
    is_open: bool
    amount: float
    open_rate: float
    close_rate: float | None = None
    close_profit: float | None = None
    close_profit_abs: float | None = None
    stake_amount: float
    strategy: str | None = None
    open_date: datetime | None = None
    close_date: datetime | None = None


class DataQualityReportItem(BaseModel):
    id: int
    exchange: str
    pair: str
    timeframe: str
    dataset_path: str
    sha256: str
    row_count: int
    start_ts: datetime | None = None
    end_ts: datetime | None = None
    missing_candles: int
    duplicate_candles: int
    invalid_ohlcv_rows: int
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ExperimentItem(BaseModel):
    id: int
    run_id: str
    name: str
    stage: str
    hypothesis: str
    strategy_name: str
    model_name: str | None = None
    pair: str
    timeframe: str
    status: str
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    limitations: str = ""
    created_at: datetime


class RiskEventItem(BaseModel):
    id: int
    event_type: str
    severity: str
    kill_switch_active: bool
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
