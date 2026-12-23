from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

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
    kill_switch_active: bool | None = None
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


class AuthStatusResponse(BaseModel):
    authenticated: bool
    username: str | None = None


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)
    remember_me: bool = True


class RuntimeSettingsResponse(BaseModel):
    kill_switch_active: bool
    dry_run_entries_enabled: bool
    max_open_trades: int
    max_daily_loss_pct: float
    max_drawdown_pct: float
    auto_refresh_sec: int
    ai_signal_mode: Literal["off", "veto", "signal", "confluence", "hybrid"] = "off"
    dry_run: bool = True
    trading_mode: str = "spot"
    updated_by: str = "system"
    updated_at: datetime | None = None


class RuntimeSettingsUpdate(BaseModel):
    kill_switch_active: bool | None = None
    dry_run_entries_enabled: bool | None = None
    max_open_trades: int | None = Field(default=None, ge=1, le=20)
    max_daily_loss_pct: float | None = Field(default=None, ge=0.5, le=20.0)
    max_drawdown_pct: float | None = Field(default=None, ge=1.0, le=50.0)
    auto_refresh_sec: int | None = Field(default=None, ge=5, le=300)
    ai_signal_mode: Literal["off", "veto", "signal", "confluence", "hybrid"] | None = None


class CandleItem(BaseModel):
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketCandlesResponse(BaseModel):
    pair: str
    timeframe: str
    last_price: float | None = None
    change_24h_pct: float | None = None
    candles: list[CandleItem] = Field(default_factory=list)
    updated_at: datetime


class MarketPulseItem(BaseModel):
    pair: str
    last_price: float | None = None
    change_pct: float | None = None
    momentum_score: int = Field(default=0, ge=-5, le=5)
    window_candles: int = 8


class MarketPulseResponse(BaseModel):
    timeframe: str
    items: list[MarketPulseItem] = Field(default_factory=list)
    updated_at: datetime


class LiveTradeItem(TradeRecord):
    current_rate: float | None = None
    current_profit_pct: float | None = None
    current_profit_abs: float | None = None
    stop_loss: float | None = None
    stop_loss_pct: float | None = None
    portfolio_share_pct: float | None = None
    fee_open: float | None = None
    min_qty: float | None = None
    min_notional_usdt: float | None = None
    tick_size: float | None = None
    step_size: float | None = None


class PortfolioSummaryResponse(BaseModel):
    stake_currency: str = "USDT"
    starting_balance: float
    total_balance: float
    free_balance: float
    in_trades_balance: float
    active_trades_count: int
    max_open_trades: int
    closed_trades_count: int
    winning_trades_count: int
    losing_trades_count: int
    win_rate_pct: float | None = None
    total_profit_abs: float
    total_profit_pct: float
    max_daily_loss_pct: float = 3.0
    max_drawdown_pct: float = 10.0
    kill_switch_active: bool = False
    trades: list[LiveTradeItem] = Field(default_factory=list)
    updated_at: datetime
