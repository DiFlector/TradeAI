from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

MarketRegime = Literal["uptrend", "downtrend", "sideways", "high_volatility", "unknown"]
MarketPhase = Literal[
    "capitulation",
    "breakdown",
    "breakout_up",
    "support_test",
    "resistance_test",
    "pullback_in_uptrend",
    "rebound",
    "squeeze",
    "accumulation",
    "uptrend",
    "downtrend",
    "unknown",
]
PostDropStage = Literal[
    "normal",
    "crash_selloff",
    "drop_resistance",
    "weak_relief_bounce",
    "failed_bounce_risk",
    "base_higher_low",
    "confirmed_recovery",
    "unknown",
]
NewsSentiment = Literal["positive", "neutral", "negative"]
NewsImpact = Literal["low", "medium", "high"]
AIAction = Literal["BUY", "SELL", "HOLD"]
AITriggerSource = Literal["auto", "manual", "watchlist", "news_high"]
WatchlistStatus = Literal["watching", "triggered", "invalidated", "expired"]
WatchSetupType = Literal["pullback", "breakout"]
QuotaCategory = Literal["auto", "chat", "manual"]
NotificationCategory = Literal["critical", "trade", "news", "ai", "risk", "digest"]


class ScannerRunItem(BaseModel):
    id: int
    exchange: str = "bybit"
    timeframe: str = "4h"
    pairs_scanned: int = 0
    duration_ms: int = 0
    status: str = "completed"
    error_message: str = ""
    created_at: datetime


class ScannerResultItem(BaseModel):
    id: int | None = None
    run_id: int | None = None
    symbol: str
    timeframe: str = "4h"
    price: float = Field(gt=0)
    change_24h_pct: float | None = None
    volume_24h_usdt: float | None = None
    spread_pct: float | None = None
    score: float = Field(ge=0.0, le=100.0)
    market_regime: MarketRegime = "sideways"
    trend_regime: MarketRegime | None = None
    market_phase: MarketPhase | None = None
    post_drop_stage: PostDropStage | None = None
    is_high_volatility: bool | None = None
    score_breakdown: list[dict[str, Any]] | None = None
    score_version: str = "legacy"
    tags: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    indicators: dict[str, Any] = Field(default_factory=dict)
    levels: dict[str, Any] = Field(default_factory=dict)
    candle_close_at: datetime | None = None
    ticker_at: datetime | None = None
    ticker_received_at: datetime | None = None
    price_source: str | None = None
    data_quality_valid: bool = False
    candle_open_price: float | None = None
    candle_high_price: float | None = None
    candle_low_price: float | None = None
    candle_close_price: float | None = None
    candle_previous_close_price: float | None = None
    created_at: datetime | None = None


class ScannerLatestResponse(BaseModel):
    run: ScannerRunItem | None = None
    items: list[ScannerResultItem] = Field(default_factory=list)


class NewsItem(BaseModel):
    id: int | None = None
    dedup_hash: str
    source: str
    title: str
    summary: str = ""
    sanitized_text: str = ""
    url: str = ""
    published_at: datetime | None
    publication_time_verified: bool = False
    related_symbols: list[str] = Field(default_factory=list)
    sentiment: NewsSentiment = "neutral"
    impact: NewsImpact = "low"
    reliability: float = Field(default=0.7, ge=0.0, le=1.0)
    recheck_triggered: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    rule_version: str | None = None
    rule_assessed_at: datetime | None = None
    sentiment_evidence: bool | None = None
    impact_evidence: bool | None = None
    rule_evidence: dict[str, Any] = Field(default_factory=dict)
    advisory_status: str | None = None
    advisory_model: str | None = None
    advisory_version: str | None = None
    advisory_sentiment: str | None = None
    advisory_impact: str | None = None
    advisory_explanation: str | None = None
    advisory_assessed_at: datetime | None = None
    advisory_payload: dict[str, Any] | None = None
    observations: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime | None = None


class NewsSentimentSummary(BaseModel):
    fear_greed_value: int | None = Field(default=None, ge=0, le=100)
    fear_greed_label: str | None = None
    total_24h: int = 0
    positive_24h: int = 0
    neutral_24h: int = 0
    negative_24h: int = 0
    high_impact_24h: int = 0
    updated_at: datetime | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    validation: list[dict[str, Any]] = Field(default_factory=list)


class WatchEntryZone(BaseModel):
    min_price: float = Field(gt=0)
    max_price: float = Field(gt=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> WatchEntryZone:
        if self.min_price > self.max_price:
            raise ValueError("watch_entry_zone.min_price не может быть больше max_price.")
        return self


class AIAnalysisPayload(BaseModel):
    """Строгий контракт JSON-ответа от LLM (advisory, без прямого доступа к ордерам)."""

    symbol: str
    timestamp: datetime
    action: AIAction
    confidence: float = Field(ge=0.0, le=1.0)
    market_regime: MarketRegime = "unknown"
    entry_price: float | None = Field(default=None, gt=0)
    watch_entry_zone: WatchEntryZone | None = None
    watch_setup_type: WatchSetupType | None = None
    take_profit: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    invalidation_price: float | None = Field(default=None, gt=0)
    upper_invalidation_price: float | None = Field(default=None, gt=0)
    time_horizon: str = ""
    risk_reward_ratio: float | None = Field(default=None, ge=0.0)
    reasoning: str
    bullish_factors: list[str] = Field(default_factory=list)
    bearish_factors: list[str] = Field(default_factory=list)
    invalidation_conditions: list[str] = Field(default_factory=list)


class AIAnalysisRecord(BaseModel):
    id: int
    symbol: str
    timeframe: str = "4h"
    provider: str
    model: str
    trigger_source: AITriggerSource = "manual"
    action: AIAction
    confidence: float = Field(ge=0.0, le=1.0)
    market_regime: MarketRegime = "unknown"
    entry_price: float | None = None
    watch_entry_min: float | None = None
    watch_entry_max: float | None = None
    watch_setup_type: WatchSetupType | None = None
    take_profit: float | None = None
    stop_loss: float | None = None
    invalidation_price: float | None = None
    time_horizon: str = ""
    risk_reward_ratio: float | None = None
    reasoning: str = ""
    bullish_factors: list[str] = Field(default_factory=list)
    bearish_factors: list[str] = Field(default_factory=list)
    invalidation_conditions: list[str] = Field(default_factory=list)
    risk_check_passed: bool = False
    risk_check_notes: list[str] = Field(default_factory=list)
    used_web_search: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    expires_at: datetime
    created_at: datetime


class AIWatchlistItem(BaseModel):
    id: int
    symbol: str
    analysis_id: int | None = None
    status: WatchlistStatus = "watching"
    setup_type: WatchSetupType = "pullback"
    recheck_status: Literal["pending", "running", "completed", "expired"] | None = None
    target_entry_min: float | None = None
    target_entry_max: float | None = None
    reference_price: float | None = None
    invalidation_price: float | None = None
    upper_invalidation_price: float | None = None
    zone_touched_at: datetime | None = None
    zone_touched_price: float | None = None
    reason: str = ""
    resolution_note: str = ""
    current_price: float | None = None
    distance_to_zone_pct: float | None = None
    expires_at: datetime
    last_checked_at: datetime | None = None
    resolved_at: datetime | None = None
    created_at: datetime


class AIChatSessionItem(BaseModel):
    id: int
    title: str
    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    created_by: str = "operator"
    created_at: datetime
    updated_at: datetime
    pending: bool = False


class AIChatMessageItem(BaseModel):
    id: int
    session_id: int
    role: Literal["user", "assistant", "system"]
    command: str | None = None
    provider: str | None = None
    model: str | None = None
    content: str
    used_web_search: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    context_summary: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class AIChatSendRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    provider: str | None = None
    model: str | None = None
    use_web_search: bool = False


class LLMQuotaPolicy(BaseModel):
    provider: str
    model: str
    enabled: bool = True
    chat_only: bool = False
    rpm_limit: int = Field(default=10, gt=0)
    tpm_limit: int = Field(default=250000, gt=0)
    rpd_limit: int = Field(default=250, gt=0)
    reserved_for_auto_rpd: int = Field(default=40, ge=0)
    reserved_for_auto_rpm: int = Field(default=2, ge=0)
    reset_timezone: str = "America/Los_Angeles"
    cooldown_until: datetime | None = None

    @model_validator(mode="after")
    def _validate_reserves(self) -> LLMQuotaPolicy:
        if self.reserved_for_auto_rpd > self.rpd_limit:
            raise ValueError("reserved_for_auto_rpd не может превышать rpd_limit.")
        if self.reserved_for_auto_rpm > self.rpm_limit:
            raise ValueError("reserved_for_auto_rpm не может превышать rpm_limit.")
        return self


class LLMQuotaPolicyUpdate(BaseModel):
    enabled: bool | None = None
    rpm_limit: int | None = Field(default=None, gt=0)
    tpm_limit: int | None = Field(default=None, gt=0)
    rpd_limit: int | None = Field(default=None, gt=0)
    reserved_for_auto_rpd: int | None = Field(default=None, ge=0)
    reserved_for_auto_rpm: int | None = Field(default=None, ge=0)
    reset_timezone: str | None = None


class LLMQuotaUsageSnapshot(BaseModel):
    total_rpd_used: int = Field(default=0, ge=0)
    auto_rpd_used: int = Field(default=0, ge=0)
    interactive_rpd_used: int = Field(default=0, ge=0)
    rpm_used: int = Field(default=0, ge=0)
    tpm_used: int = Field(default=0, ge=0)


class LLMQuotaDecision(BaseModel):
    allowed: bool
    reason: str = ""
    category: QuotaCategory
    provider: str
    model: str
    chat_rpd_limit: int = Field(ge=0)
    chat_rpd_remaining: int = Field(ge=0)
    auto_rpd_reserved: int = Field(ge=0)
    auto_rpd_remaining: int = Field(ge=0)
    total_rpd_remaining: int = Field(ge=0)
    rpm_remaining: int = Field(ge=0)
    next_reset_utc: datetime
    next_reset_msk: str


class NotificationEvent(BaseModel):
    channel: str = "telegram"
    category: NotificationCategory
    dedup_key: str = Field(min_length=1, max_length=256)
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=3500)


class NotificationLogItem(BaseModel):
    id: int
    channel: str = "telegram"
    category: NotificationCategory
    dedup_key: str
    title: str
    message_preview: str
    status: Literal["sent", "suppressed_cooldown", "suppressed_quiet", "failed"]
    error_message: str = ""
    created_at: datetime
