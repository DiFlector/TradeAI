export interface ServiceHealthItem {
  service_name: string
  status: string
  version: string
  mode: string
  updated_at: string | null
  details: Record<string, unknown>
}

export interface SystemStatusResponse {
  status: string
  environment: string
  dry_run: boolean
  trading_mode: string
  read_only_api: boolean
  kill_switch_active: boolean | null
  pair_whitelist: string[]
  services: ServiceHealthItem[]
  config_snapshot: Record<string, unknown>
}

export interface RiskEventItem {
  id: number
  event_type: string
  severity: string
  kill_switch_active: boolean
  message: string
  metadata: Record<string, unknown>
  created_at: string
}

export interface RiskAdmission {
  state: "unknown" | "blocked" | "ready" | "allowed"
  entry_allowed: boolean
  risk_ready?: boolean
  context_id?: number | null
  context_observed_at?: string | null
  context_expires_at?: string | null
  last_entry_decision?: {
    pair: string
    allowed: boolean
    reasons: string[]
    checked_at: string
    expires_at: string
    entry_tag: string | null
    risk_context_id: number | null
  } | null
  operator_entries_enabled: boolean | null
  kill_switch_active: boolean | null
  ai_signal_mode: string | null
  reasons: string[]
  reported_at: string
}

export interface ExperimentItem {
  id: number
  run_id: string
  name: string
  stage: string
  hypothesis: string
  strategy_name: string
  model_name: string | null
  pair: string
  timeframe: string
  status: string
  metrics: Record<string, unknown>
  limitations: string
  created_at: string
}

export interface TradeRecord {
  id: number
  pair: string
  is_open: boolean
  amount: number
  open_rate: number
  close_rate: number | null
  close_profit: number | null
  close_profit_abs: number | null
  stake_amount: number
  strategy: string | null
  open_date: string | null
  close_date: string | null
}

export interface LiveTradeItem extends TradeRecord {
  current_rate: number | null
  current_profit_pct: number | null
  current_profit_abs: number | null
  stop_loss?: number | null
  stop_loss_pct?: number | null
  portfolio_share_pct?: number | null
  fee_open?: number | null
  min_qty?: number | null
  min_notional_usdt?: number | null
  tick_size?: number | null
  step_size?: number | null
}

export interface PortfolioSummary {
  stake_currency: string
  starting_balance: number
  total_balance: number
  free_balance: number
  in_trades_balance: number
  active_trades_count: number
  max_open_trades: number
  closed_trades_count: number
  winning_trades_count: number
  losing_trades_count: number
  win_rate_pct: number | null
  total_profit_abs: number
  total_profit_pct: number
  max_daily_loss_pct?: number
  max_drawdown_pct?: number
  kill_switch_active?: boolean
  trades: LiveTradeItem[]
  updated_at: string
}

export interface CandleItem {
  time: number
  open: number
  high: number
  low: number
  close: number
  volume: number
}

export interface MarketCandlesResponse {
  pair: string
  timeframe: string
  last_price: number | null
  change_24h_pct: number | null
  candles: CandleItem[]
  updated_at: string
}

export interface MarketPulseItem {
  pair: string
  last_price: number | null
  change_pct: number | null
  momentum_score: number
  window_candles: number
}

export interface MarketPulseResponse {
  timeframe: string
  items: MarketPulseItem[]
  updated_at: string
}

export interface DataQualityReportItem {
  id: number
  exchange: string
  pair: string
  timeframe: string
  dataset_path: string
  sha256: string
  row_count: number
  start_ts: string | null
  end_ts: string | null
  missing_candles: number
  duplicate_candles: number
  invalid_ohlcv_rows: number
  passed: boolean
  details: Record<string, unknown>
  created_at: string
}

export interface AuthStatusResponse {
  authenticated: boolean
  username: string | null
}

export interface RuntimeSettings {
  kill_switch_active: boolean
  dry_run_entries_enabled: boolean
  max_open_trades: number
  max_daily_loss_pct: number
  max_drawdown_pct: number
  auto_refresh_sec: number
  ai_signal_mode: "off" | "veto" | "signal" | "confluence" | "hybrid"
  dry_run: boolean
  trading_mode: string
  updated_by: string
  updated_at: string | null
}

const BACKEND_URL = process.env.BACKEND_INTERNAL_URL || "http://127.0.0.1:8100"

async function fetchBackend<T>(path: string, cookieHeader?: string): Promise<T | null> {
  try {
    const res = await fetch(`${BACKEND_URL}${path}`, {
      cache: "no-store",
      headers: cookieHeader ? { cookie: cookieHeader } : undefined,
    })
    if (!res.ok) return null
    return (await res.json()) as T
  } catch {
    return null
  }
}

export async function getSystemStatus(): Promise<SystemStatusResponse | null> {
  return fetchBackend<SystemStatusResponse>("/api/v1/system/status")
}

export async function getRiskEvents(): Promise<RiskEventItem[]> {
  return (await fetchBackend<RiskEventItem[]>("/api/v1/risk/status?limit=10")) ?? []
}

export async function getRiskAdmission(): Promise<RiskAdmission | null> {
  return fetchBackend<RiskAdmission>("/api/v1/risk/admission")
}

export async function getExperiments(): Promise<ExperimentItem[]> {
  return (await fetchBackend<ExperimentItem[]>("/api/v1/experiments?limit=5")) ?? []
}

export async function getDataQualityReports(): Promise<DataQualityReportItem[]> {
  return (await fetchBackend<DataQualityReportItem[]>("/api/v1/data-quality?limit=10")) ?? []
}

export async function getTrades(): Promise<TradeRecord[]> {
  return (await fetchBackend<TradeRecord[]>("/api/v1/trades?limit=20")) ?? []
}

export async function getPortfolioSummary(): Promise<PortfolioSummary | null> {
  return fetchBackend<PortfolioSummary>("/api/v1/portfolio/summary")
}

export async function getAuthStatus(cookieHeader?: string): Promise<AuthStatusResponse> {
  return (
    (await fetchBackend<AuthStatusResponse>("/api/v1/auth/me", cookieHeader)) ?? {
      authenticated: false,
      username: null,
    }
  )
}

export async function getRuntimeSettings(): Promise<RuntimeSettings | null> {
  return fetchBackend<RuntimeSettings>("/api/v1/settings")
}

// =============================================================================
// AI Analytics & Intelligence Layer (ROADMAP_AI_ANALYS.md)
// =============================================================================

export interface ScannerRunItem {
  id: number
  exchange: string
  timeframe: string
  pairs_scanned: number
  duration_ms: number
  status: string
  error_message: string
  created_at: string
}

export interface ScannerResultItem {
  id?: number | null
  run_id?: number | null
  symbol: string
  timeframe: string
  price: number
  change_24h_pct: number | null
  volume_24h_usdt: number | null
  spread_pct: number | null
  score: number
  market_regime: string
  trend_regime?: string | null
  market_phase?: string | null
  post_drop_stage?: string | null
  is_high_volatility?: boolean | null
  score_breakdown?: { reason: string; points: number }[] | null
  score_version?: string
  tags: string[]
  reasons: string[]
  indicators: Record<string, number | null>
  levels: Record<string, number | null>
  created_at?: string | null
  candle_close_at?: string | null
  ticker_at?: string | null
  ticker_received_at?: string | null
  price_source?: string | null
  data_quality_valid?: boolean
}

export interface ScannerLatestResponse {
  run: ScannerRunItem | null
  items: ScannerResultItem[]
}

export interface NewsItem {
  id?: number | null
  dedup_hash: string
  source: string
  title: string
  summary: string
  sanitized_text: string
  url: string
  published_at: string | null
  publication_time_verified: boolean
  related_symbols: string[]
  sentiment: "positive" | "neutral" | "negative"
  impact: "low" | "medium" | "high"
  reliability: number
  recheck_triggered: boolean
  metadata: Record<string, unknown>
  created_at?: string | null
  rule_version?: string | null
  rule_assessed_at?: string | null
  sentiment_evidence?: boolean | null
  impact_evidence?: boolean | null
  rule_evidence?: Record<string, string[]>
  advisory_status?: string | null
  advisory_model?: string | null
  advisory_version?: string | null
  advisory_sentiment?: string | null
  advisory_impact?: string | null
  advisory_explanation?: string | null
  advisory_assessed_at?: string | null
  advisory_payload?: {
    significance: number | null
    category: string
    facts: string[]
    assumptions: string[]
    risks: string[]
    assets: { symbol: string; direction: string; relation: string; strength: number | null; horizon: string; explanation: string; evidence_quote?: string; mechanism?: string }[]
  } | null
  observations?: { symbol: string; horizon_minutes: number; anchor_close_at: string; target_close_at: string; change_pct: number | null; observed_at: string | null; last_attempt_at: string | null; error_kind: string }[]
}

export interface NewsTradeRisk {
  state: "ready" | "unavailable"
  reason: string
  evaluated_at: string
  expires_at: string
  blocked: Record<string, { news_id: number; title: string; reason: string; event?: string; evidence_quote?: string; assessed_at?: string }>
  exit_signals: { symbol: string; news_id: number; reason: string; evidence_quote: string }[]
  positive_events: { symbol: string; news_id: number; reason: string }[]
}

export interface NewsSentimentSummary {
  fear_greed_value: number | null
  fear_greed_label: string | null
  total_24h: number
  positive_24h: number
  neutral_24h: number
  negative_24h: number
  high_impact_24h: number
  updated_at: string | null
  sources?: { source: string; status: string; last_attempt_at: string; last_success_at: string | null; item_count: number; error_kind: string }[]
  validation?: { horizon_minutes: number; observed: number; comparable: number; matches: number }[]
}

export interface AIAnalysisRecord {
  id: number
  symbol: string
  timeframe: string
  provider: string
  model: string
  trigger_source: string
  action: "BUY" | "SELL" | "HOLD"
  confidence: number
  market_regime: string
  entry_price: number | null
  watch_entry_min: number | null
  watch_entry_max: number | null
  watch_setup_type?: "pullback" | "breakout" | null
  take_profit: number | null
  stop_loss: number | null
  invalidation_price: number | null
  time_horizon: string
  risk_reward_ratio: number | null
  reasoning: string
  bullish_factors: string[]
  bearish_factors: string[]
  invalidation_conditions: string[]
  risk_check_passed: boolean
  risk_check_notes: string[]
  used_web_search: boolean
  prompt_tokens: number
  completion_tokens: number
  expires_at: string
  created_at: string
}

export interface AIGateDecision {
  allowed: boolean
  mode: "off" | "veto" | "signal" | "confluence"
  reason: string
  analysis_id: number | null
}

export interface AIEntryDiagnostic {
  analysis_id: number
  symbol: string
  created_at: string
  expires_at: string
  risk_check_passed: boolean
  risk_check_notes: string[]
  snapshot: { id: number | null; verified_at_analysis: boolean; volume_24h_usdt: number | null; spread_pct: number | null; ticker_at: string | null }
  liquidity_at_analysis: { allowed: boolean; reason: string } | null
  latest_analysis_id: number | null
  latest_action: string | null
  current_gate: AIGateDecision | null
  freqtrade_risk_decision: { allowed: boolean; reasons: string[]; checked_at: string } | null
  claim: { claimed_at: string; status: string } | null
  trade: { id: number; is_open: boolean } | null
}

export interface AIWatchlistItem {
  id: number
  symbol: string
  analysis_id: number | null
  status: string
  setup_type?: "pullback" | "breakout"
  recheck_status: "pending" | "running" | "completed" | "expired" | null
  target_entry_min: number | null
  target_entry_max: number | null
  reference_price?: number | null
  invalidation_price: number | null
  upper_invalidation_price?: number | null
  zone_touched_at?: string | null
  zone_touched_price?: number | null
  reason: string
  resolution_note?: string
  current_price?: number | null
  distance_to_zone_pct?: number | null
  expires_at: string
  last_checked_at: string | null
  resolved_at: string | null
  created_at: string
}

export interface AIQuotaEntry {
  policy: {
    provider: string
    model: string
    enabled: boolean
    chat_only: boolean
    rpm_limit: number
    tpm_limit: number
    rpd_limit: number
    reserved_for_auto_rpd: number
    reserved_for_auto_rpm: number
    reset_timezone: string
    cooldown_until: string | null
  }
  usage: {
    total_rpd_used: number
    auto_rpd_used: number
    interactive_rpd_used: number
    rpm_used: number
    tpm_used: number
  }
  decision: {
    allowed: boolean
    reason: string
    chat_rpd_limit: number
    chat_rpd_remaining: number
    auto_rpd_reserved: number
    auto_rpd_remaining: number
    total_rpd_remaining: number
    rpm_remaining: number
    next_reset_utc: string
    next_reset_msk: string
  }
}

export interface AIChatSessionItem {
  id: number
  title: string
  provider: string
  model: string
  created_by: string
  created_at: string
  updated_at: string
  pending?: boolean
}

export interface AIChatMessageItem {
  id: number
  session_id: number
  role: "user" | "assistant" | "system"
  command: string | null
  provider: string | null
  model: string | null
  content: string
  used_web_search: boolean
  prompt_tokens: number
  completion_tokens: number
  context_summary: Record<string, unknown>
  created_at: string
}

export async function getScannerLatest(timeframe = "4h"): Promise<ScannerLatestResponse> {
  return (
    (await fetchBackend<ScannerLatestResponse>(`/api/v1/scanner/latest?timeframe=${encodeURIComponent(timeframe)}`)) ?? {
      run: null,
      items: [],
    }
  )
}

export async function getNewsList(limit = 50): Promise<NewsItem[]> {
  return (await fetchBackend<NewsItem[]>(`/api/v1/news?limit=${limit}`)) ?? []
}

export async function getNewsSentimentSummary(): Promise<NewsSentimentSummary | null> {
  return fetchBackend<NewsSentimentSummary>("/api/v1/news/sentiment-summary")
}

export async function getAIAnalyses(limit = 20): Promise<AIAnalysisRecord[]> {
  return (await fetchBackend<AIAnalysisRecord[]>(`/api/v1/ai/analyses?limit=${limit}`)) ?? []
}

export async function getAIWatchlist(): Promise<AIWatchlistItem[]> {
  return (await fetchBackend<AIWatchlistItem[]>("/api/v1/ai/watchlist?status=active")) ?? []
}

export async function getAIQuota(): Promise<AIQuotaEntry[]> {
  const res = await fetchBackend<{ items: AIQuotaEntry[] }>("/api/v1/ai/quota")
  return res?.items ?? []
}

export type OperatorLogCategory =
  | "risk"
  | "entry"
  | "trade"
  | "ai"
  | "scanner"
  | "watchlist"
  | "news"

export type OperatorLogSeverity = "info" | "warning" | "error" | "critical"

export interface OperatorLogMessage {
  id: string
  timestamp: string
  category: OperatorLogCategory
  severity: OperatorLogSeverity
  important: boolean
  source: string
  symbol: string | null
  title: string
  message: string
  tags: string[]
}

export interface OperatorLogsResponse {
  items: OperatorLogMessage[]
  total_available: number
  important_count: number
  counts_by_category: Record<string, number>
  updated_at: string
}

export async function getOperatorLogs(
  cookieHeader?: string,
  limit = 150,
): Promise<OperatorLogsResponse | null> {
  return fetchBackend<OperatorLogsResponse>(
    `/api/v1/operator/logs?limit=${limit}`,
    cookieHeader,
  )
}

export function formatMskDateTime(iso: string | null | undefined): string {
  if (!iso) return "—"
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return (
    new Intl.DateTimeFormat("ru-RU", {
      timeZone: "Europe/Moscow",
      day: "2-digit",
      month: "2-digit",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    }).format(d) + " МСК"
  )
}
