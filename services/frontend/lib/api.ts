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
  kill_switch_active: boolean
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
