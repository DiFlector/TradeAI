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
  return (await fetchBackend<ExperimentItem[]>("/api/v1/experiments?limit=10")) ?? []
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
