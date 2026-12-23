"use client"

import { NativeSelect } from "@/components/native-select"

import { useEffect, useMemo, useState } from "react"
import { RefreshCw, Sparkles } from "lucide-react"

import {
  formatMskDateTime,
  type AIAnalysisRecord,
  type AIEntryDiagnostic,
  type AIGateDecision,
  type AIWatchlistItem,
  type ScannerLatestResponse,
  type ScannerResultItem,
  type ScannerRunItem,
} from "@/lib/api"

interface ScannerWorkspaceProps {
  initialScanner: ScannerLatestResponse
  initialAnalyses: AIAnalysisRecord[]
  initialWatchlist: AIWatchlistItem[]
  autoRefreshSec: number
  authenticated: boolean
}

const REGIME_LABELS: Record<string, string> = {
  uptrend: "Рост",
  downtrend: "Снижение",
  sideways: "Нет тренда",
  high_volatility: "Высокая волат.",
  unknown: "Неизвестно",
}

const PHASE_LABELS: Record<string, string> = {
  rebound: "Отскок / восст.",
  support_test: "У поддержки",
  resistance_test: "У сопротивления",
  pullback_in_uptrend: "Откат в росте",
  breakout_up: "Пробой вверх",
  breakdown: "Пробой вниз",
  squeeze: "Сжатие",
  accumulation: "Накопление",
  capitulation: "Капитуляция",
  uptrend: "Рост",
  downtrend: "Снижение",
  sideways: "Боковик",
  high_volatility: "Высокая волат.",
  unknown: "Неизвестно",
}

const TAG_LABELS: Record<string, string> = {
  strong_trend: "тренд", high_volatility: "волатильность", breakout: "пробой",
  rebound: "отскок", support_test: "у поддержки", resistance_test: "у сопротивления",
  pullback_uptrend: "откат в росте", squeeze: "сжатие", capitulation: "капитуляция",
  accumulation: "накопление", breakdown: "пробой вниз",
  pd_crash_selloff: "обвал", pd_failed_bounce: "слом отскока", pd_weak_bounce: "слабый отскок",
  pd_drop_resistance: "торможение", pd_base_hl: "база HL", pd_recovery: "восстановление",
  oversold: "низкий RSI", overbought: "высокий RSI", bullish_divergence: "бычья дивергенция",
  bearish_divergence: "медвежья дивергенция", volume_spike: "всплеск объёма",
  wide_spread: "широкий спред", low_liquidity: "низкий оборот",
}
const POST_DROP_LABELS: Record<string, string> = {
  normal: "Норма",
  crash_selloff: "Обвал (риск ниже)",
  drop_resistance: "У дна (сопрот.)",
  weak_relief_bounce: "Слабый отскок",
  failed_bounce_risk: "Риск слома",
  base_higher_low: "База Higher Low",
  confirmed_recovery: "Восст. подтв.",
  unknown: "Неизвестно",
}

function postDropBadgeClass(stage: string | null | undefined): string {
  switch (stage) {
    case "crash_selloff":
    case "failed_bounce_risk":
      return "border-destructive/40 bg-destructive/10 text-destructive"
    case "drop_resistance":
    case "weak_relief_bounce":
      return "border-amber-500/40 bg-amber-500/10 text-amber-500"
    case "base_higher_low":
      return "border-sky-500/40 bg-sky-500/10 text-sky-500"
    case "confirmed_recovery":
      return "border-emerald-500/40 bg-emerald-500/10 text-emerald-500"
    default:
      return "border-border bg-muted/40 text-muted-foreground"
  }
}
const BUY_PAGE_SIZE = 20

function phaseBadgeClass(phase: string | null | undefined): string {
  switch (phase) {
    case "rebound":
    case "pullback_in_uptrend":
    case "breakout_up":
    case "uptrend":
      return "border-emerald-500/40 bg-emerald-500/10 text-emerald-500"
    case "support_test":
    case "squeeze":
      return "border-sky-500/40 bg-sky-500/10 text-sky-500"
    case "resistance_test":
    case "accumulation":
    case "sideways":
      return "border-amber-500/40 bg-amber-500/10 text-amber-500"
    case "capitulation":
    case "breakdown":
    case "downtrend":
      return "border-destructive/40 bg-destructive/10 text-destructive"
    default:
      return "border-border bg-muted/40 text-muted-foreground"
  }
}

function scoreClass(score: number): string {
  if (score >= 70) return "border-emerald-500/40 bg-emerald-500/10 text-emerald-500"
  if (score >= 50) return "border-amber-500/40 bg-amber-500/10 text-amber-500"
  return "border-destructive/40 bg-destructive/10 text-destructive"
}

function actionClass(action: string): string {
  if (action === "BUY") return "border-emerald-500/40 bg-emerald-500/10 text-emerald-500"
  if (action === "SELL") return "border-destructive/40 bg-destructive/10 text-destructive"
  return "border-amber-500/40 bg-amber-500/10 text-amber-500"
}

function watchStatusLabel(w: AIWatchlistItem): string {
  if (w.status === "watching") {
    return w.zone_touched_at ? "В зоне · ждём 4ч" : "Ожидание зоны"
  }
  if (w.status === "triggered") {
    if (w.recheck_status === "running") return "Повторный разбор выполняется"
    if (w.recheck_status === "pending") return "Повторный разбор в очереди"
    return "Сработал"
  }
  if (w.status === "invalidated") return "Отменён"
  if (w.status === "expired") return "Истёк"
  return w.status
}

function formatWatchDistance(dist: number | null | undefined): string | null {
  if (dist === null || dist === undefined || !Number.isFinite(dist)) return null
  if (Math.abs(dist) < 0.05) return "в зоне"
  if (dist > 0) return `+${dist.toFixed(1)}% выше зоны`
  return `${dist.toFixed(1)}% ниже зоны`
}

function snapshotFresh(item: ScannerResultItem, now: number | null): boolean {
  if (now === null || item.timeframe !== "4h" || item.data_quality_valid !== true || item.price_source !== "bybit_ticker") return false
  const close = Date.parse(item.candle_close_at ?? "")
  const ticker = Date.parse(item.ticker_at ?? "")
  const received = Date.parse(item.ticker_received_at ?? "")
  return Number.isFinite(close) && Number.isFinite(ticker) && Number.isFinite(received)
    && close === Math.floor(now / 14_400_000) * 14_400_000
    && ticker <= received && received <= now && now - ticker <= 1_200_000 && now - received <= 1_200_000
    && Number.isFinite(item.price) && item.price > 0
    && item.spread_pct !== null && Number.isFinite(item.spread_pct) && item.spread_pct >= 0
    && item.volume_24h_usdt !== null && Number.isFinite(item.volume_24h_usdt) && item.volume_24h_usdt > 0
}

export function ScannerWorkspace({
  initialScanner,
  initialAnalyses,
  initialWatchlist,
  autoRefreshSec,
  authenticated,
}: ScannerWorkspaceProps) {
  const [scanner, setScanner] = useState<ScannerLatestResponse>(initialScanner)
  const [analyses, setAnalyses] = useState<AIAnalysisRecord[]>(initialAnalyses)
  const [watchlist, setWatchlist] = useState<AIWatchlistItem[]>(initialWatchlist)
  const [watchlistTab, setWatchlistTab] = useState<"active" | "history">("active")
  const [watchlistHistory, setWatchlistHistory] = useState<AIWatchlistItem[]>([])
  const [regimeFilter, setRegimeFilter] = useState<string>("all")
  const [minScore, setMinScore] = useState<number>(0)
  const [query, setQuery] = useState<string>("")
  const [selectedSymbol, setSelectedSymbol] = useState<string>(
    initialScanner.items[0]?.symbol || "BTC/USDT"
  )
  const [scanning, setScanning] = useState(false)
  const [activeRunId, setActiveRunId] = useState<number | null>(null)
  const [analyzingSymbol, setAnalyzingSymbol] = useState<string | null>(null)
  const [feedback, setFeedback] = useState<string | null>(null)
  const [lastRefresh, setLastRefresh] = useState<number | null>(null)
  const [refreshError, setRefreshError] = useState(false)
  const [selectedGate, setSelectedGate] = useState<AIGateDecision | null>(null)
  const [entryDiagnostics, setEntryDiagnostics] = useState<AIEntryDiagnostic[] | null>(null)
  const [entryPage, setEntryPage] = useState(0)

  useEffect(() => {
    let active = true
    let inFlight = false
    async function refresh() {
      if (inFlight) return
      inFlight = true
      try {
        const signal = AbortSignal.timeout(10_000)
        const [scanRes, watchRes, analysesRes] = await Promise.all([
          fetch("/diflector/tradeai/proxy/scanner/latest?timeframe=4h", { cache: "no-store", signal }),
          fetch("/diflector/tradeai/proxy/ai/watchlist?status=active", { cache: "no-store", signal }),
          fetch("/diflector/tradeai/proxy/ai/analyses?limit=30", { cache: "no-store", signal }),
        ])
        if (!scanRes.ok || !watchRes.ok || !analysesRes.ok) throw new Error("refresh failed")
        const [scan, watch, latestAnalyses] = await Promise.all([
          scanRes.json() as Promise<ScannerLatestResponse>,
          watchRes.json() as Promise<AIWatchlistItem[]>,
          analysesRes.json() as Promise<AIAnalysisRecord[]>,
        ])
        if (!active) return
        setScanner((prev) => !scan.run || (prev.run && scan.run.id < prev.run.id) ? prev : scan)
        setWatchlist(watch)
        setAnalyses(latestAnalyses)
        setLastRefresh(Date.now())
        setRefreshError(false)
      } catch {
        if (active) setRefreshError(true)
      } finally {
        inFlight = false
      }
    }
    void refresh()
    const timer = window.setInterval(refresh, Math.max(5, autoRefreshSec) * 1000)
    return () => { active = false; window.clearInterval(timer) }
  }, [autoRefreshSec])

  useEffect(() => {
    let active = true
    setSelectedGate(null)
    async function refreshGate() {
      try {
        const slug = selectedSymbol.replace("/", "-")
        const res = await fetch(`/diflector/tradeai/proxy/ai/gate/${encodeURIComponent(slug)}?entry_type=ai`,
          { cache: "no-store", signal: AbortSignal.timeout(10_000) })
        const value = res.ok ? await res.json() as AIGateDecision : null
        if (active) setSelectedGate(value)
      } catch { if (active) setSelectedGate(null) }
    }
    void refreshGate()
    const timer = window.setInterval(refreshGate, Math.max(5, autoRefreshSec) * 1000)
    return () => { active = false; window.clearInterval(timer) }
  }, [autoRefreshSec, selectedSymbol])

  useEffect(() => {
    let active = true
    setEntryDiagnostics(null)
    async function refreshEntries() {
      try {
        const res = await fetch(`/diflector/tradeai/proxy/ai/entry-diagnostics?limit=${BUY_PAGE_SIZE}&offset=${entryPage * BUY_PAGE_SIZE}`,
          { cache: "no-store", signal: AbortSignal.timeout(10_000) })
        const value = res.ok ? await res.json() as AIEntryDiagnostic[] : null
        if (active) setEntryDiagnostics(value)
      } catch { if (active) setEntryDiagnostics(null) }
    }
    void refreshEntries()
    const timer = window.setInterval(refreshEntries, Math.max(5, autoRefreshSec) * 1000)
    return () => { active = false; window.clearInterval(timer) }
  }, [autoRefreshSec, entryPage])

  useEffect(() => {
    if (watchlistTab !== "history") return
    let active = true
    async function refreshHistory() {
      try {
        const res = await fetch("/diflector/tradeai/proxy/ai/watchlist?status=all&limit=15", {
          cache: "no-store",
          signal: AbortSignal.timeout(10_000),
        })
        if (active && res.ok) setWatchlistHistory((await res.json()) as AIWatchlistItem[])
      } catch {
        // Ошибку сети отражает основной цикл опроса.
      }
    }
    void refreshHistory()
    const timer = window.setInterval(refreshHistory, Math.max(5, autoRefreshSec) * 1000)
    return () => { active = false; window.clearInterval(timer) }
  }, [watchlistTab, autoRefreshSec])

  useEffect(() => {
    if (activeRunId === null) return
    let active = true
    let timer: ReturnType<typeof setTimeout> | undefined
    const started = Date.now()
    async function poll() {
      try {
        const res = await fetch(`/diflector/tradeai/proxy/scanner/runs/${activeRunId}`, { cache: "no-store", signal: AbortSignal.timeout(10_000) })
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        const data = (await res.json()) as ScannerLatestResponse
        if (!active) return
        if (data.run?.id !== activeRunId) throw new Error("Получен другой прогон")
        if (data.run.status === "completed") {
          setScanner(data)
          setFeedback(`Прогон #${activeRunId} завершён: ${data.items.length} пар.`)
          setScanning(false)
          setActiveRunId(null)
          return
        }
        if (data.run.status === "failed") {
          setFeedback(`Прогон #${activeRunId} завершился ошибкой: ${data.run.error_message || "нет результатов"}.`)
          setScanning(false)
          setActiveRunId(null)
          return
        }
        if (data.run.status !== "requested" && data.run.status !== "running") {
          setFeedback(`Прогон #${activeRunId}: неизвестный статус «${data.run.status}».`)
          setScanning(false)
          setActiveRunId(null)
          return
        }
        setFeedback(`Прогон #${activeRunId}: ${data.run.status === "requested" ? "в очереди" : "выполняется"}.`)
      } catch {
        if (!active) return
        setFeedback(`Не удалось проверить прогон #${activeRunId}; повторяю запрос.`)
      }
      if (!active) return
      if (Date.now() - started >= 180_000) {
        setFeedback(`Прогон #${activeRunId} ещё не подтверждён. Проверьте состояние ai-worker.`)
        setScanning(false)
        setActiveRunId(null)
        return
      }
      timer = setTimeout(poll, 2000)
    }
    void poll()
    return () => { active = false; if (timer) clearTimeout(timer) }
  }, [activeRunId])

  const filtered = useMemo(() => {
    return scanner.items.filter((item) => {
      if (regimeFilter === "high_volatility" && !(item.is_high_volatility ?? item.market_regime === "high_volatility")) return false
      if (regimeFilter === "post_drop:in_crash") {
        const pd = item.post_drop_stage
        const inCtx = item.indicators?.pd_in_context === 1
        if (!inCtx && (!pd || pd === "normal" || pd === "unknown")) return false
      } else if (regimeFilter === "post_drop:failed_bounce_risk") {
        if (item.post_drop_stage !== "failed_bounce_risk") return false
      } else if (regimeFilter === "post_drop:base_or_recovery") {
        if (item.post_drop_stage !== "base_higher_low" && item.post_drop_stage !== "confirmed_recovery") return false
      } else if (regimeFilter === "phase:breakdown_or_cap") {
        if (item.market_phase !== "breakdown" && item.market_phase !== "capitulation") return false
      } else if (regimeFilter.startsWith("phase:")) {
        if (item.market_phase !== regimeFilter.slice("phase:".length)) return false
      } else if (regimeFilter !== "all" && regimeFilter !== "high_volatility" && (item.trend_regime ?? item.market_regime) !== regimeFilter) {
        return false
      }
      if (item.score < minScore) return false
      if (query.trim() && !item.symbol.toLowerCase().includes(query.trim().toLowerCase())) return false
      return true
    }).sort((a, b) => Number(snapshotFresh(b, refreshError ? null : lastRefresh)) - Number(snapshotFresh(a, refreshError ? null : lastRefresh)) || b.score - a.score)
  }, [scanner.items, regimeFilter, minScore, query, lastRefresh, refreshError])

  const selectedItem: ScannerResultItem | undefined =
    scanner.items.find((i) => i.symbol === selectedSymbol) ?? filtered[0]

  const latestAnalysisForSelected = useMemo(
    () => analyses.find((a) => a.symbol === selectedItem?.symbol) ?? null,
    [analyses, selectedItem?.symbol]
  )

  async function handleTriggerScan() {
    setScanning(true)
    setFeedback(null)
    try {
      const res = await fetch("/diflector/tradeai/proxy/scanner/run?timeframe=4h", {
        method: "POST",
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }))
        setFeedback(`Ошибка запуска сканера: ${err.detail || res.status}`)
        setScanning(false)
        return
      }
      const requested = (await res.json()) as ScannerRunItem
      if (!Number.isInteger(requested.id) || requested.id <= 0) throw new Error("invalid run id")
      setActiveRunId(requested.id)
      setFeedback(`Прогон #${requested.id} поставлен в очередь.`)
    } catch {
      setFeedback("Сетевая ошибка при запуске сканера.")
      setScanning(false)
    }
  }

  async function handleAnalyzeSymbol(symbol: string) {
    setAnalyzingSymbol(symbol)
    setSelectedSymbol(symbol)
    setFeedback(null)
    try {
      const slug = symbol.replace("/", "-")
      const res = await fetch(
        `/diflector/tradeai/proxy/ai/analyze/${encodeURIComponent(slug)}?timeframe=4h`,
        { method: "POST" }
      )
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        setFeedback(`AI-разбор ${symbol}: ${data.detail || `HTTP ${res.status}`}`)
        return
      }
      const record = data as AIAnalysisRecord
      setAnalyses((prev) => [record, ...prev.filter((a) => a.id !== record.id)])
      setFeedback(`AI-разбор ${symbol} готов (${record.action}, модель ${record.provider}/${record.model}).`)
      try {
        const watchRes = await fetch("/diflector/tradeai/proxy/ai/watchlist?status=active", { cache: "no-store" })
        if (watchRes.ok) setWatchlist((await watchRes.json()) as AIWatchlistItem[])
        else setRefreshError(true)
        if (watchlistTab === "history") {
          const histRes = await fetch("/diflector/tradeai/proxy/ai/watchlist?status=all&limit=15", { cache: "no-store" })
          if (histRes.ok) setWatchlistHistory((await histRes.json()) as AIWatchlistItem[])
        }
      } catch {
        setRefreshError(true)
      }
    } catch {
      setFeedback(`Сетевая ошибка при AI-разборе ${symbol}.`)
    } finally {
      setAnalyzingSymbol(null)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 border border-border bg-card p-4">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">Сканер рынка (Bybit Spot · 4ч)</h1>
          <p className="text-xs text-muted-foreground">Баллы по правилам, а не вероятность роста или сигнал покупки.</p>
          <p className="font-mono text-xs text-muted-foreground">
            {scanner.run
              ? `Прогон #${scanner.run.id} · ${scanner.run.pairs_scanned} пар за ${scanner.run.duration_ms} мс · создан ${formatMskDateTime(scanner.run.created_at)}`
              : "Ожидание первого прогона сканера"}
          </p>
          <p className="font-mono text-xs text-muted-foreground">
            {refreshError ? "Не удалось обновить данные; показан последний доступный результат." : lastRefresh ? `Проверено ${formatMskDateTime(new Date(lastRefresh).toISOString())}` : "Проверяем актуальность…"}
            {scanner.run && lastRefresh && lastRefresh - Date.parse(scanner.run.created_at) > 20 * 60 * 1000 ? " · прогон создан более 20 минут назад" : ""}
          </p>
        </div>
        <button
          type="button"
          disabled={!authenticated || scanning}
          onClick={handleTriggerScan}
          className="inline-flex w-[176px] items-center justify-center gap-2 border border-border bg-background px-3 py-1.5 text-xs font-medium text-foreground transition-colors hover:border-foreground disabled:cursor-not-allowed disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 shrink-0 ${scanning ? "animate-spin" : ""}`} />
          <span>{scanning ? "Сканирую…" : "Обновить скан"}</span>
        </button>
      </div>

      {feedback ? (
        <div className="border border-border bg-card px-4 py-2.5 font-mono text-xs text-foreground">
          {feedback}
        </div>
      ) : null}

      <div className="flex flex-wrap items-center gap-3 border border-border bg-card p-3 text-xs">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Поиск пары (BTC, SOL…)"
          className="w-48 border border-border bg-background px-2.5 py-1.5 font-mono text-xs text-foreground outline-none focus:border-foreground"
        />
        <NativeSelect
          value={regimeFilter}
          onChange={(e) => setRegimeFilter(e.target.value)}
          className="outline-none"
        >
          <option value="all">Все режимы и фазы</option>
          <option value="post_drop:in_crash">После обвала: все активные</option>
          <option value="post_drop:failed_bounce_risk">После обвала: риск слома</option>
          <option value="post_drop:base_or_recovery">После обвала: база / восст.</option>
          <option value="phase:rebound">Фаза: Отскок / восстановление</option>
          <option value="phase:support_test">Фаза: У поддержки</option>
          <option value="phase:pullback_in_uptrend">Фаза: Откат в росте</option>
          <option value="phase:breakout_up">Фаза: Пробой вверх</option>
          <option value="phase:resistance_test">Фаза: У сопротивления</option>
          <option value="phase:squeeze">Фаза: Сжатие (BB Squeeze)</option>
          <option value="phase:accumulation">Фаза: Накопление / боковик</option>
          <option value="phase:breakdown_or_cap">Фаза: Пробой вниз / капитуляция</option>
          <option value="uptrend">Тренд: Рост</option>
          <option value="sideways">Тренд: Нет подтверждённого</option>
          <option value="downtrend">Тренд: Снижение</option>
          <option value="high_volatility">Волатильность: Высокая</option>
        </NativeSelect>
        <label className="flex items-center gap-2 font-mono text-muted-foreground">
          <span>Мин. рейтинг: {minScore}</span>
          <input
            type="range"
            min={0}
            max={80}
            step={5}
            value={minScore}
            onChange={(e) => setMinScore(Number(e.target.value))}
          />
        </label>
        <span className="ml-auto font-mono text-muted-foreground">
          Показано: {filtered.length} / {scanner.items.length}
        </span>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="overflow-x-auto border border-border bg-card lg:col-span-2">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-border bg-muted/40 font-mono text-[11px] uppercase text-muted-foreground">
                <th className="px-3 py-2.5">Пара</th>
                <th className="px-3 py-2.5">Рейтинг</th>
                <th className="px-3 py-2.5">Цена / 24ч</th>
                <th className="px-3 py-2.5">Режим</th>
                <th className="px-3 py-2.5">Причины</th>
                <th className="px-3 py-2.5 text-right">AI</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((item) => {
                const isSelected = item.symbol === selectedItem?.symbol
                const isBusy = analyzingSymbol === item.symbol
                return (
                  <tr
                    key={item.symbol}
                    onClick={() => setSelectedSymbol(item.symbol)}
                    className={`cursor-pointer border-b border-border/60 transition-colors hover:bg-muted/30 ${
                      isSelected ? "bg-muted/40" : ""
                    }`}
                  >
                    <td className="px-3 py-2.5 font-mono font-semibold">{item.symbol}</td>
                    <td className="px-3 py-2.5">
                      <span title={snapshotFresh(item, refreshError ? null : lastRefresh) ? "Оценка по правилам" : "Данные не подтверждены"} className={`inline-block border px-2 py-0.5 font-mono font-semibold ${snapshotFresh(item, refreshError ? null : lastRefresh) ? scoreClass(item.score) : "border-border text-muted-foreground"}`}>
                        {item.score.toFixed(1)}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-mono">
                      <div>{item.price}</div>
                      <div
                        className={
                          (item.change_24h_pct ?? 0) >= 0 ? "text-emerald-500" : "text-destructive"
                        }
                      >
                        {item.change_24h_pct !== null
                          ? `${item.change_24h_pct >= 0 ? "+" : ""}${item.change_24h_pct.toFixed(2)}%`
                          : "—"}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-muted-foreground">
                      {(() => {
                        const trendKey = item.trend_regime && item.trend_regime !== "unknown" ? item.trend_regime : item.market_regime
                        const phaseKey = item.market_phase && item.market_phase !== "unknown" ? item.market_phase : trendKey
                        const highVol = item.is_high_volatility ?? item.market_regime === "high_volatility"
                        const pdStage = item.post_drop_stage
                        const showPd = pdStage && pdStage !== "normal" && pdStage !== "unknown"
                        return (
                          <div className="space-y-0.5">
                            <span className={`inline-block border px-1.5 py-0.5 font-mono text-[10px] font-medium ${phaseBadgeClass(phaseKey)}`}>
                              {PHASE_LABELS[phaseKey] || REGIME_LABELS[phaseKey] || phaseKey}
                            </span>
                            {showPd ? (
                              <div>
                                <span className={`inline-block border px-1.5 py-0.5 font-mono text-[10px] ${postDropBadgeClass(pdStage)}`}>
                                  {POST_DROP_LABELS[pdStage] || pdStage}
                                </span>
                              </div>
                            ) : null}
                            {item.market_phase && item.market_phase !== "unknown" && trendKey !== phaseKey ? (
                              <div className="text-[11px]">тренд: {REGIME_LABELS[trendKey] || trendKey}</div>
                            ) : null}
                            {highVol ? <div className="text-[11px]">Высокая волатильность</div> : null}
                          </div>
                        )
                      })()}
                    </td>
                    <td className="max-w-[260px] px-3 py-2.5 text-muted-foreground">
                      <div className="truncate">{item.reasons[0] || "—"}</div>
                      {item.tags.length > 0 ? (
                        <div className="mt-1 flex flex-wrap gap-1">
                          {item.tags.slice(0, 3).map((t) => (
                            <span key={t} className="border border-border px-1.5 py-0.5 font-mono text-[10px]">
                              {TAG_LABELS[t] || t}
                            </span>
                          ))}
                        </div>
                      ) : null}
                    </td>
                    <td className="px-3 py-2.5 text-right" onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        disabled={!authenticated || analyzingSymbol !== null}
                        onClick={() => handleAnalyzeSymbol(item.symbol)}
                        title={authenticated ? "Запустить AI-разбор пары (пул manual)" : "Войдите как оператор"}
                        className="inline-flex w-[128px] items-center justify-center gap-1 border border-border bg-background px-2 py-1 text-[11px] font-medium text-foreground hover:border-foreground disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        <Sparkles className="h-3 w-3 shrink-0" />
                        <span>{isBusy ? "Анализ…" : "Разобрать ИИ"}</span>
                      </button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <div className="space-y-4">
          {selectedItem ? (
            <div className="border border-border bg-card p-4 text-xs">
              <div className="flex items-center justify-between border-b border-border pb-2">
                <span className="font-mono text-sm font-semibold">{selectedItem.symbol}</span>
                <span className={`border px-2 py-0.5 font-mono ${snapshotFresh(selectedItem, refreshError ? null : lastRefresh) ? scoreClass(selectedItem.score) : "border-border text-muted-foreground"}`}>
                  {selectedItem.score.toFixed(1)} / 100
                </span>
              </div>
              <div className="mt-3 grid grid-cols-2 gap-2 font-mono text-[11px]">
                <div className="col-span-2 flex flex-wrap items-center justify-between gap-2 border border-border/70 p-2">
                  <div className="flex items-center gap-2">
                    <span className="text-muted-foreground">Фаза:</span>
                    <span className={`border px-1.5 py-0.5 font-semibold ${phaseBadgeClass(selectedItem.market_phase && selectedItem.market_phase !== "unknown" ? selectedItem.market_phase : (selectedItem.trend_regime ?? selectedItem.market_regime))}`}>
                      {PHASE_LABELS[(selectedItem.market_phase && selectedItem.market_phase !== "unknown" ? selectedItem.market_phase : (selectedItem.trend_regime ?? selectedItem.market_regime))] || selectedItem.market_regime}
                    </span>
                  </div>
                  <span className="text-muted-foreground">
                    Тренд: {REGIME_LABELS[selectedItem.trend_regime ?? selectedItem.market_regime] || selectedItem.market_regime}
                    {(selectedItem.is_high_volatility ?? selectedItem.market_regime === "high_volatility") ? " · высокая волатильность" : ""}
                  </span>
                </div>
                <div className="col-span-2 border border-border/70 p-2 text-muted-foreground">
                  Данные: {snapshotFresh(selectedItem, refreshError ? null : lastRefresh) ? "актуальность подтверждена" : "актуальность не подтверждена"}
                  <div>Свеча закрыта: {selectedItem.candle_close_at ? formatMskDateTime(selectedItem.candle_close_at) : "—"}</div>
                  <div>Тикер: {selectedItem.ticker_at ? formatMskDateTime(selectedItem.ticker_at) : "—"}</div>
                </div>
                <div className="border border-border/70 p-2">
                  <div className="text-muted-foreground">RSI(14)</div>
                  <div className="font-semibold">{selectedItem.indicators.rsi_14 ?? "—"}</div>
                </div>
                <div className="border border-border/70 p-2">
                  <div className="text-muted-foreground">ADX(14)</div>
                  <div className="font-semibold">{selectedItem.indicators.adx_14 ?? "—"}</div>
                </div>
                <div className="border border-border/70 p-2">
                  <div className="text-muted-foreground">Поддержка (20)</div>
                  <div className="font-semibold">{selectedItem.levels.support_20 ?? "—"}</div>
                </div>
                <div className="border border-border/70 p-2">
                  <div className="text-muted-foreground">Сопротивление (20)</div>
                  <div className="font-semibold">{selectedItem.levels.resistance_20 ?? "—"}</div>
                </div>
                <div className="border border-border/70 p-2">
                  <div className="text-muted-foreground">Спред</div>
                  <div className="font-semibold">
                    {selectedItem.spread_pct !== null ? `${selectedItem.spread_pct.toFixed(3)}%` : "—"}
                  </div>
                </div>
                <div className="border border-border/70 p-2">
                  <div className="text-muted-foreground">Vol z-score</div>
                  <div className="font-semibold">{selectedItem.indicators.volume_zscore ?? "—"}</div>
                </div>
                {(selectedItem.indicators.pd_in_context === 1 || (selectedItem.post_drop_stage && selectedItem.post_drop_stage !== "normal" && selectedItem.post_drop_stage !== "unknown")) ? (
                  <div className="col-span-2 space-y-1 border border-border/70 bg-muted/20 p-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="uppercase text-muted-foreground">Диагностика после обвала</span>
                      <span className={`border px-1.5 py-0.5 font-semibold ${postDropBadgeClass(selectedItem.post_drop_stage)}`}>
                        {POST_DROP_LABELS[selectedItem.post_drop_stage ?? "unknown"] || selectedItem.post_drop_stage}
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-x-3 gap-y-0.5 text-muted-foreground">
                      <div>Глубина / откат: <span className="font-semibold text-foreground">{selectedItem.indicators.pd_drop_depth_pct ?? "—"}% / {selectedItem.indicators.pd_retrace_pct ?? "—"}%</span></div>
                      <div>Объём отскока: <span className="font-semibold text-foreground">{selectedItem.indicators.pd_bounce_vol_ratio ?? "—"}x</span></div>
                      <div>Потолок / запас: <span className="font-semibold text-foreground">{selectedItem.levels.pd_overhead_resistance ?? "—"} ({selectedItem.levels.pd_dist_to_overhead_pct ?? "—"}%)</span></div>
                      <div>База HL / над EMA20: <span className="font-semibold text-foreground">{selectedItem.indicators.pd_higher_low === 1 ? "Да" : "Нет"} · {selectedItem.indicators.pd_bars_above_ema20_vwap ?? 0} св.</span></div>
                      <div className="col-span-2">Фон рынка: <span className="font-semibold text-foreground">BTC {selectedItem.indicators.btc_above_ema20 === 1 ? "выше EMA20" : selectedItem.indicators.btc_above_ema20 === 0 ? "ниже EMA20" : "—"} · {selectedItem.indicators.mkt_above_ema20_pct ?? "—"}% пар выше</span></div>
                    </div>
                  </div>
                ) : null}
              </div>
              <div className="mt-3 space-y-1">
                <div className="font-mono text-[11px] uppercase text-muted-foreground">Как получены баллы</div>
                {selectedItem.score_breakdown?.length ? selectedItem.score_breakdown.map((part, idx) => (
                  <div key={idx} className="flex justify-between gap-3 text-muted-foreground">
                    <span>{part.reason}</span><span className="shrink-0 font-mono">{part.points > 0 && idx > 0 ? "+" : ""}{part.points}</span>
                  </div>
                )) : selectedItem.reasons.map((r, idx) => <div key={idx} className="text-muted-foreground">• {r}</div>)}
              </div>
              <div className="mt-3 border border-border/70 p-2 text-muted-foreground">
                <div className="font-mono text-[11px] uppercase">Текущий AI-фильтр</div>
                <p className="mt-1">{selectedGate?.reason || "Проверка временно недоступна."}</p>
                <p className="mt-1">Это предварительный допуск: Freqtrade отдельно проверяет риски и исполнение.</p>
              </div>
            </div>
          ) : null}

          <div className="border border-border bg-card p-4 text-xs">
            <div className="border-b border-border pb-2 font-mono text-[11px] uppercase text-muted-foreground">
              Последний AI-разбор ({selectedItem?.symbol || "—"})
            </div>
            {latestAnalysisForSelected ? (
              <div className="mt-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className={`border px-2 py-0.5 font-mono font-semibold ${actionClass(latestAnalysisForSelected.action)}`}>
                    {latestAnalysisForSelected.action}
                  </span>
                  <span className="font-mono text-[11px] text-muted-foreground">
                    {latestAnalysisForSelected.provider}/{latestAnalysisForSelected.model}
                  </span>
                </div>
                <p className="leading-relaxed text-foreground">{latestAnalysisForSelected.reasoning}</p>
                <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
                  <div>Вход: {latestAnalysisForSelected.entry_price ?? "—"}</div>
                  <div>R:R: {latestAnalysisForSelected.risk_reward_ratio ?? "—"}</div>
                  <div>SL: {latestAnalysisForSelected.stop_loss ?? "—"}</div>
                  <div>TP: {latestAnalysisForSelected.take_profit ?? "—"}</div>
                </div>
                {latestAnalysisForSelected.watch_entry_min && latestAnalysisForSelected.watch_entry_max ? (
                  <div className="border border-amber-500/40 bg-amber-500/10 p-2 font-mono text-[11px] text-amber-500">
                    Зона ожидания Watchlist
                    {latestAnalysisForSelected.watch_setup_type === "breakout"
                      ? " (пробой)"
                      : latestAnalysisForSelected.watch_setup_type === "pullback"
                        ? " (откат)"
                        : ""}
                    : {latestAnalysisForSelected.watch_entry_min} –{" "}
                    {latestAnalysisForSelected.watch_entry_max} (отмена: {latestAnalysisForSelected.invalidation_price ?? "—"})
                  </div>
                ) : null}
                <div className="font-mono text-[10px] text-muted-foreground">
                  Risk Check: {latestAnalysisForSelected.risk_check_passed ? "ПРОЙДЕН" : "НЕ ПРОЙДЕН"} · до{" "}
                  {formatMskDateTime(latestAnalysisForSelected.expires_at)}
                </div>
              </div>
            ) : (
              <p className="mt-3 text-muted-foreground">
                По этой паре ещё нет сохранённого AI-разбора. {authenticated ? "Нажмите «Разобрать ИИ»." : "Войдите как оператор для запуска."}
              </p>
            )}
          </div>

          <div className="border border-border bg-card p-4 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
              <div className="font-mono text-[11px] uppercase text-muted-foreground">
                Приоритетный Watchlist ({watchlist.length})
              </div>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={() => setWatchlistTab("active")}
                  className={`w-[96px] border px-2 py-1 font-mono text-[11px] transition-colors ${
                    watchlistTab === "active"
                      ? "border-foreground bg-foreground text-background"
                      : "border-border bg-background text-muted-foreground hover:border-foreground hover:text-foreground"
                  }`}
                >
                  Активные
                </button>
                <button
                  type="button"
                  onClick={() => setWatchlistTab("history")}
                  className={`w-[96px] border px-2 py-1 font-mono text-[11px] transition-colors ${
                    watchlistTab === "history"
                      ? "border-foreground bg-foreground text-background"
                      : "border-border bg-background text-muted-foreground hover:border-foreground hover:text-foreground"
                  }`}
                >
                  История
                </button>
              </div>
            </div>
            {(() => {
              const visibleWatchlist = watchlistTab === "active" ? watchlist : watchlistHistory
              if (visibleWatchlist.length === 0) {
                return (
                  <p className="mt-3 text-muted-foreground">
                    {watchlistTab === "active" ? "Активных сценариев Watchlist нет." : "История сценариев Watchlist пока пуста."}
                  </p>
                )
              }
              return (
                <div className="mt-2 space-y-2">
                  {visibleWatchlist.map((w) => {
                    const isBreakout = w.setup_type === "breakout"
                    const distLabel = formatWatchDistance(w.distance_to_zone_pct)
                    const cardTone = w.status === "watching" && w.zone_touched_at
                      ? "border-emerald-500/60 bg-emerald-500/5"
                      : w.status === "triggered"
                        ? "border-sky-500/50 bg-sky-500/5"
                        : w.status === "invalidated"
                          ? "border-destructive/40 bg-destructive/5"
                          : "border-border/70"
                    return (
                      <div key={w.id} className={`border p-2 font-mono text-[11px] ${cardTone}`}>
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => setSelectedSymbol(w.symbol)}
                              className="font-semibold text-foreground hover:underline"
                            >
                              {w.symbol}
                            </button>
                            <span
                              className={`border px-1.5 py-0.5 text-[10px] ${
                                isBreakout
                                  ? "border-sky-500/40 bg-sky-500/10 text-sky-500"
                                  : "border-amber-500/40 bg-amber-500/10 text-amber-500"
                              }`}
                            >
                              {isBreakout ? "ПРОБОЙ" : "ОТКАТ"}
                            </span>
                          </div>
                          <span
                            className={
                              w.status === "watching" && w.zone_touched_at
                                ? "text-emerald-500"
                                : w.status === "invalidated"
                                  ? "text-destructive"
                                  : "text-muted-foreground"
                            }
                          >
                            {watchStatusLabel(w)}
                          </span>
                        </div>
                        {w.current_price !== null && w.current_price !== undefined ? (
                          <div className="mt-1 text-foreground">
                            Сейчас: {w.current_price}
                            {distLabel ? <span className="text-muted-foreground"> · {distLabel}</span> : null}
                          </div>
                        ) : null}
                        <div className="mt-0.5 text-muted-foreground">
                          Зона: {w.target_entry_min ?? "—"} – {w.target_entry_max ?? "—"} | Отмена: ↓ {w.invalidation_price ?? "—"}
                          {w.upper_invalidation_price !== null && w.upper_invalidation_price !== undefined
                            ? ` · ↑ ${w.upper_invalidation_price}`
                            : ""}
                        </div>
                        {w.zone_touched_at ? (
                          <div className="mt-0.5 text-emerald-500">
                            Касание: {w.zone_touched_price ?? "—"} ({formatMskDateTime(w.zone_touched_at)})
                          </div>
                        ) : null}
                        {w.resolution_note ? (
                          <div className="mt-0.5 text-foreground/90">{w.resolution_note}</div>
                        ) : null}
                        <div className="mt-0.5 text-muted-foreground">
                          До: {formatMskDateTime(w.expires_at)} · проверено: {w.last_checked_at ? formatMskDateTime(w.last_checked_at) : "—"}
                        </div>
                        {w.status === "watching" && lastRefresh !== null && Date.parse(w.expires_at) <= lastRefresh ? (
                          <div className="text-amber-500">Срок сценария истёк; ожидается обновление статуса</div>
                        ) : null}
                      </div>
                    )
                  })}
                </div>
              )
            })()}
          </div>
        </div>
      </div>
      <div className="border border-border bg-card p-4 text-xs">
        <div className="font-mono text-[11px] uppercase text-muted-foreground">AI-сигналы BUY · причины и доказательства</div>
        <p className="mt-1 text-muted-foreground">Проверка сохранённого снимка показывает условия при разборе; она не заменяет фактическое решение Freqtrade. Запись об отсутствии попытки не всегда сохранялась.</p>
        {entryDiagnostics === null ? <p className="mt-3 text-muted-foreground">Данные проверяются или временно недоступны.</p> : entryDiagnostics.length === 0 ? <p className="mt-3 text-muted-foreground">На этой странице сигналов BUY нет.</p> : (
          <div className="mt-3 divide-y divide-border">
            {entryDiagnostics.map((d) => (
              <details key={d.analysis_id} className="py-2">
                <summary className="cursor-pointer font-mono">#{d.analysis_id} · {d.symbol} · {formatMskDateTime(d.created_at)}</summary>
                <div className="mt-2 space-y-1 text-muted-foreground">
                  <p>Проверка уровней AI: {d.risk_check_passed ? "пройдена" : "не пройдена"}. {d.risk_check_notes.join(" ")}</p>
                  <p>Сохранённый снимок: {d.liquidity_at_analysis?.reason || "ликвидность на момент разбора не подтверждена"}</p>
                  <p>{d.current_gate ? `Текущий AI-фильтр: ${d.current_gate.reason}` : `Более новый разбор: #${d.latest_analysis_id ?? "—"} (${d.latest_action ?? "неизвестно"}).`}</p>
                  <p>Последняя проверка Freqtrade: {d.freqtrade_risk_decision ? `${d.freqtrade_risk_decision.allowed ? "пройдена" : "отказ"} · ${d.freqtrade_risk_decision.reasons.join("; ") || "причины не указаны"} · ${formatMskDateTime(d.freqtrade_risk_decision.checked_at)}` : "запись отсутствует"}.</p>
                  <p>{d.trade ? `Виртуальная сделка #${d.trade.id}: ${d.trade.is_open ? "открыта" : "закрыта"}.` : d.claim ? `Попытка зарегистрирована (${d.claim.status}); исполнение не подтверждено.` : "Записи о виртуальной сделке и зарегистрированной попытке по этому сигналу нет."}</p>
                </div>
              </details>
            ))}
          </div>
        )}
        <div className="mt-3 flex items-center justify-between gap-2 text-muted-foreground">
          <span>Страница {entryPage + 1}</span>
          <div className="flex gap-2"><button className="w-24 border border-border px-2 py-1 disabled:opacity-40" disabled={entryPage === 0} onClick={() => setEntryPage((p) => Math.max(0, p-1))}>Назад</button><button className="w-24 border border-border px-2 py-1 disabled:opacity-40" disabled={!entryDiagnostics || entryDiagnostics.length < BUY_PAGE_SIZE} onClick={() => setEntryPage((p) => p+1)}>Дальше</button></div>
        </div>
      </div>
    </div>
  )
}
