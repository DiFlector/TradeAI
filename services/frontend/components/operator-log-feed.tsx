"use client"

import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  AlertTriangle,
  ArrowDownUp,
  BellRing,
  Pause,
  Play,
  RefreshCw,
  Search,
  Star,
  Terminal,
  X,
} from "lucide-react"

import { NativeSelect } from "@/components/native-select"
import {
  formatMskDateTime,
  type OperatorLogCategory,
  type OperatorLogMessage,
  type OperatorLogSeverity,
  type OperatorLogsResponse,
} from "@/lib/api"

interface OperatorLogFeedProps {
  initialData: OperatorLogsResponse | null
  autoRefreshSec: number
}

type CategoryFilter = "all" | OperatorLogCategory
type SeverityFilter = "all" | OperatorLogSeverity

const CATEGORY_OPTIONS: Array<{ key: CategoryFilter; label: string }> = [
  { key: "all", label: "Все" },
  { key: "risk", label: "Риски" },
  { key: "entry", label: "Входы" },
  { key: "trade", label: "Сделки" },
  { key: "ai", label: "AI" },
  { key: "scanner", label: "Сканер" },
  { key: "watchlist", label: "Watchlist" },
  { key: "news", label: "Новости" },
]

function categoryLabel(cat: OperatorLogCategory): string {
  switch (cat) {
    case "risk":
      return "РИСК"
    case "entry":
      return "ВХОД"
    case "trade":
      return "СДЕЛКА"
    case "ai":
      return "AI"
    case "scanner":
      return "СКАНЕР"
    case "watchlist":
      return "WATCHLIST"
    case "news":
      return "НОВОСТЬ"
  }
}

function categoryBadgeClass(cat: OperatorLogCategory): string {
  switch (cat) {
    case "risk":
      return "border-destructive/40 bg-destructive/10 text-destructive"
    case "entry":
      return "border-amber-500/40 bg-amber-500/10 text-amber-600 dark:text-amber-400"
    case "trade":
      return "border-emerald-500/40 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
    case "ai":
      return "border-sky-500/40 bg-sky-500/10 text-sky-600 dark:text-sky-400"
    case "scanner":
      return "border-violet-500/40 bg-violet-500/10 text-violet-600 dark:text-violet-400"
    case "watchlist":
      return "border-indigo-500/40 bg-indigo-500/10 text-indigo-600 dark:text-indigo-400"
    case "news":
      return "border-border bg-muted/60 text-muted-foreground"
  }
}

function severityRowClass(item: OperatorLogMessage): string {
  if (item.severity === "critical") {
    return "border-l-2 border-l-destructive bg-destructive/5"
  }
  if (item.severity === "error") {
    return "border-l-2 border-l-destructive/80 bg-destructive/5"
  }
  if (item.severity === "warning") {
    return "border-l-2 border-l-amber-500 bg-amber-500/5"
  }
  if (item.important) {
    return "border-l-2 border-l-emerald-500 bg-emerald-500/5"
  }
  return "border-l-2 border-l-border bg-background/40"
}

function severityLabel(sev: OperatorLogSeverity): string {
  switch (sev) {
    case "critical":
      return "критично"
    case "error":
      return "ошибка"
    case "warning":
      return "предупр."
    case "info":
      return "инфо"
  }
}

function formatMskWithSeconds(iso: string): string {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return (
    new Intl.DateTimeFormat("ru-RU", {
      timeZone: "Europe/Moscow",
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    }).format(d) + " МСК"
  )
}

export function OperatorLogFeed({ initialData, autoRefreshSec }: OperatorLogFeedProps) {
  const [data, setData] = useState<OperatorLogsResponse | null>(initialData)
  const [category, setCategory] = useState<CategoryFilter>("all")
  const [severity, setSeverity] = useState<SeverityFilter>("all")
  const [importantOnly, setImportantOnly] = useState(false)
  const [search, setSearch] = useState("")
  const [newestFirst, setNewestFirst] = useState(true)
  const [paused, setPaused] = useState(false)
  const [loading, setLoading] = useState(false)
  const [fetchError, setFetchError] = useState<string | null>(null)
  const scrollRef = useRef<HTMLDivElement | null>(null)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const res = await fetch("/diflector/tradeai/proxy/operator/logs?limit=150", {
        cache: "no-store",
        signal: AbortSignal.timeout(10_000),
      })
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`)
      }
      const next = (await res.json()) as OperatorLogsResponse
      setData(next)
      setFetchError(null)
    } catch {
      setFetchError("Не удалось обновить ленту логов оператора.")
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (paused) return
    const timer = window.setInterval(refresh, Math.max(5, autoRefreshSec) * 1000)
    return () => window.clearInterval(timer)
  }, [autoRefreshSec, paused, refresh])

  const filteredItems = useMemo(() => {
    const items = data?.items ?? []
    const needle = search.trim().toLowerCase()
    const matched = items.filter((item) => {
      if (category !== "all" && item.category !== category) return false
      if (severity !== "all" && item.severity !== severity) return false
      if (importantOnly && !item.important) return false
      if (needle) {
        const hit =
          item.title.toLowerCase().includes(needle) ||
          item.message.toLowerCase().includes(needle) ||
          item.source.toLowerCase().includes(needle) ||
          (item.symbol?.toLowerCase().includes(needle) ?? false) ||
          item.tags.some((t) => t.toLowerCase().includes(needle))
        if (!hit) return false
      }
      return true
    })
    return newestFirst ? matched : [...matched].reverse()
  }, [data, category, severity, importantOnly, search, newestFirst])

  const hasActiveFilters =
    category !== "all" || severity !== "all" || importantOnly || search.trim().length > 0

  const resetFilters = () => {
    setCategory("all")
    setSeverity("all")
    setImportantOnly(false)
    setSearch("")
  }

  return (
    <section className="border bg-card">
      {/* Шапка окна логов */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b bg-muted/30 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <Terminal className="size-4 text-muted-foreground" />
          <h2 className="text-base font-semibold">Лента событий и логов оператора</h2>
          <span className="border bg-background px-2 py-0.5 font-mono text-[11px] tabular-nums text-muted-foreground">
            {filteredItems.length} / {data?.total_available ?? 0}
          </span>
          {(data?.important_count ?? 0) > 0 && (
            <span className="inline-flex items-center gap-1 border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums text-amber-600 dark:text-amber-400">
              <BellRing className="size-3" />
              Важных: {data?.important_count ?? 0}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setNewestFirst((prev) => !prev)}
            className="inline-flex w-[142px] items-center justify-center gap-1.5 border bg-background px-2.5 py-1 text-xs font-medium transition-colors hover:bg-muted"
            title="Переключить порядок сообщений"
          >
            <ArrowDownUp className="size-3.5 shrink-0" />
            <span>{newestFirst ? "Сначала новые" : "Сначала старые"}</span>
          </button>

          <button
            type="button"
            onClick={() => setPaused((prev) => !prev)}
            className={`inline-flex w-[108px] items-center justify-center gap-1.5 border px-2.5 py-1 text-xs font-medium transition-colors ${
              paused
                ? "border-amber-500/40 bg-amber-500/10 text-amber-600 dark:text-amber-400"
                : "bg-background hover:bg-muted"
            }`}
            title="Включить или поставить на паузу автообновление"
          >
            {paused ? <Play className="size-3.5 shrink-0" /> : <Pause className="size-3.5 shrink-0" />}
            <span className="tabular-nums">{paused ? "Пауза" : `Авто ${autoRefreshSec}с`}</span>
          </button>

          <button
            type="button"
            onClick={refresh}
            disabled={loading}
            className="inline-flex w-[104px] items-center justify-center gap-1.5 border bg-background px-2.5 py-1 text-xs font-medium transition-colors hover:bg-muted disabled:opacity-60"
          >
            <RefreshCw className={`size-3.5 shrink-0 ${loading ? "animate-spin" : ""}`} />
            <span>{loading ? "Загрузка" : "Обновить"}</span>
          </button>
        </div>
      </div>

      {/* Панель фильтров */}
      <div className="flex flex-col gap-2.5 border-b bg-muted/15 px-4 py-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {CATEGORY_OPTIONS.map((opt) => {
            const count =
              opt.key === "all"
                ? data?.total_available ?? 0
                : data?.counts_by_category?.[opt.key] ?? 0
            const active = category === opt.key
            return (
              <button
                key={opt.key}
                type="button"
                onClick={() => setCategory(opt.key)}
                className={`inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs font-medium transition-colors ${
                  active
                    ? "border-foreground bg-foreground text-background"
                    : "bg-background text-foreground hover:bg-muted"
                }`}
              >
                <span>{opt.label}</span>
                <span
                  className={`font-mono text-[10px] tabular-nums ${
                    active ? "text-background/80" : "text-muted-foreground"
                  }`}
                >
                  {count}
                </span>
              </button>
            )
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setImportantOnly((prev) => !prev)}
            className={`inline-flex w-[148px] items-center justify-center gap-1.5 border px-2.5 py-1 text-xs font-medium transition-colors ${
              importantOnly
                ? "border-amber-500 bg-amber-500/15 text-amber-600 dark:text-amber-400"
                : "bg-background text-foreground hover:bg-muted"
            }`}
          >
            <Star className={`size-3.5 shrink-0 ${importantOnly ? "fill-current" : ""}`} />
            <span>Только важное</span>
          </button>

          <div className="w-[152px]">
            <NativeSelect
              aria-label="Фильтр по уровню важности"
              value={severity}
              onChange={(e) => setSeverity(e.target.value as SeverityFilter)}
              className="h-7 w-full text-xs"
            >
              <option value="all">Все уровни</option>
              <option value="critical">Критично</option>
              <option value="error">Ошибки</option>
              <option value="warning">Предупреждения</option>
              <option value="info">Инфо</option>
            </NativeSelect>
          </div>

          <div className="relative min-w-[200px] flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Поиск по паре, событию, тексту (BTC/USDT, Kill Switch...)"
              className="h-7 w-full border bg-background pr-7 pl-8 text-xs outline-none focus:border-foreground"
            />
            {search && (
              <button
                type="button"
                onClick={() => setSearch("")}
                aria-label="Очистить поиск"
                className="absolute top-1/2 right-2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
              >
                <X className="size-3.5" />
              </button>
            )}
          </div>

          {hasActiveFilters && (
            <button
              type="button"
              onClick={resetFilters}
              className="inline-flex w-[96px] items-center justify-center gap-1 border bg-background px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            >
              <X className="size-3 shrink-0" />
              <span>Сбросить</span>
            </button>
          )}
        </div>
      </div>

      {/* Ошибка обновления */}
      {fetchError && (
        <div className="flex items-center gap-2 border-b border-destructive/30 bg-destructive/10 px-4 py-2 text-xs text-destructive">
          <AlertTriangle className="size-3.5 shrink-0" />
          <span>{fetchError}</span>
        </div>
      )}

      {/* Прокручиваемое окно сообщений */}
      <div
        ref={scrollRef}
        className="h-[440px] divide-y overflow-y-auto overscroll-contain bg-background/50"
      >
        {filteredItems.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center gap-2 px-4 text-center text-xs text-muted-foreground">
            <Terminal className="size-5 opacity-50" />
            <p>
              {hasActiveFilters
                ? "По выбранным фильтрам сообщений не найдено."
                : "Событий и логов пока нет."}
            </p>
            {hasActiveFilters && (
              <button
                type="button"
                onClick={resetFilters}
                className="border bg-background px-3 py-1 text-xs text-foreground hover:bg-muted"
              >
                Сбросить фильтры
              </button>
            )}
          </div>
        ) : (
          filteredItems.map((item) => (
            <article
              key={item.id}
              className={`px-4 py-3 transition-colors hover:bg-muted/30 ${severityRowClass(item)}`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={`border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${categoryBadgeClass(item.category)}`}
                  >
                    {categoryLabel(item.category)}
                  </span>

                  {item.important && (
                    <span className="inline-flex items-center gap-1 border border-amber-500/50 bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-600 dark:text-amber-400">
                      <Star className="size-2.5 fill-current" />
                      ВАЖНО
                    </span>
                  )}

                  {item.severity !== "info" && (
                    <span
                      className={`border px-1.5 py-0.5 font-mono text-[10px] uppercase ${
                        item.severity === "critical" || item.severity === "error"
                          ? "border-destructive/40 bg-destructive/10 text-destructive"
                          : "border-amber-500/40 bg-amber-500/10 text-amber-600 dark:text-amber-400"
                      }`}
                    >
                      {severityLabel(item.severity)}
                    </span>
                  )}

                  {item.symbol && (
                    <span className="border bg-muted px-1.5 py-0.5 font-mono text-[10px] font-semibold">
                      {item.symbol}
                    </span>
                  )}

                  <span className="font-mono text-muted-foreground">{item.source}</span>
                </div>

                <time className="font-mono tabular-nums text-muted-foreground">
                  {formatMskWithSeconds(item.timestamp)}
                </time>
              </div>

              <div className="mt-1.5 text-xs font-semibold leading-snug text-foreground">
                {item.title}
              </div>

              {item.message && (
                <p className="mt-1 break-words text-xs leading-relaxed text-muted-foreground">
                  {item.message}
                </p>
              )}

              {item.tags.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1">
                  {item.tags.map((tag, idx) => (
                    <span
                      key={`${item.id}-tag-${idx}`}
                      className="border bg-muted/40 px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground"
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              )}
            </article>
          ))
        )}
      </div>

      {/* Подвал */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t bg-muted/20 px-4 py-2 font-mono text-[11px] text-muted-foreground">
        <span>Только для оператора · read-only журнал (риски, входы, сделки, AI, сканер, новости)</span>
        <span>Обновлено: {formatMskDateTime(data?.updated_at)}</span>
      </div>
    </section>
  )
}
