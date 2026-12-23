import Link from "next/link"
import { headers } from "next/headers"
export const metadata = { title: "TradeAI - Обзор" }
import {
  Activity,
  Database,
  FlaskConical,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react"

import { AppNav } from "@/components/app-nav"
import { LivePortfolioAndChart } from "@/components/live-portfolio-and-chart"
import {
  OperatorAuthBar,
  OperatorSettingsPanel,
} from "@/components/operator-controls"
import { OperatorLogFeed } from "@/components/operator-log-feed"
import { PortfolioPositionsTable } from "@/components/portfolio-positions-table"
import { RiskAdmissionPanel } from "@/components/risk-admission"
import {
  getAIQuota,
  getAuthStatus,
  getDataQualityReports,
  getExperiments,
  getNewsSentimentSummary,
  getOperatorLogs,
  getPortfolioSummary,
  getRiskEvents,
  getRiskAdmission,
  getRuntimeSettings,
  getScannerLatest,
  getSystemStatus,
} from "@/lib/api"

export const dynamic = "force-dynamic"

function statusBadgeClass(status: string): string {
  switch (status) {
    case "healthy":
    case "ok":
    case "completed":
    case "passed_research":
      return "border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
    case "offline":
    case "recorded":
    case "needs_more_data":
      return "border-amber-500/30 bg-amber-500/10 text-amber-600 dark:text-amber-400"
    default:
      return "border-destructive/30 bg-destructive/10 text-destructive"
  }
}

function pickMetricNumber(metrics: Record<string, unknown> | undefined, keys: string[]): number | null {
  if (!metrics) return null
  for (const k of keys) {
    const val = metrics[k]
    if (typeof val === "number" && !Number.isNaN(val)) return val
  }
  return null
}

function formatMetricPct(val: number | null): string {
  if (val === null) return "—"
  return `${val >= 0 ? "+" : ""}${val.toFixed(2)}%`
}

function translateEnv(env: string): string {
  switch (env) {
    case "dry_run":
      return "Симуляция"
    case "research":
      return "Исследование"
    case "demo":
      return "Демосчёт"
    default:
      return env
  }
}

function translateStatus(st: string): string {
  switch (st) {
    case "ok":
      return "в норме"
    case "healthy":
      return "работает"
    case "offline":
      return "отключён"
    case "degraded":
      return "сбой"
    case "error":
      return "ошибка"
    case "completed":
      return "завершён"
    case "rejected":
      return "отклонён"
    case "passed_research":
      return "прошёл проверку"
    case "recorded":
      return "записан"
    case "needs_more_data":
      return "мало данных"
    default:
      return st
  }
}

function translateSeverity(sev: string): string {
  switch (sev) {
    case "info":
      return "инфо"
    case "warning":
      return "предупреждение"
    case "error":
      return "ошибка"
    case "critical":
      return "критично"
    default:
      return sev
  }
}

function translateTimeframe(tf: string): string {
  const map: Record<string, string> = {
    "15m": "15м",
    "1h": "1ч",
    "4h": "4ч",
    "1d": "1д",
  }
  return map[tf] ?? tf
}

export default async function HomePage() {
  const reqHeaders = await headers()
  const cookieHeader = reqHeaders.get("cookie") || ""

  const [
    system,
    riskEvents,
    riskAdmission,
    experiments,
    dqReports,
    portfolio,
    auth,
    runtimeSettings,
    scanner,
    newsSummary,
    quotaItems,
    operatorLogs,
  ] = await Promise.all([
    getSystemStatus(),
    getRiskEvents(),
    getRiskAdmission(),
    getExperiments(),
    getDataQualityReports(),
    getPortfolioSummary(),
    getAuthStatus(cookieHeader),
    getRuntimeSettings(),
    getScannerLatest("4h"),
    getNewsSentimentSummary(),
    getAIQuota(),
    getOperatorLogs(cookieHeader, 150),
  ])

  const latestExperiments = experiments.slice(0, 5)
  const top3Scanner = scanner.items.slice(0, 3)
  const primaryGeminiQuota = quotaItems.find((q) => q.policy.provider === "gemini")

  return (
    <div className="min-h-screen bg-background text-foreground">
      <AppNav quotaItems={quotaItems} />
      <main className="mx-auto flex max-w-7xl flex-col gap-6 px-4 py-8 sm:px-6">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b pb-5 lg:flex-nowrap">
        <div className="min-w-0 space-y-1">
          <h1 className="text-2xl font-semibold tracking-tight">
            TradeAI · Панель наблюдаемости
          </h1>
          <p className="text-sm text-muted-foreground">
            Исследовательский AI-трейдер Bybit · время: МСК (UTC+3)
          </p>
        </div>
        <div className="ml-auto flex shrink-0 flex-wrap items-center justify-end gap-2 text-xs font-medium">
          <span className="inline-flex items-center gap-1.5 border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-emerald-600 dark:text-emerald-400">
            <ShieldCheck className="size-3.5" />
            {system?.dry_run ? "СИМУЛЯЦИЯ" : "НЕ ПОДТВЕРЖДЁН"}
          </span>
          <span className="inline-flex items-center border bg-muted px-3 py-1 uppercase">
            {system?.trading_mode === "spot" ? "ТОЛЬКО СПОТ" : system?.trading_mode ?? "ТОЛЬКО СПОТ"}
          </span>
          <OperatorAuthBar auth={auth} />
        </div>
      </header>

      {!system ? (
        <section className="border border-destructive/30 bg-destructive/5 p-5 text-sm">
          Не удалось подключиться к backend API. Проверьте статус контейнеров.
        </section>
      ) : (
        <>
          <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="border bg-card p-4">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>Окружение</span>
                <Activity className="size-4" />
              </div>
              <p className="mt-2 text-xl font-semibold">{translateEnv(system.environment)}</p>
              <p className="mt-1 text-xs text-muted-foreground">
                Статус: {translateStatus(system.status)}
              </p>
            </div>

            <div className="border bg-card p-4">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>Список пар</span>
                <Database className="size-4" />
              </div>
              <p className="mt-2 font-mono text-sm font-semibold leading-snug">
                {system.pair_whitelist.map((p) => p.replace("/USDT", "")).join(", ") || "—"}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                {system.pair_whitelist.length} спотовых пар Bybit
              </p>
            </div>

            <div className="border bg-card p-4">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>Аварийный стоп</span>
                <ShieldAlert className="size-4" />
              </div>
              <p className="mt-2 text-xl font-semibold">
                {system.kill_switch_active === null ? "Неизвестно" : system.kill_switch_active ? "АКТИВЕН" : "Выключен"}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                {runtimeSettings
                  ? `Разрешение оператора: ${runtimeSettings.dry_run_entries_enabled ? "вкл" : "выкл"}`
                  : "Управление ордерами отключено"}
              </p>
            </div>

            <div className="border bg-card p-4">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>Отчёты качества</span>
                <FlaskConical className="size-4" />
              </div>
              <p className="mt-2 font-mono text-xl font-semibold tabular-nums">
                {dqReports.length}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                Проверок свечей в базе
              </p>
            </div>
          </section>

          <section className="grid gap-4 md:grid-cols-3">
            <Link href="/scanner" className="border bg-card p-4 transition-colors hover:border-foreground/50">
              <div className="font-mono text-[11px] uppercase text-muted-foreground">Топ-3 AI Сканера (4ч)</div>
              <div className="mt-2 space-y-1 font-mono text-xs">
                {top3Scanner.length === 0 ? (
                  <div className="text-muted-foreground">Нет данных сканера</div>
                ) : (
                  top3Scanner.map((it) => (
                    <div key={it.symbol} className="flex items-center justify-between">
                      <span className="font-semibold">{it.symbol}</span>
                      <span>
                        {it.score.toFixed(1)}/100 · {it.market_regime}
                      </span>
                    </div>
                  ))
                )}
              </div>
            </Link>

            <Link href="/news" className="border bg-card p-4 transition-colors hover:border-foreground/50">
              <div className="font-mono text-[11px] uppercase text-muted-foreground">Fear &amp; Greed и Новости</div>
              <div className="mt-2 flex items-baseline gap-2 font-mono">
                <span className="text-xl font-semibold">
                  {newsSummary?.fear_greed_value ?? "—"}
                </span>
                <span className="text-xs text-muted-foreground">
                  {newsSummary?.fear_greed_label || "Нет данных"}
                </span>
              </div>
              <p className="mt-1 font-mono text-[11px] text-muted-foreground">
                24ч: +{newsSummary?.positive_24h ?? 0} / {newsSummary?.neutral_24h ?? 0} / -
                {newsSummary?.negative_24h ?? 0} · high: {newsSummary?.high_impact_24h ?? 0}
              </p>
            </Link>

            <Link href="/assistant" className="border bg-card p-4 transition-colors hover:border-foreground/50">
              <div className="font-mono text-[11px] uppercase text-muted-foreground">Квота ИИ (Чат / Резерв авто)</div>
              {primaryGeminiQuota ? (
                <div className="mt-2 space-y-1 font-mono text-xs">
                  <div>
                    Чат:{" "}
                    <span className="font-semibold">
                      {primaryGeminiQuota.decision.chat_rpd_remaining}/{primaryGeminiQuota.decision.chat_rpd_limit}
                    </span>{" "}
                    RPD
                  </div>
                  <div className="text-amber-500">
                    Резерв авто: {primaryGeminiQuota.decision.auto_rpd_reserved} RPD
                  </div>
                  <div className="text-[11px] text-muted-foreground">
                    Сброс: {primaryGeminiQuota.decision.next_reset_msk}
                  </div>
                </div>
              ) : (
                <p className="mt-2 text-xs text-muted-foreground">Нет данных квот</p>
              )}
            </Link>
          </section>

          <RiskAdmissionPanel initialAdmission={riskAdmission} autoRefreshSec={runtimeSettings?.auto_refresh_sec ?? 15} />
          <PortfolioPositionsTable portfolio={portfolio} />

          {auth.authenticated && runtimeSettings && (
            <OperatorSettingsPanel initialSettings={runtimeSettings} />
          )}

          <section className="space-y-3">
            <h2 className="text-base font-semibold">Микросервисы</h2>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {system.services.map((svc) => (
                <div
                  key={svc.service_name}
                  className="flex flex-col justify-between gap-2 border bg-card p-4"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-sm font-medium">
                      {svc.service_name}
                    </span>
                    <span
                      className={`border px-2 py-0.5 text-xs font-medium ${statusBadgeClass(svc.status)}`}
                    >
                      {translateStatus(svc.status)}
                    </span>
                  </div>
                  <p className="text-xs text-muted-foreground">
                    режим: {translateEnv(svc.mode)} · v{svc.version}
                  </p>
                </div>
              ))}
            </div>
          </section>

          {/* Виртуальные сделки, единый баланс и графики в реальном времени — сразу под микросервисами */}
          <LivePortfolioAndChart
            initialPortfolio={portfolio}
            pairWhitelist={system.pair_whitelist}
            autoRefreshSec={runtimeSettings?.auto_refresh_sec ?? 15}
          />

          {auth.authenticated && (
            <OperatorLogFeed
              initialData={operatorLogs}
              autoRefreshSec={runtimeSettings?.auto_refresh_sec ?? 15}
            />
          )}

          <section className="space-y-3">
            <h2 className="text-base font-semibold">Эксперименты и модели</h2>
            <div className="overflow-x-auto border bg-card">
              <table className="w-full text-left text-sm">
                <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
                  <tr>
                    <th className="px-4 py-2.5">Идентификатор</th>
                    <th className="px-4 py-2.5">Стратегия / Модель</th>
                    <th className="px-4 py-2.5">Чист. доходность</th>
                    <th className="px-4 py-2.5">Макс. просадка</th>
                    <th className="px-4 py-2.5">Сделок</th>
                    <th className="px-4 py-2.5">Статус</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {latestExperiments.length === 0 ? (
                    <tr>
                      <td
                        colSpan={6}
                        className="px-4 py-4 text-center text-xs text-muted-foreground"
                      >
                        Экспериментов пока нет
                      </td>
                    </tr>
                  ) : (
                    latestExperiments.map((exp) => {
                      const retPct = pickMetricNumber(exp.metrics, [
                        "dev_return_pct",
                        "net_return_pct",
                        "holdout_est_pnl_pct",
                      ])
                      const ddPct = pickMetricNumber(exp.metrics, [
                        "dev_dd_pct",
                        "dev_max_dd_pct",
                        "max_drawdown_pct",
                      ])
                      const tradesCount = pickMetricNumber(exp.metrics, [
                        "dev_trades",
                        "trades",
                      ])

                      return (
                        <tr key={exp.id}>
                          <td className="px-4 py-2.5 font-mono text-xs">
                            <div>{exp.run_id}</div>
                            <div className="text-muted-foreground">
                              {exp.pair} · {translateTimeframe(exp.timeframe)}
                            </div>
                          </td>
                          <td className="px-4 py-2.5 text-xs">
                            <div className="font-medium">{exp.strategy_name}</div>
                            <div className="text-muted-foreground">
                              {exp.model_name ?? "по правилам"}
                            </div>
                          </td>
                          <td className="px-4 py-2.5 font-mono text-xs tabular-nums">
                            {formatMetricPct(retPct)}
                          </td>
                          <td className="px-4 py-2.5 font-mono text-xs tabular-nums">
                            {ddPct !== null ? `${Math.abs(ddPct).toFixed(2)}%` : "—"}
                          </td>
                          <td className="px-4 py-2.5 font-mono text-xs tabular-nums">
                            {tradesCount !== null ? tradesCount : "—"}
                          </td>
                          <td className="px-4 py-2.5 text-xs">
                            <span
                              className={`border px-2 py-0.5 font-medium ${statusBadgeClass(exp.status)}`}
                            >
                              {translateStatus(exp.status)}
                            </span>
                          </td>
                        </tr>
                      )
                    })
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="space-y-3">
            <h2 className="text-base font-semibold">Качество исторических свечей</h2>
            <div className="overflow-x-auto border bg-card">
              <table className="w-full text-left text-sm">
                <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
                  <tr>
                    <th className="px-4 py-2.5">Пара / ТФ</th>
                    <th className="px-4 py-2.5">Свечей</th>
                    <th className="px-4 py-2.5">Пропуски / Дубл. / Ошибки</th>
                    <th className="px-4 py-2.5">SHA-256</th>
                    <th className="px-4 py-2.5">Статус</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {dqReports.length === 0 ? (
                    <tr>
                      <td
                        colSpan={5}
                        className="px-4 py-4 text-center text-xs text-muted-foreground"
                      >
                        Отчётов качества пока нет
                      </td>
                    </tr>
                  ) : (
                    dqReports.map((r) => (
                      <tr key={r.id}>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          {r.exchange.toUpperCase()} {r.pair} ({translateTimeframe(r.timeframe)})
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs tabular-nums">
                          {r.row_count}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs tabular-nums">
                          {r.missing_candles} / {r.duplicate_candles} / {r.invalid_ohlcv_rows}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs text-muted-foreground">
                          {r.sha256.slice(0, 12)}…
                        </td>
                        <td className="px-4 py-2.5 text-xs">
                          <span
                            className={`border px-2 py-0.5 font-medium ${statusBadgeClass(r.passed ? "ok" : "error")}`}
                          >
                            {r.passed ? "ОК" : "ОШИБКА"}
                          </span>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="space-y-3">
            <h2 className="text-base font-semibold">Журнал риск-контура</h2>
            <div className="overflow-hidden border bg-card">
              <table className="w-full text-left text-sm">
                <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
                  <tr>
                    <th className="px-4 py-2.5">Событие</th>
                    <th className="px-4 py-2.5">Уровень</th>
                    <th className="px-4 py-2.5">Сообщение</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {riskEvents.length === 0 ? (
                    <tr>
                      <td
                        colSpan={3}
                        className="px-4 py-4 text-center text-muted-foreground"
                      >
                        Событий пока нет
                      </td>
                    </tr>
                  ) : (
                    riskEvents.map((ev) => (
                      <tr key={ev.id}>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          {ev.event_type}
                        </td>
                        <td className="px-4 py-2.5 text-xs">{translateSeverity(ev.severity)}</td>
                        <td className="px-4 py-2.5 text-xs">{ev.message}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
      </main>
    </div>
  )
}
