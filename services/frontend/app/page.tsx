import { headers } from "next/headers"
import {
  Activity,
  Database,
  FlaskConical,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react"

import {
  OperatorAuthBar,
  OperatorSettingsPanel,
} from "@/components/operator-controls"
import {
  getAuthStatus,
  getDataQualityReports,
  getExperiments,
  getRiskEvents,
  getRuntimeSettings,
  getSystemStatus,
  getTrades,
} from "@/lib/api"

export const dynamic = "force-dynamic"

function statusBadgeClass(status: string): string {
  switch (status) {
    case "healthy":
    case "ok":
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

function formatMetricPct(val: unknown): string {
  if (typeof val !== "number" || Number.isNaN(val)) return "—"
  return `${val >= 0 ? "+" : ""}${val.toFixed(2)}%`
}

export default async function HomePage() {
  const reqHeaders = await headers()
  const cookieHeader = reqHeaders.get("cookie") || ""

  const [system, riskEvents, experiments, dqReports, trades, auth, runtimeSettings] =
    await Promise.all([
      getSystemStatus(),
      getRiskEvents(),
      getExperiments(),
      getDataQualityReports(),
      getTrades(),
      getAuthStatus(cookieHeader),
      getRuntimeSettings(),
    ])

  return (
    <main className="mx-auto flex min-h-screen max-w-6xl flex-col gap-6 px-6 py-8">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b pb-5 lg:flex-nowrap">
        <div className="min-w-0 space-y-1">
          <h1 className="text-2xl font-semibold tracking-tight">
            tradeAI · Панель наблюдаемости
          </h1>
          <p className="text-sm text-muted-foreground">
            Исследовательский AI-трейдер OKX · только спот ·{" "}
            {auth.authenticated ? "режим оператора" : "режим просмотра"}
          </p>
        </div>
        <div className="ml-auto flex shrink-0 flex-wrap items-center justify-end gap-2 text-xs font-medium">
          <span className="inline-flex items-center gap-1.5 border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-emerald-600 dark:text-emerald-400">
            <ShieldCheck className="size-3.5" />
            {system?.dry_run ? "DRY-RUN" : "НЕ ПОДТВЕРЖДЁН"}
          </span>
          <span className="inline-flex items-center border bg-muted px-3 py-1 uppercase">
            {system?.trading_mode ?? "spot"} ONLY
          </span>
          <OperatorAuthBar auth={auth} />
        </div>
      </header>

      {!system ? (
        <section className="border border-destructive/30 bg-destructive/5 p-5 text-sm">
          Не удалось подключиться к <code>backend</code> API. Проверьте статус контейнеров{" "}
          <code>docker compose ps</code>.
        </section>
      ) : (
        <>
          <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="border bg-card p-4">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>Окружение</span>
                <Activity className="size-4" />
              </div>
              <p className="mt-2 text-xl font-semibold">{system.environment}</p>
              <p className="mt-1 text-xs text-muted-foreground">
                Статус: {system.status}
              </p>
            </div>

            <div className="border bg-card p-4">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>Whitelist пар</span>
                <Database className="size-4" />
              </div>
              <p className="mt-2 font-mono text-xl font-semibold">
                {system.pair_whitelist.join(", ") || "—"}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                Только спотовые пары OKX
              </p>
            </div>

            <div className="border bg-card p-4">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>Kill Switch</span>
                <ShieldAlert className="size-4" />
              </div>
              <p className="mt-2 text-xl font-semibold">
                {system.kill_switch_active ? "АКТИВЕН" : "Выключен"}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                {runtimeSettings
                  ? `Входы dry-run: ${runtimeSettings.dry_run_entries_enabled ? "вкл" : "выкл"}`
                  : "Управление ордерами отключено"}
              </p>
            </div>

            <div className="border bg-card p-4">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>Эксперименты / Отчёты</span>
                <FlaskConical className="size-4" />
              </div>
              <p className="mt-2 text-xl font-semibold">
                {experiments.length} / {dqReports.length}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                Сделок dry-run: {trades.length}
              </p>
            </div>
          </section>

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
                      {svc.status}
                    </span>
                  </div>
                  <p className="text-xs text-muted-foreground">
                    mode: {svc.mode} · v{svc.version}
                  </p>
                </div>
              ))}
            </div>
          </section>

          <section className="space-y-3">
            <h2 className="text-base font-semibold">
              Качество данных OHLCV (Этап 1)
            </h2>
            <div className="overflow-x-auto border bg-card">
              <table className="w-full text-left text-sm">
                <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
                  <tr>
                    <th className="px-4 py-2.5">Пара / TF</th>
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
                          {r.exchange.toUpperCase()} {r.pair} ({r.timeframe})
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          {r.row_count}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          {r.missing_candles} / {r.duplicate_candles} / {r.invalid_ohlcv_rows}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs text-muted-foreground">
                          {r.sha256.slice(0, 12)}…
                        </td>
                        <td className="px-4 py-2.5 text-xs">
                          <span
                            className={`border px-2 py-0.5 font-medium ${statusBadgeClass(r.passed ? "ok" : "error")}`}
                          >
                            {r.passed ? "PASS" : "FAIL"}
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
            <h2 className="text-base font-semibold">
              Эксперименты и модели (Этапы 2–3)
            </h2>
            <div className="overflow-x-auto border bg-card">
              <table className="w-full text-left text-sm">
                <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
                  <tr>
                    <th className="px-4 py-2.5">Run ID / Этап</th>
                    <th className="px-4 py-2.5">Стратегия / Модель</th>
                    <th className="px-4 py-2.5">Чист. доходность</th>
                    <th className="px-4 py-2.5">Max DD</th>
                    <th className="px-4 py-2.5">Сделок</th>
                    <th className="px-4 py-2.5">Статус</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {experiments.length === 0 ? (
                    <tr>
                      <td
                        colSpan={6}
                        className="px-4 py-4 text-center text-xs text-muted-foreground"
                      >
                        Экспериментов пока нет
                      </td>
                    </tr>
                  ) : (
                    experiments.map((exp) => (
                      <tr key={exp.id}>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          <div>{exp.run_id}</div>
                          <div className="text-muted-foreground">{exp.stage}</div>
                        </td>
                        <td className="px-4 py-2.5 text-xs">
                          <div className="font-medium">{exp.strategy_name}</div>
                          <div className="text-muted-foreground">
                            {exp.model_name ?? "rule-based"}
                          </div>
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          {formatMetricPct(exp.metrics?.net_return_pct)}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          {formatMetricPct(exp.metrics?.max_drawdown_pct)}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          {typeof exp.metrics?.trades === "number"
                            ? exp.metrics.trades
                            : "—"}
                        </td>
                        <td className="px-4 py-2.5 text-xs">
                          <span
                            className={`border px-2 py-0.5 font-medium ${statusBadgeClass(exp.status)}`}
                          >
                            {exp.status}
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
            <h2 className="text-base font-semibold">
              Виртуальные сделки Dry-Run (схема freqtrade · RO)
            </h2>
            <div className="overflow-x-auto border bg-card">
              <table className="w-full text-left text-sm">
                <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
                  <tr>
                    <th className="px-4 py-2.5">ID / Пара</th>
                    <th className="px-4 py-2.5">Стратегия</th>
                    <th className="px-4 py-2.5">Статус</th>
                    <th className="px-4 py-2.5">Цена входа</th>
                    <th className="px-4 py-2.5">Прибыль</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {trades.length === 0 ? (
                    <tr>
                      <td
                        colSpan={5}
                        className="px-4 py-4 text-center text-xs text-muted-foreground"
                      >
                        Виртуальных сделок пока нет
                      </td>
                    </tr>
                  ) : (
                    trades.map((tr) => (
                      <tr key={tr.id}>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          #{tr.id} {tr.pair}
                        </td>
                        <td className="px-4 py-2.5 text-xs">
                          {tr.strategy ?? "—"}
                        </td>
                        <td className="px-4 py-2.5 text-xs">
                          {tr.is_open ? "OPEN" : "CLOSED"}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          {tr.open_rate.toFixed(2)}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs">
                          {tr.close_profit !== null
                            ? `${(tr.close_profit * 100).toFixed(2)}%`
                            : "—"}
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
                        <td className="px-4 py-2.5 text-xs">{ev.severity}</td>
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
  )
}
