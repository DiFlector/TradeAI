"use client"

import { useState, type FormEvent } from "react"
import { useRouter } from "next/navigation"
import { Lock, LogIn, LogOut, Save, SlidersHorizontal } from "lucide-react"

import { Button } from "@/components/ui/button"
import type { AuthStatusResponse, RuntimeSettings } from "@/lib/api"

const BASE_PATH = "/diflector/tradeai"

interface OperatorAuthBarProps {
  auth: AuthStatusResponse
  onLoginToggle?: () => void
}

export function OperatorAuthBar({ auth }: OperatorAuthBarProps) {
  const router = useRouter()
  const [showForm, setShowForm] = useState(false)
  const [username, setUsername] = useState("diflector")
  const [password, setPassword] = useState("")
  const [rememberMe, setRememberMe] = useState(true)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleLogin(e: FormEvent) {
    e.preventDefault()
    setLoading(true)
    setError(null)
    try {
      const res = await fetch(`${BASE_PATH}/session/login`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ username, password, remember_me: rememberMe }),
      })
      if (!res.ok) {
        const data = (await res.json().catch(() => ({}))) as { detail?: string }
        setError(data.detail || "Ошибка авторизации")
        return
      }
      setPassword("")
      setShowForm(false)
      router.refresh()
    } catch {
      setError("Нет связи с сервером авторизации")
    } finally {
      setLoading(false)
    }
  }

  async function handleLogout() {
    setLoading(true)
    try {
      await fetch(`${BASE_PATH}/session/logout`, { method: "POST" })
      router.refresh()
    } finally {
      setLoading(false)
    }
  }

  if (auth.authenticated) {
    return (
      <div className="flex items-center gap-2">
        <span className="inline-flex items-center gap-1.5 border border-primary/30 bg-primary/10 px-3 py-1 text-xs font-medium">
          <Lock className="size-3.5" />
          ОПЕРАТОР: {auth.username}
        </span>
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="w-24 justify-center"
          disabled={loading}
          onClick={handleLogout}
        >
          <LogOut className="size-3.5" />
          Выйти
        </Button>
      </div>
    )
  }

  return (
    <div className="relative">
      <div className="flex items-center gap-2">
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="w-24 justify-center"
          onClick={() => setShowForm((v) => !v)}
        >
          <LogIn className="size-3.5" />
          {showForm ? "Скрыть" : "Войти"}
        </Button>
      </div>

      {showForm && (
        <form
          onSubmit={handleLogin}
          className="absolute right-0 z-20 mt-2 w-72 space-y-3 border bg-card p-4 shadow-md"
        >
          <div className="space-y-1">
            <p className="text-xs font-semibold uppercase tracking-wide">
              Вход оператора
            </p>
            <p className="text-xs text-muted-foreground">
              Открывает настройки контура симуляции
            </p>
          </div>

          <div className="space-y-1">
            <label className="block text-xs text-muted-foreground" htmlFor="login-user">
              Логин
            </label>
            <input
              id="login-user"
              type="text"
              required
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full border bg-background px-2.5 py-1.5 text-xs outline-none focus:border-ring"
            />
          </div>

          <div className="space-y-1">
            <label className="block text-xs text-muted-foreground" htmlFor="login-pass">
              Пароль
            </label>
            <input
              id="login-pass"
              type="password"
              required
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full border bg-background px-2.5 py-1.5 text-xs outline-none focus:border-ring"
            />
          </div>

          <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
            <input
              type="checkbox"
              checked={rememberMe}
              onChange={(e) => setRememberMe(e.target.checked)}
              className="size-3.5 accent-primary"
            />
            <span>Запомнить меня на 30 дней</span>
          </label>

          {error && (
            <p className="border border-destructive/40 bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive">
              {error}
            </p>
          )}

          <Button type="submit" size="sm" className="w-full" disabled={loading}>
            {loading ? "Проверка..." : "Авторизоваться"}
          </Button>
        </form>
      )}
    </div>
  )
}

interface OperatorSettingsPanelProps {
  initialSettings: RuntimeSettings
}

export function OperatorSettingsPanel({ initialSettings }: OperatorSettingsPanelProps) {
  const router = useRouter()
  const [killSwitch, setKillSwitch] = useState(initialSettings.kill_switch_active)
  const [entriesEnabled, setEntriesEnabled] = useState(initialSettings.dry_run_entries_enabled)
  const [maxOpenTrades, setMaxOpenTrades] = useState(initialSettings.max_open_trades)
  const [maxDailyLoss, setMaxDailyLoss] = useState(initialSettings.max_daily_loss_pct)
  const [maxDrawdown, setMaxDrawdown] = useState(initialSettings.max_drawdown_pct)
  const [autoRefresh, setAutoRefresh] = useState(initialSettings.auto_refresh_sec)
  const [aiMode, setAiMode] = useState(initialSettings.ai_signal_mode)
  const [saving, setSaving] = useState(false)
  const [feedback, setFeedback] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function handleSave(e: FormEvent) {
    e.preventDefault()
    setSaving(true)
    setFeedback(null)
    setError(null)
    try {
      const res = await fetch(`${BASE_PATH}/session/settings`, {
        method: "PATCH",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          kill_switch_active: killSwitch,
          dry_run_entries_enabled: killSwitch ? false : entriesEnabled,
          max_open_trades: Number(maxOpenTrades),
          max_daily_loss_pct: Number(maxDailyLoss),
          max_drawdown_pct: Number(maxDrawdown),
          auto_refresh_sec: Number(autoRefresh),
          ai_signal_mode: aiMode,
        }),
      })
      if (!res.ok) {
        const data = (await res.json().catch(() => ({}))) as { detail?: string }
        setError(data.detail || "Не удалось сохранить настройки")
        return
      }
      const updated = (await res.json()) as RuntimeSettings
      setKillSwitch(updated.kill_switch_active)
      setEntriesEnabled(updated.dry_run_entries_enabled)
      setAiMode(updated.ai_signal_mode)
      setFeedback("Настройки сохранены и записаны в журнал аудита.")
      router.refresh()
    } catch {
      setError("Ошибка сети при сохранении настроек")
    } finally {
      setSaving(false)
    }
  }

  return (
    <section className="space-y-3 border bg-card p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b pb-3">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="size-4" />
          <h2 className="text-base font-semibold">
            Настройки контура (Симуляция · Спот)
          </h2>
        </div>
        <span className="text-xs text-muted-foreground">
          Обновлено: {initialSettings.updated_by}
        </span>
      </div>

      <form onSubmit={handleSave} className="space-y-4">
        <div className="grid gap-4 md:grid-cols-2">
          <label className="flex cursor-pointer items-center justify-between gap-4 border p-3">
            <div>
              <p className="text-sm font-medium">Аварийный стоп (блокировка входов)</p>
              <p className="text-xs text-muted-foreground">
                Блокирует новые входы; защитные ордера не отменяет
              </p>
            </div>
            <input
              type="checkbox"
              checked={killSwitch}
              onChange={(e) => {
                const checked = e.target.checked
                setKillSwitch(checked)
                if (checked) setEntriesEnabled(false)
              }}
              className="size-4 accent-destructive"
            />
          </label>

          <label className="flex cursor-pointer items-center justify-between gap-4 border p-3">
            <div>
              <p className="text-sm font-medium">Виртуальные входы (симуляция)</p>
              <p className="text-xs text-muted-foreground">
                Разрешение новых симуляционных сделок на закрытых свечах
              </p>
            </div>
            <input
              type="checkbox"
              checked={!killSwitch && entriesEnabled}
              disabled={killSwitch}
              onChange={(e) => setEntriesEnabled(e.target.checked)}
              className="size-4 accent-primary"
            />
          </label>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="space-y-1">
            <label className="block text-xs text-muted-foreground" htmlFor="set-open">
              Макс. открытых позиций (1–20)
            </label>
            <input
              id="set-open"
              type="number"
              min={1}
              max={20}
              step={1}
              value={maxOpenTrades}
              onChange={(e) => setMaxOpenTrades(Number(e.target.value))}
              className="w-full border bg-background px-2.5 py-1.5 font-mono text-xs outline-none focus:border-ring"
            />
          </div>

          <div className="space-y-1">
            <label className="block text-xs text-muted-foreground" htmlFor="set-loss">
              Лимит дневного убытка, % (0.5–20)
            </label>
            <input
              id="set-loss"
              type="number"
              min={0.5}
              max={20}
              step={0.5}
              value={maxDailyLoss}
              onChange={(e) => setMaxDailyLoss(Number(e.target.value))}
              className="w-full border bg-background px-2.5 py-1.5 font-mono text-xs outline-none focus:border-ring"
            />
          </div>

          <div className="space-y-1">
            <label className="block text-xs text-muted-foreground" htmlFor="set-dd">
              Макс. просадка, % (1–50)
            </label>
            <input
              id="set-dd"
              type="number"
              min={1}
              max={50}
              step={0.5}
              value={maxDrawdown}
              onChange={(e) => setMaxDrawdown(Number(e.target.value))}
              className="w-full border bg-background px-2.5 py-1.5 font-mono text-xs outline-none focus:border-ring"
            />
          </div>

          <div className="space-y-1">
            <label className="block text-xs text-muted-foreground" htmlFor="set-refresh">
              Интервал обновления, сек (5–300)
            </label>
            <input
              id="set-refresh"
              type="number"
              min={5}
              max={300}
              step={5}
              value={autoRefresh}
              onChange={(e) => setAutoRefresh(Number(e.target.value))}
              className="w-full border bg-background px-2.5 py-1.5 font-mono text-xs outline-none focus:border-ring"
            />
          </div>
        </div>

        <div className="space-y-1">
          <label className="block text-xs text-muted-foreground" htmlFor="set-ai-mode">Режим AI для виртуальных входов</label>
          <select id="set-ai-mode" value={aiMode} onChange={(e) => setAiMode(e.target.value as RuntimeSettings["ai_signal_mode"])} className="w-full max-w-sm border bg-background px-2.5 py-1.5 text-xs outline-none focus:border-ring">
            <option value="hybrid">Гибрид: Confluence + AI-рукав</option>
            <option value="confluence">Накопительный скоринг (Confluence + AI)</option>
            <option value="veto">AI-фильтр технического сигнала</option>
            <option value="signal">AI-инициатор входа</option>
            <option value="off">Только техническая стратегия</option>
          </select>
          <p className="text-xs text-muted-foreground">Фактический вход возможен только после всех проверок риска.</p>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <p className="text-xs text-muted-foreground">
            Режим симуляции и торговля только на споте заблокированы политикой безопасности.
          </p>
          <Button type="submit" size="sm" className="w-44 justify-center" disabled={saving}>
            <Save className="size-3.5" />
            {saving ? "Сохранение..." : "Сохранить настройки"}
          </Button>
        </div>

        {feedback && (
          <p className="border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-600 dark:text-emerald-400">
            {feedback}
          </p>
        )}
        {error && (
          <p className="border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive">
            {error}
          </p>
        )}
      </form>
    </section>
  )
}
