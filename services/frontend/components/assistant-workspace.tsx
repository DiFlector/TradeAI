"use client"

import { NativeSelect } from "@/components/native-select"

import Link from "next/link"
import { useEffect, useMemo, useRef, useState } from "react"
import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"
import { Globe, Plus, Send, X } from "lucide-react"

import {
  formatMskDateTime,
  type AIChatMessageItem,
  type AIChatSessionItem,
  type AIQuotaEntry,
} from "@/lib/api"

interface AssistantWorkspaceProps {
  initialQuota: AIQuotaEntry[]
  authenticated: boolean
}

const SLASH_COMMANDS = [
  { cmd: "/help", desc: "Справка по всем командам (без расхода квоты)" },
  { cmd: "/portfolio", desc: "Сводка портфеля, позиций и ограничений (локально / Qwen 3B)" },
  { cmd: "/scan 5", desc: "Топ-5 пар сканера из текущих 20 (локально / Qwen 3B)" },
  { cmd: "/news", desc: "Fear & Greed и свежие новости (локально / Qwen 3B)" },
  { cmd: "/risk", desc: "Статус риск-контура и Kill Switch (локально)" },
  { cmd: "/limits", desc: "Лимиты RPM/TPM/RPD и резерв автоанализа в МСК (локально)" },
  { cmd: "/analyze BTC/USDT", desc: "Структурированный AI-разбор пары (Gemini)" },
  { cmd: "/web ", desc: "Запрос в Gemini с поиском в интернете" },
  { cmd: "/model local", desc: "Переключить на локальную Qwen 3B (только чат)" },
  { cmd: "/model gemini", desc: "Переключить на Gemini по умолчанию" },
  { cmd: "/clear", desc: "Сбросить контекст диалога" },
]

const MODEL_OPTIONS = [
  { key: "gemini:gemini-3.8-flash", provider: "gemini", model: "gemini-3.8-flash", label: "Gemini 3.8 Flash (по умолчанию)" },
  { key: "gemini:gemini-3.5-flash-lite", provider: "gemini", model: "gemini-3.5-flash-lite", label: "Gemini 3.5 Flash-Lite (быстрая)" },
  { key: "ollama:qwen2.5:3b", provider: "ollama", model: "qwen2.5:3b", label: "Qwen 3B локально" },
]

export function AssistantWorkspace({ initialQuota, authenticated }: AssistantWorkspaceProps) {
  const [quota, setQuota] = useState<AIQuotaEntry[]>(initialQuota)
  const [sessions, setSessions] = useState<AIChatSessionItem[]>([])
  const [activeSessionId, setActiveSessionId] = useState<number | null>(null)
  const [messages, setMessages] = useState<AIChatMessageItem[]>([])
  const activeSessionRef = useRef<number | null>(null)
  const messageCache = useRef<Record<number, AIChatMessageItem[]>>({})
  const pendingSessionRef = useRef<number | null>(null)
  const loadSequence = useRef(0)
  const [pendingSession, setPendingSession] = useState<number | null>(null)
  const [restoredPending, setRestoredPending] = useState<number | null>(null)
  const messagesRef = useRef<HTMLDivElement>(null)
  const [loadingSession, setLoadingSession] = useState(false)
  const [savingModel, setSavingModel] = useState(false)
  const [selectedModelKey, setSelectedModelKey] = useState<string>("gemini:gemini-3.8-flash")
  const [useWebSearch, setUseWebSearch] = useState<boolean>(false)
  const [input, setInput] = useState<string>("")
  const [sending, setSending] = useState<boolean>(false)
  const [deletingId, setDeletingId] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  const selectedModel = useMemo(
    () => MODEL_OPTIONS.find((m) => m.key === selectedModelKey) ?? MODEL_OPTIONS[0],
    [selectedModelKey]
  )

  const activeQuota = useMemo(() => {
    return (
      quota.find((q) => q.policy.provider === selectedModel.provider && q.policy.model === selectedModel.model) ??
      quota.find((q) => q.policy.provider === "gemini") ??
      null
    )
  }, [quota, selectedModel])

  const slashSuggestions = useMemo(() => {
    if (!input.startsWith("/")) return []
    const needle = input.toLowerCase()
    return SLASH_COMMANDS.filter((c) => c.cmd.toLowerCase().startsWith(needle)).slice(0, 6)
  }, [input])

  async function refreshQuota() {
    const res = await fetch("/diflector/tradeai/proxy/ai/quota")
    if (res.ok) {
      const data = (await res.json()) as { items: AIQuotaEntry[] }
      setQuota(data.items || [])
    }
  }

  async function changeModel(key: string) {
    const option = MODEL_OPTIONS.find((item) => item.key === key)
    if (!option || savingModel) return
    const previous = selectedModelKey
    const sid = activeSessionId
    setSelectedModelKey(key)
    setError(null)
    if (sid === null) return
    setSavingModel(true)
    try {
      const res = await fetch(`/diflector/tradeai/proxy/ai/chat/sessions/${sid}/model`, {
        method: "PATCH",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ provider: option.provider, model: option.model }),
      })
      if (!res.ok) throw new Error("save failed")
      const updated = (await res.json()) as AIChatSessionItem
      setSessions((prev) => prev.map((session) => session.id === sid ? updated : session))
    } catch {
      if (activeSessionRef.current === sid) {
        setSelectedModelKey(previous)
        setError("Не удалось сохранить модель диалога.")
      }
    } finally {
      setSavingModel(false)
    }
  }

  async function loadSessionMessages(sid: number) {
    const sequence = ++loadSequence.current
    activeSessionRef.current = sid
    setActiveSessionId(sid)
    setError(null)
    if (pendingSessionRef.current === sid) {
      setLoadingSession(false)
      setMessages(messageCache.current[sid] || [])
      const session = sessions.find((item) => item.id === sid)
      const key = session && `${session.provider}:${session.model}`
      if (key && MODEL_OPTIONS.some((model) => model.key === key)) setSelectedModelKey(key)
      return
    }
    setMessages(messageCache.current[sid] || [])
    setLoadingSession(true)
    try {
    const res = await fetch(`/diflector/tradeai/proxy/ai/chat/sessions/${sid}`)
    if (res.ok) {
      const data = (await res.json()) as { session: AIChatSessionItem; messages: AIChatMessageItem[] }
      if (activeSessionRef.current !== sid || loadSequence.current !== sequence) return
      messageCache.current[sid] = data.messages || []
      setMessages(messageCache.current[sid])
      const mKey = `${data.session.provider}:${data.session.model}`
      if (MODEL_OPTIONS.some((m) => m.key === mKey)) {
        setSelectedModelKey(mKey)
      }
    }
    } finally {
      if (activeSessionRef.current === sid && loadSequence.current === sequence) setLoadingSession(false)
    }
  }

  useEffect(() => {
    const container = messagesRef.current
    if (container) container.scrollTop = container.scrollHeight
  }, [messages])

  useEffect(() => {
    if (activeSessionId !== null) localStorage.setItem("tradeai-active-chat", String(activeSessionId))
  }, [activeSessionId])

  async function handleNewSession(preserveMessages = false): Promise<number | null> {
    const res = await fetch("/diflector/tradeai/proxy/ai/chat/sessions", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        title: "Диалог с ИИ-аналитиком",
        provider: selectedModel.provider,
        model: selectedModel.model,
      }),
    })
    if (!res.ok) return null
    const created = (await res.json()) as AIChatSessionItem
    setSessions((prev) => [created, ...prev])
    activeSessionRef.current = created.id
    setActiveSessionId(created.id)
    if (!preserveMessages) setMessages([])
    return created.id
  }

  async function deleteSession(sid: number) {
    setDeletingId(sid)
    setError(null)
    try {
      const res = await fetch(`/diflector/tradeai/proxy/ai/chat/sessions/${sid}`, { method: "DELETE" })
      if (!res.ok) {
        setError("Не удалось удалить диалог.")
        return
      }
      setSessions((prev) => prev.filter((session) => session.id !== sid))
      if (sid === activeSessionId) {
        localStorage.removeItem("tradeai-active-chat")
        activeSessionRef.current = null
        setActiveSessionId(null)
        setMessages([])
      }
    } catch {
      setError("Сетевая ошибка при удалении диалога.")
    } finally {
      setDeletingId(null)
    }
  }

  useEffect(() => {
    if (!authenticated) return
    ;(async () => {
      const res = await fetch("/diflector/tradeai/proxy/ai/chat/sessions")
      if (!res.ok) return
      const list = (await res.json()) as AIChatSessionItem[]
      setSessions(list)
      if (list.length > 0) {
        const savedId = Number(localStorage.getItem("tradeai-active-chat"))
        await loadSessionMessages(list.find((session) => session.id === savedId)?.id ?? list[0].id)
      }
      const pending = list.find((session) => session.pending)
      if (pending) {
        pendingSessionRef.current = pending.id
        setPendingSession(pending.id)
        setRestoredPending(pending.id)
        setSending(true)
      }
    })()
  }, [authenticated])

  useEffect(() => {
    if (restoredPending === null) return
    let cancelled = false
    let checking = false
    async function checkPending() {
      if (checking) return
      checking = true
      try {
        const sessionsResponse = await fetch("/diflector/tradeai/proxy/ai/chat/sessions")
        const detailResponse = await fetch(`/diflector/tradeai/proxy/ai/chat/sessions/${restoredPending}`)
        if (!sessionsResponse.ok || !detailResponse.ok || cancelled) return
        const list = (await sessionsResponse.json()) as AIChatSessionItem[]
        const detail = (await detailResponse.json()) as { messages: AIChatMessageItem[] }
        if (cancelled) return
        setSessions(list)
        messageCache.current[restoredPending!] = detail.messages || []
        if (activeSessionRef.current === restoredPending) setMessages(detail.messages || [])
        if (!list.find((session) => session.id === restoredPending)?.pending) {
          pendingSessionRef.current = null
          setPendingSession(null)
          setRestoredPending(null)
          setSending(false)
          void refreshQuota().catch(() => undefined)
        }
      } catch {
        // Повторим опрос; сетевой сбой не означает завершение генерации.
      } finally {
        checking = false
      }
    }
    void checkPending()
    const timer = window.setInterval(checkPending, 2500)
    return () => { cancelled = true; window.clearInterval(timer) }
  }, [restoredPending])

  async function handleSend(textOverride?: string) {
    const content = (textOverride ?? input).trim()
    if (!content || sending || loadingSession || savingModel || !authenticated) return
    setSending(true)
    setError(null)
    const temporaryId = -Date.now()
    const pendingMessage: AIChatMessageItem = {
      id: temporaryId, session_id: activeSessionId ?? 0, role: "user", command: null,
      provider: null, model: null, content, used_web_search: false,
      prompt_tokens: 0, completion_tokens: 0, context_summary: {}, created_at: new Date().toISOString(),
    }
    let sid = activeSessionId
    const updatePending = (update: (items: AIChatMessageItem[]) => AIChatMessageItem[]) => {
      if (sid === null) {
        setMessages(update)
        return
      }
      const updated = update(messageCache.current[sid] || [])
      messageCache.current[sid] = updated
      if (activeSessionRef.current === sid) setMessages(updated)
    }
    if (sid !== null) {
      pendingSessionRef.current = sid
      setPendingSession(sid)
    }
    updatePending((prev) => [...prev, pendingMessage])
    if (textOverride === undefined) setInput("")
    const markFailed = () => updatePending((prev) => prev.map((message) => message.id === temporaryId ? { ...message, context_summary: { client_failed: true } } : message))
    try {
      if (sid === null) {
        sid = await handleNewSession(true)
        if (sid !== null) {
          messageCache.current[sid] = [pendingMessage]
          pendingSessionRef.current = sid
          setPendingSession(sid)
        }
      }
      if (sid === null) {
        markFailed()
        setError("Не удалось создать сессию чата.")
        return
      }
      const res = await fetch(`/diflector/tradeai/proxy/ai/chat/sessions/${sid}/messages`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          content,
          provider: selectedModel.provider,
          model: selectedModel.model,
          use_web_search: selectedModel.provider === "gemini" ? useWebSearch : false,
        }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        markFailed()
        if (activeSessionRef.current === sid) setError(data.detail || `HTTP ${res.status}`)
        return
      }
      updatePending((prev) => [...prev.map((message) => message.id === temporaryId ? data.user_message as AIChatMessageItem : message), data.assistant_message as AIChatMessageItem])
      if (/^\/model\s+\S+/i.test(content)) {
        const userMessage = data.user_message as AIChatMessageItem
        if (userMessage.provider && userMessage.model) {
          const provider = userMessage.provider
          const model = userMessage.model
          const key = `${provider}:${model}`
          setSessions((prev) => prev.map((session) => session.id === sid ? { ...session, provider, model } : session))
          if (activeSessionRef.current === sid && MODEL_OPTIONS.some((item) => item.key === key)) setSelectedModelKey(key)
        }
      }
      await refreshQuota().catch(() => undefined)
    } catch {
      markFailed()
      if (sid === null || activeSessionRef.current === sid) setError("Сетевая ошибка при отправке сообщения.")
    } finally {
      setSending(false)
      pendingSessionRef.current = null
      setPendingSession(null)
    }
  }

  if (!authenticated) {
    return (
      <div className="border border-border bg-card p-6 text-sm">
        <h1 className="text-base font-semibold">AI-Аналитик доступен только авторизованному оператору</h1>
        <p className="mt-2 text-xs text-muted-foreground">
          Чтобы не расходовать квоты LLM посторонними запросами, чат и slash-команды защищены авторизацией.
        </p>
        <Link
          href="/"
          className="mt-4 inline-flex border border-foreground bg-foreground px-4 py-1.5 text-xs font-medium text-background"
        >
          Перейти на Обзор и войти
        </Link>
      </div>
    )
  }

  return (
    <div className="flex flex-1 flex-col gap-4 lg:min-h-0">
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border border-border bg-card p-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <NativeSelect
            value={selectedModelKey}
            onChange={(e) => void changeModel(e.target.value)}
            disabled={savingModel || loadingSession || sending}
            aria-label="Выбор модели"
            className="font-mono"
          >
            {MODEL_OPTIONS.map((opt) => (
              <option key={opt.key} value={opt.key}>
                {opt.label}
              </option>
            ))}
          </NativeSelect>

          <button
            type="button"
            disabled={selectedModel.provider !== "gemini"}
            onClick={() => setUseWebSearch((v) => !v)}
            className={`inline-flex w-[178px] items-center justify-center gap-1.5 border px-2.5 py-1.5 font-mono text-[11px] transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
              useWebSearch && selectedModel.provider === "gemini"
                ? "border-emerald-500 bg-emerald-500/15 text-emerald-500"
                : "border-border bg-background text-muted-foreground hover:text-foreground"
            }`}
          >
            <Globe className="h-3.5 w-3.5 shrink-0" />
            <span>{useWebSearch ? "Поиск Google: ВКЛ" : "Поиск Google: ВЫКЛ"}</span>
          </button>
        </div>

        {activeQuota ? (
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
            <span className="border border-border bg-background px-2 py-1">
              Чат: {activeQuota.decision.chat_rpd_remaining}/{activeQuota.decision.chat_rpd_limit} RPD
            </span>
            <span className="border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-amber-500">
              Резерв авто: {activeQuota.decision.auto_rpd_reserved} RPD
            </span>
            <span className="border border-border bg-background px-2 py-1 text-muted-foreground">
              RPM: {activeQuota.usage.rpm_used}/{activeQuota.policy.rpm_limit} · Сброс: {activeQuota.decision.next_reset_msk}
            </span>
          </div>
        ) : null}
      </div>

      <div className="grid gap-4 lg:min-h-0 lg:flex-1 lg:grid-cols-4 lg:grid-rows-[minmax(0,1fr)]">
        <aside className="flex min-h-0 flex-col gap-2 border border-border bg-card p-3">
          <button
            type="button"
            onClick={() => void handleNewSession()}
            disabled={sending || loadingSession || savingModel || deletingId !== null}
            className="inline-flex w-full items-center justify-center gap-1.5 border border-foreground bg-foreground px-3 py-1.5 text-xs font-medium text-background"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>Новый диалог</span>
          </button>
          <div className="max-h-48 min-h-0 space-y-1 overflow-y-auto pt-1 [scrollbar-gutter:stable] lg:max-h-none lg:flex-1">
            {sessions.map((s) => (
              <div
                key={s.id}
                className={`group relative border text-foreground ${s.id === activeSessionId ? "border-foreground bg-muted/50" : "border-border/60 bg-background"}`}
              >
              <button
                type="button"
                disabled={(sending && pendingSession === null) || savingModel || deletingId !== null}
                onClick={() => {
                  void loadSessionMessages(s.id)
                }}
                className="w-full px-2.5 py-2 pr-10 text-left text-xs"
              >
                <div className="truncate font-medium">{s.title}</div>
                <div className="mt-0.5 flex min-w-0 items-center gap-2 font-mono text-[10px] text-muted-foreground">
                  <span className="truncate">{s.provider}/{s.model}</span>
                  {sending && pendingSession === s.id && (
                    <span role="status" className="shrink-0 text-emerald-400">
                      Думает<span aria-hidden="true" className="motion-safe:animate-pulse">…</span>
                    </span>
                  )}
                </div>
              </button>
              <button type="button" aria-label={`Удалить диалог ${s.title}, номер ${s.id}`} title="Удалить диалог"
                disabled={sending || loadingSession || savingModel || deletingId !== null}
                onClick={() => void deleteSession(s.id)}
                className="absolute right-2 top-1/2 flex h-6 w-6 -translate-y-1/2 items-center justify-center border border-border text-muted-foreground opacity-0 transition-opacity hover:border-foreground hover:text-foreground focus:opacity-100 group-hover:opacity-100 group-focus-within:opacity-100 max-lg:opacity-100">
                <X className="h-3.5 w-3.5" />
              </button>
              </div>
            ))}
          </div>
        </aside>

        <section className="flex h-[60dvh] min-h-[320px] min-w-0 flex-col border border-border bg-card lg:col-span-3 lg:h-full lg:min-h-0">
          <div className="flex flex-wrap gap-1.5 border-b border-border bg-muted/30 p-2.5">
            {["/help", "/portfolio", "/scan 5", "/news", "/risk", "/limits"].map((cmd) => (
              <button
                key={cmd}
                type="button"
                disabled={sending || loadingSession || savingModel}
                onClick={() => handleSend(cmd)}
                className="min-w-[84px] border border-border bg-background px-2.5 py-1 font-mono text-[11px] text-muted-foreground hover:border-foreground hover:text-foreground disabled:opacity-50"
              >
                {cmd}
              </button>
            ))}
          </div>

          <div ref={messagesRef} className="min-h-0 flex-1 space-y-3 overflow-y-auto p-4 [scrollbar-gutter:stable]">
            {messages.length === 0 ? (
              <div className="border border-border/70 bg-background p-4 text-xs text-muted-foreground">
                Введите <span className="font-mono text-foreground">/help</span> для списка всех команд или задайте любой вопрос по портфелю, сканеру и рынку. Локальные команды не тратят квоту Gemini.
              </div>
            ) : (
              messages.map((m) => (
                <div
                  key={m.id}
                  className={`border p-3 text-xs ${
                    m.role === "user"
                      ? "ml-8 border-foreground/40 bg-muted/40"
                      : "mr-4 border-border bg-background"
                  }`}
                >
                  <div className="mb-1.5 flex items-center justify-between font-mono text-[10px] text-muted-foreground">
                    <span>
                      {m.role === "user"
                        ? "Оператор"
                        : m.provider && m.model
                        ? `AI-Аналитик (${m.provider}/${m.model})`
                        : "AI-Аналитик (локально · 0 квоты)"}
                    </span>
                    <span>
                      {m.prompt_tokens > 0 ? `${m.prompt_tokens}/${m.completion_tokens} tok · ` : ""}
                      {formatMskDateTime(m.created_at)}
                    </span>
                  </div>
                  {m.role === "user" ? (
                    <div className="whitespace-pre-wrap break-words text-xs leading-relaxed">{m.content}{(m.context_summary.client_failed === true || m.context_summary.turn_status === "failed") && <div className="mt-1 text-destructive">Не удалось получить ответ.</div>}</div>
                  ) : (
                    <div className="break-words text-xs leading-relaxed text-foreground [&_p]:my-2 [&_p:first-child]:mt-0 [&_p:last-child]:mb-0 [&_ul]:my-2 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:my-2 [&_ol]:list-decimal [&_ol]:pl-5 [&_code]:font-mono [&_code]:text-emerald-400 [&_pre]:overflow-x-auto [&_a]:text-emerald-400 [&_a]:underline">
                      <ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml>{m.content.replaceAll("tradeAI", "TradeAI")}</ReactMarkdown>
                    </div>
                  )}
                </div>
              ))
            )}
            {sending && activeSessionId === pendingSession && messages.at(-1)?.role === "user" && messages.at(-1)?.context_summary.client_failed !== true && (
              <div role="status" aria-label="AI-аналитик готовит ответ" className="mr-4 border border-border bg-background p-3 text-xs">
                <div className="mb-2 font-mono text-[10px] text-muted-foreground">AI-Аналитик</div>
                <div className="flex items-center gap-2 text-muted-foreground">
                  <span>Готовлю ответ</span>
                  <span aria-hidden="true" className="flex gap-1">
                    <span className="h-1 w-1 bg-emerald-400 motion-safe:animate-pulse" />
                    <span className="h-1 w-1 bg-emerald-400 motion-safe:animate-pulse [animation-delay:200ms]" />
                    <span className="h-1 w-1 bg-emerald-400 motion-safe:animate-pulse [animation-delay:400ms]" />
                  </span>
                </div>
              </div>
            )}
          </div>

          {error ? (
            <div className="border-t border-destructive/40 bg-destructive/10 px-4 py-2 font-mono text-xs text-destructive">
              {error}
            </div>
          ) : null}

          <div className="relative border-t border-border p-3">
            {slashSuggestions.length > 0 ? (
              <div className="absolute bottom-full left-3 right-3 mb-1 border border-border bg-card shadow-md">
                {slashSuggestions.map((s) => (
                  <button
                    key={s.cmd}
                    type="button"
                    onClick={() => setInput(s.cmd)}
                    className="flex w-full items-center justify-between border-b border-border/50 px-3 py-1.5 text-left text-xs hover:bg-muted/50"
                  >
                    <span className="font-mono font-semibold text-foreground">{s.cmd}</span>
                    <span className="text-[11px] text-muted-foreground">{s.desc}</span>
                  </button>
                ))}
              </div>
            ) : null}

            <form
              onSubmit={(e) => {
                e.preventDefault()
                void handleSend()
              }}
              className="flex gap-2"
            >
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Напишите вопрос или команду (/help, /portfolio, /analyze BTC/USDT)…"
                className="flex-1 border border-border bg-background px-3 py-2 text-xs text-foreground outline-none focus:border-foreground"
              />
              <button
                type="submit"
                disabled={sending || loadingSession || savingModel || !input.trim()}
                className="inline-flex w-[124px] items-center justify-center gap-1.5 border border-foreground bg-foreground px-3 py-2 text-xs font-medium text-background disabled:opacity-50"
              >
                <Send className="h-3.5 w-3.5 shrink-0" />
                <span>{sending && activeSessionId === pendingSession ? "Думаю…" : "Отправить"}</span>
              </button>
            </form>
          </div>
        </section>
      </div>
    </div>
  )
}
