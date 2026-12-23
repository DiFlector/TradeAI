"use client"

import { useEffect, useState } from "react"
import { ExternalLink } from "lucide-react"
import { NativeSelect } from "@/components/native-select"
import { formatMskDateTime, type NewsItem, type NewsSentimentSummary, type NewsTradeRisk } from "@/lib/api"

interface NewsWorkspaceProps {
  initialNews: NewsItem[]
  summary: NewsSentimentSummary | null
  symbols: string[]
}

const TONE: Record<string, string> = { positive: "позитивная", neutral: "нейтральная", negative: "негативная", uncertain: "не определена" }
const IMPACT: Record<string, string> = { high: "высокая", medium: "средняя", low: "низкая", uncertain: "не определена" }
const CATEGORY: Record<string, string> = { hack: "взлом", regulation: "регулирование", listing: "листинг", investment: "инвестиции", macro: "макроэкономика", technology: "технологии", market: "рынок", other: "другое", uncertain: "не определена" }
const HORIZON: Record<string, string> = { minutes: "минуты", hours: "часы", days: "дни", weeks: "недели", uncertain: "не определён" }
const RELATION: Record<string, string> = { direct: "прямое", indirect: "косвенное", uncertain: "связь не определена" }
const DURATION: Record<number, string> = { 15: "15 мин", 60: "1 ч", 240: "4 ч", 1440: "24 ч" }
const PAGE_SIZE = 60

function toneClass(s: string): string {
  if (s === "positive") return "border-emerald-500/40 text-emerald-500"
  if (s === "negative") return "border-destructive/40 text-destructive"
  return "border-border text-muted-foreground"
}

function NewsCard({ item, risk }: { item: NewsItem; risk: NewsTradeRisk | null }) {
  const analysis = item.advisory_status === "ready" ? item.advisory_payload : null
  const exits = risk?.exit_signals.filter((s) => s.news_id === item.id) ?? []
  const blocked = Object.entries(risk?.blocked ?? {}).filter(([, value]) => value.news_id === item.id)
  const positives = risk?.positive_events.filter((s) => s.news_id === item.id) ?? []
  return (
    <article className="space-y-2 p-4">
      <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
        <span className="border border-border px-1.5 py-0.5">{item.source}</span>
        <span className={`border px-1.5 py-0.5 ${toneClass(item.sentiment)}`} title="Оценка по ключевым словам">
          Слова: {item.sentiment_evidence ? TONE[item.sentiment] : "не определено"}
        </span>
        <span className="border border-border px-1.5 py-0.5 text-muted-foreground" title="Срабатывание списка ключевых слов">
          Признак события: {item.impact_evidence ? IMPACT[item.impact] : "не обнаружен"}
        </span>
        {item.related_symbols.map((sym) => <span key={sym} className="border border-foreground/30 px-1.5 py-0.5">{sym}</span>)}
        <span className="ml-auto text-muted-foreground">{item.publication_time_verified ? formatMskDateTime(item.published_at) : `Поступила ${formatMskDateTime(item.created_at)} · публикация не подтверждена`}</span>
      </div>
      <div className="flex items-start justify-between gap-3">
        <h2 className="text-sm font-medium leading-snug">{item.title}</h2>
        {item.url ? <a href={item.url} target="_blank" rel="noreferrer" className="inline-flex shrink-0 items-center gap-1 border border-border px-2 py-1 text-[11px] text-muted-foreground hover:border-foreground">Источник <ExternalLink className="h-3 w-3" /></a> : null}
      </div>
      {item.summary ? <p className="text-xs leading-relaxed text-muted-foreground">{item.summary}</p> : null}
      {exits.map((s) => <div key={`exit-${s.symbol}`} className="text-xs text-destructive"><p>{s.symbol}: в режимах AI вход блокируется; событие может вызвать выход из виртуальной позиции, если оценка получена после открытия.</p><details className="text-muted-foreground"><summary className="cursor-pointer">Основание Qwen</summary>Цитата: «{s.evidence_quote}»</details></div>)}
      {blocked.filter(([symbol]) => !exits.some((s) => s.symbol === symbol)).map(([symbol, value]) => <div key={`block-${symbol}`} className="text-xs text-destructive"><p>{symbol}: в режимах AI вход блокируется — {value.reason}.</p>{value.evidence_quote ? <details className="text-muted-foreground"><summary className="cursor-pointer">Основание Qwen</summary>Цитата: «{value.evidence_quote}»</details> : null}</div>)}
      {positives.map((s) => <p key={`positive-${s.symbol}`} className="text-xs text-emerald-500">{s.symbol}: в режимах AI позитивное событие Qwen может запустить повторный разбор; вход требует остальных проверок.</p>)}
      {analysis ? (
        <div className="border-l-2 border-foreground/30 pl-3 text-xs">
          <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-muted-foreground">
            <span>Qwen · предположение</span>
            <span>Тон: {TONE[item.advisory_sentiment ?? "uncertain"]}</span>
            <span>Влияние: {IMPACT[item.advisory_impact ?? "uncertain"]}</span>
            <span>Значимость: {analysis.significance === null || item.advisory_impact === "uncertain" ? "не определена" : `${analysis.significance}/10`}</span>
            <span>Тема: {CATEGORY[analysis.category] || analysis.category}</span>
          </div>
          <p className="mt-1 leading-relaxed">{item.advisory_explanation}</p>
          {analysis.assets.map((asset) => !asset.evidence_quote ? (
            <div key={asset.symbol} className="mt-1 text-muted-foreground"><span className="font-mono font-semibold text-foreground">{asset.symbol}</span> · недостаточно подтверждений для оценки влияния</div>
          ) : (
            <div key={asset.symbol} className="mt-1 text-muted-foreground">
              <span className="font-mono font-semibold text-foreground">{asset.symbol}</span>{" · "}
              {RELATION[asset.relation] || asset.relation}, {TONE[asset.direction] || asset.direction}{" · "}
              оценка {asset.strength === null ? "не определена" : `${asset.strength > 0 ? "+" : ""}${asset.strength}/10`}{" · "}
              горизонт: {HORIZON[asset.horizon] || asset.horizon}
              <div>{asset.explanation}</div>
              {asset.mechanism ? <div>Возможный механизм: {asset.mechanism}</div> : null}
              <div>Цитата из источника: «{asset.evidence_quote}»</div>
              {item.observations?.some((o) => o.symbol === asset.symbol) ? (
                <div className="mt-1 font-mono text-[11px]">
                  Цена после разбора:{" "}
                  {item.observations.filter((o) => o.symbol === asset.symbol).map((o) => (
                    <span key={o.horizon_minutes} className="mr-2" title={`Контрольное время: ${formatMskDateTime(o.target_close_at)}`}>
                      {DURATION[o.horizon_minutes]}: {o.change_pct === null ? (o.last_attempt_at ? "нет цены" : "ожидается") : `${o.change_pct >= 0 ? "+" : ""}${o.change_pct.toFixed(2)}%`}
                    </span>
                  ))}
                </div>
              ) : null}
            </div>
          ))}
          <details className="mt-1 text-muted-foreground">
            <summary className="cursor-pointer">Подробнее: тезисы и неопределённость</summary>
            <p className="mt-1">Модель выделила в тексте: {analysis.facts.join("; ") || "не определено"}.</p>
            <p>Предположения: {analysis.assumptions.join("; ") || "не указаны"}.</p>
            <p>Риски: {analysis.risks.join("; ") || "не указаны"}.</p>
            <p>Модель показывает до четырёх активов; список может быть неполным.</p>
            <p>Разбор: {formatMskDateTime(item.advisory_assessed_at)} · {item.advisory_model} · {item.advisory_version}. Тезисы модели нужно сверять с источником.</p>
          </details>
        </div>
      ) : <p className="text-[11px] text-muted-foreground">Qwen: {!item.publication_time_verified ? "время публикации не подтверждено; автоматический разбор не назначен" : item.advisory_status === "error" ? "разбор временно недоступен, будет повторён" : "ожидает разбора"}</p>}
    </article>
  )
}

export function NewsWorkspace({ initialNews, summary: initialSummary, symbols }: NewsWorkspaceProps) {
  const [news, setNews] = useState(initialNews)
  const [summary, setSummary] = useState(initialSummary)
  const [sentiment, setSentiment] = useState("all")
  const [impact, setImpact] = useState("all")
  const [symbol, setSymbol] = useState("all")
  const [page, setPage] = useState(0)
  const [refreshKey, setRefreshKey] = useState(0)
  const [refreshError, setRefreshError] = useState(false)
  const [loading, setLoading] = useState(false)
  const [tradeRisk, setTradeRisk] = useState<NewsTradeRisk | null>(null)

  useEffect(() => {
    let active = true
    let busy = false
    const controller = new AbortController()
    async function refresh() {
      if (busy) return
      busy = true
      setLoading(true)
      const params = new URLSearchParams({ hours: "48", limit: String(PAGE_SIZE), offset: String(page * PAGE_SIZE) })
      if (symbol !== "all") params.set("symbol", symbol)
      if (sentiment !== "all") params.set("sentiment", sentiment)
      if (impact !== "all") params.set("impact", impact)
      try {
        const [newsRes, summaryRes, riskRes] = await Promise.all([
          fetch(`/diflector/tradeai/proxy/news?${params}`, { cache: "no-store", signal: controller.signal }),
          fetch("/diflector/tradeai/proxy/news/sentiment-summary", { cache: "no-store", signal: controller.signal }),
          fetch("/diflector/tradeai/proxy/news/trade-risk", { cache: "no-store", signal: controller.signal }),
        ])
        if (!newsRes.ok || !summaryRes.ok) throw new Error("refresh failed")
        const [items, totals] = await Promise.all([newsRes.json() as Promise<NewsItem[]>, summaryRes.json() as Promise<NewsSentimentSummary>])
        const risk = riskRes.ok ? await riskRes.json() as NewsTradeRisk : null
        if (active) { setNews(items); setSummary(totals); setTradeRisk(risk); setRefreshError(false) }
      } catch {
        if (active) { setTradeRisk(null); setRefreshError(true) }
      } finally {
        busy = false
        if (active) setLoading(false)
      }
    }
    void refresh()
    const timer = window.setInterval(refresh, 30_000)
    return () => { active = false; controller.abort(); window.clearInterval(timer) }
  }, [symbol, sentiment, impact, page, refreshKey])

  const errors = summary?.sources?.filter((s) => s.status !== "ok") ?? []
  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="border border-border bg-card p-4"><div className="text-xs text-muted-foreground">Fear &amp; Greed · Bitcoin</div><div className="mt-1 font-mono text-xl">{summary?.fear_greed_value ?? "—"} / 100</div><div className="text-xs text-muted-foreground">{summary?.fear_greed_label || "Нет данных"}</div></div>
        <div className="border border-border bg-card p-4"><div className="text-xs text-muted-foreground">Публикаций за 24 часа</div><div className="mt-1 font-mono text-xl">{summary?.total_24h ?? "—"}</div><div className="text-xs text-muted-foreground">Последняя добавлена: {formatMskDateTime(summary?.updated_at)}</div></div>
        <div className="border border-border bg-card p-4"><div className="text-xs text-muted-foreground">Оценка по словам за 24 часа</div><div className="mt-1 font-mono text-xl">{summary ? `+${summary.positive_24h} / ${summary.neutral_24h} / −${summary.negative_24h}` : "—"}</div><div className="text-xs text-muted-foreground">Позитив / неясно / негатив</div></div>
        <div className="border border-border bg-card p-4"><div className="text-xs text-muted-foreground">Источники</div><div className="mt-1 text-sm">{summary?.sources?.length ? (errors.length ? `Есть ограничения: ${errors.length}` : "Последние проверки успешны") : "Нет данных о проверках"}</div><details className="mt-1 text-xs text-muted-foreground"><summary className="cursor-pointer">Состояние источников</summary>{summary?.sources?.map((s) => <div key={s.source}>{s.source}: {s.status === "ok" ? `получено ${s.item_count}` : s.status === "partial" ? `получено частично: ${s.item_count}` : `ошибка ${s.error_kind}`} · {formatMskDateTime(s.last_attempt_at)}</div>)}</details></div>
      </div>
      <p className="text-xs text-muted-foreground">{tradeRisk?.state === "ready" ? "В режимах AI Qwen учитывается в dry-run: негативное событие может блокировать вход и вызвать выход; позитивное — запросить дополнительный разбор. При выключенном AI-фильтре эти действия отключены." : `Новостной риск не подтверждён: ${tradeRisk?.reason || "нет свежих данных"}. В режимах AI новые входы блокируются.`} Изменение цены не доказывает влияния новости; комиссии не учтены.</p>
      <details className="text-xs text-muted-foreground"><summary className="cursor-pointer">Проверка направления по фактической цене</summary><p className="mt-1">Первое закрытие полной минутной свечи после разбора служит начальной ценой. Совпадение направления не доказывает причинную связь.</p>{summary?.validation?.length ? summary.validation.map((v) => <span key={v.horizon_minutes} className="mr-4 font-mono">{DURATION[v.horizon_minutes]}: {v.matches} из {v.comparable} совпало</span>) : <p>Пока нет завершённых наблюдений.</p>}</details>
      <div className="flex flex-wrap items-center gap-3 border border-border bg-card p-3 text-xs">
        <NativeSelect value={symbol} onChange={(e) => { setSymbol(e.target.value); setPage(0) }}><option value="all">Все монеты</option>{symbols.map((s) => <option key={s} value={s}>{s}</option>)}</NativeSelect>
        <NativeSelect value={sentiment} onChange={(e) => { setSentiment(e.target.value); setPage(0) }}><option value="all">Любой тон по словам</option><option value="positive">Позитив</option><option value="neutral">Неясно / нейтрально</option><option value="negative">Негатив</option></NativeSelect>
        <NativeSelect value={impact} onChange={(e) => { setImpact(e.target.value); setPage(0) }}><option value="all">Любой признак события</option><option value="high">Высокий</option><option value="medium">Средний</option><option value="low">Не обнаружен</option></NativeSelect>
        <button type="button" className="w-28 border border-border px-2 py-1.5 disabled:opacity-50" disabled={loading} onClick={() => setRefreshKey((n) => n + 1)}>{loading ? "Обновление…" : "Обновить"}</button>
        <span className="ml-auto text-muted-foreground">{refreshError ? "Ошибка обновления · показаны прежние данные" : `За 48 часов · страница ${page + 1}`}</span>
      </div>
      <div className="divide-y divide-border border border-border bg-card">
        {news.length ? news.map((item) => <NewsCard key={item.dedup_hash} item={item} risk={tradeRisk} />) : <div className="p-6 text-center text-xs text-muted-foreground">По выбранным условиям публикаций нет.</div>}
      </div>
      <div className="flex items-center justify-between gap-3 text-xs text-muted-foreground">
        <span>Показано: {news.length} · фильтры применяются ко всей ленте за 48 часов.</span>
        <div className="flex gap-2"><button className="w-24 border border-border px-2 py-1 disabled:opacity-40" disabled={page === 0 || loading} onClick={() => setPage((p) => Math.max(0, p - 1))}>Назад</button><button className="w-24 border border-border px-2 py-1 disabled:opacity-40" disabled={news.length < PAGE_SIZE || loading} onClick={() => setPage((p) => p + 1)}>Дальше</button></div>
      </div>
    </div>
  )
}
