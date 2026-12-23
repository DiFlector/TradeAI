"use client"

import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useTheme } from "next-themes"
import {
  CandlestickSeries,
  ColorType,
  HistogramSeries,
  LineStyle,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type UTCTimestamp,
  createChart,
} from "lightweight-charts"
import { Activity, Pause, Play, RefreshCw, TrendingUp, Wallet } from "lucide-react"

import type {
  MarketCandlesResponse,
  MarketPulseItem,
  MarketPulseResponse,
  PortfolioSummary,
} from "@/lib/api"

const BASE_PATH = "/diflector/tradeai"
const TIMEFRAMES = ["15m", "1h", "4h", "1d"] as const
type Timeframe = (typeof TIMEFRAMES)[number]
const TIMEFRAME_LABELS: Record<Timeframe, string> = {
  "15m": "15м",
  "1h": "1ч",
  "4h": "4ч",
  "1d": "1д",
}

interface Props {
  initialPortfolio: PortfolioSummary | null
  pairWhitelist: string[]
  autoRefreshSec?: number
}

function formatUsdt(val: number): string {
  return `${val.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })} USDT`
}

function formatSignedPct(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—"
  return `${val >= 0 ? "+" : ""}${val.toFixed(2)}%`
}

function formatPrice(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—"
  if (val >= 1000) return val.toFixed(2)
  if (val >= 1) return val.toFixed(4)
  return val.toFixed(5)
}

const MSK_TIME_FMT = new Intl.DateTimeFormat("ru-RU", {
  timeZone: "Europe/Moscow",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
})

const MSK_CROSSHAIR_FMT = new Intl.DateTimeFormat("ru-RU", {
  timeZone: "Europe/Moscow",
  day: "2-digit",
  month: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
})

const MSK_TICK_TIME_FMT = new Intl.DateTimeFormat("ru-RU", {
  timeZone: "Europe/Moscow",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
})

const MSK_TICK_DATE_FMT = new Intl.DateTimeFormat("ru-RU", {
  timeZone: "Europe/Moscow",
  day: "2-digit",
  month: "2-digit",
})

function formatTimeMsk(iso: string | null | undefined): string {
  if (!iso) return "—"
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return "—"
  return `${MSK_TIME_FMT.format(d)} МСК`
}

function momentumButtonStyle(score: number): React.CSSProperties | undefined {
  if (score === 0) return undefined
  const level = Math.min(5, Math.abs(score)) / 5
  const bgAlpha = 0.08 + level * 0.24 // от 0.128 до 0.32
  const borderAlpha = 0.28 + level * 0.47 // от 0.374 до 0.75
  if (score > 0) {
    return {
      backgroundColor: `rgba(16, 185, 129, ${bgAlpha.toFixed(3)})`,
      borderColor: `rgba(16, 185, 129, ${borderAlpha.toFixed(3)})`,
    }
  }
  return {
    backgroundColor: `rgba(239, 68, 68, ${bgAlpha.toFixed(3)})`,
    borderColor: `rgba(239, 68, 68, ${borderAlpha.toFixed(3)})`,
  }
}

export function LivePortfolioAndChart({
  initialPortfolio,
  pairWhitelist,
  autoRefreshSec = 15,
}: Props) {
  const { resolvedTheme } = useTheme()
  const [portfolio, setPortfolio] = useState<PortfolioSummary | null>(initialPortfolio)

  const defaultPair = useMemo(() => {
    const openFirst = initialPortfolio?.trades.find((t) => t.is_open)?.pair
    if (openFirst && pairWhitelist.includes(openFirst)) return openFirst
    return pairWhitelist[0] || "BTC/USDT"
  }, [initialPortfolio, pairWhitelist])

  const [selectedPair, setSelectedPair] = useState<string>(defaultPair)
  const [timeframe, setTimeframe] = useState<Timeframe>("4h")
  const [candlesData, setCandlesData] = useState<MarketCandlesResponse | null>(null)
  const [pulseMap, setPulseMap] = useState<Record<string, MarketPulseItem>>({})
  const [chartLoading, setChartLoading] = useState<boolean>(false)
  const [chartError, setChartError] = useState<string | null>(null)
  const [pulseNeedsRetry, setPulseNeedsRetry] = useState<boolean>(false)
  const [autoRefresh, setAutoRefresh] = useState<boolean>(true)
  const [refreshing, setRefreshing] = useState<boolean>(false)

  const chartContainerRef = useRef<HTMLDivElement | null>(null)
  const tooltipRef = useRef<HTMLDivElement | null>(null)
  const chartApiRef = useRef<IChartApi | null>(null)
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null)
  const volumeSeriesRef = useRef<ISeriesApi<"Histogram"> | null>(null)
  const entryLineRef = useRef<IPriceLine | null>(null)
  const lastFittedKeyRef = useRef<string | null>(null)

  const candlesAbortRef = useRef<AbortController | null>(null)
  const candlesReqIdRef = useRef<number>(0)
  const pulseAbortRef = useRef<AbortController | null>(null)
  const pulseReqIdRef = useRef<number>(0)
  const pulseTimeframeRef = useRef<Timeframe>(timeframe)
  const pulsePopulatedRef = useRef<boolean>(false)
  const candlesRetryCountRef = useRef<number>(0)
  const pulseRetryCountRef = useRef<number>(0)

  const hasChartDataForCurrent =
    candlesData !== null &&
    candlesData.pair === selectedPair &&
    candlesData.timeframe === timeframe &&
    candlesData.candles.length > 0

  const activePairs = useMemo(() => {
    const s = new Set<string>()
    for (const t of portfolio?.trades ?? []) {
      if (t.is_open) s.add(t.pair)
    }
    return s
  }, [portfolio])

  const activeTradeForSelected = useMemo(
    () => (portfolio?.trades ?? []).find((t) => t.is_open && t.pair === selectedPair) ?? null,
    [portfolio, selectedPair],
  )

  const loadPortfolio = useCallback(async () => {
    try {
      const res = await fetch(`${BASE_PATH}/portfolio/summary`, { cache: "no-store" })
      if (!res.ok) return
      const data = (await res.json()) as PortfolioSummary
      setPortfolio(data)
    } catch {
      // Сохраняем последнее валидное состояние
    }
  }, [])

  const loadCandles = useCallback(
    async (pair: string, tf: Timeframe, showSpinner: boolean) => {
      candlesAbortRef.current?.abort()
      const controller = new AbortController()
      candlesAbortRef.current = controller
      const reqId = ++candlesReqIdRef.current

      if (showSpinner) {
        setChartLoading(true)
        setChartError(null)
      }
      try {
        const qs = new URLSearchParams({ pair, timeframe: tf, limit: "120" })
        const res = await fetch(`${BASE_PATH}/market/candles?${qs.toString()}`, {
          cache: "no-store",
          signal: controller.signal,
        })
        if (reqId !== candlesReqIdRef.current) return
        if (!res.ok) {
          setChartError("Не удалось загрузить свечи Bybit")
          return
        }
        const data = (await res.json()) as MarketCandlesResponse
        if (reqId !== candlesReqIdRef.current) return
        if (data.candles.length === 0) {
          setChartError("Bybit вернул пустой список свечей")
          return
        }
        candlesRetryCountRef.current = 0
        setCandlesData(data)
        setChartError(null)
      } catch (err) {
        if (
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === "AbortError")
        ) {
          return
        }
        if (reqId === candlesReqIdRef.current) {
          setChartError("Ошибка сети при загрузке графика")
        }
      } finally {
        if (showSpinner && reqId === candlesReqIdRef.current) {
          setChartLoading(false)
        }
      }
    },
    [],
  )

  const loadPulse = useCallback(async (tf: Timeframe) => {
    pulseAbortRef.current?.abort()
    const controller = new AbortController()
    pulseAbortRef.current = controller
    const reqId = ++pulseReqIdRef.current

    try {
      const qs = new URLSearchParams({ timeframe: tf })
      const res = await fetch(`${BASE_PATH}/market/pulse?${qs.toString()}`, {
        cache: "no-store",
        signal: controller.signal,
      })
      if (reqId !== pulseReqIdRef.current) return
      if (!res.ok) {
        if (pulseTimeframeRef.current !== tf || !pulsePopulatedRef.current) {
          setPulseNeedsRetry(true)
        }
        return
      }
      const data = (await res.json()) as MarketPulseResponse
      if (reqId !== pulseReqIdRef.current) return

      const isSameTf = pulseTimeframeRef.current === tf
      pulseTimeframeRef.current = tf
      setPulseMap((prev) => {
        const next: Record<string, MarketPulseItem> = isSameTf ? { ...prev } : {}
        for (const item of data.items) {
          const existing = next[item.pair]
          if (
            isSameTf &&
            existing &&
            existing.change_pct !== null &&
            item.change_pct === null
          ) {
            continue
          }
          next[item.pair] = item
        }
        return next
      })

      const hasAnyPct = data.items.some((it) => it.change_pct !== null)
      if (hasAnyPct) {
        pulsePopulatedRef.current = true
        pulseRetryCountRef.current = 0
        setPulseNeedsRetry(false)
      } else {
        if (!isSameTf) {
          pulsePopulatedRef.current = false
        }
        setPulseNeedsRetry(true)
      }
    } catch (err) {
      if (
        controller.signal.aborted ||
        (err instanceof DOMException && err.name === "AbortError")
      ) {
        return
      }
      if (
        reqId === pulseReqIdRef.current &&
        (pulseTimeframeRef.current !== tf || !pulsePopulatedRef.current)
      ) {
        setPulseNeedsRetry(true)
      }
    }
  }, [])

  const handleManualRefresh = useCallback(async () => {
    setRefreshing(true)
    await Promise.all([
      loadPortfolio(),
      loadCandles(selectedPair, timeframe, false),
      loadPulse(timeframe),
    ])
    setRefreshing(false)
  }, [loadPortfolio, loadCandles, loadPulse, selectedPair, timeframe])

  // Загрузка свечей при смене пары или таймфрейма
  useEffect(() => {
    candlesRetryCountRef.current = 0
    const timer = window.setTimeout(() => {
      void loadCandles(selectedPair, timeframe, true)
    }, 0)
    return () => window.clearTimeout(timer)
  }, [selectedPair, timeframe, loadCandles])

  // Загрузка импульса всех пар при смене таймфрейма
  useEffect(() => {
    pulseRetryCountRef.current = 0
    pulsePopulatedRef.current = false
    const timer = window.setTimeout(() => {
      setPulseNeedsRetry(false)
      void loadPulse(timeframe)
    }, 0)
    return () => window.clearTimeout(timer)
  }, [timeframe, loadPulse])

  // Быстрый авто-ретрай свечей при холодном старте / кратковременном сетевом сбое
  useEffect(() => {
    if (!chartError || hasChartDataForCurrent || chartLoading) return
    if (candlesRetryCountRef.current >= 3) return
    const timer = window.setTimeout(() => {
      candlesRetryCountRef.current += 1
      void loadCandles(selectedPair, timeframe, true)
    }, 3000)
    return () => window.clearTimeout(timer)
  }, [chartError, hasChartDataForCurrent, chartLoading, selectedPair, timeframe, loadCandles])

  // Быстрый авто-ретрай импульса монет, если ответ пришёл пустым или оборвался
  useEffect(() => {
    if (!pulseNeedsRetry || pulseRetryCountRef.current >= 3) return
    const timer = window.setTimeout(() => {
      pulseRetryCountRef.current += 1
      setPulseNeedsRetry(false)
      void loadPulse(timeframe)
    }, 3000)
    return () => window.clearTimeout(timer)
  }, [pulseNeedsRetry, timeframe, loadPulse])

  // Отмена активных запросов при размонтировании компонента
  useEffect(() => {
    return () => {
      candlesAbortRef.current?.abort()
      pulseAbortRef.current?.abort()
    }
  }, [])

  // Периодическое автообновление в реальном времени
  useEffect(() => {
    if (!autoRefresh) return
    const ms = Math.max(5, autoRefreshSec) * 1000
    const timer = window.setInterval(() => {
      void loadPortfolio()
      void loadCandles(selectedPair, timeframe, false)
      void loadPulse(timeframe)
    }, ms)
    return () => window.clearInterval(timer)
  }, [autoRefresh, autoRefreshSec, loadPortfolio, loadCandles, loadPulse, selectedPair, timeframe])

  // Инициализация и пересоздание Canvas-графика при смене темы
  useEffect(() => {
    const container = chartContainerRef.current
    if (!container) return

    const isDark = resolvedTheme !== "light"
    const chart = createChart(container, {
      width: container.clientWidth,
      height: 360,
      layout: {
        background: { type: ColorType.Solid, color: isDark ? "#0a0a0a" : "#ffffff" },
        textColor: isDark ? "#a1a1aa" : "#52525b",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: isDark ? "#1f1f23" : "#e4e4e7" },
        horzLines: { color: isDark ? "#1f1f23" : "#e4e4e7" },
      },
      crosshair: {
        vertLine: { color: isDark ? "#52525b" : "#a1a1aa", style: LineStyle.Dashed },
        horzLine: { color: isDark ? "#52525b" : "#a1a1aa", style: LineStyle.Dashed },
      },
      rightPriceScale: {
        borderColor: isDark ? "#27272a" : "#d4d4d8",
      },
      localization: {
        locale: "ru-RU",
        timeFormatter: (t: number) => `${MSK_CROSSHAIR_FMT.format(new Date(t * 1000))} МСК`,
      },
      timeScale: {
        borderColor: isDark ? "#27272a" : "#d4d4d8",
        timeVisible: true,
        secondsVisible: false,
        tickMarkFormatter: (t: number) => {
          const d = new Date(t * 1000)
          const hm = MSK_TICK_TIME_FMT.format(d)
          return hm === "00:00" ? MSK_TICK_DATE_FMT.format(d) : hm
        },
      },
    })

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#10b981",
      downColor: "#ef4444",
      borderUpColor: "#10b981",
      borderDownColor: "#ef4444",
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    })

    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "",
    })
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.82, bottom: 0 },
    })

    chartApiRef.current = chart
    candleSeriesRef.current = candleSeries
    volumeSeriesRef.current = volumeSeries
    entryLineRef.current = null

    const handleCrosshairMove = (param: {
      point?: { x: number; y: number }
      time?: unknown
      seriesData: Map<unknown, unknown>
    }) => {
      const tip = tooltipRef.current
      if (!tip) return
      const pt = param.point
      if (
        !pt ||
        param.time === undefined ||
        pt.x < 0 ||
        pt.y < 0 ||
        pt.x > container.clientWidth ||
        pt.y > container.clientHeight
      ) {
        tip.style.display = "none"
        return
      }

      const cursorPrice = candleSeries.coordinateToPrice(pt.y)
      const bar = param.seriesData.get(candleSeries) as
        | { open?: number; high?: number; low?: number; close?: number }
        | undefined

      const displayPrice =
        cursorPrice !== null && Number.isFinite(cursorPrice)
          ? Number(cursorPrice)
          : bar?.close ?? null

      if (displayPrice === null) {
        tip.style.display = "none"
        return
      }

      const tsSec = typeof param.time === "number" ? param.time : null
      const timeText = tsSec ? `${MSK_CROSSHAIR_FMT.format(new Date(tsSec * 1000))} МСК` : ""
      const barRet =
        bar?.open && bar?.close
          ? ((bar.close - bar.open) / bar.open) * 100
          : null
      const retColor =
        barRet === null
          ? ""
          : barRet >= 0
            ? "color: #10b981;"
            : "color: #ef4444;"

      tip.innerHTML =
        `<div style="font-weight:600;font-size:12px;line-height:1.2;">${formatPrice(displayPrice)} USDT</div>` +
        (timeText
          ? `<div style="font-size:10px;opacity:0.75;margin-top:2px;">${timeText}</div>`
          : "") +
        (bar?.open !== undefined && bar?.close !== undefined
          ? `<div style="font-size:10px;opacity:0.85;margin-top:3px;border-top:1px solid currentColor;padding-top:3px;border-color:rgba(128,128,128,0.25);">` +
            `Откр ${formatPrice(bar.open)} · Закр ${formatPrice(bar.close)}` +
            (barRet !== null
              ? ` <span style="${retColor}">(${barRet >= 0 ? "+" : ""}${barRet.toFixed(2)}%)</span>`
              : "") +
            `</div>`
          : "")

      tip.style.display = "block"
      const tipW = tip.offsetWidth || 170
      const tipH = tip.offsetHeight || 56
      const margin = 14
      let left = pt.x + margin
      let top = pt.y - tipH - 10
      if (left + tipW > container.clientWidth - 8) {
        left = Math.max(8, pt.x - tipW - margin)
      }
      if (top < 8) {
        top = Math.min(container.clientHeight - tipH - 8, pt.y + margin)
      }
      tip.style.left = `${Math.round(left)}px`
      tip.style.top = `${Math.round(top)}px`
    }

    chart.subscribeCrosshairMove(handleCrosshairMove)

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          chart.applyOptions({ width: Math.floor(entry.contentRect.width) })
        }
      }
    })
    ro.observe(container)

    return () => {
      chart.unsubscribeCrosshairMove(handleCrosshairMove)
      ro.disconnect()
      chart.remove()
      chartApiRef.current = null
      candleSeriesRef.current = null
      volumeSeriesRef.current = null
      entryLineRef.current = null
      lastFittedKeyRef.current = null
    }
  }, [resolvedTheme])

  // Обновление данных свечей и линии входа активной сделки (без сброса зума пользователя)
  useEffect(() => {
    const candleSeries = candleSeriesRef.current
    const volumeSeries = volumeSeriesRef.current
    const chart = chartApiRef.current
    if (!candleSeries || !volumeSeries || !chart || !candlesData || !candlesData.candles.length) {
      return
    }

    const viewKey = `${candlesData.pair}:${candlesData.timeframe}`
    const isSameView = lastFittedKeyRef.current === viewKey
    const savedRange = isSameView ? chart.timeScale().getVisibleLogicalRange() : null

    const cData = candlesData.candles.map((c) => ({
      time: c.time as UTCTimestamp,
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
    }))
    const vData = candlesData.candles.map((c) => ({
      time: c.time as UTCTimestamp,
      value: c.volume,
      color: c.close >= c.open ? "rgba(16, 185, 129, 0.25)" : "rgba(239, 68, 68, 0.25)",
    }))

    candleSeries.setData(cData)
    volumeSeries.setData(vData)

    if (entryLineRef.current) {
      candleSeries.removePriceLine(entryLineRef.current)
      entryLineRef.current = null
    }
    if (activeTradeForSelected) {
      entryLineRef.current = candleSeries.createPriceLine({
        price: activeTradeForSelected.open_rate,
        color: "#f59e0b",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: `Вход #${activeTradeForSelected.id}`,
      })
    }

    if (isSameView && savedRange) {
      chart.timeScale().setVisibleLogicalRange(savedRange)
    } else {
      chart.timeScale().fitContent()
      lastFittedKeyRef.current = viewKey
    }
  }, [candlesData, activeTradeForSelected, resolvedTheme])

  const totalBal = portfolio?.total_balance ?? 1000
  const freeBal = portfolio?.free_balance ?? 1000
  const inTradesBal = portfolio?.in_trades_balance ?? 0
  const freeSharePct = totalBal > 0 ? Math.min(100, Math.max(0, (freeBal / totalBal) * 100)) : 100
  const inTradesSharePct = Math.max(0, 100 - freeSharePct)
  const profitPct = portfolio?.total_profit_pct ?? 0
  const profitAbs = portfolio?.total_profit_abs ?? 0
  const profitPositive = profitAbs >= 0

  return (
    <div className="space-y-6">
      {/* Секция 1: Единый баланс и виртуальные сделки (сразу под микросервисами) */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Wallet className="size-4 text-muted-foreground" />
            <h2 className="text-base font-semibold">
              Виртуальные сделки и баланс (Симуляция · Спот)
            </h2>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span className="font-mono text-muted-foreground tabular-nums">
              Обновлено: {formatTimeMsk(portfolio?.updated_at)}
            </span>
            <button
              type="button"
              onClick={() => setAutoRefresh((v) => !v)}
              className="inline-flex w-24 items-center justify-center gap-1.5 border bg-card px-2.5 py-1 text-xs font-medium hover:bg-muted"
            >
              {autoRefresh ? (
                <>
                  <Pause className="size-3" />
                  Пауза
                </>
              ) : (
                <>
                  <Play className="size-3" />
                  Авто
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => void handleManualRefresh()}
              disabled={refreshing}
              className="inline-flex w-24 items-center justify-center gap-1.5 border bg-card px-2.5 py-1 text-xs font-medium hover:bg-muted disabled:opacity-50"
            >
              <RefreshCw className={`size-3 ${refreshing ? "animate-spin" : ""}`} />
              {refreshing ? "Загрузка" : "Обновить"}
            </button>
          </div>
        </div>

        {/* Единый блок баланса */}
        <div className="border bg-card p-5">
          <div className="flex flex-wrap items-end justify-between gap-4 border-b pb-4">
            <div>
              <p className="text-xs uppercase tracking-wide text-muted-foreground">
                Единый виртуальный баланс
              </p>
              <p className="mt-1 font-mono text-3xl font-semibold tabular-nums">
                {formatUsdt(totalBal)}
              </p>
              <p className="mt-1 text-xs text-muted-foreground tabular-nums">
                Старт: {formatUsdt(portfolio?.starting_balance ?? 1000)}
              </p>
            </div>
            <div className="text-right">
              <p className="text-xs uppercase tracking-wide text-muted-foreground">
                В выигрыше
              </p>
              <p
                className={`mt-1 font-mono text-2xl font-semibold tabular-nums ${
                  profitPositive
                    ? "text-emerald-600 dark:text-emerald-400"
                    : "text-destructive"
                }`}
              >
                {formatSignedPct(profitPct)}
              </p>
              <p
                className={`mt-0.5 font-mono text-xs tabular-nums ${
                  profitPositive
                    ? "text-emerald-600 dark:text-emerald-400"
                    : "text-destructive"
                }`}
              >
                {profitAbs >= 0 ? "+" : ""}
                {formatUsdt(profitAbs)}
              </p>
            </div>
          </div>

          {/* Полоса распределения: На балансе / В сделках */}
          <div className="mt-4 space-y-1.5">
            <div className="flex h-2 w-full overflow-hidden border bg-muted">
              <div
                className="bg-emerald-500/70 transition-all"
                style={{ width: `${freeSharePct}%` }}
                title={`На балансе: ${formatUsdt(freeBal)}`}
              />
              <div
                className="bg-amber-500/80 transition-all"
                style={{ width: `${inTradesSharePct}%` }}
                title={`В сделках: ${formatUsdt(inTradesBal)}`}
              />
            </div>
            <div className="flex justify-between text-[11px] text-muted-foreground tabular-nums">
              <span>На балансе: {freeSharePct.toFixed(1)}%</span>
              <span>В сделках: {inTradesSharePct.toFixed(1)}%</span>
            </div>
          </div>

          {/* 5 ключевых метрик */}
          <div className="mt-4 grid gap-3 border-t pt-4 sm:grid-cols-2 lg:grid-cols-5">
            <div>
              <p className="text-xs text-muted-foreground">На балансе</p>
              <p className="mt-1 font-mono text-base font-semibold tabular-nums">
                {formatUsdt(freeBal)}
              </p>
            </div>
            <div>
              <p className="text-xs text-muted-foreground">В сделках</p>
              <p className="mt-1 font-mono text-base font-semibold tabular-nums">
                {formatUsdt(inTradesBal)}
              </p>
            </div>
            <div>
              <p className="text-xs text-muted-foreground">Активно сделок</p>
              <p className="mt-1 font-mono text-base font-semibold tabular-nums">
                {portfolio?.active_trades_count ?? 0} / {portfolio?.max_open_trades ?? 10}
              </p>
            </div>
            <div>
              <p className="text-xs text-muted-foreground">Процент попадания</p>
              <p className="mt-1 font-mono text-base font-semibold tabular-nums">
                {portfolio?.win_rate_pct !== null && portfolio?.win_rate_pct !== undefined
                  ? `${portfolio.win_rate_pct.toFixed(1)}%`
                  : "—"}
              </p>
              <p className="text-[11px] text-muted-foreground tabular-nums">
                Закрыто: {portfolio?.closed_trades_count ?? 0} ({portfolio?.winning_trades_count ?? 0}+ /{" "}
                {portfolio?.losing_trades_count ?? 0}−)
              </p>
            </div>
            <div>
              <p className="text-xs text-muted-foreground">В выигрыше (%)</p>
              <p
                className={`mt-1 font-mono text-base font-semibold tabular-nums ${
                  profitPositive
                    ? "text-emerald-600 dark:text-emerald-400"
                    : "text-destructive"
                }`}
              >
                {formatSignedPct(profitPct)}
              </p>
              <p className="text-[11px] text-muted-foreground tabular-nums">
                {profitAbs >= 0 ? "+" : ""}
                {profitAbs.toFixed(2)} USDT
              </p>
            </div>
          </div>
        </div>

        {/* Таблица виртуальных сделок */}
        <div className="overflow-x-auto border bg-card">
          <table className="w-full text-left text-sm">
            <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
              <tr>
                <th className="px-4 py-2.5">ID / Пара</th>
                <th className="px-4 py-2.5">Стратегия</th>
                <th className="px-4 py-2.5">Статус</th>
                <th className="px-4 py-2.5">Сумма</th>
                <th className="px-4 py-2.5">Цена входа</th>
                <th className="px-4 py-2.5">Текущая / Выход</th>
                <th className="px-4 py-2.5">Прибыль</th>
              </tr>
            </thead>
            <tbody className="divide-y">
              {!portfolio || portfolio.trades.length === 0 ? (
                <tr>
                  <td
                    colSpan={7}
                    className="px-4 py-4 text-center text-xs text-muted-foreground"
                  >
                    Виртуальных сделок пока нет
                  </td>
                </tr>
              ) : (
                portfolio.trades.map((tr) => {
                  const pct = tr.is_open
                    ? tr.current_profit_pct
                    : tr.close_profit !== null
                      ? tr.close_profit * 100
                      : null
                  const abs = tr.is_open ? tr.current_profit_abs : tr.close_profit_abs
                  const isPos = (pct ?? 0) >= 0
                  const isSelected = tr.pair === selectedPair

                  return (
                    <tr
                      key={tr.id}
                      onClick={() => setSelectedPair(tr.pair)}
                      className={`cursor-pointer transition-colors hover:bg-muted/50 ${
                        isSelected ? "bg-muted/30" : ""
                      }`}
                      title="Нажмите, чтобы открыть пару на графике"
                    >
                      <td className="px-4 py-2.5 font-mono text-xs font-medium">
                        #{tr.id} {tr.pair}
                      </td>
                      <td className="px-4 py-2.5 text-xs text-muted-foreground">
                        {tr.strategy ?? "—"}
                      </td>
                      <td className="px-4 py-2.5 text-xs">
                        <span
                          className={`inline-block border px-2 py-0.5 font-medium ${
                            tr.is_open
                              ? "border-amber-500/30 bg-amber-500/10 text-amber-600 dark:text-amber-400"
                              : "border-border bg-muted text-muted-foreground"
                          }`}
                        >
                          {tr.is_open ? "ОТКРЫТА" : "ЗАКРЫТА"}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-xs tabular-nums">
                        {tr.stake_amount.toFixed(2)} USDT
                      </td>
                      <td className="px-4 py-2.5 font-mono text-xs tabular-nums">
                        {formatPrice(tr.open_rate)}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-xs tabular-nums">
                        {tr.is_open
                          ? formatPrice(tr.current_rate)
                          : formatPrice(tr.close_rate)}
                      </td>
                      <td
                        className={`px-4 py-2.5 font-mono text-xs font-medium tabular-nums ${
                          pct === null
                            ? "text-muted-foreground"
                            : isPos
                              ? "text-emerald-600 dark:text-emerald-400"
                              : "text-destructive"
                        }`}
                      >
                        {formatSignedPct(pct)}
                        {abs !== null && abs !== undefined
                          ? ` (${abs >= 0 ? "+" : ""}${abs.toFixed(2)})`
                          : ""}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Секция 2: График в реальном времени (Bybit Spot) */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <TrendingUp className="size-4 text-muted-foreground" />
            <h2 className="text-base font-semibold">График в реальном времени (Bybit Спот)</h2>
            {candlesData?.pair === selectedPair &&
              candlesData.last_price !== null &&
              candlesData.last_price !== undefined && (
                <span className="ml-2 font-mono text-sm font-semibold tabular-nums">
                  {selectedPair}: {formatPrice(candlesData.last_price)}
                </span>
              )}
            {candlesData?.pair === selectedPair &&
              candlesData.change_24h_pct !== null &&
              candlesData.change_24h_pct !== undefined && (
                <span
                  className={`font-mono text-xs font-medium tabular-nums ${
                    candlesData.change_24h_pct >= 0
                      ? "text-emerald-600 dark:text-emerald-400"
                      : "text-destructive"
                  }`}
                >
                  {formatSignedPct(candlesData.change_24h_pct)} (24ч)
                </span>
              )}
          </div>

          <div className="flex items-center gap-1">
            {TIMEFRAMES.map((tf) => (
              <button
                key={tf}
                type="button"
                onClick={() => setTimeframe(tf)}
                className={`w-11 border py-1 font-mono text-xs font-medium ${
                  timeframe === tf
                    ? "border-foreground bg-foreground text-background"
                    : "bg-card text-muted-foreground hover:bg-muted hover:text-foreground"
                }`}
              >
                {TIMEFRAME_LABELS[tf]}
              </button>
            ))}
          </div>
        </div>

        {/* Селектор пар whitelist с накопительной цветовой индикацией импульса (точка 0 = серый) */}
        <div className="flex flex-wrap gap-1.5">
          {pairWhitelist.map((pair) => {
            const shortName = pair.replace("/USDT", "")
            const isSel = pair === selectedPair
            const hasOpen = activePairs.has(pair)
            const pulse = pulseMap[pair]
            const score = pulse?.momentum_score ?? 0
            const changePct = pulse?.change_pct ?? null
            const colorStyle = momentumButtonStyle(score)
            const pctClass =
              score > 0
                ? "text-emerald-700 dark:text-emerald-300"
                : score < 0
                  ? "text-red-700 dark:text-red-300"
                  : "text-muted-foreground"

            return (
              <button
                key={pair}
                type="button"
                onClick={() => setSelectedPair(pair)}
                style={colorStyle}
                title={`Импульс за ${pulse?.window_candles ?? 8} свечей (${TIMEFRAME_LABELS[timeframe]}): ${score > 0 ? `+${score}` : score} / ±5`}
                className={`inline-flex w-[92px] flex-col items-center justify-center border px-1.5 py-1.5 font-mono text-xs transition-colors ${
                  score === 0 ? "bg-card hover:bg-muted" : "hover:brightness-105"
                } ${
                  isSel
                    ? "ring-2 ring-foreground font-semibold text-foreground"
                    : "font-medium text-foreground/90"
                }`}
              >
                <span className="inline-flex items-center gap-1">
                  {hasOpen && (
                    <span
                      className="inline-block size-1.5 bg-amber-500"
                      title="Есть активная виртуальная сделка"
                    />
                  )}
                  <span>{shortName}</span>
                </span>
                <span className={`mt-0.5 text-[10px] leading-none tabular-nums ${pctClass}`}>
                  {changePct !== null ? `${changePct >= 0 ? "+" : ""}${changePct.toFixed(2)}%` : "—"}
                </span>
              </button>
            )
          })}
        </div>

        <div className="relative border bg-card">
          <div ref={chartContainerRef} className="h-[360px] w-full" />
          {chartError && !hasChartDataForCurrent && (
            <div className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-3 bg-card/95 px-4 text-center text-xs text-destructive">
              <span>{chartError}</span>
              <button
                type="button"
                onClick={() => void loadCandles(selectedPair, timeframe, true)}
                className="inline-flex w-28 items-center justify-center border bg-card px-2.5 py-1 text-xs font-medium text-foreground hover:bg-muted"
              >
                Повторить
              </button>
            </div>
          )}
          {chartError && hasChartDataForCurrent && (
            <div className="pointer-events-none absolute left-3 top-3 z-10 border border-destructive/40 bg-card/95 px-2.5 py-1 text-[11px] text-destructive">
              {chartError}
            </div>
          )}
          <div
            ref={tooltipRef}
            style={{ display: "none" }}
            className="pointer-events-none absolute z-10 border border-foreground/30 bg-card/95 px-2.5 py-1.5 font-mono text-foreground shadow-sm tabular-nums backdrop-blur-xs"
          />
          {chartLoading && (
            <div className="pointer-events-none absolute right-3 top-3 inline-flex items-center gap-1.5 border bg-card/90 px-2.5 py-1 text-xs text-muted-foreground">
              <Activity className="size-3 animate-pulse" />
              Загрузка…
            </div>
          )}
        </div>
      </section>
    </div>
  )
}
