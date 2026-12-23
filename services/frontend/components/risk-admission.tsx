"use client"

import { useEffect, useState } from "react"

import { formatMskDateTime, type RiskAdmission } from "@/lib/api"

interface RiskAdmissionProps {
  initialAdmission: RiskAdmission | null
  autoRefreshSec: number
}

export function RiskAdmissionPanel({ initialAdmission, autoRefreshSec }: RiskAdmissionProps) {
  const [admission, setAdmission] = useState(initialAdmission)
  const [requestFailed, setRequestFailed] = useState(false)

  useEffect(() => {
    let active = true
    async function refresh() {
      try {
        const res = await fetch("/diflector/tradeai/proxy/risk/admission", { cache: "no-store", signal: AbortSignal.timeout(10_000) })
        if (!res.ok) throw new Error("risk admission unavailable")
        const data = (await res.json()) as RiskAdmission
        if (active) {
          setAdmission(data)
          setRequestFailed(false)
        }
      } catch {
        if (active) setRequestFailed(true)
      }
    }
    const timer = window.setInterval(refresh, Math.max(5, autoRefreshSec) * 1000)
    return () => { active = false; window.clearInterval(timer) }
  }, [autoRefreshSec])

  const verified = !requestFailed && admission?.state === "ready" && admission.risk_ready === true
  const title = requestFailed || !admission
    ? "СОСТОЯНИЕ ВХОДОВ НЕИЗВЕСТНО"
    : verified
      ? "РИСК-ДАННЫЕ ГОТОВЫ"
      : admission.state === "blocked"
        ? "ВХОДЫ ЗАБЛОКИРОВАНЫ"
        : "ДОПУСК НЕ ПОДТВЕРЖДЁН"

  return (
    <section className={`border p-4 text-xs ${verified ? "border-emerald-500/40 bg-emerald-500/5" : "border-amber-500/40 bg-amber-500/5"}`}>
      <div className="font-mono font-semibold">{title}</div>
      {requestFailed || !admission ? (
        <p className="mt-1 text-muted-foreground">Проверка допуска недоступна; состояние нельзя считать безопасным.</p>
      ) : (
        <>
          <p className="mt-1 text-muted-foreground">{admission.reasons.join(" ")}</p>
          {verified && <p className="mt-1 text-muted-foreground">Каждый виртуальный вход проверяется отдельно.</p>}
          <p className="mt-1 font-mono text-muted-foreground">
            Разрешение оператора: {admission.operator_entries_enabled === null ? "неизвестно" : admission.operator_entries_enabled ? "вкл" : "выкл"}
            {" · "}AI: {admission.ai_signal_mode ?? "неизвестно"}
            {" · "}Статус получен: {formatMskDateTime(admission.reported_at)}
          </p>
          {admission.context_observed_at && (
            <p className="mt-1 font-mono text-muted-foreground">
              Снимок{admission.context_id != null ? ` #${admission.context_id}` : ""}: {formatMskDateTime(admission.context_observed_at)}
              {admission.context_expires_at ? ` · действителен до ${formatMskDateTime(admission.context_expires_at)}` : ""}
            </p>
          )}
          {admission.last_entry_decision && (
            <p className="mt-1 text-muted-foreground">
              Проверка {admission.last_entry_decision.pair}: {admission.last_entry_decision.allowed ? "пройдена" : "отклонена"}
              {admission.last_entry_decision.reasons.length ? ` — ${admission.last_entry_decision.reasons.join("; ")}` : ""}
              {` · ${formatMskDateTime(admission.last_entry_decision.checked_at)}`}
            </p>
          )}
        </>
      )}
    </section>
  )
}
