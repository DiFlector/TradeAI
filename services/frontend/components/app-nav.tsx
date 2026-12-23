"use client"

import Link from "next/link"
import { usePathname } from "next/navigation"
import { Bot, LayoutDashboard, Newspaper, Radar } from "lucide-react"

import type { AIQuotaEntry } from "@/lib/api"

interface AppNavProps {
  quotaItems?: AIQuotaEntry[]
}

const NAV_ITEMS = [
  { href: "/", label: "Обзор", icon: LayoutDashboard },
  { href: "/scanner", label: "AI Сканер", icon: Radar },
  { href: "/news", label: "Новости", icon: Newspaper },
  { href: "/assistant", label: "AI-Аналитик", icon: Bot },
]

export function AppNav({ quotaItems = [] }: AppNavProps) {
  const pathname = usePathname() || "/"
  const primaryGemini = quotaItems.find((q) => q.policy.provider === "gemini")

  return (
    <nav className="border-b border-border bg-card/80 backdrop-blur-sm">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-2 border border-border bg-background px-2.5 py-1 font-mono text-xs font-semibold tracking-wider text-foreground">
            TradeAI
          </span>
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active = href === "/" ? pathname === "/" : pathname.startsWith(href)
            return (
              <Link
                key={href}
                href={href}
                className={
                  active
                    ? "inline-flex min-w-[108px] items-center justify-center gap-1.5 border border-foreground bg-foreground px-3 py-1.5 text-xs font-medium text-background transition-colors"
                    : "inline-flex min-w-[108px] items-center justify-center gap-1.5 border border-border bg-background px-3 py-1.5 text-xs font-medium text-muted-foreground transition-colors hover:border-foreground/50 hover:text-foreground"
                }
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span>{label}</span>
              </Link>
            )
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <span className="border border-emerald-500/40 bg-emerald-500/10 px-2 py-1 text-emerald-500">
            СИМУЛЯЦИЯ · BYBIT SPOT
          </span>
          {primaryGemini ? (
            <Link
              href="/assistant"
              title={`Сброс лимита: ${primaryGemini.decision.next_reset_msk}`}
              className="border border-border bg-background px-2 py-1 text-muted-foreground hover:border-foreground/50 hover:text-foreground"
            >
              Чат: {primaryGemini.decision.chat_rpd_remaining}/{primaryGemini.decision.chat_rpd_limit} · Авто-резерв:{" "}
              {primaryGemini.decision.auto_rpd_reserved}
            </Link>
          ) : null}
        </div>
      </div>
    </nav>
  )
}
