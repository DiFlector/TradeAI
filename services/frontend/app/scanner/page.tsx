import { headers } from "next/headers"

import { AppNav } from "@/components/app-nav"
import { ScannerWorkspace } from "@/components/scanner-workspace"
import {
  getAIAnalyses,
  getAIQuota,
  getAIWatchlist,
  getAuthStatus,
  getScannerLatest,
  getRuntimeSettings,
} from "@/lib/api"

export const dynamic = "force-dynamic"
export const metadata = { title: "TradeAI - AI Сканер" }

export default async function ScannerPage() {
  const cookieHeader = (await headers()).get("cookie") || undefined
  const [scanner, analyses, watchlist, quota, auth, settings] = await Promise.all([
    getScannerLatest("4h"),
    getAIAnalyses(30),
    getAIWatchlist(),
    getAIQuota(),
    getAuthStatus(cookieHeader),
    getRuntimeSettings(),
  ])

  return (
    <div className="min-h-screen bg-background text-foreground">
      <AppNav quotaItems={quota} />
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        <ScannerWorkspace
          initialScanner={scanner}
          initialAnalyses={analyses}
          initialWatchlist={watchlist}
          autoRefreshSec={settings?.auto_refresh_sec ?? 15}
          authenticated={auth.authenticated}
        />
      </main>
    </div>
  )
}
