import { AppNav } from "@/components/app-nav"
import { NewsWorkspace } from "@/components/news-workspace"
import { getAIQuota, getNewsList, getNewsSentimentSummary, getSystemStatus } from "@/lib/api"

export const dynamic = "force-dynamic"
export const metadata = { title: "TradeAI - Новости" }

export default async function NewsPage() {
  const [news, summary, quota, system] = await Promise.all([
    getNewsList(60),
    getNewsSentimentSummary(),
    getAIQuota(),
    getSystemStatus(),
  ])

  return (
    <div className="min-h-screen bg-background text-foreground">
      <AppNav quotaItems={quota} />
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        <NewsWorkspace initialNews={news} summary={summary} symbols={system?.pair_whitelist ?? []} />
      </main>
    </div>
  )
}
