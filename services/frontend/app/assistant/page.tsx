import { headers } from "next/headers"

import { AppNav } from "@/components/app-nav"
import { AssistantWorkspace } from "@/components/assistant-workspace"
import { getAIQuota, getAuthStatus } from "@/lib/api"

export const dynamic = "force-dynamic"
export const metadata = { title: "TradeAI - AI-Аналитик" }

export default async function AssistantPage() {
  const cookieHeader = (await headers()).get("cookie") || undefined
  const [quota, auth] = await Promise.all([getAIQuota(), getAuthStatus(cookieHeader)])

  return (
    <div className="flex min-h-dvh flex-col bg-background text-foreground lg:h-dvh">
      <AppNav quotaItems={quota} />
      <main className="mx-auto flex w-full max-w-7xl flex-1 flex-col px-4 py-6 sm:px-6 lg:min-h-0">
        <AssistantWorkspace initialQuota={quota} authenticated={auth.authenticated} />
      </main>
    </div>
  )
}
