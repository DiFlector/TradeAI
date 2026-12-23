import { NextRequest, NextResponse } from "next/server"

const BACKEND_URL = process.env.BACKEND_INTERNAL_URL || "http://127.0.0.1:8100"
const ALLOWED_PREFIXES = ["scanner/", "news", "ai/"]

function isAllowedPath(joined: string, method: string): boolean {
  if (joined === "risk/admission" || joined === "operator/logs") return method === "GET"
  return ALLOWED_PREFIXES.some((prefix) => joined === prefix || joined.startsWith(prefix))
}

async function forward(req: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params
  const joined = path.join("/")
  if (!isAllowedPath(joined, req.method)) {
    return NextResponse.json({ detail: "Маршрут прокси запрещён." }, { status: 403 })
  }

  const search = req.nextUrl.search || ""
  const targetUrl = `${BACKEND_URL}/api/v1/${joined}${search}`
  const method = req.method
  const init: RequestInit = {
    method,
    headers: {
      "content-type": req.headers.get("content-type") || "application/json",
      cookie: req.headers.get("cookie") || "",
    },
    cache: "no-store",
  }
  if (method !== "GET" && method !== "HEAD") {
    init.body = await req.text()
  }

  const upstream = await fetch(targetUrl, init)
  const text = await upstream.text()
  return new NextResponse(text, {
    status: upstream.status,
    headers: { "content-type": upstream.headers.get("content-type") || "application/json" },
  })
}

export const GET = forward
export const POST = forward
export const PATCH = forward
export const DELETE = forward
