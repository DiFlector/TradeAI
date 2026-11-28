import { NextRequest, NextResponse } from "next/server"

const BACKEND_URL = process.env.BACKEND_INTERNAL_URL || "http://127.0.0.1:8100"

export async function POST(req: NextRequest) {
  const body = await req.text()
  const upstream = await fetch(`${BACKEND_URL}/api/v1/auth/login`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body,
    cache: "no-store",
  })

  const text = await upstream.text()
  const res = new NextResponse(text, {
    status: upstream.status,
    headers: { "content-type": "application/json" },
  })
  const setCookie = upstream.headers.get("set-cookie")
  if (setCookie) {
    res.headers.set("set-cookie", setCookie)
  }
  return res
}
