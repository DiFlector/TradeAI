import { NextRequest, NextResponse } from "next/server"

const BACKEND_URL = process.env.BACKEND_INTERNAL_URL || "http://127.0.0.1:8100"

export async function GET(req: NextRequest) {
  const qs = req.nextUrl.searchParams.toString()
  const url = `${BACKEND_URL}/api/v1/market/pulse${qs ? `?${qs}` : ""}`
  try {
    const upstream = await fetch(url, { cache: "no-store" })
    const text = await upstream.text()
    return new NextResponse(text, {
      status: upstream.status,
      headers: { "content-type": "application/json" },
    })
  } catch {
    return NextResponse.json(
      { detail: "Не удалось подключиться к backend для получения импульса рынков." },
      { status: 502 },
    )
  }
}
