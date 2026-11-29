import { NextResponse } from "next/server"

const BACKEND_URL = process.env.BACKEND_INTERNAL_URL || "http://127.0.0.1:8100"

export async function GET() {
  try {
    const upstream = await fetch(`${BACKEND_URL}/api/v1/portfolio/summary`, {
      cache: "no-store",
    })
    const text = await upstream.text()
    return new NextResponse(text, {
      status: upstream.status,
      headers: { "content-type": "application/json" },
    })
  } catch {
    return NextResponse.json(
      { detail: "Не удалось подключиться к backend для получения сводки портфеля." },
      { status: 502 },
    )
  }
}
