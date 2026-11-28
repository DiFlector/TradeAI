import { NextResponse } from "next/server"

export async function GET() {
  return NextResponse.json({
    status: "ok",
    service: "frontend",
    read_only_ui: true,
    base_path: "/diflector/tradeai",
  })
}
