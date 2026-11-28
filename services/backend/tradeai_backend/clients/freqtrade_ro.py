from __future__ import annotations

import httpx

from tradeai_backend.config import settings


async def ping_freqtrade() -> dict[str, object]:
    """Read-only ping внутреннего REST API Freqtrade (только внутри Docker-сети)."""
    url = f"{settings.freqtrade_api_url.rstrip('/')}/api/v1/ping"
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                return {"status": "healthy", "details": resp.json()}
            return {"status": "degraded", "details": {"http_status": resp.status_code}}
    except Exception:
        return {
            "status": "offline",
            "details": {"note": "Контейнер freqtrade не запущен (профиль dry-run)"},
        }
