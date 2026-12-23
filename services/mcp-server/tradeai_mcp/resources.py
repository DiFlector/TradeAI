from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from tradeai_mcp.client import TradeAIClient, annotate_msk_timestamps
from tradeai_mcp.tools import _get_full_overview


@dataclass(frozen=True)
class ResourceDefinition:
    uri: str
    name: str
    description: str
    mime_type: str
    loader: Callable[[TradeAIClient], Any]

    def to_mcp_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mimeType": self.mime_type,
        }


def build_resource_registry() -> dict[str, ResourceDefinition]:
    resources = [
        ResourceDefinition(
            uri="tradeai://overview",
            name="TradeAI Full Overview",
            description="Полная агрегированная сводка TradeAI (здоровье, сервисы, риски, портфель, новости, квоты, топ-5 сканера) в МСК.",
            mime_type="application/json",
            loader=lambda c: _get_full_overview(c, {"timeframe": "4h", "trades_limit": 15}),
        ),
        ResourceDefinition(
            uri="tradeai://portfolio",
            name="TradeAI Dry-Run Portfolio",
            description="Текущая сводка виртуального dry-run портфеля и активных сделок.",
            mime_type="application/json",
            loader=lambda c: c.get("/api/v1/portfolio/summary", params={"limit": 30}),
        ),
        ResourceDefinition(
            uri="tradeai://risk/admission",
            name="TradeAI Risk Admission",
            description="Актуальный статус готовности риск-контура и последнее решение Freqtrade о входе.",
            mime_type="application/json",
            loader=lambda c: c.get("/api/v1/risk/admission"),
        ),
        ResourceDefinition(
            uri="tradeai://scanner/latest",
            name="TradeAI Market Scanner (4h)",
            description="Последний завершённый прогон Market Scanner по таймфрейму 4h.",
            mime_type="application/json",
            loader=lambda c: c.get("/api/v1/scanner/latest", params={"timeframe": "4h"}),
        ),
        ResourceDefinition(
            uri="tradeai://news/sentiment",
            name="TradeAI News & Fear/Greed Sentiment",
            description="Сводка Fear & Greed Index и распределения тональности новостей за 24 часа.",
            mime_type="application/json",
            loader=lambda c: c.get("/api/v1/news/sentiment-summary"),
        ),
        ResourceDefinition(
            uri="tradeai://settings",
            name="TradeAI Dry-Run Runtime Settings",
            description="Текущие настройки dry-run контура (Kill Switch, лимиты, ai_signal_mode).",
            mime_type="application/json",
            loader=lambda c: c.get("/api/v1/settings"),
        ),
    ]
    return {res.uri: res for res in resources}


def read_resource(
    registry: dict[str, ResourceDefinition],
    client: TradeAIClient,
    uri: str,
) -> dict[str, Any]:
    res = registry.get(uri)
    if res is None:
        raise KeyError(f"Неизвестный ресурс MCP: {uri}")
    data = annotate_msk_timestamps(res.loader(client))
    return {
        "contents": [
            {
                "uri": res.uri,
                "mimeType": res.mime_type,
                "text": json.dumps(data, ensure_ascii=False, indent=2),
            }
        ]
    }
