from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PromptDefinition:
    name: str
    description: str
    arguments: list[dict[str, Any]]

    def to_mcp_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "arguments": self.arguments,
        }


def build_prompt_registry() -> dict[str, PromptDefinition]:
    prompts = [
        PromptDefinition(
            name="daily_market_brief",
            description="Сформировать оперативный обзор состояния TradeAI, dry-run портфеля, рисков, сканера и новостей в МСК.",
            arguments=[
                {
                    "name": "timeframe",
                    "description": "Таймфрейм сканера (по умолчанию 4h).",
                    "required": False,
                }
            ],
        ),
        PromptDefinition(
            name="symbol_deep_dive",
            description="Провести глубокий разбор конкретной торговой пары по сканеру, AI-гейту, свечам, новостям и сделкам.",
            arguments=[
                {
                    "name": "symbol",
                    "description": "Торговая пара, например BTC/USDT.",
                    "required": True,
                },
                {
                    "name": "timeframe",
                    "description": "Таймфрейм (по умолчанию 4h).",
                    "required": False,
                },
            ],
        ),
        PromptDefinition(
            name="risk_audit",
            description="Провести аудит безопасности и риск-контура TradeAI (config_guard, risk_admission, risk_context, risk_events).",
            arguments=[],
        ),
    ]
    return {p.name: p for p in prompts}


def render_prompt(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    args = arguments or {}
    if name == "daily_market_brief":
        timeframe = str(args.get("timeframe") or "4h").strip() or "4h"
        text = (
            f"Используй инструмент tradeai_get_full_overview(timeframe='{timeframe}') и при необходимости "
            "tradeai_list_ai_watchlist(status='active'). Подготовь структурированный отчёт на русском языке "
            "со временем строго в МСК (Europe/Moscow, UTC+3): "
            "1) здоровье сервисов и режим dry_run/spot; "
            "2) состояние риск-контура и Kill Switch; "
            "3) сводка виртуального портфеля и открытых позиций; "
            "4) топ-5 пар сканера и рыночный сентимент (Fear & Greed); "
            "5) статус квот LLM и заметные риски. Не давай гарантий доходности."
        )
        return {
            "description": "Оперативный обзор TradeAI в МСК",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "symbol_deep_dive":
        symbol = str(args.get("symbol") or "BTC/USDT").strip() or "BTC/USDT"
        timeframe = str(args.get("timeframe") or "4h").strip() or "4h"
        text = (
            f"Используй tradeai_get_symbol_dossier(symbol='{symbol}', timeframe='{timeframe}') и "
            "подготовь подробный разбор пары на русском языке со временем в МСК: "
            "1) техническая картина и уровни по сканеру и свечам; "
            "2) решение AI-гейта (technical и ai) и причины допуска/блокировки; "
            "3) последние AI-разборы и их актуальность; "
            "4) новостной фон; "
            "5) текущие или прошлые виртуальные сделки по паре. "
            "Явно отмечай, что это dry-run / исследовательский анализ, а не инвестиционный совет."
        )
        return {
            "description": f"Глубокий разбор пары {symbol}",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "risk_audit":
        text = (
            "Выполни аудит безопасности и риск-контура TradeAI, вызвав: "
            "1) tradeai_verify_config_guard(environment='dry_run'); "
            "2) tradeai_verify_config_guard(environment='research'); "
            "3) tradeai_get_risk_admission(); "
            "4) tradeai_get_risk_context(); "
            "5) tradeai_list_risk_events(limit=20). "
            "Оформи краткий отчёт на русском языке со временем в МСК: подтверждён ли dry_run+spot, "
            "нет ли ошибок config_guard, свежий ли risk_context, каково состояние Kill Switch и "
            "какие критичные события зафиксированы в журнале."
        )
        return {
            "description": "Аудит безопасности и риск-контура TradeAI",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    raise KeyError(f"Неизвестный промпт MCP: {name}")
