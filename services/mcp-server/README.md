# TradeAI MCP Server (`tradeai`)

Полноценный **Model Context Protocol (MCP)** сервер для исследовательского AI-трейдера **TradeAI** (Python 3.12, нулевые внешние runtime-зависимости, транспорт `stdio` JSON-RPC 2.0).

## Безопасность

- Только `dry_run: true` и `trading_mode: spot`.
- Физически отсутствуют инструменты размещения, изменения или отмены реальных ордеров, включения `live`, маржи/плеча/деривативов, вывода средств или чтения секретов.
- Для операторских действий в `dry-run` контуре используется короткоживущая HMAC-SHA256 сессия (`tradeai_session`) с аудит-именем `diflector_mcp` (секрет читается локально из `.env` и никогда не выводится в ответы или логи).
- Поддерживается строгий режим просмотра: `TRADEAI_MCP_READ_ONLY=true`.
- Все временные метки в ответах автоматически дублируются в московском времени (`МСК`, `Europe/Moscow`, `UTC+3`).

## Переменные окружения

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `TRADEAI_API_URL` | `http://127.0.0.1:8100` | Базовый URL TradeAI Backend API |
| `TRADEAI_ENV_FILE` | `/srv/tradeAI/.env` | Путь к локальному `.env` для чтения `AUTH_USERNAME` и `AUTH_SESSION_SECRET` |
| `TRADEAI_REPO_ROOT` | `/srv/tradeAI` | Корень репозитория для `tradeai_verify_config_guard` |
| `TRADEAI_MCP_OPERATOR` | `<AUTH_USERNAME>_mcp` | Имя оператора в аудите `app.risk_events` / `updated_by` |
| `TRADEAI_MCP_READ_ONLY` | `false` | При `true` блокирует все мутирующие инструменты |
| `TRADEAI_MCP_TIMEOUT_SEC` | `30` | Базовый HTTP-таймаут (сек) |
| `TRADEAI_MCP_LONG_TIMEOUT_SEC` | `120` | Таймаут для AI-анализа и чата (сек) |

## Запуск

```bash
PYTHONPATH=/srv/tradeAI/services/mcp-server python3 -u /srv/tradeAI/services/mcp-server/tradeai_mcp/server.py
```

## Возможности

- **35 инструментов** (`tools/list`): сводные брифинги (`tradeai_get_full_overview`, `tradeai_get_symbol_dossier`), здоровье и статус системы, локальный `config_guard`, управление настройками `dry-run` и Kill Switch, портфель, сделки, риск-допуск, риск-контекст, аудит-события, свечи и импульс рынка, Market Scanner (чтение и внеплановый запуск), новости и Fear & Greed, AI-гейт, история AI-разборов и разовый AI-разбор, Watchlist, квоты LLM, чат-сессии с AI-аналитиком, отчёты качества OHLCV и эксперименты.
- **6 ресурсов** (`resources/list`): `tradeai://overview`, `tradeai://portfolio`, `tradeai://risk/admission`, `tradeai://scanner/latest`, `tradeai://news/sentiment`, `tradeai://settings`.
- **3 промпта** (`prompts/list`): `daily_market_brief`, `symbol_deep_dive`, `risk_audit`.
