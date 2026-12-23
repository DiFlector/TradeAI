from __future__ import annotations

import copy
import json
import os
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from tradeai_mcp.client import TradeAIAPIError, TradeAIClient, annotate_msk_timestamps, format_msk

SENSITIVE_KEYS = frozenset(
    {
        "key",
        "secret",
        "password",
        "passphrase",
        "token",
        "jwt_secret_key",
        "ws_token",
        "api_key",
        "db_url",
        "database_url",
        "gemini_api_key",
        "deepseek_api_key",
        "openai_api_key",
        "anthropic_api_key",
        "openrouter_api_key",
        "telegram_bot_token",
        "bot_token",
        "auth_session_secret",
        "auth_password_hash",
    }
)
SENSITIVE_KEY_SUFFIXES = (
    "_api_key",
    "_secret",
    "_token",
    "_password",
    "_passphrase",
)


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[TradeAIClient, dict[str, Any]], Any]
    read_only: bool = True
    destructive: bool = False
    idempotent: bool = True

    def to_mcp_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "readOnlyHint": self.read_only,
                "destructiveHint": self.destructive,
                "idempotentHint": self.idempotent,
                "openWorldHint": False,
            },
        }


def _normalize_symbol(raw: str) -> str:
    cleaned = str(raw or "").strip().upper().replace("-", "/")
    if not cleaned:
        raise ValueError("Параметр symbol обязателен (например, BTC/USDT).")
    if "/" not in cleaned and cleaned.endswith("USDT") and len(cleaned) > 4:
        cleaned = f"{cleaned[:-4]}/USDT"
    return cleaned


def _quote_symbol_path(symbol: str) -> str:
    return urllib.parse.quote(_normalize_symbol(symbol), safe="/")


def _int_arg(args: dict[str, Any], key: str, default: int, *, min_val: int, max_val: int) -> int:
    raw = args.get(key, default)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"Параметр {key} должен быть целым числом.")
    if raw < min_val or raw > max_val:
        raise ValueError(f"Параметр {key} должен быть в диапазоне [{min_val}, {max_val}].")
    return raw


def _bool_arg(args: dict[str, Any], key: str, default: bool | None = None) -> bool | None:
    if key not in args or args[key] is None:
        return default
    val = args[key]
    if not isinstance(val, bool):
        raise ValueError(f"Параметр {key} должен быть boolean (true/false).")
    return val


def _float_arg(
    args: dict[str, Any],
    key: str,
    *,
    min_val: float,
    max_val: float,
) -> float | None:
    if key not in args or args[key] is None:
        return None
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Параметр {key} должен быть числом.")
    fval = float(val)
    if fval < min_val or fval > max_val:
        raise ValueError(f"Параметр {key} должен быть в диапазоне [{min_val}, {max_val}].")
    return fval


def _str_arg(args: dict[str, Any], key: str, default: str | None = None) -> str | None:
    val = args.get(key, default)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"Параметр {key} должен быть строкой.")
    stripped = val.strip()
    return stripped if stripped else default


# ---------------------------------------------------------------------------
# Локальная проверка config_guard (stdlib fallback + поддержка tradeai_shared)
# ---------------------------------------------------------------------------


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in SENSITIVE_KEYS or lowered.endswith(SENSITIVE_KEY_SUFFIXES)


def _redact_config(data: Any) -> Any:
    if isinstance(data, dict):
        return {
            k: ("***REDACTED***" if v else "") if _is_sensitive_key(k) else _redact_config(v)
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [_redact_config(item) for item in data]
    return data


def _parse_env_value(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered == "null":
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _apply_freqtrade_env_overrides(
    config: dict[str, Any],
    env: Mapping[str, str],
) -> dict[str, Any]:
    merged = copy.deepcopy(config)
    for env_key, raw_value in env.items():
        if not env_key.startswith("FREQTRADE__"):
            continue
        parts = [p.lower() for p in env_key[len("FREQTRADE__") :].split("__") if p]
        if not parts:
            continue
        cursor: dict[str, Any] = merged
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = _parse_env_value(raw_value)
    return merged


def _validate_config_stdlib(
    config_path: Path,
    *,
    environment: str,
    env: Mapping[str, str],
) -> dict[str, Any]:
    if not config_path.is_file():
        return {
            "ok": False,
            "environment": environment,
            "config_path": str(config_path),
            "errors": [f"Файл конфигурации не найден: {config_path}"],
        }
    try:
        raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "ok": False,
            "environment": environment,
            "config_path": str(config_path),
            "errors": [f"Ошибка чтения JSON: {type(exc).__name__}"],
        }

    effective = _apply_freqtrade_env_overrides(raw_cfg, env)
    errors: list[str] = []

    if environment.lower() == "live":
        errors.append("Окружение live запрещено без отдельного явного разрешения пользователя.")

    dry_run = effective.get("dry_run")
    if dry_run is not True:
        errors.append(f"Небезопасный режим: dry_run должен быть строго true, получено: {dry_run!r}.")

    trading_mode = str(effective.get("trading_mode", "")).lower()
    if trading_mode != "spot":
        errors.append(f"Разрешён только trading_mode='spot', получено: {trading_mode!r}.")

    margin_mode = effective.get("margin_mode")
    if margin_mode not in (None, ""):
        errors.append(f"Маржинальная торговля запрещена: margin_mode={margin_mode!r}.")

    if effective.get("force_entry_enable") is True:
        errors.append("force_entry_enable должен быть false.")

    exchange = effective.get("exchange")
    if not isinstance(exchange, dict):
        errors.append("Отсутствует секция exchange.")
        exchange = {}

    exchange_name = str(exchange.get("name", "")).lower()
    if exchange_name not in {"bybit", "okx"}:
        errors.append(f"Неподдерживаемая биржа в конфиге: {exchange_name!r}.")

    pair_whitelist = exchange.get("pair_whitelist")
    clean_pairs: list[str] = []
    if not isinstance(pair_whitelist, list) or len(pair_whitelist) == 0:
        errors.append("exchange.pair_whitelist должен быть явным непустым списком спотовых пар.")
    else:
        clean_pairs = [str(p) for p in pair_whitelist]
        for pair in clean_pairs:
            if ":" in pair or "/" not in pair:
                errors.append(f"Недопустимый формат спотовой пары в whitelist: {pair!r}.")

    live_keys_present = bool(
        str(exchange.get("key", "") or "").strip()
        or str(exchange.get("secret", "") or "").strip()
        or str(exchange.get("password", "") or "").strip()
    )
    if live_keys_present:
        errors.append("В dry-run/research запрещено передавать API-ключи биржи (key/secret/password).")

    return {
        "ok": len(errors) == 0,
        "environment": environment,
        "config_path": str(config_path),
        "dry_run": dry_run is True,
        "trading_mode": trading_mode,
        "exchange_name": exchange_name,
        "pair_whitelist_count": len(clean_pairs),
        "pair_whitelist": clean_pairs,
        "live_keys_present": live_keys_present,
        "errors": errors,
        "config_snapshot": _redact_config(effective),
    }


def _verify_config_guard(client: TradeAIClient, args: dict[str, Any]) -> dict[str, Any]:
    env_name = _str_arg(args, "environment", "dry_run") or "dry_run"
    if env_name not in {"dry_run", "research"}:
        raise ValueError("Параметр environment должен быть 'dry_run' или 'research'.")

    cfg_path = client.settings.repo_root / "configs" / env_name / "freqtrade.config.json"
    include_snapshot = bool(_bool_arg(args, "include_snapshot", False))

    try:
        from tradeai_shared.config_guard import load_and_validate_config, redact_config  # type: ignore

        effective, report = load_and_validate_config([cfg_path], environment=env_name)
        result: dict[str, Any] = {
            "validator": "tradeai_shared.config_guard",
            "ok": report.ok,
            "environment": report.environment,
            "config_path": str(cfg_path),
            "dry_run": report.dry_run,
            "trading_mode": report.trading_mode,
            "exchange_name": report.exchange_name,
            "pair_whitelist_count": len(report.pair_whitelist),
            "pair_whitelist": report.pair_whitelist,
            "live_keys_present": report.live_keys_present,
            "errors": report.errors,
        }
        if include_snapshot:
            result["config_snapshot"] = redact_config(effective)
        return result
    except ImportError:
        result = _validate_config_stdlib(cfg_path, environment=env_name, env=os.environ)
        result["validator"] = "tradeai_mcp.stdlib_fallback"
        if not include_snapshot:
            result.pop("config_snapshot", None)
        return result


# ---------------------------------------------------------------------------
# Безопасный helper для композитных AI-брифов (graceful degradation)
# ---------------------------------------------------------------------------


def _safe_call(
    fn: Callable[[], Any],
    *,
    errors: dict[str, str],
    section: str,
) -> Any:
    try:
        return fn()
    except TradeAIAPIError as exc:
        errors[section] = str(exc)
        return None
    except Exception as exc:
        errors[section] = f"{type(exc).__name__}: {exc}"
        return None


def _get_full_overview(client: TradeAIClient, args: dict[str, Any]) -> dict[str, Any]:
    timeframe = _str_arg(args, "timeframe", "4h") or "4h"
    trades_limit = _int_arg(args, "trades_limit", 15, min_val=1, max_val=100)
    errors: dict[str, str] = {}

    health = _safe_call(lambda: client.get("/healthz"), errors=errors, section="health")
    system = _safe_call(lambda: client.get("/api/v1/system/status"), errors=errors, section="system_status")
    settings_data = _safe_call(lambda: client.get("/api/v1/settings"), errors=errors, section="runtime_settings")
    risk_admission = _safe_call(lambda: client.get("/api/v1/risk/admission"), errors=errors, section="risk_admission")
    portfolio = _safe_call(
        lambda: client.get("/api/v1/portfolio/summary", params={"limit": trades_limit}),
        errors=errors,
        section="portfolio_summary",
    )
    news_sentiment = _safe_call(
        lambda: client.get("/api/v1/news/sentiment-summary"),
        errors=errors,
        section="news_sentiment",
    )
    ai_quota = _safe_call(lambda: client.get("/api/v1/ai/quota"), errors=errors, section="ai_quota")
    scanner_latest = _safe_call(
        lambda: client.get("/api/v1/scanner/latest", params={"timeframe": timeframe}),
        errors=errors,
        section="scanner_latest",
    )

    top_scanner_items: list[dict[str, Any]] = []
    if isinstance(scanner_latest, dict) and isinstance(scanner_latest.get("items"), list):
        for item in scanner_latest["items"][:5]:
            top_scanner_items.append(
                {
                    "symbol": item.get("symbol"),
                    "price": item.get("price"),
                    "change_24h_pct": item.get("change_24h_pct"),
                    "score": item.get("score"),
                    "market_regime": item.get("market_regime"),
                    "tags": item.get("tags"),
                }
            )

    if isinstance(system, dict):
        # Не раздуваем сводный отчёт полным config_snapshot — для него есть tradeai_get_system_status.
        system = {k: v for k, v in system.items() if k != "config_snapshot"}

    return {
        "generated_at_msk": format_msk(),
        "timezone_standard": "Europe/Moscow (МСК, UTC+3)",
        "mcp_runtime": client.settings.redacted_summary(),
        "health": health,
        "system_status": system,
        "runtime_settings": settings_data,
        "risk_admission": risk_admission,
        "portfolio_summary": portfolio,
        "news_sentiment": news_sentiment,
        "ai_quota": ai_quota,
        "scanner_top5": {
            "timeframe": timeframe,
            "run": scanner_latest.get("run") if isinstance(scanner_latest, dict) else None,
            "top_items": top_scanner_items,
        },
        "partial_errors": errors,
    }


def _get_symbol_dossier(client: TradeAIClient, args: dict[str, Any]) -> dict[str, Any]:
    symbol = _normalize_symbol(args.get("symbol", ""))
    timeframe = _str_arg(args, "timeframe", "4h") or "4h"
    candles_limit = _int_arg(args, "candles_limit", 24, min_val=5, max_val=200)
    news_hours = _int_arg(args, "news_hours", 72, min_val=1, max_val=720)
    quoted = _quote_symbol_path(symbol)
    errors: dict[str, str] = {}

    scanner = _safe_call(
        lambda: client.get(f"/api/v1/scanner/symbol/{quoted}", params={"timeframe": timeframe}),
        errors=errors,
        section="scanner",
    )
    gate_technical = _safe_call(
        lambda: client.get(
            f"/api/v1/ai/gate/{quoted}",
            params={"entry_type": "technical", "timeframe": "4h"},
        ),
        errors=errors,
        section="ai_gate_technical",
    )
    gate_ai = _safe_call(
        lambda: client.get(
            f"/api/v1/ai/gate/{quoted}",
            params={"entry_type": "ai", "timeframe": "4h"},
        ),
        errors=errors,
        section="ai_gate_ai",
    )
    analyses = _safe_call(
        lambda: client.get("/api/v1/ai/analyses", params={"symbol": symbol, "limit": 5}),
        errors=errors,
        section="recent_analyses",
    )
    news = _safe_call(
        lambda: client.get("/api/v1/news", params={"symbol": symbol, "hours": news_hours, "limit": 10}),
        errors=errors,
        section="news",
    )
    candles_raw = _safe_call(
        lambda: client.get(
            "/api/v1/market/candles",
            params={"pair": symbol, "timeframe": timeframe, "limit": candles_limit},
        ),
        errors=errors,
        section="candles",
    )
    portfolio = _safe_call(
        lambda: client.get("/api/v1/portfolio/summary", params={"limit": 50}),
        errors=errors,
        section="portfolio_trades",
    )

    symbol_trades: list[dict[str, Any]] = []
    if isinstance(portfolio, dict) and isinstance(portfolio.get("trades"), list):
        symbol_trades = [t for t in portfolio["trades"] if t.get("pair") == symbol]

    candles_summary: dict[str, Any] | None = None
    if isinstance(candles_raw, dict):
        candle_list = candles_raw.get("candles") or []
        last_candle = candle_list[-1] if candle_list else None
        first_candle = candle_list[0] if candle_list else None
        highs = [float(c["high"]) for c in candle_list if "high" in c]
        lows = [float(c["low"]) for c in candle_list if "low" in c]
        candles_summary = {
            "pair": candles_raw.get("pair"),
            "timeframe": candles_raw.get("timeframe"),
            "count": len(candle_list),
            "period_high": max(highs) if highs else None,
            "period_low": min(lows) if lows else None,
            "first_candle": first_candle,
            "last_candle": last_candle,
        }

    return {
        "generated_at_msk": format_msk(),
        "timezone_standard": "Europe/Moscow (МСК, UTC+3)",
        "symbol": symbol,
        "timeframe": timeframe,
        "scanner": scanner,
        "ai_gate_technical": gate_technical,
        "ai_gate_ai": gate_ai,
        "recent_analyses": analyses,
        "news": news,
        "candles_summary": candles_summary,
        "trades_for_symbol": symbol_trades,
        "partial_errors": errors,
    }


# ---------------------------------------------------------------------------
# Индивидуальные обработчики инструментов
# ---------------------------------------------------------------------------


def _update_runtime_settings(client: TradeAIClient, args: dict[str, Any]) -> Any:
    payload: dict[str, Any] = {}
    for key in ("kill_switch_active", "dry_run_entries_enabled"):
        val = _bool_arg(args, key)
        if val is not None:
            payload[key] = val
    if "max_open_trades" in args and args["max_open_trades"] is not None:
        payload["max_open_trades"] = _int_arg(args, "max_open_trades", 1, min_val=1, max_val=20)
    if "auto_refresh_sec" in args and args["auto_refresh_sec"] is not None:
        payload["auto_refresh_sec"] = _int_arg(args, "auto_refresh_sec", 30, min_val=5, max_val=300)
    max_daily_loss = _float_arg(args, "max_daily_loss_pct", min_val=0.5, max_val=20.0)
    if max_daily_loss is not None:
        payload["max_daily_loss_pct"] = max_daily_loss
    max_dd = _float_arg(args, "max_drawdown_pct", min_val=1.0, max_val=50.0)
    if max_dd is not None:
        payload["max_drawdown_pct"] = max_dd
    ai_mode = _str_arg(args, "ai_signal_mode")
    if ai_mode is not None:
        if ai_mode not in {"off", "veto", "signal", "confluence", "hybrid"}:
            raise ValueError("ai_signal_mode должен быть одним из: off, veto, signal, confluence, hybrid.")
        payload["ai_signal_mode"] = ai_mode

    if not payload:
        raise ValueError("Нужно передать хотя бы один параметр для обновления настроек dry-run.")
    return client.patch("/api/v1/settings", json_body=payload)


def _set_kill_switch(client: TradeAIClient, args: dict[str, Any]) -> Any:
    active = _bool_arg(args, "active")
    if active is None:
        raise ValueError("Параметр active (true/false) обязателен.")
    payload: dict[str, Any] = {"kill_switch_active": active}
    if not active:
        enable_entries = _bool_arg(args, "enable_entries")
        if enable_entries is not None:
            payload["dry_run_entries_enabled"] = enable_entries
    return client.patch("/api/v1/settings", json_body=payload)


def _update_ai_quota_policy(client: TradeAIClient, args: dict[str, Any]) -> Any:
    provider = _str_arg(args, "provider")
    model = _str_arg(args, "model")
    if not provider or not model:
        raise ValueError("Параметры provider и model обязательны.")
    body: dict[str, Any] = {}
    enabled = _bool_arg(args, "enabled")
    if enabled is not None:
        body["enabled"] = enabled
    for key, min_v, max_v in (
        ("rpm_limit", 1, 10000),
        ("tpm_limit", 1, 100_000_000),
        ("rpd_limit", 1, 1_000_000),
        ("reserved_for_auto_rpd", 0, 1_000_000),
        ("reserved_for_auto_rpm", 0, 10000),
    ):
        if key in args and args[key] is not None:
            body[key] = _int_arg(args, key, min_v, min_val=min_v, max_val=max_v)
    tz = _str_arg(args, "reset_timezone")
    if tz is not None:
        body["reset_timezone"] = tz
    if not body:
        raise ValueError("Нужно передать хотя бы одно поле политики квот для обновления.")
    return client.patch(
        "/api/v1/ai/quota/policy",
        params={"provider": provider, "model": model},
        json_body=body,
    )


def build_tool_registry() -> dict[str, ToolDefinition]:
    """Создаёт полный реестр безопасных MCP-инструментов TradeAI."""
    tools: list[ToolDefinition] = [
        # --- 1. Сводные AI-брифы ---
        ToolDefinition(
            name="tradeai_get_full_overview",
            description=(
                "Получить полную агрегированную сводку TradeAI за 1 вызов: health, статус сервисов, "
                "настройки dry-run, риск-допуск, виртуальный портфель, сентимент новостей (Fear & Greed), "
                "квоты LLM и топ-5 пар сканера. Все временные метки дублируются в МСК (UTC+3)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "timeframe": {
                        "type": "string",
                        "description": "Таймфрейм для топ-5 сканера (по умолчанию 4h).",
                        "default": "4h",
                    },
                    "trades_limit": {
                        "type": "integer",
                        "description": "Максимум сделок в сводке портфеля (1-100, по умолчанию 15).",
                        "default": 15,
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
            },
            handler=_get_full_overview,
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_symbol_dossier",
            description=(
                "Получить полное досье по конкретной спотовой паре (например BTC/USDT) за 1 вызов: "
                "индикаторы и уровни сканера, решения AI-гейта (technical и ai), последние AI-разборы, "
                "новости по паре, сводку свечей и сделки по паре в портфеле."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Торговая пара, например BTC/USDT или BTCUSDT.",
                    },
                    "timeframe": {
                        "type": "string",
                        "description": "Таймфрейм сканера и свечей (по умолчанию 4h).",
                        "default": "4h",
                    },
                    "candles_limit": {
                        "type": "integer",
                        "description": "Количество свечей для сводки (5-200, по умолчанию 24).",
                        "default": 24,
                        "minimum": 5,
                        "maximum": 200,
                    },
                    "news_hours": {
                        "type": "integer",
                        "description": "Окно новостей в часах (1-720, по умолчанию 72).",
                        "default": 72,
                        "minimum": 1,
                        "maximum": 720,
                    },
                },
                "required": ["symbol"],
            },
            handler=_get_symbol_dossier,
            read_only=True,
        ),
        # --- 2. Система, здоровье и конфигурация ---
        ToolDefinition(
            name="tradeai_get_health",
            description="Проверить базовое состояние TradeAI Backend, БД PostgreSQL и config_guard (/healthz).",
            input_schema={"type": "object", "properties": {}},
            handler=lambda c, _: c.get("/healthz"),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_system_status",
            description=(
                "Получить полный статус системы: состояние всех сервисов (postgres, backend, freqtrade, "
                "ai-worker и др.), режим dry_run/spot, kill_switch, pair_whitelist и маскированный config_snapshot."
            ),
            input_schema={"type": "object", "properties": {}},
            handler=lambda c, _: c.get("/api/v1/system/status"),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_runtime_settings",
            description=(
                "Получить текущие runtime-настройки dry-run контура: kill_switch_active, "
                "dry_run_entries_enabled, max_open_trades, max_daily_loss_pct, max_drawdown_pct, "
                "auto_refresh_sec, ai_signal_mode."
            ),
            input_schema={"type": "object", "properties": {}},
            handler=lambda c, _: c.get("/api/v1/settings"),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_verify_config_guard",
            description=(
                "Выполнить локальную проверку безопасности конфигурации Freqtrade (dry_run=true, "
                "trading_mode=spot, отсутствие маржи, отсутствие API-ключей, валидный whitelist)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "environment": {
                        "type": "string",
                        "enum": ["dry_run", "research"],
                        "default": "dry_run",
                        "description": "Окружение конфига для проверки: dry_run или research.",
                    },
                    "include_snapshot": {
                        "type": "boolean",
                        "default": False,
                        "description": "Включить маскированный снимок конфига в ответ.",
                    },
                },
            },
            handler=_verify_config_guard,
            read_only=True,
        ),
        # --- 3. Управление dry-run контуром (строго spot + dry_run, с аудитом) ---
        ToolDefinition(
            name="tradeai_update_runtime_settings",
            description=(
                "Обновить настройки dry-run контура (только spot + dry_run, с записью в аудит app.risk_events). "
                "При включении kill_switch_active виртуальные входы автоматически отключаются. "
                "Режимы dry_run=true и trading_mode=spot изменению не подлежат."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "kill_switch_active": {"type": "boolean", "description": "Включить/выключить Kill Switch."},
                    "dry_run_entries_enabled": {
                        "type": "boolean",
                        "description": "Разрешить/запретить новые виртуальные входы в dry-run.",
                    },
                    "max_open_trades": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Максимум одновременно открытых позиций (1-20).",
                    },
                    "max_daily_loss_pct": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 20.0,
                        "description": "Лимит дневного убытка в % (0.5-20.0).",
                    },
                    "max_drawdown_pct": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 50.0,
                        "description": "Лимит максимальной просадки в % (1.0-50.0).",
                    },
                    "auto_refresh_sec": {
                        "type": "integer",
                        "minimum": 5,
                        "maximum": 300,
                        "description": "Интервал автообновления UI в секундах (5-300).",
                    },
                    "ai_signal_mode": {
                        "type": "string",
                        "enum": ["off", "veto", "signal", "confluence", "hybrid"],
                        "description": "Режим AI-гейта: off, veto, signal, confluence или hybrid.",
                    },
                },
            },
            handler=_update_runtime_settings,
            read_only=False,
            destructive=False,
            idempotent=True,
        ),
        ToolDefinition(
            name="tradeai_set_kill_switch",
            description=(
                "Быстро включить или выключить Kill Switch dry-run контура. "
                "При active=true новые виртуальные входы немедленно блокируются (защитные ордера не отменяются)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "active": {
                        "type": "boolean",
                        "description": "true — активировать Kill Switch; false — снять Kill Switch.",
                    },
                    "enable_entries": {
                        "type": "boolean",
                        "description": "Опционально при active=false: сразу включить dry_run_entries_enabled.",
                    },
                },
                "required": ["active"],
            },
            handler=_set_kill_switch,
            read_only=False,
            destructive=False,
            idempotent=True,
        ),
        # --- 4. Портфель и сделки ---
        ToolDefinition(
            name="tradeai_get_portfolio_summary",
            description=(
                "Получить сводку виртуального dry-run портфеля: баланс, свободные средства, в сделках, "
                "активные/закрытые сделки, win rate, общий PnL, стоп-лоссы и доли позиций."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 30,
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Максимум сделок в списке (1-200).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/portfolio/summary",
                params={"limit": _int_arg(a, "limit", 30, min_val=1, max_val=200)},
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_list_trades",
            description="Получить историю виртуальных сделок из БД freqtrade.trades (read-only).",
            input_schema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 500,
                        "description": "Количество записей (1-500).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/trades",
                params={"limit": _int_arg(a, "limit", 50, min_val=1, max_val=500)},
            ),
            read_only=True,
        ),
        # --- 5. Риск-менеджмент ---
        ToolDefinition(
            name="tradeai_get_risk_admission",
            description=(
                "Получить актуальный статус готовности риск-контура (state: ready/blocked/unknown), "
                "причины блокировок и последнее фактическое решение Freqtrade о входе."
            ),
            input_schema={"type": "object", "properties": {}},
            handler=lambda c, _: c.get("/api/v1/risk/admission"),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_risk_context",
            description=(
                "Получить последний предварительно собранный риск-снимок (app.dry_run_risk_contexts): "
                "equity, exposure, daily_loss_pct, drawdown_pct, peak_equity, spreads, instruments, provenance."
            ),
            input_schema={"type": "object", "properties": {}},
            handler=lambda c, _: c.get("/api/v1/risk/context"),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_list_risk_events",
            description="Получить журнал риск- и аудит-событий из app.risk_events.",
            input_schema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Количество последних событий (1-200).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/risk/status",
                params={"limit": _int_arg(a, "limit", 50, min_val=1, max_val=200)},
            ),
            read_only=True,
        ),
        # --- 6. Рыночные данные и Market Scanner ---
        ToolDefinition(
            name="tradeai_get_market_pulse",
            description="Получить рыночный импульс и % изменения по всем парам из whitelist за выбранный таймфрейм.",
            input_schema={
                "type": "object",
                "properties": {
                    "timeframe": {
                        "type": "string",
                        "default": "4h",
                        "description": "Таймфрейм (например 15m, 1h, 4h, 1d).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/market/pulse",
                params={"timeframe": _str_arg(a, "timeframe", "4h")},
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_market_candles",
            description="Получить актуальные спотовые OHLCV-свечи для пары из whitelist.",
            input_schema={
                "type": "object",
                "properties": {
                    "pair": {
                        "type": "string",
                        "default": "BTC/USDT",
                        "description": "Спотовая пара из whitelist (например BTC/USDT).",
                    },
                    "timeframe": {
                        "type": "string",
                        "default": "4h",
                        "description": "Таймфрейм (например 15m, 1h, 4h, 1d).",
                    },
                    "limit": {
                        "type": "integer",
                        "default": 120,
                        "minimum": 1,
                        "maximum": 500,
                        "description": "Количество свечей (1-500).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/market/candles",
                params={
                    "pair": _normalize_symbol(a.get("pair") or "BTC/USDT"),
                    "timeframe": _str_arg(a, "timeframe", "4h"),
                    "limit": _int_arg(a, "limit", 120, min_val=1, max_val=500),
                },
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_scanner_latest",
            description="Получить результаты последнего завершённого прогона Market Scanner по всем парам.",
            input_schema={
                "type": "object",
                "properties": {
                    "timeframe": {
                        "type": "string",
                        "default": "4h",
                        "description": "Таймфрейм сканера (по умолчанию 4h).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/scanner/latest",
                params={"timeframe": _str_arg(a, "timeframe", "4h")},
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_scanner_run",
            description="Получить статус и результаты конкретного прогона Market Scanner по его run_id.",
            input_schema={
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Идентификатор прогона сканера.",
                    },
                },
                "required": ["run_id"],
            },
            handler=lambda c, a: c.get(
                f"/api/v1/scanner/runs/{_int_arg(a, 'run_id', 1, min_val=1, max_val=10_000_000)}"
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_scanner_symbol",
            description="Получить последнюю детализацию индикаторов, уровней и скоринга сканера по конкретной паре.",
            input_schema={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Пара, например ETH/USDT."},
                    "timeframe": {"type": "string", "default": "4h", "description": "Таймфрейм (по умолчанию 4h)."},
                },
                "required": ["symbol"],
            },
            handler=lambda c, a: c.get(
                f"/api/v1/scanner/symbol/{_quote_symbol_path(a.get('symbol', ''))}",
                params={"timeframe": _str_arg(a, "timeframe", "4h")},
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_trigger_scanner_run",
            description=(
                "Поставить внеплановый прогон Market Scanner в очередь для ai-worker. "
                "Возвращает run_id со статусом 'requested'; результат затем можно проверить через tradeai_get_scanner_run."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "timeframe": {
                        "type": "string",
                        "default": "4h",
                        "description": "Таймфрейм для сканирования (по умолчанию 4h).",
                    },
                },
            },
            handler=lambda c, a: c.post(
                "/api/v1/scanner/run",
                params={"timeframe": _str_arg(a, "timeframe", "4h")},
            ),
            read_only=False,
            destructive=False,
            idempotent=False,
        ),
        # --- 7. Новости и сентимент ---
        ToolDefinition(
            name="tradeai_list_news",
            description="Получить ленту нормализованных крипто-новостей с фильтрами по паре, тональности и влиянию.",
            input_schema={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Фильтр по паре (например BTC/USDT или BTC)."},
                    "sentiment": {
                        "type": "string",
                        "enum": ["positive", "neutral", "negative"],
                        "description": "Фильтр по тональности.",
                    },
                    "impact": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                        "description": "Фильтр по уровню влияния.",
                    },
                    "hours": {
                        "type": "integer",
                        "default": 48,
                        "minimum": 1,
                        "maximum": 720,
                        "description": "Окно новостей в часах (1-720).",
                    },
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Максимум новостей (1-200).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/news",
                params={
                    "symbol": _str_arg(a, "symbol"),
                    "sentiment": _str_arg(a, "sentiment"),
                    "impact": _str_arg(a, "impact"),
                    "hours": _int_arg(a, "hours", 48, min_val=1, max_val=720),
                    "limit": _int_arg(a, "limit", 50, min_val=1, max_val=200),
                },
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_news_sentiment_summary",
            description="Получить сводку Fear & Greed Index и распределение тональности новостей за последние 24 часа.",
            input_schema={"type": "object", "properties": {}},
            handler=lambda c, _: c.get("/api/v1/news/sentiment-summary"),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_news_trade_risk",
            description="Получить текущее состояние Qwen-новостей, блокировки входа и возможные выходы только для dry-run.",
            input_schema={"type": "object", "properties": {}},
            handler=lambda c, _: c.get("/api/v1/news/trade-risk"),
            read_only=True,
        ),
        # --- 8. AI-аналитика, гейт, Watchlist и квоты LLM ---
        ToolDefinition(
            name="tradeai_evaluate_ai_gate",
            description=(
                "Проверить fail-closed решение AI-гейта для входа по паре (режимы off / veto / signal, "
                "свежесть снимка, отсутствие high-impact негативных новостей, здоровье ai-worker)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Торговая пара, например BTC/USDT."},
                    "entry_type": {
                        "type": "string",
                        "enum": ["technical", "ai"],
                        "default": "technical",
                        "description": "Тип проверяемого входа: technical или ai.",
                    },
                    "timeframe": {
                        "type": "string",
                        "enum": ["4h"],
                        "default": "4h",
                        "description": "Таймфрейм гейта (поддерживается 4h).",
                    },
                },
                "required": ["symbol"],
            },
            handler=lambda c, a: c.get(
                f"/api/v1/ai/gate/{_quote_symbol_path(a.get('symbol', ''))}",
                params={
                    "entry_type": _str_arg(a, "entry_type", "technical"),
                    "timeframe": _str_arg(a, "timeframe", "4h"),
                },
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_ai_entry_diagnostics",
            description="Доказательства по BUY: рыночный снимок, ликвидность, текущий AI-гейт и фактические записи Freqtrade.",
            input_schema={"type": "object", "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 50},
                "offset": {"type": "integer", "minimum": 0, "maximum": 10000, "default": 0},
            }},
            handler=lambda c, a: c.get("/api/v1/ai/entry-diagnostics", params={
                "limit": _int_arg(a, "limit", 50, min_val=1, max_val=100),
                "offset": _int_arg(a, "offset", 0, min_val=0, max_val=10000),
            }),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_list_ai_analyses",
            description="Получить историю структурированных AI-разборов (BUY / SELL / HOLD) с фильтрами.",
            input_schema={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Фильтр по паре (например BTC/USDT)."},
                    "action": {
                        "type": "string",
                        "enum": ["BUY", "SELL", "HOLD"],
                        "description": "Фильтр по итоговому действию.",
                    },
                    "limit": {
                        "type": "integer",
                        "default": 30,
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Максимум записей (1-200).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/ai/analyses",
                params={
                    "symbol": _normalize_symbol(a["symbol"]) if a.get("symbol") else None,
                    "action": _str_arg(a, "action"),
                    "limit": _int_arg(a, "limit", 30, min_val=1, max_val=200),
                },
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_trigger_ai_analysis",
            description=(
                "Запустить разовый структурированный AI-разбор торговой пары из пула manual "
                "(не затрагивая резерв автоанализа). Может занимать 10-60 секунд."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Торговая пара, например BTC/USDT."},
                    "timeframe": {"type": "string", "default": "4h", "description": "Таймфрейм (по умолчанию 4h)."},
                    "model": {"type": "string", "description": "Опционально: конкретная модель LLM."},
                    "use_web_search": {
                        "type": "boolean",
                        "default": False,
                        "description": "Использовать веб-поиск при разборе.",
                    },
                },
                "required": ["symbol"],
            },
            handler=lambda c, a: c.post(
                f"/api/v1/ai/analyze/{_quote_symbol_path(a.get('symbol', ''))}",
                params={
                    "timeframe": _str_arg(a, "timeframe", "4h"),
                    "model": _str_arg(a, "model"),
                    "use_web_search": bool(_bool_arg(a, "use_web_search", False)),
                },
                timeout=c.settings.long_timeout_sec,
            ),
            read_only=False,
            destructive=False,
            idempotent=False,
        ),
        ToolDefinition(
            name="tradeai_list_ai_watchlist",
            description="Получить список пар в приоритетном AI Watchlist (ожидание целевой зоны или invalidation).",
            input_schema={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["watching", "triggered", "invalidated", "expired", "active", "all"],
                        "default": "watching",
                        "description": "Фильтр статуса watchlist.",
                    },
                    "limit": {
                        "type": "integer",
                        "default": 30,
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Максимум записей (1-100).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/ai/watchlist",
                params={
                    "status": _str_arg(a, "status", "watching"),
                    "limit": _int_arg(a, "limit", 30, min_val=1, max_val=100),
                },
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_get_ai_quota",
            description="Получить текущее состояние квот LLM (RPM/TPM/RPD, резерв под автоанализ, cooldown).",
            input_schema={"type": "object", "properties": {}},
            handler=lambda c, _: c.get("/api/v1/ai/quota"),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_update_ai_quota_policy",
            description="Обновить лимиты квот и резерв под автоанализ для выбранного провайдера и модели LLM.",
            input_schema={
                "type": "object",
                "properties": {
                    "provider": {"type": "string", "description": "Провайдер LLM (например gemini, deepseek, ollama)."},
                    "model": {"type": "string", "description": "Идентификатор модели LLM."},
                    "enabled": {"type": "boolean", "description": "Включить/выключить политику модели."},
                    "rpm_limit": {"type": "integer", "minimum": 1, "description": "Лимит запросов в минуту."},
                    "tpm_limit": {"type": "integer", "minimum": 1, "description": "Лимит токенов в минуту."},
                    "rpd_limit": {"type": "integer", "minimum": 1, "description": "Лимит запросов в день."},
                    "reserved_for_auto_rpd": {"type": "integer", "minimum": 0, "description": "Резерв RPD под автоанализ."},
                    "reserved_for_auto_rpm": {"type": "integer", "minimum": 0, "description": "Резерв RPM под автоанализ."},
                    "reset_timezone": {"type": "string", "description": "Таймзона сброса дневной квоты (IANA)."},
                },
                "required": ["provider", "model"],
            },
            handler=_update_ai_quota_policy,
            read_only=False,
            destructive=False,
            idempotent=True,
        ),
        # --- 9. Чат-сессии с встроенным AI-аналитиком ---
        ToolDefinition(
            name="tradeai_list_chat_sessions",
            description="Получить список чат-сессий с встроенным AI-аналитиком TradeAI.",
            input_schema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 25,
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Максимум сессий (1-100).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/ai/chat/sessions",
                params={"limit": _int_arg(a, "limit", 25, min_val=1, max_val=100)},
                require_auth=True,
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_create_chat_session",
            description="Создать новую чат-сессию с встроенным AI-аналитиком TradeAI.",
            input_schema={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "default": "Диалог MCP",
                        "description": "Заголовок чат-сессии (1-120 символов).",
                    },
                    "provider": {"type": "string", "description": "Опционально: провайдер LLM."},
                    "model": {"type": "string", "description": "Опционально: модель LLM."},
                },
            },
            handler=lambda c, a: c.post(
                "/api/v1/ai/chat/sessions",
                json_body={
                    k: v
                    for k, v in {
                        "title": _str_arg(a, "title", "Диалог MCP"),
                        "provider": _str_arg(a, "provider"),
                        "model": _str_arg(a, "model"),
                    }.items()
                    if v is not None
                },
            ),
            read_only=False,
            destructive=False,
            idempotent=False,
        ),
        ToolDefinition(
            name="tradeai_get_chat_session",
            description="Получить детали чат-сессии и всю историю сообщений по session_id.",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "integer", "minimum": 1, "description": "ID чат-сессии."},
                },
                "required": ["session_id"],
            },
            handler=lambda c, a: c.get(
                f"/api/v1/ai/chat/sessions/{_int_arg(a, 'session_id', 1, min_val=1, max_val=10_000_000)}",
                require_auth=True,
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_send_chat_message",
            description=(
                "Отправить сообщение встроенному AI-аналитику TradeAI в указанную чат-сессию "
                "и получить его ответ с учётом контекста портфеля, сканера и новостей."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "integer", "minimum": 1, "description": "ID чат-сессии."},
                    "content": {"type": "string", "description": "Текст сообщения (1-4000 символов)."},
                    "provider": {"type": "string", "description": "Опционально: переопределить провайдера."},
                    "model": {"type": "string", "description": "Опционально: переопределить модель."},
                    "use_web_search": {
                        "type": "boolean",
                        "default": False,
                        "description": "Разрешить веб-поиск для этого сообщения.",
                    },
                },
                "required": ["session_id", "content"],
            },
            handler=lambda c, a: c.post(
                f"/api/v1/ai/chat/sessions/{_int_arg(a, 'session_id', 1, min_val=1, max_val=10_000_000)}/messages",
                json_body={
                    k: v
                    for k, v in {
                        "content": _str_arg(a, "content"),
                        "provider": _str_arg(a, "provider"),
                        "model": _str_arg(a, "model"),
                        "use_web_search": bool(_bool_arg(a, "use_web_search", False)),
                    }.items()
                    if v is not None
                },
                timeout=c.settings.long_timeout_sec,
            ),
            read_only=False,
            destructive=False,
            idempotent=False,
        ),
        ToolDefinition(
            name="tradeai_update_chat_session_model",
            description="Сменить провайдера и модель LLM для существующей чат-сессии (gemini или ollama).",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "integer", "minimum": 1, "description": "ID чат-сессии."},
                    "provider": {
                        "type": "string",
                        "enum": ["gemini", "ollama"],
                        "description": "Провайдер чата: gemini или ollama.",
                    },
                    "model": {"type": "string", "description": "Идентификатор модели из доступных алиасов."},
                },
                "required": ["session_id", "provider", "model"],
            },
            handler=lambda c, a: c.patch(
                f"/api/v1/ai/chat/sessions/{_int_arg(a, 'session_id', 1, min_val=1, max_val=10_000_000)}/model",
                json_body={
                    "provider": _str_arg(a, "provider"),
                    "model": _str_arg(a, "model"),
                },
            ),
            read_only=False,
            destructive=False,
            idempotent=True,
        ),
        ToolDefinition(
            name="tradeai_delete_chat_session",
            description="Удалить чат-сессию AI-аналитика по session_id.",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "integer", "minimum": 1, "description": "ID чат-сессии."},
                },
                "required": ["session_id"],
            },
            handler=lambda c, a: c.delete(
                f"/api/v1/ai/chat/sessions/{_int_arg(a, 'session_id', 1, min_val=1, max_val=10_000_000)}"
            ),
            read_only=False,
            destructive=True,
            idempotent=True,
        ),
        # --- 10. Исследования и качество данных ---
        ToolDefinition(
            name="tradeai_list_data_quality_reports",
            description="Получить историю отчётов проверки качества исторических данных OHLCV (пропуски, дубликаты, SHA-256).",
            input_schema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Максимум отчётов (1-200).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/data-quality",
                params={"limit": _int_arg(a, "limit", 50, min_val=1, max_val=200)},
            ),
            read_only=True,
        ),
        ToolDefinition(
            name="tradeai_list_experiments",
            description="Получить список карточек и метрик исследовательских экспериментов из app.experiments.",
            input_schema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Максимум экспериментов (1-200).",
                    },
                },
            },
            handler=lambda c, a: c.get(
                "/api/v1/experiments",
                params={"limit": _int_arg(a, "limit", 50, min_val=1, max_val=200)},
            ),
            read_only=True,
        ),
    ]

    return {tool.name: tool for tool in tools}


def execute_tool(
    registry: dict[str, ToolDefinition],
    client: TradeAIClient,
    name: str,
    arguments: dict[str, Any] | None,
) -> Any:
    tool = registry.get(name)
    if tool is None:
        raise KeyError(f"Неизвестный инструмент MCP: {name}")
    raw_result = tool.handler(client, arguments or {})
    return annotate_msk_timestamps(raw_result)
