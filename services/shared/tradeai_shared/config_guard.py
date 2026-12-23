from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

from pydantic import BaseModel, Field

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


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in SENSITIVE_KEYS or lowered.endswith(SENSITIVE_KEY_SUFFIXES)


class ConfigGuardError(ValueError):
    """Исключение при нарушении правил безопасности торговой конфигурации."""


class SafetyReport(BaseModel):
    ok: bool
    environment: str
    dry_run: bool
    trading_mode: str
    exchange_name: str
    pair_whitelist: list[str] = Field(default_factory=list)
    live_keys_present: bool
    errors: list[str] = Field(default_factory=list)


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


def apply_freqtrade_env_overrides(
    config: dict[str, Any],
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Применяет переменные окружения вида FREQTRADE__SECTION__KEY поверх конфига."""
    merged = copy.deepcopy(config)
    source_env = env if env is not None else os.environ

    for env_key, raw_value in source_env.items():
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


def redact_config(data: Any) -> Any:
    """Рекурсивно маскирует секретные поля перед логированием или отдачей в API."""
    if isinstance(data, dict):
        result: dict[str, Any] = {}
        for k, v in data.items():
            if _is_sensitive_key(k):
                result[k] = "***REDACTED***" if v else ""
            else:
                result[k] = redact_config(v)
        return result
    if isinstance(data, list):
        return [redact_config(item) for item in data]
    return data


def validate_effective_config(
    config: dict[str, Any],
    *,
    environment: str = "dry_run",
    env: Mapping[str, str] | None = None,
) -> SafetyReport:
    """Проверяет объединённую конфигурацию на соответствие правилам AGENTS.md."""
    effective = apply_freqtrade_env_overrides(config, env=env)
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
    if exchange_name != "bybit":
        errors.append(f"Ожидается биржа 'bybit', получено: {exchange_name!r}.")

    pair_whitelist = exchange.get("pair_whitelist")
    if not isinstance(pair_whitelist, list) or len(pair_whitelist) == 0:
        errors.append("exchange.pair_whitelist должен быть явным непустым списком спотовых пар.")
        clean_pairs: list[str] = []
    else:
        clean_pairs = [str(p) for p in pair_whitelist]
        for pair in clean_pairs:
            if ":" in pair or "/" not in pair:
                errors.append(f"Недопустимый формат спотовой пары в whitelist: {pair!r}.")

    key_val = str(exchange.get("key", "") or "").strip()
    secret_val = str(exchange.get("secret", "") or "").strip()
    pass_val = str(exchange.get("password", "") or "").strip()
    live_keys_present = bool(key_val or secret_val or pass_val)
    if live_keys_present:
        errors.append("В dry-run/research запрещено передавать API-ключи Bybit (key/secret/password).")

    return SafetyReport(
        ok=len(errors) == 0,
        environment=environment,
        dry_run=dry_run is True,
        trading_mode=trading_mode,
        exchange_name=exchange_name,
        pair_whitelist=clean_pairs,
        live_keys_present=live_keys_present,
        errors=errors,
    )


def load_and_validate_config(
    config_paths: list[str | Path],
    *,
    environment: str = "dry_run",
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], SafetyReport]:
    """Загружает один или несколько JSON-конфигов Freqtrade и проверяет итоговый результат."""
    merged: dict[str, Any] = {}
    for raw_path in config_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise ConfigGuardError(f"Файл конфигурации не найден: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ConfigGuardError(f"Конфигурация должна быть JSON-объектом: {path}")
        merged = _deep_merge(merged, data)

    effective = apply_freqtrade_env_overrides(merged, env=env)
    report = validate_effective_config(effective, environment=environment, env=env)
    if not report.ok:
        raise ConfigGuardError("; ".join(report.errors))
    return effective, report


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Проверка безопасности объединённой конфигурации TradeAI перед запуском."
    )
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="Путь к JSON-конфигурации Freqtrade (можно указать несколько).",
    )
    parser.add_argument(
        "--env",
        default=os.getenv("TRADEAI_ENV", "dry_run"),
        help="Имя окружения (по умолчанию dry_run).",
    )
    args = parser.parse_args(argv)

    try:
        _, report = load_and_validate_config(args.config, environment=args.env)
    except ConfigGuardError as exc:
        print(f"[CONFIG_GUARD][FAIL] {exc}", file=sys.stderr)
        return 1

    print(
        f"[CONFIG_GUARD][OK] env={report.environment} dry_run={report.dry_run} "
        f"mode={report.trading_mode} exchange={report.exchange_name} "
        f"pairs={report.pair_whitelist} live_keys={report.live_keys_present}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
