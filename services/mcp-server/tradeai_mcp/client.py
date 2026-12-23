from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from tradeai_mcp.config import MCPSettings

SESSION_COOKIE_NAME = "tradeai_session"
MCP_SESSION_TTL_SECONDS = 300
MSK_TZ = ZoneInfo("Europe/Moscow")

_ISO_DT_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$"
)
_TIME_FIELD_HINTS = (
    "_at",
    "_date",
    "_ts",
    "timestamp",
    "cooldown_until",
)


class TradeAIAPIError(RuntimeError):
    """Безопасное исключение при обращении к TradeAI Backend API."""

    def __init__(self, message: str, *, status_code: int | None = None, detail: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


def create_operator_session_token(
    username: str,
    secret: str,
    *,
    ttl_seconds: int = MCP_SESSION_TTL_SECONDS,
    now_ts: int | None = None,
) -> str:
    """Создаёт подписанный HMAC-SHA256 токен, совместимый с tradeai_backend.auth."""
    clean_user = username.replace(":", "_").strip()
    if not clean_user or not secret:
        raise ValueError("Не заданы имя оператора или секрет сессии.")
    base_ts = int(time.time()) if now_ts is None else int(now_ts)
    expires_at = base_ts + ttl_seconds
    payload = f"{clean_user}:{expires_at}"
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}:{sig}"


def format_msk(dt: datetime | None = None) -> str:
    """Форматирует datetime в стандарт МСК (Europe/Moscow, UTC+3)."""
    target = dt if dt is not None else datetime.now(timezone.utc)
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    return target.astimezone(MSK_TZ).strftime("%Y-%m-%d %H:%M:%S МСК")


def parse_iso_to_msk(raw: str) -> str | None:
    if not isinstance(raw, str) or not _ISO_DT_RE.match(raw.strip()):
        return None
    normalized = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return format_msk(dt)


def annotate_msk_timestamps(obj: Any) -> Any:
    """Рекурсивно добавляет поля *_msk для ISO-временных меток без изменения исходных UTC-полей."""
    if isinstance(obj, list):
        return [annotate_msk_timestamps(item) for item in obj]
    if isinstance(obj, dict):
        result: dict[str, Any] = {}
        for key, value in obj.items():
            processed = annotate_msk_timestamps(value)
            result[key] = processed
            if (
                isinstance(key, str)
                and not key.endswith("_msk")
                and isinstance(value, str)
                and any(key.endswith(hint) or key == hint for hint in _TIME_FIELD_HINTS)
            ):
                msk_str = parse_iso_to_msk(value)
                if msk_str is not None and f"{key}_msk" not in obj:
                    result[f"{key}_msk"] = msk_str
        return result
    return obj


def redact_text(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Маскирует известные секреты и cookie в диагностических сообщениях."""
    masked = text
    for secret in secrets:
        if secret and len(secret) >= 6:
            masked = masked.replace(secret, "***REDACTED***")
    masked = re.sub(
        r"(tradeai_session=)[^;\s\"']+",
        r"\1***REDACTED***",
        masked,
        flags=re.IGNORECASE,
    )
    masked = re.sub(
        r"(Authorization:\s*(?:Bearer|Basic)\s+)[^\s\"']+",
        r"\1***REDACTED***",
        masked,
        flags=re.IGNORECASE,
    )
    return masked


class TradeAIClient:
    """HTTP-клиент к TradeAI Backend API на стандартной библиотеке Python."""

    def __init__(self, settings: MCPSettings) -> None:
        self.settings = settings

    def _secrets_to_mask(self) -> tuple[str, ...]:
        if self.settings.auth_session_secret:
            return (self.settings.auth_session_secret,)
        return ()

    def _build_url(self, path: str, params: dict[str, Any] | None = None) -> str:
        clean_path = path if path.startswith("/") else f"/{path}"
        url = f"{self.settings.api_url}{clean_path}"
        if params:
            filtered = {
                k: ("true" if v is True else "false" if v is False else str(v))
                for k, v in params.items()
                if v is not None
            }
            if filtered:
                url = f"{url}?{urllib.parse.urlencode(filtered)}"
        return url

    def _auth_cookie_header(self) -> str:
        if not self.settings.can_authenticate:
            raise TradeAIAPIError(
                "Авторизация оператора не настроена для MCP: отсутствует AUTH_SESSION_SECRET.",
                status_code=401,
            )
        token = create_operator_session_token(
            self.settings.operator_name,
            self.settings.auth_session_secret,
        )
        return f"{SESSION_COOKIE_NAME}={token}"

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        require_auth: bool = False,
        mutating: bool = False,
        timeout: float | None = None,
    ) -> Any:
        if mutating and self.settings.read_only:
            raise TradeAIAPIError(
                "MCP-сервер запущен в режиме TRADEAI_MCP_READ_ONLY=true: мутирующие действия запрещены.",
                status_code=403,
            )

        url = self._build_url(path, params=params)
        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": "tradeai-mcp/0.1.0",
        }

        data: bytes | None = None
        if json_body is not None:
            data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"

        if require_auth or mutating:
            headers["Cookie"] = self._auth_cookie_header()

        req = urllib.request.Request(url=url, data=data, headers=headers, method=method.upper())
        effective_timeout = timeout if timeout is not None else self.settings.timeout_sec

        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                if not raw.strip():
                    return {}
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            raw_err = ""
            try:
                raw_err = exc.read().decode("utf-8", errors="replace")
            except Exception:
                raw_err = ""
            detail: Any = raw_err
            try:
                parsed = json.loads(raw_err)
                detail = parsed.get("detail", parsed) if isinstance(parsed, dict) else parsed
            except Exception:
                pass
            safe_detail = redact_text(str(detail), self._secrets_to_mask())
            raise TradeAIAPIError(
                f"TradeAI Backend вернул HTTP {exc.code} для {method.upper()} {path}: {safe_detail}",
                status_code=exc.code,
                detail=safe_detail,
            ) from None
        except urllib.error.URLError as exc:
            safe_reason = redact_text(str(exc.reason), self._secrets_to_mask())
            raise TradeAIAPIError(
                f"Не удалось подключиться к TradeAI Backend ({self.settings.api_url}): {safe_reason}",
                status_code=None,
            ) from None
        except TimeoutError:
            raise TradeAIAPIError(
                f"Превышен таймаут ({effective_timeout:.0f}с) при запросе {method.upper()} {path}.",
                status_code=504,
            ) from None
        except json.JSONDecodeError as exc:
            raise TradeAIAPIError(
                f"Некорректный JSON-ответ от TradeAI Backend ({method.upper()} {path}): {exc.msg}",
                status_code=502,
            ) from None

    def get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        require_auth: bool = False,
        timeout: float | None = None,
    ) -> Any:
        return self.request(
            "GET",
            path,
            params=params,
            require_auth=require_auth,
            mutating=False,
            timeout=timeout,
        )

    def post(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        require_auth: bool = True,
        timeout: float | None = None,
    ) -> Any:
        return self.request(
            "POST",
            path,
            params=params,
            json_body=json_body,
            require_auth=require_auth,
            mutating=True,
            timeout=timeout,
        )

    def patch(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        require_auth: bool = True,
        timeout: float | None = None,
    ) -> Any:
        return self.request(
            "PATCH",
            path,
            params=params,
            json_body=json_body,
            require_auth=require_auth,
            mutating=True,
            timeout=timeout,
        )

    def delete(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        require_auth: bool = True,
        timeout: float | None = None,
    ) -> Any:
        return self.request(
            "DELETE",
            path,
            params=params,
            require_auth=require_auth,
            mutating=True,
            timeout=timeout,
        )
