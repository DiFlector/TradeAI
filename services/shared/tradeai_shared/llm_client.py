from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from tradeai_shared.analytics_schemas import (
    LLMQuotaDecision,
    LLMQuotaPolicy,
    LLMQuotaUsageSnapshot,
    QuotaCategory,
)
from tradeai_shared.quota_manager import evaluate_quota_request, get_quota_day_window

logger = logging.getLogger("tradeai.llm_client")

_API_KEY_QUERY_RE = re.compile(r"([?&]key=)[^&\s]+", re.IGNORECASE)


class LLMError(RuntimeError):
    """Базовая ошибка вызова LLM-провайдера."""


class LLMNotConfiguredError(LLMError):
    """API-ключ или адрес провайдера не настроен."""


class LLMRateLimitError(LLMError):
    """Провайдер вернул 429 RESOURCE_EXHAUSTED / Too Many Requests."""


class LLMUnavailableError(LLMError):
    """Провайдер временно перегружен или модель недоступна (HTTP 500/502/503/504, 404, timeout)."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLMQuotaExceededError(LLMError):
    """Локальный Quota Guard заблокировал вызов (исчерпан пул или защищён резерв автоанализа)."""

    def __init__(self, decision: LLMQuotaDecision) -> None:
        super().__init__(decision.reason)
        self.decision = decision


class LLMChatOnlyViolationError(LLMError):
    """Попытка использовать chat_only модель (например, Qwen 3B) для автоанализа/сигналов."""


class LLMAnalysisOnlyViolationError(LLMError):
    """Попытка использовать analysis-only модель (например, gemini-4-hydrogen) в чате."""


ANALYSIS_ONLY_MODELS: frozenset[tuple[str, str]] = frozenset(
    {
        ("gemini", "gemini-4-hydrogen"),
    }
)


def is_analysis_only_model(provider: str, model: str) -> bool:
    """Возвращает True, если модель разрешена только для анализа и запрещена в чате."""
    return (provider.strip().lower(), model.strip()) in ANALYSIS_ONLY_MODELS


@dataclass(frozen=True)
class LLMMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    used_web_search: bool = False


class BaseLLMProvider(Protocol):
    provider_name: str
    chat_only: bool

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        json_mode: bool = False,
        use_web_search: bool = False,
        temperature: float = 0.2,
        timeout: float | None = 30.0,
    ) -> LLMResponse: ...


def _sanitize_error_url(msg: str) -> str:
    return _API_KEY_QUERY_RE.sub(r"\1***REDACTED***", msg)


class GeminiProvider:
    """Адаптер официального Gemini REST API с поддержкой Structured Output и Google Search Grounding."""

    provider_name = "gemini"
    chat_only = False

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        model: str = "gemini-2.5-flash",
        json_mode: bool = False,
        use_web_search: bool = False,
        temperature: float = 0.2,
        timeout: float | None = None,
    ) -> LLMResponse:
        if not self._api_key:
            raise LLMNotConfiguredError("GEMINI_API_KEY не задан в окружении.")

        daily_model = os.getenv("GEMINI_DAILY_GLOBAL_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
        effective_timeout = (
            timeout
            if timeout is not None
            else (
                float(os.getenv("GEMINI_DAILY_TIMEOUT_SECS", "90.0"))
                if model in (daily_model, "gemini-4-hydrogen")
                else 30.0
            )
        )

        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                system_parts.append({"text": msg.content})
            else:
                role = "model" if msg.role == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": msg.content}]})

        body: dict[str, Any] = {
            "contents": contents or [{"role": "user", "parts": [{"text": "Привет"}]}],
            "generationConfig": {
                "temperature": temperature,
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}

        # Gemini API не допускает responseMimeType='application/json' одновременно с google_search
        if json_mode and not use_web_search:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if use_web_search:
            body["tools"] = [{"google_search": {}}]

        safe_model = urllib.parse.quote(model, safe=".-_")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{safe_model}:generateContent?key={urllib.parse.quote(self._api_key, safe='')}"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            proxy = os.getenv("GEMINI_HTTPS_PROXY", "").strip()
            if proxy:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": proxy}))
                response = opener.open(req, timeout=effective_timeout)
            else:
                response = urllib.request.urlopen(req, timeout=effective_timeout)
            with response as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            clean_err = _sanitize_error_url(f"HTTP {exc.code}: {err_body}")
            if exc.code == 429:
                raise LLMRateLimitError(f"Gemini 429 RESOURCE_EXHAUSTED: {clean_err}") from exc
            if exc.code in (500, 502, 503, 504):
                raise LLMUnavailableError(f"Gemini {exc.code} UNAVAILABLE: {clean_err}", retryable=True) from exc
            if exc.code == 404:
                raise LLMUnavailableError(f"Gemini 404 MODEL_UNAVAILABLE: {clean_err}", retryable=False) from exc
            raise LLMError(f"Ошибка Gemini API: {clean_err}") from exc
        except TimeoutError as exc:
            raise LLMUnavailableError(
                f"Таймаут Gemini API: {_sanitize_error_url(str(exc))}",
                retryable=True,
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError) or "timed out" in str(exc).lower():
                raise LLMUnavailableError(
                    f"Таймаут Gemini API: {_sanitize_error_url(str(exc))}",
                    retryable=True,
                ) from exc
            raise LLMError(f"Сетевая ошибка Gemini API: {_sanitize_error_url(str(exc))}") from exc
        except Exception as exc:
            raise LLMError(f"Сетевая ошибка Gemini API: {_sanitize_error_url(str(exc))}") from exc

        candidates = payload.get("candidates") or []
        answer_chunks: list[str] = []
        all_text_chunks: list[str] = []
        if candidates:
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            for part in parts:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    all_text_chunks.append(part["text"])
                    if not part.get("thought"):
                        answer_chunks.append(part["text"])
        full_text = "\n".join(answer_chunks or all_text_chunks).strip()
        if not full_text:
            raise LLMError("Gemini вернул пустой ответ (candidates пуст или заблокирован).")

        usage = payload.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        candidates_tokens = int(usage.get("candidatesTokenCount") or 0)
        thoughts_tokens = int(usage.get("thoughtsTokenCount") or 0)
        total_reported = int(usage.get("totalTokenCount") or 0)
        if thoughts_tokens > 0 and total_reported >= prompt_tokens + candidates_tokens:
            completion_tokens = max(candidates_tokens, total_reported - prompt_tokens)
        else:
            completion_tokens = candidates_tokens
        return LLMResponse(
            text=full_text,
            provider="gemini",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            used_web_search=use_web_search,
        )


class OllamaLocalProvider:
    """Адаптер локальной Ollama LLM (например, qwen2.5:3b) — СТРОГО chat_only=True."""

    provider_name = "ollama"
    chat_only = True

    def __init__(self, base_url: str | None = None) -> None:
        raw = base_url if base_url is not None else os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
        self._base_url = raw.rstrip("/")

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        model: str = "qwen2.5:3b",
        json_mode: bool = False,
        use_web_search: bool = False,
        temperature: float = 0.2,
        timeout: float = 180.0,
    ) -> LLMResponse:
        if not self._base_url:
            raise LLMNotConfiguredError("OLLAMA_BASE_URL не задан.")
        body: dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "options": {"temperature": temperature},
        }
        if json_mode:
            body["format"] = "json"

        url = f"{self._base_url}/api/chat"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise LLMError(f"Ошибка локальной Ollama ({self._base_url}): {exc}") from exc

        content = str(((payload.get("message") or {}).get("content")) or "").strip()
        if not content:
            raise LLMError("Локальная модель Ollama вернула пустой ответ.")

        return LLMResponse(
            text=content,
            provider="ollama",
            model=model,
            prompt_tokens=int(payload.get("prompt_eval_count") or 0),
            completion_tokens=int(payload.get("eval_count") or 0),
            used_web_search=False,
        )


# Ориентировочная стоимость DeepSeek API (USD за 1M токенов) для контроля дневного бюджета
DEEPSEEK_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "deepseek-chat": (0.28, 0.42),
    "deepseek-reasoner": (0.55, 2.19),
}


def estimate_deepseek_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = DEEPSEEK_PRICING_PER_1M.get(model, (0.55, 2.19))
    return (prompt_tokens / 1_000_000.0) * in_price + (completion_tokens / 1_000_000.0) * out_price


class DeepSeekProvider:
    """Адаптер официального OpenAI-совместимого DeepSeek API (Этап A8)."""

    provider_name = "deepseek"
    chat_only = False

    def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")).strip()
        self._base_url = (base_url if base_url is not None else os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")).rstrip("/")

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        model: str = "deepseek-chat",
        json_mode: bool = False,
        use_web_search: bool = False,
        temperature: float = 0.2,
        timeout: float = 45.0,
    ) -> LLMResponse:
        if not self._api_key:
            raise LLMNotConfiguredError("DEEPSEEK_API_KEY не задан в окружении.")

        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
        }
        # deepseek-reasoner не принимает temperature в ряде версий API
        if model != "deepseek-reasoner":
            body["temperature"] = temperature
        if json_mode and model != "deepseek-reasoner":
            body["response_format"] = {"type": "json_object"}

        url = f"{self._base_url}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            clean_err = _sanitize_error_url(f"HTTP {exc.code}: {err_body}")
            if exc.code == 429:
                raise LLMRateLimitError(f"DeepSeek 429 rate limit: {clean_err}") from exc
            if exc.code in (502, 503, 504):
                raise LLMUnavailableError(f"DeepSeek {exc.code} unavailable: {clean_err}") from exc
            raise LLMError(f"Ошибка DeepSeek API: {clean_err}") from exc
        except Exception as exc:
            raise LLMError(f"Сетевая ошибка DeepSeek API: {_sanitize_error_url(str(exc))}") from exc

        choices = payload.get("choices") or []
        content = str((((choices[0].get("message") or {}).get("content")) if choices else "") or "").strip()
        if not content:
            raise LLMError("DeepSeek API вернул пустой ответ.")

        usage = payload.get("usage") or {}
        return LLMResponse(
            text=content,
            provider="deepseek",
            model=model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            used_web_search=False,
        )


def load_quota_policy(conn: Connection, provider: str, model: str) -> LLMQuotaPolicy:
    """Читает политику квот модели из app.llm_quota_policies или возвращает безопасный дефолт."""
    row = conn.execute(
        text(
            """
            SELECT provider, model, enabled, chat_only, rpm_limit, tpm_limit, rpd_limit,
                   reserved_for_auto_rpd, reserved_for_auto_rpm, reset_timezone, cooldown_until
            FROM app.llm_quota_policies
            WHERE provider = :provider AND model = :model
            """
        ),
        {"provider": provider, "model": model},
    ).mappings().first()
    if row is not None:
        return LLMQuotaPolicy(**dict(row))
    return LLMQuotaPolicy(
        provider=provider,
        model=model,
        chat_only=(provider == "ollama"),
    )


def get_quota_usage_snapshot(
    conn: Connection,
    policy: LLMQuotaPolicy,
    *,
    now_utc: datetime | None = None,
) -> LLMQuotaUsageSnapshot:
    """Считает фактический расход RPD (auto vs chat/manual), RPM и TPM из app.llm_usage_logs."""
    current = now_utc or datetime.now(timezone.utc)
    day_start_utc, _, _ = get_quota_day_window(current, reset_timezone=policy.reset_timezone)
    minute_ago_utc = current - timedelta(seconds=60)

    day_row = conn.execute(
        text(
            """
            SELECT
                COUNT(*)::int AS total_rpd_used,
                COUNT(*) FILTER (WHERE category = 'auto')::int AS auto_rpd_used,
                COUNT(*) FILTER (WHERE category IN ('chat', 'manual'))::int AS interactive_rpd_used
            FROM app.llm_usage_logs
            WHERE provider = :provider
              AND model = :model
              AND status <> 'blocked_by_reserve'
              AND created_at >= :day_start
            """
        ),
        {"provider": policy.provider, "model": policy.model, "day_start": day_start_utc},
    ).mappings().one()

    min_row = conn.execute(
        text(
            """
            SELECT
                COUNT(*)::int AS rpm_used,
                COALESCE(SUM(total_tokens), 0)::int AS tpm_used
            FROM app.llm_usage_logs
            WHERE provider = :provider
              AND model = :model
              AND status <> 'blocked_by_reserve'
              AND created_at >= :minute_ago
            """
        ),
        {"provider": policy.provider, "model": policy.model, "minute_ago": minute_ago_utc},
    ).mappings().one()

    return LLMQuotaUsageSnapshot(
        total_rpd_used=day_row["total_rpd_used"] or 0,
        auto_rpd_used=day_row["auto_rpd_used"] or 0,
        interactive_rpd_used=day_row["interactive_rpd_used"] or 0,
        rpm_used=min_row["rpm_used"] or 0,
        tpm_used=min_row["tpm_used"] or 0,
    )


def list_quota_decisions(
    conn: Connection,
    *,
    category: QuotaCategory = "chat",
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Возвращает полный срез политик, расхода и решений квот по всем моделям для UI и /limits."""
    current = now_utc or datetime.now(timezone.utc)
    rows = conn.execute(
        text(
            """
            SELECT provider, model, enabled, chat_only, rpm_limit, tpm_limit, rpd_limit,
                   reserved_for_auto_rpd, reserved_for_auto_rpm, reset_timezone, cooldown_until
            FROM app.llm_quota_policies
            ORDER BY (provider = 'gemini') DESC, provider ASC, model ASC
            """
        )
    ).mappings().all()

    result: list[dict[str, Any]] = []
    for row in rows:
        policy = LLMQuotaPolicy(**dict(row))
        usage = get_quota_usage_snapshot(conn, policy, now_utc=current)
        decision = evaluate_quota_request(policy, usage, category=category, now_utc=current)
        result.append(
            {
                "policy": policy.model_dump(mode="json"),
                "usage": usage.model_dump(mode="json"),
                "decision": decision.model_dump(mode="json"),
            }
        )
    return result


def record_llm_usage(
    engine: Engine,
    *,
    provider: str,
    model: str,
    category: QuotaCategory,
    status: str,
    symbol: str | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    used_web_search: bool = False,
    error_message: str = "",
) -> None:
    """Фиксирует вызов (или блокировку по квоте) в app.llm_usage_logs."""
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO app.llm_usage_logs (
                    provider, model, category, symbol,
                    prompt_tokens, completion_tokens, total_tokens,
                    used_web_search, status, error_message
                )
                VALUES (
                    :provider, :model, :category, :symbol,
                    :prompt_tokens, :completion_tokens, :total_tokens,
                    :used_web_search, :status, :error_message
                )
                """
            ),
            {
                "provider": provider,
                "model": model,
                "category": category,
                "symbol": symbol,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "used_web_search": used_web_search,
                "status": status,
                "error_message": _sanitize_error_url(error_message)[:500],
            },
        )


def set_provider_cooldown(
    engine: Engine,
    *,
    provider: str,
    model: str,
    cooldown_seconds: int = 120,
) -> None:
    """Выставляет временный cooldown после ошибки 429, чтобы не спамить провайдера."""
    until = datetime.now(timezone.utc) + timedelta(seconds=cooldown_seconds)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE app.llm_quota_policies
                SET cooldown_until = :until, updated_at = NOW()
                WHERE provider = :provider AND model = :model
                """
            ),
            {"until": until, "provider": provider, "model": model},
        )


def build_provider(provider_name: str) -> BaseLLMProvider:
    lowered = provider_name.strip().lower()
    if lowered == "gemini":
        return GeminiProvider()
    if lowered == "ollama":
        return OllamaLocalProvider()
    if lowered == "deepseek":
        return DeepSeekProvider()
    raise LLMNotConfiguredError(f"Неизвестный LLM-провайдер '{provider_name}'.")


def get_deepseek_daily_spend_usd(conn: Connection, *, now_utc: datetime | None = None) -> float:
    """Считает ориентировочный дневной расход DeepSeek API в USD (по UTC суткам)."""
    current = now_utc or datetime.now(timezone.utc)
    day_start = current.replace(hour=0, minute=0, second=0, microsecond=0)
    rows = conn.execute(
        text(
            """
            SELECT model,
                   COALESCE(SUM(CASE WHEN status = 'ok' THEN prompt_tokens ELSE 0 END), 0)::int AS pt,
                   COALESCE(SUM(CASE WHEN status = 'ok' THEN completion_tokens ELSE total_tokens END), 0)::int AS ct
            FROM app.llm_usage_logs
            WHERE provider = 'deepseek' AND status <> 'blocked_by_reserve' AND created_at >= :day_start
            GROUP BY model
            """
        ),
        {"day_start": day_start},
    ).mappings().all()
    total = 0.0
    for r in rows:
        total += estimate_deepseek_cost_usd(str(r["model"]), int(r["pt"]), int(r["ct"]))
    return round(total, 6)


def resolve_gemini_fallback_chain(model: str) -> list[str]:
    """Возвращает упорядоченную цепочку fallback-моделей Gemini для указанной основной модели."""
    normalized = model.strip()
    daily_model = os.getenv("GEMINI_DAILY_GLOBAL_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    flash_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"
    lite_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    if normalized in (daily_model, "gemini-4-hydrogen"):
        candidates = [flash_model, lite_model]
    elif normalized in (flash_model, "gemini-3.8-flash"):
        candidates = [lite_model]
    else:
        candidates = []

    chain: list[str] = []
    for candidate in candidates:
        cleaned = candidate.strip()
        if cleaned and cleaned != normalized and cleaned not in chain:
            chain.append(cleaned)
    return chain


def invoke_llm_with_quota(
    engine: Engine,
    *,
    provider_name: str,
    model: str,
    category: QuotaCategory,
    messages: list[LLMMessage],
    symbol: str | None = None,
    json_mode: bool = False,
    use_web_search: bool = False,
    temperature: float = 0.2,
    estimated_tokens: int = 1500,
    max_retries: int = 1,
    retry_delay_secs: float = 0.0,
    fallback_model: str | None = None,
    fallback_models: list[str] | tuple[str, ...] | None = None,
    timeout: float | None = None,
    provider_override: BaseLLMProvider | None = None,
) -> LLMResponse:
    """Централизованный вызов LLM с проверкой chat_only/analysis_only, Quota Guard, ретраями и fallback при 503/429."""
    provider = provider_override or build_provider(provider_name)
    if provider.chat_only and category == "auto":
        raise LLMChatOnlyViolationError(
            f"Провайдер {provider.provider_name}/{model} помечен chat_only и запрещён для автоанализа."
        )
    if is_analysis_only_model(provider.provider_name, model) and category == "chat":
        raise LLMAnalysisOnlyViolationError(
            f"Модель {provider.provider_name}/{model} предназначена только для анализа и запрещена для чата."
        )

    # Многоуровневый fallback (например, gemini-4-hydrogen -> gemini-3.8-flash -> gemini-3.5-flash-lite)
    fallback_chain: list[str] = []
    if fallback_models is not None:
        for item in fallback_models:
            cleaned = item.strip()
            if cleaned and cleaned != model and cleaned not in fallback_chain:
                fallback_chain.append(cleaned)
    elif fallback_model is not None:
        cleaned = fallback_model.strip()
        if cleaned and cleaned != model:
            fallback_chain.append(cleaned)
    elif provider.provider_name == "gemini":
        fallback_chain = resolve_gemini_fallback_chain(model)

    def _call_single_model(target_provider: BaseLLMProvider, target_model: str, attempts: int) -> LLMResponse:
        last_exc: Exception | None = None
        total_attempts = max(1, attempts)
        for attempt in range(1, total_attempts + 1):
            # Один транзакционный lock объединяет backend и worker, проверка и
            # резервирование каждой фактической попытки больше не разделены.
            with engine.begin() as conn:
                conn.execute(text("SELECT pg_advisory_xact_lock(195365, 1)"))
                policy = load_quota_policy(conn, target_provider.provider_name, target_model)
                usage = get_quota_usage_snapshot(conn, policy)
                decision = evaluate_quota_request(policy, usage, category=category, estimated_tokens=estimated_tokens)
                if target_provider.provider_name == "deepseek":
                    daily_budget = float(os.getenv("AI_DAILY_BUDGET_USD", "1.0"))
                    spent = get_deepseek_daily_spend_usd(conn)
                    estimated_cost = estimate_deepseek_cost_usd(target_model, 0, estimated_tokens)
                    if daily_budget > 0 and spent + estimated_cost > daily_budget:
                        decision = decision.model_copy(update={"allowed": False, "reason": "Превышен дневной бюджет DeepSeek."})
                if decision.allowed:
                    reservation = conn.execute(text("""INSERT INTO app.llm_usage_logs
                        (provider, model, category, symbol, total_tokens, used_web_search, status)
                        VALUES (:provider, :model, :category, :symbol, :tokens, :search, 'reserved') RETURNING id"""),
                        {"provider": target_provider.provider_name, "model": target_model, "category": category,
                         "symbol": symbol, "tokens": estimated_tokens, "search": use_web_search}).scalar_one()
                else:
                    reservation = None
            if reservation is None:
                raise LLMQuotaExceededError(decision)

            def finish(status: str, *, response: LLMResponse | None = None, error: str = "") -> None:
                with engine.begin() as conn:
                    conn.execute(text("""UPDATE app.llm_usage_logs SET status=:status, error_message=:error,
                        prompt_tokens=:prompt, completion_tokens=:completion,
                        total_tokens=:total, used_web_search=:search WHERE id=:id AND status='reserved'"""),
                        {"id": reservation, "status": status, "error": _sanitize_error_url(error)[:500],
                         "prompt": response.prompt_tokens if response else 0,
                         "completion": response.completion_tokens if response else 0,
                         "total": (response.prompt_tokens + response.completion_tokens or estimated_tokens) if response else estimated_tokens,
                         "search": response.used_web_search if response else use_web_search})
            try:
                gen_kwargs: dict[str, Any] = {
                    "model": target_model,
                    "json_mode": json_mode,
                    "use_web_search": use_web_search,
                    "temperature": temperature,
                }
                if timeout is not None:
                    gen_kwargs["timeout"] = timeout
                response = target_provider.generate(messages, **gen_kwargs)
                finish("ok", response=response)
                return response
            except LLMUnavailableError as exc:
                finish("error", error=str(exc))
                last_exc = exc
                logger.warning(
                    "Модель %s/%s временно недоступна (попытка %s/%s): %s",
                    target_provider.provider_name,
                    target_model,
                    attempt,
                    total_attempts,
                    exc,
                )
                if not exc.retryable:
                    set_provider_cooldown(
                        engine,
                        provider=target_provider.provider_name,
                        model=target_model,
                        cooldown_seconds=300,
                    )
                    raise
                if attempt < total_attempts and retry_delay_secs > 0:
                    time.sleep(retry_delay_secs)
            except LLMRateLimitError as exc:
                finish("rate_limited", error=str(exc))
                set_provider_cooldown(
                    engine,
                    provider=target_provider.provider_name,
                    model=target_model,
                    cooldown_seconds=120,
                )
                raise
            except Exception as exc:
                finish("error", error=str(exc))
                raise

        set_provider_cooldown(
            engine,
            provider=target_provider.provider_name,
            model=target_model,
            cooldown_seconds=120,
        )
        assert last_exc is not None
        raise last_exc

    models_to_try: list[tuple[str, int]] = [(model, max_retries), *((fb, 2) for fb in fallback_chain)]
    last_chain_exc: Exception | None = None
    for idx, (target_model, target_attempts) in enumerate(models_to_try):
        if idx > 0:
            logger.warning(
                "Переключение на fallback-модель %s/%s после сбоя %s: %s",
                provider.provider_name,
                target_model,
                models_to_try[idx - 1][0],
                last_chain_exc,
            )
        try:
            return _call_single_model(provider, target_model, attempts=target_attempts)
        except (LLMUnavailableError, LLMRateLimitError, LLMQuotaExceededError) as exc:
            last_chain_exc = exc
            continue

    # Опциональный кросс-провайдерный fallback Gemini -> DeepSeek (Этап A8)
    cross_fallback = os.getenv("AI_FALLBACK_PROVIDER", "").strip().lower()
    if (
        provider.provider_name == "gemini"
        and cross_fallback == "deepseek"
        and os.getenv("DEEPSEEK_API_KEY", "").strip()
    ):
        ds_provider = DeepSeekProvider()
        ds_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()
        logger.warning("Кросс-провайдерный fallback на deepseek/%s после сбоя Gemini.", ds_model)
        return _call_single_model(ds_provider, ds_model, attempts=1)

    assert last_chain_exc is not None
    raise last_chain_exc
