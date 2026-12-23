from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from tradeai_shared.analytics_schemas import (
    LLMQuotaDecision,
    LLMQuotaPolicy,
    LLMQuotaUsageSnapshot,
    QuotaCategory,
)

MSK_TZ = ZoneInfo("Europe/Moscow")


def format_msk_datetime(dt: datetime) -> str:
    """Форматирует UTC/aware datetime в московское время (МСК)."""
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    msk = aware.astimezone(MSK_TZ)
    return msk.strftime("%d.%m.%Y %H:%M МСК")


def get_quota_day_window(
    now_utc: datetime,
    reset_timezone: str = "America/Los_Angeles",
) -> tuple[datetime, datetime, str]:
    """Возвращает (начало текущих квотных суток UTC, следующий сброс UTC, строка сброса МСК)."""
    aware_now = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    tz = ZoneInfo(reset_timezone)
    local_now = aware_now.astimezone(tz)
    local_start = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    local_next = local_start + timedelta(days=1)

    start_utc = local_start.astimezone(timezone.utc)
    next_reset_utc = local_next.astimezone(timezone.utc)
    return start_utc, next_reset_utc, format_msk_datetime(next_reset_utc)


def evaluate_quota_request(
    policy: LLMQuotaPolicy,
    usage: LLMQuotaUsageSnapshot,
    *,
    category: QuotaCategory,
    now_utc: datetime | None = None,
    estimated_tokens: int = 0,
) -> LLMQuotaDecision:
    """Проверяет доступность квоты LLM с жёсткой защитой резерва под автоанализ.

    Ключевые инварианты:
    1. Модели с chat_only=True (например, локальная Qwen 3B) запрещены для category='auto'.
    2. Запросы из чата и ручных разборов (chat/manual) никогда не могут забрать
       зарезервированный пул reserved_for_auto_rpd / reserved_for_auto_rpm.
    3. Автоанализ (category='auto') имеет доступ к своему резерву и общему остатку.
    """
    current = now_utc or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)

    _, next_reset_utc, next_reset_msk = get_quota_day_window(
        current,
        reset_timezone=policy.reset_timezone,
    )

    chat_rpd_limit = max(0, policy.rpd_limit - policy.reserved_for_auto_rpd)
    total_rpd_remaining = max(0, policy.rpd_limit - usage.total_rpd_used)
    auto_reserve_remaining = max(0, policy.reserved_for_auto_rpd - usage.auto_rpd_used)
    chat_rpd_remaining = max(
        0,
        min(
            chat_rpd_limit - usage.interactive_rpd_used,
            total_rpd_remaining - auto_reserve_remaining,
        ),
    )
    auto_rpd_remaining = total_rpd_remaining
    rpm_remaining = max(0, policy.rpm_limit - usage.rpm_used)

    def _decision(allowed: bool, reason: str = "") -> LLMQuotaDecision:
        return LLMQuotaDecision(
            allowed=allowed,
            reason=reason,
            category=category,
            provider=policy.provider,
            model=policy.model,
            chat_rpd_limit=chat_rpd_limit,
            chat_rpd_remaining=chat_rpd_remaining,
            auto_rpd_reserved=policy.reserved_for_auto_rpd,
            auto_rpd_remaining=auto_rpd_remaining,
            total_rpd_remaining=total_rpd_remaining,
            rpm_remaining=rpm_remaining,
            next_reset_utc=next_reset_utc,
            next_reset_msk=next_reset_msk,
        )

    if not policy.enabled:
        return _decision(False, f"Модель {policy.provider}/{policy.model} отключена в политике квот.")

    if policy.chat_only and category == "auto":
        return _decision(
            False,
            f"Модель {policy.provider}/{policy.model} помечена как chat_only и запрещена для автоанализа.",
        )

    if policy.cooldown_until is not None:
        cooldown_aware = (
            policy.cooldown_until
            if policy.cooldown_until.tzinfo is not None
            else policy.cooldown_until.replace(tzinfo=timezone.utc)
        )
        if cooldown_aware > current:
            return _decision(
                False,
                f"Активен cooldown провайдера до {format_msk_datetime(cooldown_aware)}.",
            )

    if total_rpd_remaining <= 0:
        return _decision(
            False,
            f"Дневной лимит модели ({policy.rpd_limit} RPD) исчерпан. Сброс: {next_reset_msk}.",
        )

    if category in ("chat", "manual"):
        if chat_rpd_remaining <= 0:
            return _decision(
                False,
                (
                    f"Дневной пул чата/ручных разборов ({chat_rpd_limit} RPD) исчерпан: "
                    f"остаток ({auto_reserve_remaining} RPD) зарезервирован под автоанализ. "
                    f"Переключитесь на локальную модель или дождитесь сброса ({next_reset_msk})."
                ),
            )
        interactive_rpm_cap = max(0, policy.rpm_limit - policy.reserved_for_auto_rpm)
        if usage.rpm_used >= interactive_rpm_cap:
            return _decision(
                False,
                (
                    f"Минутный пул чата ({interactive_rpm_cap} RPM) занят; "
                    f"{policy.reserved_for_auto_rpm} RPM зарезервировано под автоанализ. Повторите через минуту."
                ),
            )
    else:
        if rpm_remaining <= 0:
            return _decision(
                False,
                f"Минутный лимит модели ({policy.rpm_limit} RPM) исчерпан. Повторите через минуту.",
            )

    if estimated_tokens > 0 and (usage.tpm_used + estimated_tokens) > policy.tpm_limit:
        return _decision(
            False,
            f"Превышен минутный лимит токенов ({policy.tpm_limit} TPM). Повторите через минуту.",
        )

    return _decision(True, "ok")
