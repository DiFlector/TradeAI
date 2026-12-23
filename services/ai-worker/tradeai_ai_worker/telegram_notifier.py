from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import text
from sqlalchemy.engine import Engine

from tradeai_shared.analytics_schemas import NotificationCategory, NotificationEvent
from tradeai_shared.llm_client import list_quota_decisions
from tradeai_shared.quota_manager import format_msk_datetime

logger = logging.getLogger("tradeai.telegram_notifier")
MSK_TZ = ZoneInfo("Europe/Moscow")

CATEGORY_TAGS: dict[NotificationCategory, str] = {
    "critical": "[КРИТИЧНО]",
    "trade": "[СДЕЛКА]",
    "news": "[НОВОСТЬ]",
    "ai": "[AI]",
    "risk": "[РИСК]",
    "digest": "[СВОДКА]",
}

# Паттерны секретов, которые гарантированно вырезаются перед отправкой в Telegram
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{8,12}:[A-Za-z0-9_-]{25,}\b"),  # Telegram bot token
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),  # Google API key
    re.compile(r"\bAQ\.[0-9A-Za-z_-]{20,}\b"),  # Google Cloud/Vertex Express key
    re.compile(r"\bsk-[0-9A-Za-z_-]{16,}\b"),  # OpenAI / DeepSeek key
    re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*\S+"),
)


def strip_secrets_from_notification(message: str) -> str:
    """Гарантирует отсутствие ключей, токенов и паролей в тексте уведомления."""
    cleaned = message
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("***REDACTED***", cleaned)
    return cleaned


def is_quiet_hours_msk(
    now_utc: datetime,
    *,
    start_hour_msk: int = 23,
    end_hour_msk: int = 7,
) -> bool:
    """Проверяет, попадает ли текущее время в тихие часы по МСК."""
    aware = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    hour_msk = aware.astimezone(MSK_TZ).hour
    if start_hour_msk > end_hour_msk:
        return hour_msk >= start_hour_msk or hour_msk < end_hour_msk
    return start_hour_msk <= hour_msk < end_hour_msk


def format_notification_text(event: NotificationEvent, *, now_utc: datetime | None = None) -> str:
    tag = CATEGORY_TAGS.get(event.category, "[ИНФО]")
    ts_str = format_msk_datetime(now_utc or datetime.now(timezone.utc))
    raw = f"{tag} {event.title}\n{event.body}\n\nВремя: {ts_str}"
    return strip_secrets_from_notification(raw)[:3900]


def format_trade_open_event(trade: dict[str, Any]) -> NotificationEvent:
    pair = str(trade["pair"])
    tid = trade["id"]
    open_rate = float(trade["open_rate"])
    amount = float(trade["amount"])
    stake = float(trade["stake_amount"])
    sl = trade.get("stop_loss")
    strategy = trade.get("strategy") or "—"
    body = (
        f"Пара: {pair} (DRY-RUN · Spot)\n"
        f"Вход: {open_rate} | Объём: {amount} ({stake:.2f} USDT)\n"
        f"Stop-Loss: {sl if sl else 'по стратегии'} | Стратегия: {strategy}"
    )
    return NotificationEvent(
        category="trade",
        dedup_key=f"trade_open:{tid}",
        title=f"Открыта сделка #{tid} · {pair}",
        body=body,
    )


def format_trade_close_event(trade: dict[str, Any]) -> NotificationEvent:
    pair = str(trade["pair"])
    tid = trade["id"]
    open_rate = float(trade["open_rate"])
    close_rate = float(trade.get("close_rate") or open_rate)
    pnl_abs = float(trade.get("close_profit_abs") or 0.0)
    pnl_pct = float(trade.get("close_profit") or 0.0) * 100.0
    reason = trade.get("exit_reason") or "по стратегии"
    body = (
        f"Пара: {pair} (DRY-RUN · Spot)\n"
        f"Цена: {open_rate} -> {close_rate}\n"
        f"Итог PnL: {pnl_abs:+.2f} USDT ({pnl_pct:+.2f}%)\n"
        f"Причина выхода: {reason}"
    )
    return NotificationEvent(
        category="trade",
        dedup_key=f"trade_close:{tid}",
        title=f"Закрыта сделка #{tid} · {pair} ({pnl_pct:+.2f}%)",
        body=body,
    )


def format_high_news_event(news: dict[str, Any]) -> NotificationEvent:
    syms = ", ".join(news.get("related_symbols") or []) or "крипторынок"
    body = (
        f"Монеты: {syms} | Тональность: {news.get('sentiment', 'neutral')} | Источник: {news.get('source', 'news')}\n"
        f"{news.get('title', '')}\n"
        f"Действие: {'поставлена в очередь перепроверки' if news.get('recheck_triggered') else 'справочное уведомление'}."
    )
    return NotificationEvent(
        category="news",
        dedup_key=f"news_high:{news['dedup_hash'][:24]}",
        title=f"Критичная новость ({syms})",
        body=body,
    )


def format_scanner_setup_event(item: dict[str, Any]) -> NotificationEvent:
    sym = str(item["symbol"])
    score = float(item["score"])
    reasons = "; ".join((item.get("reasons") or [])[:3])
    body = (
        f"Рейтинг: {score:.1f}/100 | Режим: {item.get('market_regime', '—')} | Цена: {item.get('price')}\n"
        f"Причины: {reasons}"
    )
    return NotificationEvent(
        category="ai",
        dedup_key=f"scanner_setup:{sym}:{int(score // 5) * 5}",
        title=f"Сильный сетап сканера · {sym} ({score:.1f}/100)",
        body=body,
    )


def format_ai_signal_event(rec: dict[str, Any]) -> NotificationEvent:
    sym = str(rec["symbol"])
    action = str(rec["action"])
    conf = int(float(rec.get("confidence") or 0.0) * 100)
    body = (
        f"Сигнал: {action} (уверенность: {conf}%, модель: {rec.get('provider')}/{rec.get('model')})\n"
        f"Вход: {rec.get('entry_price') or '—'} | SL: {rec.get('stop_loss') or '—'} | "
        f"TP: {rec.get('take_profit') or '—'} | R:R: {rec.get('risk_reward_ratio') or '—'}\n"
        f"Risk Check: {'ПРОЙДЕН' if rec.get('risk_check_passed') else 'НЕ ПРОЙДЕН'}\n"
        f"{str(rec.get('reasoning') or '')[:320]}"
    )
    return NotificationEvent(
        category="ai",
        dedup_key=f"ai_signal:{rec['id']}",
        title=f"AI-сигнал {action} · {sym}",
        body=body,
    )


def _send_telegram_http(token: str, chat_id: str, text_message: str, timeout: float = 8.0) -> None:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps(
        {
            "chat_id": chat_id,
            "text": text_message,
            "disable_web_page_preview": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        proxy = os.getenv("TELEGRAM_HTTPS_PROXY", "").strip()
        if proxy:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": proxy}))
            response = opener.open(req, timeout=timeout)
        else:
            response = urllib.request.urlopen(req, timeout=timeout)
        with response as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if not body.get("ok"):
                raise RuntimeError(f"Telegram API ok=false: {body.get('description')}")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Telegram HTTP {exc.code}") from exc


def get_allowed_telegram_chat_ids() -> list[str]:
    """Парсит список разрешённых Telegram user/chat ID из TELEGRAM_ALLOWED_USER_IDS (JSON-массив или CSV)."""
    raw_list = os.getenv("TELEGRAM_ALLOWED_USER_IDS", "").strip()
    ids: list[str] = []
    if raw_list:
        if raw_list.startswith("["):
            try:
                parsed = json.loads(raw_list)
                if isinstance(parsed, list):
                    ids = [str(item).strip() for item in parsed if str(item).strip()]
            except json.JSONDecodeError:
                ids = []
        else:
            ids = [part.strip() for part in raw_list.split(",") if part.strip()]
    if not ids:
        fallback = os.getenv("TELEGRAM_CHAT_ID", "").strip()
        if fallback:
            ids = [fallback]
    # Сохраняем порядок и убираем дубли
    return list(dict.fromkeys(ids))


def send_notification(
    engine: Engine,
    event: NotificationEvent,
    *,
    cooldown_minutes: int = 30,
    quiet_hours_enabled: bool = True,
    now_utc: datetime | None = None,
    transport_override: Any | None = None,
) -> str:
    """Отправляет уведомление в Telegram только разрешённым пользователям с дедупликацией и аудитом."""
    current = now_utc or datetime.now(timezone.utc)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    allowed_chat_ids = get_allowed_telegram_chat_ids()

    formatted = format_notification_text(event, now_utc=current)
    preview = formatted[:280]

    # 1. Антиспам-дедупликация по dedup_key
    cutoff = current - timedelta(minutes=cooldown_minutes)
    with engine.connect() as conn:
        dup = conn.execute(
            text(
                """
                SELECT 1 FROM app.notification_logs
                WHERE dedup_key = :key
                  AND status = 'sent'
                  AND created_at >= :cutoff
                LIMIT 1
                """
            ),
            {"key": event.dedup_key, "cutoff": cutoff},
        ).first()

    if dup is not None:
        _log_notification(engine, event, preview, status="suppressed_cooldown")
        return "suppressed_cooldown"

    # 2. Тихие часы (critical и trade всегда проходят)
    if quiet_hours_enabled and event.category not in ("critical", "trade") and is_quiet_hours_msk(current):
        _log_notification(engine, event, preview, status="suppressed_quiet")
        return "suppressed_quiet"

    # 3. Отправка строго разрешённым chat_id
    if transport_override is None and (not token or not allowed_chat_ids):
        _log_notification(
            engine,
            event,
            preview,
            status="failed",
            error_message="TELEGRAM_BOT_TOKEN или TELEGRAM_ALLOWED_USER_IDS не заданы.",
        )
        return "failed"

    try:
        if transport_override is not None:
            transport_override(formatted)
        else:
            for cid in allowed_chat_ids:
                _send_telegram_http(token, cid, formatted)
        _log_notification(engine, event, preview, status="sent")
        return "sent"
    except Exception as exc:
        err = strip_secrets_from_notification(str(exc))[:300]
        logger.warning("Ошибка отправки Telegram (%s): %s", event.dedup_key, err)
        _log_notification(engine, event, preview, status="failed", error_message=err)
        return "failed"


def _log_notification(
    engine: Engine,
    event: NotificationEvent,
    preview: str,
    *,
    status: str,
    error_message: str = "",
) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO app.notification_logs (
                    channel, category, dedup_key, title, message_preview, status, error_message
                )
                VALUES (:channel, :category, :dedup_key, :title, :preview, :status, :err)
                """
            ),
            {
                "channel": event.channel,
                "category": event.category,
                "dedup_key": event.dedup_key,
                "title": event.title[:200],
                "preview": preview,
                "status": status,
                "err": error_message[:400],
            },
        )


def build_daily_digest_event(engine: Engine, *, now_utc: datetime | None = None) -> NotificationEvent:
    """Собирает ежедневную сводку в 21:00 МСК (PnL, позиции, риски, Топ-3 сканера, Fear & Greed, квота ИИ)."""
    current = now_utc or datetime.now(timezone.utc)
    today_msk = current.astimezone(MSK_TZ).date().isoformat()
    with engine.connect() as conn:
        open_cnt = 0
        day_pnl = 0.0
        try:
            open_cnt = int(
                conn.execute(text("SELECT COUNT(*) FROM freqtrade.trades WHERE is_open = TRUE")).scalar_one() or 0
            )
            day_pnl = float(
                conn.execute(
                    text(
                        "SELECT COALESCE(SUM(close_profit_abs), 0) FROM freqtrade.trades "
                        "WHERE is_open = FALSE AND close_date >= NOW() - INTERVAL '24 hours'"
                    )
                ).scalar_one()
                or 0.0
            )
        except Exception:
            pass

        rs = conn.execute(
            text("SELECT kill_switch_active, max_open_trades FROM app.runtime_settings WHERE id = 1")
        ).mappings().first()

        top3 = conn.execute(
            text(
                """
                SELECT sr.symbol, sr.score, sr.market_regime
                FROM app.scanner_results sr
                JOIN (
                    SELECT id FROM app.scanner_runs
                    WHERE timeframe = '4h' AND status = 'completed'
                    ORDER BY created_at DESC LIMIT 1
                ) lr ON lr.id = sr.run_id
                ORDER BY sr.score DESC
                LIMIT 3
                """
            )
        ).mappings().all()

        fng = conn.execute(
            text(
                "SELECT metadata FROM app.news_items WHERE source = 'fear_and_greed' "
                "ORDER BY published_at DESC LIMIT 1"
            )
        ).mappings().first()

        quotas = list_quota_decisions(conn, category="chat", now_utc=current)

    fng_txt = "—"
    if fng and fng["metadata"]:
        fng_txt = f"{fng['metadata'].get('fear_greed_value', '—')}/100 ({fng['metadata'].get('fear_greed_label', '—')})"

    top_txt = ", ".join(f"{r['symbol']} ({r['score']:.0f})" for r in top3) if top3 else "нет данных"
    ks_txt = "АКТИВЕН" if (rs and rs["kill_switch_active"]) else "выкл"
    max_t = rs["max_open_trades"] if rs else 20

    q_line = "—"
    gem = next((q for q in quotas if q["policy"]["provider"] == "gemini"), None)
    if gem:
        q_line = (
            f"Чат {gem['decision']['chat_rpd_remaining']}/{gem['decision']['chat_rpd_limit']} RPD, "
            f"Авто-резерв {gem['decision']['auto_rpd_reserved']} RPD"
        )

    body = (
        f"PnL закрытых за 24ч: {day_pnl:+.2f} USDT | Открытых позиций: {open_cnt}/{max_t}\n"
        f"Kill Switch: {ks_txt} | Fear & Greed: {fng_txt}\n"
        f"Топ-3 сканера (4ч): {top_txt}\n"
        f"Квота ИИ: {q_line}"
    )
    return NotificationEvent(
        category="digest",
        dedup_key=f"daily_digest:{today_msk}",
        title=f"Ежедневная сводка TradeAI · {today_msk}",
        body=body,
    )


def poll_and_dispatch_alerts(engine: Engine, *, now_utc: datetime | None = None) -> int:
    """Единый цикл проверки событий обоих контуров и отправки в Telegram."""
    if not os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or not get_allowed_telegram_chat_ids():
        return 0

    current = now_utc or datetime.now(timezone.utc)
    sent_count = 0
    events: list[tuple[NotificationEvent, int]] = []

    with engine.connect() as conn:
        # 1. Новые сделки Freqtrade за последние 15 минут
        try:
            recent_open = conn.execute(
                text(
                    """
                    SELECT id, pair, amount, open_rate, stake_amount, stop_loss, strategy, open_date
                    FROM freqtrade.trades
                    WHERE is_open = TRUE AND open_date >= NOW() - INTERVAL '15 minutes'
                    ORDER BY id DESC LIMIT 5
                    """
                )
            ).mappings().all()
            for t in recent_open:
                events.append((format_trade_open_event(dict(t)), 1440))

            recent_closed = conn.execute(
                text(
                    """
                    SELECT id, pair, open_rate, close_rate, close_profit, close_profit_abs, exit_reason
                    FROM freqtrade.trades
                    WHERE is_open = FALSE AND close_date >= NOW() - INTERVAL '15 minutes'
                    ORDER BY id DESC LIMIT 5
                    """
                )
            ).mappings().all()
            for t in recent_closed:
                events.append((format_trade_close_event(dict(t)), 1440))
        except Exception:
            pass

    # 2. Ежедневная сводка в 21:00 МСК
    now_msk = current.astimezone(MSK_TZ)
    if now_msk.hour == 21:
        events.append((build_daily_digest_event(engine, now_utc=current), 1380))

    for ev, cd_min in events:
        st = send_notification(engine, ev, cooldown_minutes=cd_min, now_utc=current)
        if st == "sent":
            sent_count += 1

    return sent_count
