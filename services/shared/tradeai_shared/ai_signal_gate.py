from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

AISignalMode = Literal["off", "veto", "signal", "confluence", "hybrid"]
EntrySourceType = Literal["technical", "ai"]


class AISignalGateInput(BaseModel):
    symbol: str
    mode: AISignalMode = "off"
    entry_type: EntrySourceType = "technical"
    now_utc: datetime
    ai_state_known: bool = True
    ai_worker_healthy: bool = True
    has_high_negative_news: bool = False
    high_negative_news_title: str = ""
    analysis_id: int | None = None
    analysis_action: Literal["BUY", "SELL", "HOLD"] | None = None
    analysis_confidence: float | None = None
    analysis_risk_check_passed: bool = False
    analysis_expires_at: datetime | None = None
    min_confidence: float = Field(default=0.60, ge=0.0, le=1.0)


class AISignalGateDecision(BaseModel):
    allowed: bool
    mode: AISignalMode
    vetoed: bool = False
    signal_triggered: bool = False
    ai_score_delta: int = 0
    analysis_id: int | None = None
    analysis_action: Literal["BUY", "SELL", "HOLD"] | None = None
    analysis_created_at: datetime | None = None
    analysis_expires_at: datetime | None = None
    market_spread_pct: float | None = None
    market_volume_24h_usdt: float | None = None
    reason: str = ""


def _ensure_utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def evaluate_ai_signal_gate(inp: AISignalGateInput) -> AISignalGateDecision:
    """Строго fail-closed оценка допуска входа в Freqtrade с учётом AI-сигнала, TTL и новостей.

    - Режим 'off': технические входы не фильтруются ИИ; AI-инициированные входы запрещены.
    - Режим 'veto' (2А): блокирует вход при критическом негативе, отказе ai-worker,
      просроченном TTL, HOLD/SELL или проваленном risk_check.
    - Режим 'signal' (2Б): разрешает вход только при свежем валидном BUY-сигнале с
      risk_check_passed=True, confidence >= min_confidence и без критических негативных новостей.
    - Режим 'confluence': сохраняет fail-closed защиту по ai-worker и структурному негативу Qwen,
      и возвращает аддитивный балл ai_score_delta (+1 на свежий валидный BUY, 0 на HOLD/нет анализа, -1 на SELL).
    - Режим 'hybrid': для technical работает как 'confluence' (ai_score_delta +1/0/-1), а для ai
      работает как 'signal' (независимый наблюдательный AI-рукав s5_ai_direct).
    """
    now_utc = _ensure_utc(inp.now_utc)

    if inp.mode == "off":
        if inp.entry_type == "ai":
            return AISignalGateDecision(
                allowed=False,
                mode="off",
                reason="AI-сигналы отключены (ai_signal_mode='off').",
            )
        return AISignalGateDecision(
            allowed=True,
            mode="off",
            reason="Режим AI-фильтра выключен ('off'): разрешён стандартный технический вход.",
        )

    # Общие fail-closed проверки для режимов 'veto', 'signal' и 'confluence'
    if not inp.ai_state_known or not inp.ai_worker_healthy:
        return AISignalGateDecision(
            allowed=False,
            mode=inp.mode,
            vetoed=True,
            reason="Fail-closed: состояние AI-контура неизвестно или ai-worker недоступен/устарел.",
        )

    if inp.has_high_negative_news:
        note = f" ({inp.high_negative_news_title[:100]})" if inp.high_negative_news_title else ""
        return AISignalGateDecision(
            allowed=False,
            mode=inp.mode,
            vetoed=True,
            analysis_id=inp.analysis_id,
            reason=f"Вето по критичной негативной новости (impact=high){note}.",
        )

    if inp.mode in ("confluence", "hybrid") and not (inp.mode == "hybrid" and inp.entry_type == "ai"):
        if inp.entry_type == "ai":
            return AISignalGateDecision(
                allowed=False,
                mode="confluence",
                vetoed=True,
                reason="Режим confluence использует AI как балл подтверждения (+1/-1), а не как прямой инициатор.",
            )
        delta = 0
        note = "нет актуального AI-разбора (балл=0)"
        if inp.analysis_id is not None and inp.analysis_action is not None:
            conf = inp.analysis_confidence if inp.analysis_confidence is not None else 0.0
            if inp.analysis_action == "SELL":
                delta = -1
                note = f"AI #{inp.analysis_id} SELL (балл=-1)"
            elif (
                inp.analysis_action == "BUY"
                and inp.analysis_risk_check_passed
                and math.isfinite(conf)
                and conf >= inp.min_confidence
            ):
                delta = 1
                note = f"AI #{inp.analysis_id} BUY conf={conf:.2f} (балл=+1)"
            else:
                note = f"AI #{inp.analysis_id} {inp.analysis_action} (балл=0)"
        return AISignalGateDecision(
            allowed=True,
            mode=inp.mode,
            vetoed=False,
            ai_score_delta=delta,
            analysis_id=inp.analysis_id,
            reason=f"Режим {inp.mode}: структурных новостных вето нет; {note}.",
        )

    if inp.mode == "veto":
        if inp.entry_type == "ai":
            return AISignalGateDecision(
                allowed=False,
                mode="veto",
                vetoed=True,
                reason="Режим 2А (veto) не инициирует AI-входы.",
            )
        if inp.analysis_id is None or inp.analysis_action is None:
            return AISignalGateDecision(
                allowed=True,
                mode="veto",
                vetoed=False,
                reason=f"Режим 2А: активного AI-вето по {inp.symbol} нет (ai-worker здоров, критичного негатива нет).",
            )
        if inp.analysis_action != "BUY":
            return AISignalGateDecision(
                allowed=False,
                mode="veto",
                vetoed=True,
                analysis_id=inp.analysis_id,
                reason=f"AI вето: актуальная оценка по {inp.symbol} — {inp.analysis_action} (не BUY).",
            )
        if not inp.analysis_risk_check_passed:
            return AISignalGateDecision(
                allowed=False,
                mode="veto",
                vetoed=True,
                analysis_id=inp.analysis_id,
                reason=f"AI-сигнал #{inp.analysis_id} не прошёл независимую проверку risk_check (R:R / уровни).",
            )
        return AISignalGateDecision(
            allowed=True,
            mode="veto",
            vetoed=False,
            analysis_id=inp.analysis_id,
            reason=f"Режим 2А: AI вето-фильтр пройден (валидный BUY #{inp.analysis_id}).",
        )

    # Режим 'signal' (2Б) и AI-ветка 'hybrid': требуется свежий валидный BUY с TTL и risk_check
    if inp.analysis_id is None or inp.analysis_action is None or inp.analysis_expires_at is None:
        return AISignalGateDecision(
            allowed=False,
            mode=inp.mode,
            vetoed=True,
            reason=f"Fail-closed: отсутствует актуальный AI-разбор для {inp.symbol}.",
        )

    expires_utc = _ensure_utc(inp.analysis_expires_at)
    if expires_utc <= now_utc:
        return AISignalGateDecision(
            allowed=False,
            mode=inp.mode,
            vetoed=True,
            analysis_id=inp.analysis_id,
            reason=f"Fail-closed: AI-сигнал #{inp.analysis_id} просрочен по TTL.",
        )

    if inp.analysis_action != "BUY":
        return AISignalGateDecision(
            allowed=False,
            mode=inp.mode,
            vetoed=True,
            analysis_id=inp.analysis_id,
            reason=f"AI вето: актуальная оценка по {inp.symbol} — {inp.analysis_action} (не BUY).",
        )

    if not inp.analysis_risk_check_passed:
        return AISignalGateDecision(
            allowed=False,
            mode=inp.mode,
            vetoed=True,
            analysis_id=inp.analysis_id,
            reason=f"AI-сигнал #{inp.analysis_id} не прошёл независимую проверку risk_check (R:R / уровни).",
        )

    conf = inp.analysis_confidence if inp.analysis_confidence is not None else 0.0
    if not math.isfinite(conf) or conf < inp.min_confidence:
        return AISignalGateDecision(
            allowed=False,
            mode=inp.mode,
            vetoed=True,
            analysis_id=inp.analysis_id,
            reason=f"Уверенность AI-сигнала ({conf:.2f}) ниже порога {inp.min_confidence:.2f}.",
        )
    prefix = "Режим hybrid (AI-рукав)" if inp.mode == "hybrid" else "Режим 2Б"
    return AISignalGateDecision(
        allowed=True,
        mode=inp.mode,
        signal_triggered=True,
        analysis_id=inp.analysis_id,
        reason=f"{prefix}: подтверждён свежий AI-сигнал BUY #{inp.analysis_id} (conf={conf:.2f}).",
    )
