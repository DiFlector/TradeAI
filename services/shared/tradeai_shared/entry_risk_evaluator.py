from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence

from sqlalchemy import text

from tradeai_shared.risk_context_contract import risk_config_fingerprint, risk_state_fingerprint
from tradeai_shared.risk_guard import (
    InstrumentRules,
    RiskLimits,
    RiskSnapshot,
    evaluate_entry_risk,
)

logger = logging.getLogger("tradeai.entry_risk_evaluator")


def _parse_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.utcoffset() is not None else None
    if isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            return dt.astimezone(timezone.utc) if dt.utcoffset() is not None else None
        except ValueError:
            return None
    return None


def evaluate_precomputed_entry_risk(
    *,
    pair: str,
    amount: float,
    rate: float,
    now_utc: datetime,
    runtime_settings: Mapping[str, Any] | None,
    risk_context: Mapping[str, Any] | None,
    local_wallets: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]] | None,
    local_trades: Sequence[Mapping[str, Any]] | None,
    local_config: Mapping[str, Any],
    actual_whitelist: Sequence[str],
    last_closed_candle_ts: datetime | None,
    duplicate_signal: bool = False,
    max_context_age_seconds: int = 60,
    max_candle_age_seconds: int = 4 * 3600 + 25 * 60,
) -> tuple[bool, list[str], int | None]:
    """Сверяет предварительно собранный риск-снимок с фактическим состоянием Freqtrade и вызывает risk_guard."""
    now = _parse_utc(now_utc)
    if now is None:
        return False, ["Некорректная метка времени UTC при проверке входа."], None

    if not isinstance(runtime_settings, Mapping):
        return False, ["Настройки оператора недоступны (fail-closed)."], None

    if not isinstance(risk_context, Mapping):
        return False, ["Предварительный риск-снимок недоступен (fail-closed)."], None

    context_id = risk_context.get("id")
    ctx_id_int = context_id if type(context_id) is int and context_id > 0 else None
    if ctx_id_int is None:
        return False, ["Отсутствует идентификатор риск-снимка."], None

    observed = _parse_utc(risk_context.get("observed_at"))
    expires = _parse_utc(risk_context.get("expires_at"))
    if observed is None or expires is None or not (observed <= now < expires):
        return False, ["Риск-снимок устарел или имеет некорректный срок действия."], ctx_id_int
    if (now - observed).total_seconds() > max_context_age_seconds:
        return False, ["Риск-снимок старше допустимого окна свежести (60с)."], ctx_id_int

    if risk_context.get("environment") != "dry_run":
        return False, ["Окружение риск-снимка не подтверждено как dry_run."], ctx_id_int

    if risk_context.get("data_ready") is not True:
        ctx_reasons = risk_context.get("reasons")
        reasons = [r for r in ctx_reasons if isinstance(r, str) and r] if isinstance(ctx_reasons, list) else []
        if not reasons:
            reasons = ["Риск-данные и исторический максимум портфеля не подтверждены."]
        return False, reasons, ctx_id_int

    # Сверка отпечатков виртуального состояния и конфигурации Freqtrade
    if local_wallets is None or local_trades is None:
        return False, ["Нет полного фактического состояния балансов/позиций Freqtrade для сверки."], ctx_id_int

    try:
        actual_state_fp = risk_state_fingerprint(local_wallets, local_trades)
        actual_cfg_fp = risk_config_fingerprint(local_config, actual_whitelist)
    except ValueError as exc:
        return False, [f"Ошибка сверки состояния Freqtrade: {exc}"], ctx_id_int

    if actual_state_fp != risk_context.get("state_fingerprint"):
        return False, ["Расхождение виртуального состояния Freqtrade со снимком риска (баланс/позиции/ордера)."], ctx_id_int
    if actual_cfg_fp != risk_context.get("config_fingerprint"):
        return False, ["Расхождение конфигурации Freqtrade со снимком риска."], ctx_id_int

    # Извлечение правил пары Bybit Spot и спреда из снимка
    instruments_map = risk_context.get("instruments")
    raw_inst = instruments_map.get(pair) if isinstance(instruments_map, Mapping) else None
    instrument_rules: InstrumentRules | None = None
    if isinstance(raw_inst, Mapping):
        inst_obs = _parse_utc(raw_inst.get("observed_at"))
        try:
            if inst_obs is not None:
                instrument_rules = InstrumentRules(
                    pair=str(raw_inst.get("pair") or pair),
                    price_step=float(Decimal(str(raw_inst["price_step"]))),
                    amount_step=float(Decimal(str(raw_inst["amount_step"]))),
                    min_amount=float(Decimal(str(raw_inst["min_amount"]))),
                    min_notional=float(Decimal(str(raw_inst["min_notional"]))),
                    observed_at=inst_obs,
                )
        except (KeyError, InvalidOperation, ValueError, TypeError):
            instrument_rules = None

    spreads_map = risk_context.get("spreads")
    raw_spread = spreads_map.get(pair) if isinstance(spreads_map, Mapping) else None
    spread_pct: float | None = None
    if isinstance(raw_spread, Mapping):
        sp_obs = _parse_utc(raw_spread.get("observed_at"))
        if sp_obs is not None and sp_obs <= now and (now - sp_obs).total_seconds() <= max_context_age_seconds:
            try:
                spread_pct = float(raw_spread["spread_pct"])
            except (KeyError, ValueError, TypeError):
                spread_pct = None

    try:
        order_quote = float(Decimal(str(amount)) * Decimal(str(rate)))
    except (InvalidOperation, ValueError, TypeError):
        return False, ["Некорректная цена или объём виртуальной заявки."], ctx_id_int

    try:
        wallet_quote = float(local_config.get("dry_run_wallet") or 1000.0)
    except (TypeError, ValueError):
        wallet_quote = 1000.0
    if wallet_quote <= 0:
        wallet_quote = 1000.0
    scaled_order_limit = min(150.0, max(15.0, round(wallet_quote * 0.25, 2)))
    scaled_exposure_limit = min(1050.0, round(wallet_quote * 1.05, 2))

    limits = RiskLimits(
        allowed_pairs=frozenset(actual_whitelist),
        max_order_quote=scaled_order_limit,
        max_total_exposure_quote=scaled_exposure_limit,
        max_open_trades=int(runtime_settings.get("max_open_trades", 20)),
        max_daily_loss_pct=float(runtime_settings.get("max_daily_loss_pct", 3.0)),
        max_drawdown_pct=float(runtime_settings.get("max_drawdown_pct", 10.0)),
        max_candle_age_seconds=max_candle_age_seconds,
    )

    snapshot = RiskSnapshot(
        pair=pair,
        order_quote=order_quote,
        order_price=float(rate),
        order_amount=float(amount),
        now_utc=now,
        last_candle_ts=last_closed_candle_ts,
        kill_switch_active=bool(runtime_settings.get("kill_switch_active", True)),
        entries_enabled=bool(runtime_settings.get("dry_run_entries_enabled", False)),
        open_trades_count=len(local_trades),
        current_exposure_quote=risk_context.get("exposure_quote"),
        daily_loss_pct=risk_context.get("daily_loss_pct"),
        current_drawdown_pct=risk_context.get("drawdown_pct"),
        spread_pct=spread_pct,
        exchange_healthy=True,
        state_known=True,
        duplicate_signal=duplicate_signal,
        instrument=instrument_rules,
    )
    decision = evaluate_entry_risk(snapshot, limits)
    return decision.allowed, decision.reasons, ctx_id_int


def record_risk_entry_decision(
    bind: Any,
    *,
    pair: str,
    risk_context_id: int | None,
    checked_at: datetime,
    allowed: bool,
    reasons: list[str],
    entry_tag: str | None = None,
    ttl_seconds: int = 300,
) -> None:
    """Записывает фактическое решение Freqtrade о входе в freqtrade.risk_entry_decisions."""
    checked = _parse_utc(checked_at) or datetime.now(timezone.utc)
    expires = checked + timedelta(seconds=ttl_seconds)
    try:
        with bind.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO freqtrade.risk_entry_decisions (
                        pair, risk_context_id, checked_at, expires_at, allowed, reasons, entry_tag
                    )
                    VALUES (
                        :pair, :ctx_id, :checked_at, :expires_at, :allowed, CAST(:reasons AS jsonb), :tag
                    )
                    """
                ),
                {
                    "pair": pair,
                    "ctx_id": risk_context_id,
                    "checked_at": checked,
                    "expires_at": expires,
                    "allowed": allowed,
                    "reasons": json.dumps(reasons, ensure_ascii=False),
                    "tag": entry_tag,
                },
            )
    except Exception as exc:
        logger.debug("Не удалось записать freqtrade.risk_entry_decisions (%s)", type(exc).__name__)


def reconcile_ai_signal_claims(
    bind: Any,
    *,
    trades_by_tag: Mapping[str, int],
    now_utc: datetime | None = None,
    unresolved_after_seconds: int = 120,
) -> dict[str, int]:
    """Сверяет записи claimed в freqtrade.ai_signal_consumptions с фактическими сделками Freqtrade.

    Неизвестный результат помечается unresolved и никогда не повторяется автоматически.
    """
    now = _parse_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
    assert now is not None
    counts = {"matched": 0, "unresolved": 0, "pending": 0}
    with bind.begin() as conn:
        rows = conn.execute(
            text(
                """
                SELECT analysis_id, pair, claimed_at
                FROM freqtrade.ai_signal_consumptions
                WHERE reconciliation_status = 'claimed'
                ORDER BY claimed_at ASC
                """
            )
        ).mappings().all()

        for row in rows:
            aid = int(row["analysis_id"])
            tag = f"ai_{aid}"
            matched_trade_id = trades_by_tag.get(tag)
            if matched_trade_id is not None:
                conn.execute(
                    text(
                        """
                        UPDATE freqtrade.ai_signal_consumptions
                        SET reconciliation_status = 'matched',
                            trade_id = :tid,
                            reconciled_at = NOW()
                        WHERE analysis_id = :aid AND reconciliation_status = 'claimed'
                        """
                    ),
                    {"tid": int(matched_trade_id), "aid": aid},
                )
                counts["matched"] += 1
            else:
                claimed_at = _parse_utc(row["claimed_at"])
                age = (now - claimed_at).total_seconds() if claimed_at is not None else unresolved_after_seconds
                if age >= unresolved_after_seconds:
                    conn.execute(
                        text(
                            """
                            UPDATE freqtrade.ai_signal_consumptions
                            SET reconciliation_status = 'unresolved',
                                reconciled_at = NOW()
                            WHERE analysis_id = :aid AND reconciliation_status = 'claimed'
                            """
                        ),
                        {"aid": aid},
                    )
                    counts["unresolved"] += 1
                else:
                    counts["pending"] += 1
    return counts
