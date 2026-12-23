"""Read-only сбор наблюдений виртуального портфеля Freqtrade.

Сборщик пишет только отдельные снимки; он не подтверждает исторический пик,
не включает входы и не обращается к приватному API биржи.
"""
from __future__ import annotations

import json
import asyncio
import logging
import math
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import text
from sqlalchemy.engine import Engine

from tradeai_backend.config import settings
from tradeai_shared.config_guard import load_and_validate_config
from tradeai_shared.risk_context_contract import risk_config_fingerprint, risk_state_fingerprint
from tradeai_shared.risk_valuation import (
    EquityEvidence,
    PositionMark,
    VirtualPortfolio,
    assess_virtual_portfolio,
)

logger = logging.getLogger("tradeai.risk_collector")


class RiskEvidenceError(ValueError):
    """Достоверный снимок не получен; торговать по нему нельзя."""


def _decimal(value: Any) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise RiskEvidenceError("Отсутствует число из Freqtrade.")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise RiskEvidenceError("Некорректное число из Freqtrade.") from None
    if not number.is_finite() or number < 0:
        raise RiskEvidenceError("Некорректное число из Freqtrade.")
    return number


def _local_freqtrade_url(raw: str) -> str:
    parsed = urlparse(raw)
    if parsed.scheme != "http" or parsed.hostname not in {"freqtrade", "localhost", "127.0.0.1", "::1"} or parsed.username or parsed.password:
        raise RiskEvidenceError("Freqtrade API должен находиться во внутренней сети или на localhost.")
    return raw.rstrip("/")


def _wallets(payload: Any) -> dict[str, tuple[Decimal, Decimal, Decimal]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("currencies"), list):
        raise RiskEvidenceError("Нет полного виртуального баланса Freqtrade.")
    wallets: dict[str, tuple[Decimal, Decimal, Decimal]] = {}
    for row in payload["currencies"]:
        if not isinstance(row, dict) or not isinstance(row.get("currency"), str):
            raise RiskEvidenceError("Некорректная валюта виртуального баланса.")
        currency = row["currency"].upper()
        if not currency or currency in wallets:
            raise RiskEvidenceError("Дублирующаяся валюта виртуального баланса.")
        free, used, total = (_decimal(row.get(k)) for k in ("free", "used", "balance"))
        if abs(free + used - total) > Decimal("0.00000001"):
            raise RiskEvidenceError("Несогласованные free, used и total виртуального баланса.")
        wallets[currency] = (free, used, total)
    return wallets


def _trades(payload: Any, pairs: set[str]) -> tuple[dict[str, Decimal], bool, Decimal, tuple]:
    if not isinstance(payload, list):
        raise RiskEvidenceError("Нет полного списка виртуальных позиций.")
    positions: dict[str, Decimal] = {}
    open_buy = False
    pending_buy_minimum = Decimal("0")
    signatures = []
    ids: set[int] = set()
    for trade in payload:
        if not isinstance(trade, dict) or type(trade.get("trade_id")) is not int:
            raise RiskEvidenceError("Некорректная виртуальная позиция.")
        tid, pair = trade["trade_id"], trade.get("pair")
        if tid in ids or pair not in pairs or ":" in pair or trade.get("is_open") is not True or trade.get("is_short") is not False:
            raise RiskEvidenceError("Виртуальные позиции несовместимы со spot whitelist.")
        ids.add(tid)
        if trade.get("leverage") not in (None, 1, 1.0):
            raise RiskEvidenceError("Позиция с плечом не поддерживается.")
        amount = _decimal(trade.get("amount"))
        base = pair.split("/")[0]
        if base in positions:
            raise RiskEvidenceError("Две позиции одной базовой валюты невозможно сверить.")
        positions[base] = amount
        orders = trade.get("orders")
        if not isinstance(orders, list) or type(trade.get("has_open_orders")) is not bool:
            raise RiskEvidenceError("Нет полного состояния ордеров виртуальной позиции.")
        live_orders = []
        for order in orders:
            if not isinstance(order, dict) or type(order.get("is_open")) is not bool:
                raise RiskEvidenceError("Некорректный виртуальный ордер.")
            if order["is_open"]:
                side = order.get("ft_order_side")
                if side not in ("buy", "sell", "stoploss") or not isinstance(order.get("order_id"), str):
                    raise RiskEvidenceError("Неизвестный открытый виртуальный ордер.")
                amount_order = _decimal(order.get("amount"))
                remaining = _decimal(order.get("remaining"))
                price = _decimal(order.get("safe_price"))
                if amount_order <= 0 or price <= 0 or remaining > amount_order:
                    raise RiskEvidenceError("Некорректные данные частичного исполнения.")
                open_buy = open_buy or side == "buy"
                if side == "buy":
                    pending_buy_minimum += remaining * price
                live_orders.append((order["order_id"], side, str(amount_order), str(remaining), str(price)))
        # Freqtrade считает has_open_orders без биржевых stoploss-ордеров.
        if any(order[1] != "stoploss" for order in live_orders) != trade["has_open_orders"]:
            raise RiskEvidenceError("Не удалось сверить открытые виртуальные ордера.")
        signatures.append((tid, pair, str(amount), tuple(sorted(live_orders))))
    return positions, open_buy, pending_buy_minimum, tuple(sorted(signatures))


async def collect_risk_evidence(engine: Engine, *, client: httpx.AsyncClient | None = None) -> dict[str, Any]:
    """Сохраняет согласованный snapshot; всегда оставляет peak неподтверждённым.

    Для интеграции вызывается по расписанию с backend Engine. При любом сбое
    возбуждает RiskEvidenceError и не записывает снимок.
    """
    try:
        effective, report = load_and_validate_config([settings.freqtrade_config_path], environment=settings.tradeai_env)
        if not report.ok or report.dry_run is not True or report.trading_mode != "spot" or report.exchange_name != "bybit":
            raise RiskEvidenceError("Конфигурация dry-run не подтверждена.")
        quote = effective.get("stake_currency")
        fee = effective.get("fee")
        if quote != "USDT" or not isinstance(fee, (int, float)) or isinstance(fee, bool) or not math.isfinite(fee) or not 0 <= fee < 1:
            raise RiskEvidenceError("В конфигурации не подтверждены USDT и комиссия.")
        auth = (settings.freqtrade_api_username, settings.freqtrade_api_password)
        if not all(auth):
            raise RiskEvidenceError("Внутренний read-only доступ к Freqtrade не настроен.")
        base = _local_freqtrade_url(settings.freqtrade_api_url)
        own_client = client is None
        if own_client:
            client = httpx.AsyncClient(timeout=6.0, trust_env=False)
        assert client is not None
        try:
            async def local(path: str) -> Any:
                response = await client.get(f"{base}/api/v1/{path}", auth=auth)
                response.raise_for_status()
                return response.json()

            config = await local("show_config")
            if (not isinstance(config, dict) or config.get("dry_run") is not True
                    or config.get("trading_mode") != "spot" or config.get("exchange") != "bybit"
                    or config.get("stake_currency") != quote):
                raise RiskEvidenceError("Работающий Freqtrade не подтвердил Bybit spot dry-run.")
            wallets = _wallets(await local("balance"))
            positions, open_buy, pending_buy_minimum, trade_signature = _trades(await local("status"), set(report.pair_whitelist))
            if quote not in wallets:
                raise RiskEvidenceError("В виртуальном балансе нет валюты USDT.")
            if (wallets[quote][1] > 0) != open_buy:
                raise RiskEvidenceError("Не совпадают заблокированные средства и открытые заявки на вход.")
            if wallets[quote][1] + Decimal("0.00000001") < pending_buy_minimum:
                raise RiskEvidenceError("Виртуальный резерв меньше незавершённых заявок на вход.")
            marks = []
            for base_currency, amount in positions.items():
                if amount == 0:
                    continue
                if base_currency not in wallets or abs(wallets[base_currency][2] - amount) > Decimal("0.00000001"):
                    raise RiskEvidenceError("Количество в виртуальной позиции не совпадает с балансом.")
                pair = f"{base_currency}/{quote}"
                if pair not in report.pair_whitelist:
                    raise RiskEvidenceError("Виртуальная валюта вне spot whitelist.")
                response = await client.get("https://api.bybit.com/v5/market/tickers", params={"category": "spot", "symbol": pair.replace("/", "")}, auth=None)
                response.raise_for_status()
                data = response.json()
                rows = (data.get("result") or {}).get("list") if isinstance(data, dict) else None
                if data.get("retCode") != 0 or not isinstance(rows, list) or len(rows) != 1 or rows[0].get("symbol") != pair.replace("/", ""):
                    raise RiskEvidenceError("Нет достоверной публичной котировки пары.")
                server_ms = _decimal(data.get("time"))
                tick_at = datetime.fromtimestamp(float(server_ms) / 1000, tz=timezone.utc)
                bid = _decimal(rows[0].get("bid1Price"))
                if bid <= 0:
                    raise RiskEvidenceError("Нет цены bid для оценки позиции.")
                marks.append(PositionMark(pair, float(amount), float(bid), tick_at))
            for currency, (_, _, total) in wallets.items():
                if currency != quote and total > 0 and currency not in positions:
                    raise RiskEvidenceError("Баланс содержит актив без сопоставленной виртуальной позиции.")
            if _wallets(await local("balance")) != wallets:
                raise RiskEvidenceError("Виртуальный баланс изменился во время сбора.")
            positions_after, open_buy_after, pending_after, signature_after = _trades(await local("status"), set(report.pair_whitelist))
            if (positions_after, open_buy_after, pending_after, signature_after) != (positions, open_buy, pending_buy_minimum, trade_signature):
                raise RiskEvidenceError("Состояние виртуальных позиций изменилось во время сбора.")
            observed = datetime.now(timezone.utc)
            portfolio = VirtualPortfolio(quote, float(wallets[quote][2]), float(wallets[quote][1]), tuple(marks), observed, float(fee))
            value = assess_virtual_portfolio(portfolio, None, now_utc=observed)
            if value.equity_quote is None or value.exposure_quote is None:
                raise RiskEvidenceError("; ".join(value.reasons))
            details = {"source": "freqtrade_dry_run_and_bybit_public_bid", "pairs": [m.pair for m in marks], "marks_at": [m.observed_at.isoformat() for m in marks], "pending_buy_quote": float(wallets[quote][1]), "fee_rate": float(fee)}
            with engine.begin() as conn:
                row = conn.execute(text("""INSERT INTO app.dry_run_equity_samples (account_scope, observed_at, equity_quote, exposure_quote, source_details)
                    VALUES ('freqtrade_dry_run', :observed, :equity, :exposure, CAST(:details AS jsonb)) RETURNING id"""),
                    {"observed": observed, "equity": value.equity_quote, "exposure": value.exposure_quote, "details": json.dumps(details)}).first()
            return {"id": row[0], "observed_at": observed, "equity_quote": value.equity_quote, "exposure_quote": value.exposure_quote, "baseline_verified": False}
        finally:
            if own_client:
                await client.aclose()
    except RiskEvidenceError:
        raise
    except Exception as exc:
        raise RiskEvidenceError(f"Сбор виртуального риск-снимка не выполнен ({type(exc).__name__}).") from None


async def _fetch_bybit_spot_rules_and_spreads(
    client: httpx.AsyncClient,
    pairs: list[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Получает актуальные правила пар Bybit Spot (v5 instruments-info) и публичные спреды (v5 tickers)."""
    wanted = {p.replace("/", ""): p for p in pairs}
    instruments: dict[str, dict[str, Any]] = {}
    spreads: dict[str, dict[str, Any]] = {}

    inst_resp = await client.get(
        "https://api.bybit.com/v5/market/instruments-info",
        params={"category": "spot"},
        auth=None,
    )
    inst_resp.raise_for_status()
    inst_data = inst_resp.json()
    inst_ts_ms = _decimal(inst_data.get("time"))
    inst_observed = datetime.fromtimestamp(float(inst_ts_ms) / 1000, tz=timezone.utc)
    if inst_data.get("retCode") == 0:
        for row in (inst_data.get("result") or {}).get("list") or []:
            sym = row.get("symbol")
            if sym not in wanted:
                continue
            pair = wanted[sym]
            lot = row.get("lotSizeFilter") or {}
            price_f = row.get("priceFilter") or {}
            try:
                price_step = _decimal(price_f.get("tickSize"))
                amount_step = _decimal(lot.get("basePrecision"))
                min_amount = _decimal(lot.get("minOrderQty"))
                min_notional = _decimal(lot.get("minOrderAmt"))
                if price_step > 0 and amount_step > 0 and min_amount > 0 and min_notional > 0:
                    instruments[pair] = {
                        "pair": pair,
                        "price_step": str(price_step),
                        "amount_step": str(amount_step),
                        "min_amount": str(min_amount),
                        "min_notional": str(min_notional),
                        "observed_at": inst_observed.isoformat(),
                        "source": "bybit_v5_instruments_info_spot",
                    }
            except RiskEvidenceError:
                continue

    tick_resp = await client.get(
        "https://api.bybit.com/v5/market/tickers",
        params={"category": "spot"},
        auth=None,
    )
    tick_resp.raise_for_status()
    tick_data = tick_resp.json()
    tick_ts_ms = _decimal(tick_data.get("time"))
    tick_observed = datetime.fromtimestamp(float(tick_ts_ms) / 1000, tz=timezone.utc)
    if tick_data.get("retCode") == 0:
        for row in (tick_data.get("result") or {}).get("list") or []:
            sym = row.get("symbol")
            if sym not in wanted:
                continue
            pair = wanted[sym]
            try:
                bid = _decimal(row.get("bid1Price"))
                ask = _decimal(row.get("ask1Price"))
                if bid > 0 and ask >= bid:
                    mid = (bid + ask) / Decimal("2")
                    spread_pct = ((ask - bid) / mid) * Decimal("100")
                    spreads[pair] = {
                        "bid": str(bid),
                        "ask": str(ask),
                        "spread_pct": float(spread_pct),
                        "observed_at": tick_observed.isoformat(),
                        "source": "bybit_v5_tickers_spot",
                    }
            except RiskEvidenceError:
                continue

    return instruments, spreads


_MSK_TZ = ZoneInfo("Europe/Moscow")
MAX_CONTINUITY_GAP_SECONDS = 180


def _msk_day_boundary_utc(dt_utc: datetime) -> datetime:
    msk_day = dt_utc.astimezone(_MSK_TZ).date()
    return datetime.combine(msk_day, time.min, tzinfo=_MSK_TZ).astimezone(timezone.utc)


def _advance_verified_baseline(
    engine: Engine,
    *,
    observed: datetime,
    current_equity: float | None,
    has_open_exposure: bool,
    max_gap_seconds: int = MAX_CONTINUITY_GAP_SECONDS,
) -> EquityEvidence | None:
    """Сопровождает уже подтверждённую базу Bybit dry-run без самоинициализации.

    - Если подтверждённой базы нет — возвращает None (fail-closed).
    - Если обнаружен разрыв > max_gap_seconds при наличии открытых позиций/ордеров —
      помечает continuous_history_verified = FALSE и блокирует дальнейшие входы.
    - При непрерывном наблюдении (или при отсутствии открытой экспозиции) продлевает
      coverage_end, обновляет peak_equity и фиксирует новую дневную базу в 00:00 МСК.
    """
    if current_equity is None or not math.isfinite(current_equity) or current_equity <= 0:
        return _load_latest_equity_baseline(engine)
    try:
        with engine.begin() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT id, daily_equity, daily_boundary_utc, peak_equity,
                           account_start, coverage_start, coverage_end,
                           daily_baseline_verified, continuous_history_verified, evidence
                    FROM app.dry_run_equity_baselines
                    WHERE account_scope = 'freqtrade_dry_run'
                    ORDER BY daily_boundary_utc DESC, created_at DESC
                    LIMIT 1
                    """
                )
            ).mappings().first()
            if row is None:
                return None

            daily_ok = bool(row["daily_baseline_verified"])
            cont_ok = bool(row["continuous_history_verified"])
            daily_eq = float(row["daily_equity"])
            peak_eq = float(row["peak_equity"])
            daily_boundary = row["daily_boundary_utc"]
            account_start = row["account_start"]
            coverage_start = row["coverage_start"]
            coverage_end = row["coverage_end"]

            if isinstance(daily_boundary, str):
                daily_boundary = datetime.fromisoformat(daily_boundary.replace("Z", "+00:00"))
            if isinstance(account_start, str):
                account_start = datetime.fromisoformat(account_start.replace("Z", "+00:00"))
            if isinstance(coverage_start, str):
                coverage_start = datetime.fromisoformat(coverage_start.replace("Z", "+00:00"))
            if isinstance(coverage_end, str):
                coverage_end = datetime.fromisoformat(coverage_end.replace("Z", "+00:00"))

            if daily_boundary.tzinfo is None:
                daily_boundary = daily_boundary.replace(tzinfo=timezone.utc)
            if account_start.tzinfo is None:
                account_start = account_start.replace(tzinfo=timezone.utc)
            if coverage_start.tzinfo is None:
                coverage_start = coverage_start.replace(tzinfo=timezone.utc)
            if coverage_end.tzinfo is None:
                coverage_end = coverage_end.replace(tzinfo=timezone.utc)

            if not daily_ok or not cont_ok:
                return EquityEvidence(
                    daily_equity=daily_eq,
                    daily_boundary_utc=daily_boundary,
                    peak_equity=peak_eq,
                    account_start=account_start,
                    coverage_start=coverage_start,
                    coverage_end=coverage_end,
                    continuous_history_verified=cont_ok,
                    daily_baseline_verified=daily_ok,
                )

            gap_seconds = (observed - coverage_end).total_seconds()
            if gap_seconds > max_gap_seconds and has_open_exposure:
                prev_ev = row["evidence"]
                if isinstance(prev_ev, str):
                    try:
                        prev_ev = json.loads(prev_ev)
                    except Exception:
                        prev_ev = {}
                if not isinstance(prev_ev, dict):
                    prev_ev = {}
                prev_ev["continuity_gap_detected_at"] = observed.isoformat()
                prev_ev["continuity_gap_seconds"] = round(gap_seconds, 2)
                prev_ev["continuity_gap_reason"] = "Разрыв наблюдения при наличии открытых позиций или заявок."
                ev_expr = "CAST(:ev AS jsonb)" if engine.dialect.name == "postgresql" else ":ev"
                conn.execute(
                    text(
                        f"""
                        UPDATE app.dry_run_equity_baselines
                        SET continuous_history_verified = FALSE,
                            evidence = {ev_expr}
                        WHERE id = :id
                        """
                    ),
                    {"id": row["id"], "ev": json.dumps(prev_ev, ensure_ascii=False)},
                )
                return EquityEvidence(
                    daily_equity=daily_eq,
                    daily_boundary_utc=daily_boundary,
                    peak_equity=peak_eq,
                    account_start=account_start,
                    coverage_start=coverage_start,
                    coverage_end=coverage_end,
                    continuous_history_verified=False,
                    daily_baseline_verified=daily_ok,
                )

            expected_boundary = _msk_day_boundary_utc(observed)
            new_peak = max(peak_eq, current_equity)
            new_coverage_end = max(coverage_end, observed)

            if expected_boundary > daily_boundary:
                ev = {
                    "source": "bybit_dry_run_continuous_rollover",
                    "previous_boundary_utc": daily_boundary.isoformat(),
                    "previous_coverage_end": coverage_end.isoformat(),
                    "has_open_exposure": has_open_exposure,
                }
                ev_expr = "CAST(:ev AS jsonb)" if engine.dialect.name == "postgresql" else ":ev"
                conn.execute(
                    text(
                        f"""
                        INSERT INTO app.dry_run_equity_baselines (
                            account_scope, daily_boundary_utc, daily_equity, peak_equity,
                            account_start, coverage_start, coverage_end,
                            daily_baseline_verified, continuous_history_verified, evidence
                        )
                        VALUES (
                            'freqtrade_dry_run', :boundary, :daily_eq, :peak_eq,
                            :account_start, :coverage_start, :coverage_end,
                            TRUE, TRUE, {ev_expr}
                        )
                        """
                    ),
                    {
                        "boundary": expected_boundary,
                        "daily_eq": current_equity,
                        "peak_eq": new_peak,
                        "account_start": account_start,
                        "coverage_start": coverage_start,
                        "coverage_end": new_coverage_end,
                        "ev": json.dumps(ev, ensure_ascii=False),
                    },
                )
                return EquityEvidence(
                    daily_equity=current_equity,
                    daily_boundary_utc=expected_boundary,
                    peak_equity=new_peak,
                    account_start=account_start,
                    coverage_start=coverage_start,
                    coverage_end=new_coverage_end,
                    continuous_history_verified=True,
                    daily_baseline_verified=True,
                )

            conn.execute(
                text(
                    """
                    UPDATE app.dry_run_equity_baselines
                    SET peak_equity = :peak_eq,
                        coverage_end = :coverage_end
                    WHERE id = :id
                    """
                ),
                {
                    "id": row["id"],
                    "peak_eq": new_peak,
                    "coverage_end": new_coverage_end,
                },
            )
            return EquityEvidence(
                daily_equity=daily_eq,
                daily_boundary_utc=daily_boundary,
                peak_equity=new_peak,
                account_start=account_start,
                coverage_start=coverage_start,
                coverage_end=new_coverage_end,
                continuous_history_verified=True,
                daily_baseline_verified=True,
            )
    except Exception:
        logger.exception("Ошибка обновления подтверждённой базы риска")
        return _load_latest_equity_baseline(engine)


def _load_latest_equity_baseline(engine: Engine) -> EquityEvidence | None:
    """Читает последнюю запись подтверждённой истории (если существует)."""
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT daily_equity, daily_boundary_utc, peak_equity,
                           account_start, coverage_start, coverage_end,
                           daily_baseline_verified, continuous_history_verified
                    FROM app.dry_run_equity_baselines
                    WHERE account_scope = 'freqtrade_dry_run'
                    ORDER BY daily_boundary_utc DESC, created_at DESC
                    LIMIT 1
                    """
                )
            ).mappings().first()
        if row is None:
            return None
        return EquityEvidence(
            daily_equity=float(row["daily_equity"]),
            daily_boundary_utc=row["daily_boundary_utc"],
            peak_equity=float(row["peak_equity"]),
            account_start=row["account_start"],
            coverage_start=row["coverage_start"],
            coverage_end=row["coverage_end"],
            continuous_history_verified=bool(row["continuous_history_verified"]),
            daily_baseline_verified=bool(row["daily_baseline_verified"]),
        )
    except Exception:
        return None


async def collect_risk_context_snapshot(
    engine: Engine,
    *,
    client: httpx.AsyncClient | None = None,
    ttl_seconds: int = 55,
) -> dict[str, Any]:
    """Собирает расширенный риск-снимок с отпечатками состояния/конфига и правилами Bybit Spot.

    Не подтверждает исторический максимум самостоятельно; если история не доказана,
    data_ready остаётся False и входы остаются заблокированными.
    """
    effective, report = load_and_validate_config([settings.freqtrade_config_path], environment=settings.tradeai_env)
    if not report.ok or report.dry_run is not True or report.trading_mode != "spot" or report.exchange_name != "bybit":
        raise RiskEvidenceError("Конфигурация dry-run не подтверждена.")
    quote = effective.get("stake_currency")
    fee = effective.get("fee")
    if quote != "USDT" or not isinstance(fee, (int, float)) or isinstance(fee, bool) or not math.isfinite(fee) or not 0 <= fee < 1:
        raise RiskEvidenceError("В конфигурации не подтверждены USDT и комиссия.")
    auth = (settings.freqtrade_api_username, settings.freqtrade_api_password)
    if not all(auth):
        raise RiskEvidenceError("Внутренний read-only доступ к Freqtrade не настроен.")
    base = _local_freqtrade_url(settings.freqtrade_api_url)
    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(timeout=6.0, trust_env=False)
    assert client is not None
    try:
        async def local(path: str) -> Any:
            response = await client.get(f"{base}/api/v1/{path}", auth=auth)
            response.raise_for_status()
            return response.json()

        ft_cfg = await local("show_config")
        if (not isinstance(ft_cfg, dict) or ft_cfg.get("dry_run") is not True
                or ft_cfg.get("trading_mode") != "spot" or ft_cfg.get("exchange") != "bybit"
                or ft_cfg.get("stake_currency") != quote):
            raise RiskEvidenceError("Работающий Freqtrade не подтвердил Bybit spot dry-run.")

        wl_payload = await local("whitelist")
        actual_wl = wl_payload.get("whitelist") if isinstance(wl_payload, dict) else report.pair_whitelist
        cfg_fp = risk_config_fingerprint(effective, actual_wl)

        raw_balance = await local("balance")
        raw_status = await local("status")
        wallets = _wallets(raw_balance)
        positions, open_buy, pending_buy_minimum, trade_signature = _trades(raw_status, set(report.pair_whitelist))
        if quote not in wallets:
            raise RiskEvidenceError("В виртуальном балансе нет валюты USDT.")
        if (wallets[quote][1] > 0) != open_buy:
            raise RiskEvidenceError("Не совпадают заблокированные средства и открытые заявки на вход.")
        if wallets[quote][1] + Decimal("0.00000001") < pending_buy_minimum:
            raise RiskEvidenceError("Виртуальный резерв меньше незавершённых заявок на вход.")

        state_fp = risk_state_fingerprint(raw_balance["currencies"], raw_status)

        instruments, spreads = await _fetch_bybit_spot_rules_and_spreads(client, list(report.pair_whitelist))
        marks: list[PositionMark] = []
        for base_currency, amount in positions.items():
            if amount == 0:
                continue
            if base_currency not in wallets or abs(wallets[base_currency][2] - amount) > Decimal("0.00000001"):
                raise RiskEvidenceError("Количество в виртуальной позиции не совпадает с балансом.")
            pair = f"{base_currency}/{quote}"
            sp = spreads.get(pair)
            if not sp:
                raise RiskEvidenceError(f"Нет достоверной публичной котировки {pair}.")
            marks.append(PositionMark(pair, float(amount), float(sp["bid"]), datetime.fromisoformat(sp["observed_at"])))

        for currency, (_, _, total) in wallets.items():
            if currency != quote and total > 0 and currency not in positions:
                raise RiskEvidenceError("Баланс содержит актив без сопоставленной виртуальной позиции.")

        # Повторная сверка после внешних запросов: состояние не должно было измениться
        raw_balance_after = await local("balance")
        raw_status_after = await local("status")
        if risk_state_fingerprint(raw_balance_after["currencies"], raw_status_after) != state_fp:
            raise RiskEvidenceError("Виртуальное состояние Freqtrade изменилось во время сбора риск-снимка.")

        observed = datetime.now(timezone.utc)
        expires = observed + timedelta(seconds=ttl_seconds)
        portfolio = VirtualPortfolio(quote, float(wallets[quote][2]), float(wallets[quote][1]), tuple(marks), observed, float(fee))
        prelim = assess_virtual_portfolio(portfolio, None, now_utc=observed)
        baseline = _advance_verified_baseline(
            engine,
            observed=observed,
            current_equity=prelim.equity_quote,
            has_open_exposure=bool(marks or open_buy),
        )
        assessed = assess_virtual_portfolio(portfolio, baseline, now_utc=observed)

        provenance = {
            "wallets": "freqtrade_internal_api:/api/v1/balance",
            "positions_and_orders": "freqtrade_internal_api:/api/v1/status",
            "instruments": "bybit_v5_public:/v5/market/instruments-info",
            "spreads_and_bids": "bybit_v5_public:/v5/market/tickers",
            "daily_equity": "app.dry_run_equity_baselines" if baseline else "missing",
            "peak_equity": "app.dry_run_equity_baselines" if baseline else "unverified_history",
        }
        details = {
            "source": "freqtrade_dry_run_and_bybit_public_bid",
            "state_fingerprint": state_fp,
            "config_fingerprint": cfg_fp,
            "pairs": [m.pair for m in marks],
            "pending_buy_quote": float(wallets[quote][1]),
            "fee_rate": float(fee),
        }

        with engine.begin() as conn:
            if assessed.equity_quote is not None and assessed.exposure_quote is not None:
                conn.execute(
                    text(
                        """
                        INSERT INTO app.dry_run_equity_samples (account_scope, observed_at, equity_quote, exposure_quote, source_details)
                        VALUES ('freqtrade_dry_run', :observed, :equity, :exposure, CAST(:details AS jsonb))
                        ON CONFLICT (account_scope, observed_at) DO NOTHING
                        """
                    ),
                    {
                        "observed": observed,
                        "equity": assessed.equity_quote,
                        "exposure": assessed.exposure_quote,
                        "details": json.dumps(details),
                    },
                )
            ctx_row = conn.execute(
                text(
                    """
                    INSERT INTO app.dry_run_risk_contexts (
                        account_scope, environment, observed_at, expires_at,
                        state_fingerprint, config_fingerprint, data_ready,
                        equity_quote, exposure_quote, daily_loss_pct, drawdown_pct,
                        daily_equity, peak_equity, daily_baseline_verified, continuous_history_verified,
                        reasons, provenance, instruments, spreads
                    )
                    VALUES (
                        'freqtrade_dry_run', 'dry_run', :observed, :expires,
                        :state_fp, :cfg_fp, :data_ready,
                        :equity, :exposure, :daily_loss, :drawdown,
                        :daily_eq, :peak_eq, :daily_ok, :cont_ok,
                        CAST(:reasons AS jsonb), CAST(:provenance AS jsonb),
                        CAST(:instruments AS jsonb), CAST(:spreads AS jsonb)
                    )
                    RETURNING id
                    """
                ),
                {
                    "observed": observed,
                    "expires": expires,
                    "state_fp": state_fp,
                    "cfg_fp": cfg_fp,
                    "data_ready": assessed.allowed,
                    "equity": assessed.equity_quote,
                    "exposure": assessed.exposure_quote,
                    "daily_loss": assessed.daily_loss_pct,
                    "drawdown": assessed.drawdown_pct,
                    "daily_eq": baseline.daily_equity if baseline else None,
                    "peak_eq": baseline.peak_equity if baseline else None,
                    "daily_ok": bool(baseline and baseline.daily_baseline_verified),
                    "cont_ok": bool(baseline and baseline.continuous_history_verified),
                    "reasons": json.dumps(list(assessed.reasons), ensure_ascii=False),
                    "provenance": json.dumps(provenance, ensure_ascii=False),
                    "instruments": json.dumps(instruments, ensure_ascii=False),
                    "spreads": json.dumps(spreads, ensure_ascii=False),
                },
            ).first()
        return {
            "id": int(ctx_row[0]),
            "observed_at": observed,
            "expires_at": expires,
            "state_fingerprint": state_fp,
            "config_fingerprint": cfg_fp,
            "data_ready": assessed.allowed,
            "equity_quote": assessed.equity_quote,
            "exposure_quote": assessed.exposure_quote,
            "reasons": list(assessed.reasons),
        }
    finally:
        if own_client:
            await client.aclose()


async def run_collector() -> None:
    """Независимый сборщик, не влияющий на решение о допуске к входам."""
    from tradeai_backend.db import get_engine
    from tradeai_backend.risk_history_recovery import RecoveryUnavailable, attempt_recovery

    async def recover_history() -> None:
        while True:
            try:
                await asyncio.to_thread(attempt_recovery, get_engine())
            except RecoveryUnavailable as exc:
                logger.info("Восстановление истории пока недоступно: %s", exc)
            except Exception:
                logger.exception("Ошибка восстановления истории риска")
            await asyncio.sleep(900)

    asyncio.create_task(recover_history())

    while True:
        try:
            result = await collect_risk_context_snapshot(get_engine())
            logger.info(
                "Сохранён риск-контекст #%s (data_ready=%s, equity=%s)",
                result["id"],
                result["data_ready"],
                result["equity_quote"],
            )
        except Exception as exc:
            logger.warning("Риск-снимок недоступен: %s", exc)
        await asyncio.sleep(30)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(run_collector())
