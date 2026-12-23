"""Восстановление пропуска оценки единственной неизменной dry-run позиции.

Архив не является подтверждением исполнения ордеров: это проверяется отдельно
по снимкам и журналу Freqtrade. При неполных доказательствах восстановление запрещено.
"""
from __future__ import annotations

import io
import hashlib
import json
import logging
import math
import re
import zipfile
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import text

log = logging.getLogger('tradeai.risk_recovery')
MAX_GAP = 180
MAX_ARCHIVE_BYTES = 100_000_000


class RecoveryUnavailable(ValueError):
    pass


def archive_max_bid(content: bytes, symbol: str, start: datetime, end: datetime) -> float:
    """Восстанавливает книгу из snapshot/delta и максимальный bid внутри пропуска."""
    if start >= end or start.date() != end.date() or not re.fullmatch(r'[A-Z0-9]{2,30}', symbol):
        raise RecoveryUnavailable('Неподдерживаемый период или инструмент архива')
    if len(content) > MAX_ARCHIVE_BYTES:
        raise RecoveryUnavailable('Архив превышает допустимый размер')
    bids: dict[Decimal, Decimal] = {}
    previous = None
    previous_seq = None
    max_bid = None
    covered_end = False
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            entries = z.infolist()
            if len(entries) != 1 or entries[0].file_size > 2_000_000_000:
                raise RecoveryUnavailable('Некорректный архив')
            with z.open(entries[0]) as source:
                for line in source:
                    obj = json.loads(line)
                    data = obj['data']
                    if data['s'] != symbol or obj['type'] not in ('snapshot', 'delta'):
                        raise RecoveryUnavailable('Некорректное содержимое стакана')
                    stamp = datetime.fromtimestamp(obj['ts'] / 1000, tz=timezone.utc)
                    seq = data['seq']
                    if type(seq) is not int or (previous_seq is not None and seq < previous_seq):
                        raise RecoveryUnavailable('Нарушена последовательность стакана')
                    if previous is None and stamp > start:
                        raise RecoveryUnavailable('Нет стакана на начало пропуска')
                    if stamp.date() < start.date() or (previous and stamp < previous):
                        raise RecoveryUnavailable('Нарушена хронология архива')
                    if previous is not None and previous < end and stamp > start and (stamp - previous).total_seconds() > MAX_GAP:
                        raise RecoveryUnavailable('Пропуск в архиве стакана')
                    if obj['type'] == 'snapshot':
                        bids.clear()
                    elif previous is None:
                        raise RecoveryUnavailable('В архиве отсутствует начальный snapshot')
                    for price, quantity in data['b']:
                        p, q = Decimal(price), Decimal(quantity)
                        if not p.is_finite() or not q.is_finite() or p <= 0 or q < 0:
                            raise RecoveryUnavailable('Некорректный уровень стакана')
                        if q:
                            bids[p] = q
                        else:
                            bids.pop(p, None)
                    if not bids:
                        raise RecoveryUnavailable('В архиве отсутствует bid')
                    # Состояние до следующего обновления действует на начало интервала.
                    if previous is not None and previous <= end and stamp >= start:
                        candidate = previous_bid
                        max_bid = candidate if max_bid is None else max(max_bid, candidate)
                    previous_bid = max(bids)
                    if start <= stamp <= end:
                        max_bid = previous_bid if max_bid is None else max(max_bid, previous_bid)
                    if stamp >= end:
                        covered_end = True
                    previous = stamp
                    previous_seq = seq
                # Читаем весь ZIP для проверки CRC; не доверяем неполному файлу.
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, ArithmeticError, OverflowError) as exc:
        raise RecoveryUnavailable(f'Архив не прошёл проверку: {exc}') from exc
    if not covered_end or max_bid is None:
        raise RecoveryUnavailable('Архив не покрывает пропуск')
    return float(max_bid)


def recovery_chain(samples: list[dict], start: datetime, end: datetime):
    if len(samples) < 3 or samples[0]['observed_at'] != start or samples[-1]['observed_at'] != end:
        raise RecoveryUnavailable('Нет граничных снимков')
    first = samples[0]['source_details']
    if isinstance(first, str):
        first = json.loads(first)
    if (first.get('source') != 'freqtrade_dry_run_and_bybit_public_bid'
            or len(first.get('pairs', [])) != 1 or first.get('pending_buy_quote') != 0
            or not first.get('state_fingerprint') or not first.get('config_fingerprint')):
        raise RecoveryUnavailable('Состояние портфеля неподтверждено')
    gaps = []
    for i, sample in enumerate(samples):
        details = sample['source_details']
        if isinstance(details, str):
            details = json.loads(details)
        if (details.get('source') != first['source'] or details.get('config_fingerprint') != first['config_fingerprint']
                or details.get('fee_rate') != first['fee_rate'] or not math.isfinite(float(sample['equity_quote'])) or float(sample['equity_quote']) <= 0):
            raise RecoveryUnavailable('Состояние или конфигурация изменились')
        if i:
            interval = (sample['observed_at'] - samples[i-1]['observed_at']).total_seconds()
            if interval <= 0:
                raise RecoveryUnavailable('Нарушен порядок снимков')
            if interval > MAX_GAP:
                gaps.append((samples[i-1]['observed_at'], sample['observed_at']))
    if len(gaps) != 1:
        raise RecoveryUnavailable('Требуется ровно один пропуск истории')
    left = next(x for x in samples if x['observed_at'] == gaps[0][0])['source_details']
    right = next(x for x in samples if x['observed_at'] == gaps[0][1])['source_details']
    if left != right or left != first:
        raise RecoveryUnavailable('Состояние изменилось во время пропуска')
    return gaps[0][0], gaps[0][1], first


def attempt_recovery(engine) -> bool:
    """Одна попытка: архив доступен только после его публикации биржей."""
    with engine.connect() as conn:
        baseline = conn.execute(text("""SELECT * FROM app.dry_run_equity_baselines
            WHERE account_scope='freqtrade_dry_run' ORDER BY daily_boundary_utc DESC, created_at DESC LIMIT 1""")).mappings().first()
        if not baseline or baseline['continuous_history_verified'] or not baseline['daily_baseline_verified']:
            return False
        evidence = baseline['evidence']
        if isinstance(evidence, str):
            evidence = json.loads(evidence)
        if not isinstance(evidence, dict) or not evidence.get('continuity_gap_detected_at'):
            return False
        start = baseline['coverage_end']
        rows = [dict(x) for x in conn.execute(text("""SELECT observed_at,equity_quote,source_details
            FROM app.dry_run_equity_samples WHERE account_scope='freqtrade_dry_run' AND observed_at >= :start
            ORDER BY observed_at LIMIT 100000"""), {'start': start}).mappings()]
        if not rows:
            raise RecoveryUnavailable('Нет снимков после пропуска')
        end = rows[-1]['observed_at']
        if (datetime.now(timezone.utc) - end).total_seconds() > MAX_GAP:
            raise RecoveryUnavailable('Последний снимок устарел')
        gap_start, gap_end, details = recovery_chain(rows, start, end)
        pair = details['pairs'][0]
        if not re.fullmatch(r'[A-Z0-9]+/USDT', pair):
            raise RecoveryUnavailable('Неподдерживаемая пара')
        trades = conn.execute(text("SELECT pair, amount FROM freqtrade.trades WHERE open_date <= :start AND (close_date IS NULL OR close_date > :end)"), {'start': gap_start.replace(tzinfo=None), 'end': gap_end.replace(tzinfo=None)}).mappings().all()
        if len(trades) != 1 or trades[0]['pair'] != pair or not math.isfinite(float(trades[0]['amount'])) or float(trades[0]['amount']) <= 0:
            raise RecoveryUnavailable('Позиция не подтверждена')
        changes = conn.execute(text("""SELECT count(*) FROM freqtrade.orders WHERE
            (order_date <= :end AND (ft_is_open = TRUE OR order_update_date >= :start))"""),
            {'start': gap_start.replace(tzinfo=None), 'end': gap_end.replace(tzinfo=None)}).scalar_one()
        if changes:
            raise RecoveryUnavailable('Найдены открытые или изменённые ордера')
        context = conn.execute(text("""SELECT equity_quote, spreads, state_fingerprint, config_fingerprint
            FROM app.dry_run_risk_contexts WHERE observed_at=:observed AND account_scope='freqtrade_dry_run'"""),
            {'observed': start}).mappings().first()
        if not context or context['state_fingerprint'] != details['state_fingerprint'] or context['config_fingerprint'] != details['config_fingerprint']:
            raise RecoveryUnavailable('Риск-снимок не совпадает с портфелем')
        bid = Decimal(str(context['spreads'][pair]['bid']))
        amount = Decimal(str(trades[0]['amount']))
        fee = Decimal(str(details['fee_rate']))
        cash = Decimal(str(context['equity_quote'])) - amount * bid * (1-fee)
        if not all(x.is_finite() for x in (bid, amount, fee, cash)) or bid <= 0 or cash < 0 or not 0 <= fee < 1:
            raise RecoveryUnavailable('Баланс не удалось восстановить')
    if gap_start.date() != gap_end.date():
        raise RecoveryUnavailable('Пропуск пересекает границу UTC')
    symbol = pair.replace('/', '')
    url = f'https://quote-saver.bycsi.com/orderbook/spot/{symbol}/{gap_start.date()}_{symbol}_ob200.data.zip'
    with httpx.Client(timeout=90, follow_redirects=False) as client:
        with client.stream('GET', url) as response:
            if response.status_code != 200:
                raise RecoveryUnavailable(f'Архив Bybit пока недоступен: HTTP {response.status_code}')
            content = bytearray()
            for chunk in response.iter_bytes():
                content.extend(chunk)
                if len(content) > MAX_ARCHIVE_BYTES:
                    raise RecoveryUnavailable('Архив слишком велик')
    historical_bid = Decimal(str(archive_max_bid(bytes(content), symbol, gap_start, gap_end)))
    historical_peak = cash + amount * historical_bid * (1-fee)
    peak = max(Decimal(str(baseline['peak_equity'])), historical_peak, *(Decimal(str(row['equity_quote'])) for row in rows))
    boundary = datetime.combine(end.astimezone(ZoneInfo('Europe/Moscow')).date(), datetime.min.time(), tzinfo=ZoneInfo('Europe/Moscow')).astimezone(timezone.utc)
    daily = Decimal(str(baseline['daily_equity']))
    if boundary != baseline['daily_boundary_utc']:
        candidates = [x for x in rows if x['observed_at'] >= boundary]
        if not candidates or (candidates[0]['observed_at'] - boundary).total_seconds() > MAX_GAP or gap_start < boundary <= gap_end:
            raise RecoveryUnavailable('Не подтверждена дневная база')
        daily = Decimal(str(candidates[0]['equity_quote']))
    evidence = dict(evidence, recovery_source=url, recovery_sha256=hashlib.sha256(content).hexdigest(), recovery_gap_start=gap_start.isoformat(), recovery_gap_end=gap_end.isoformat(), recovery_max_bid=str(historical_bid), recovery_sample_count=len(rows))
    with engine.begin() as conn:
        # Повторная сверка: пока загружался архив, нельзя принимать изменившуюся базу или ордер.
        locked = conn.execute(text('SELECT coverage_end, continuous_history_verified FROM app.dry_run_equity_baselines WHERE id=:id FOR UPDATE'), {'id': baseline['id']}).mappings().first()
        changes = conn.execute(text("""SELECT count(*) FROM freqtrade.orders WHERE (order_date <= :end AND (ft_is_open = TRUE OR order_update_date >= :start))"""), {'start': gap_start.replace(tzinfo=None), 'end': gap_end.replace(tzinfo=None)}).scalar_one()
        if not locked or locked['continuous_history_verified'] or locked['coverage_end'] != start or changes or (datetime.now(timezone.utc)-end).total_seconds() > MAX_GAP:
            raise RecoveryUnavailable('Состояние изменилось во время восстановления')
        conn.execute(text("""UPDATE app.dry_run_equity_baselines SET daily_boundary_utc=:boundary,
            daily_equity=:daily, peak_equity=:peak, coverage_end=:end, continuous_history_verified=TRUE,
            evidence=CAST(:evidence AS jsonb) WHERE id=:id"""), {'boundary': boundary, 'daily': daily, 'peak': peak, 'end': end, 'evidence': json.dumps(evidence), 'id': baseline['id']})
    log.info('История риска восстановлена по архиву %s', url)
    return True
