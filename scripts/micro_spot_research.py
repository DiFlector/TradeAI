"""Изолированное предварительное исследование v1 BTC/USDT; не подключается к бирже или торговле.

ВНИМАНИЕ (аудит 06.12.2026): этот файл сохранён без изменения логики для воспроизводимости
исходных результатов v1 (`docs/micro_spot_results_2026-12-06.json`). В нём обнаружены
искажения: изоляция `dust`, смешение `dust` в `wins` и окнах, «hold until bounce» при
заблокированном стопе, `float`-округление и неполная обработка гэпов. Актуальная
исправленная реализация: `tradeai_ai_worker.micro_spot_simulator` и
`scripts/micro_spot_research_v2.py`.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd

START = pd.Timestamp('2025-01-01', tz='UTC')
END = pd.Timestamp('2026-11-30', tz='UTC')
FEE, MIN_ORDER, STEP = 0.001, 5.0, 0.000001


def prepare(path: str) -> tuple[pd.DataFrame, dict]:
    raw = open(path, 'rb').read()
    df = pd.read_feather(path).copy()
    df['date'] = pd.to_datetime(df['date'], utc=True)
    df = df.sort_values('date').reset_index(drop=True)
    if df.date.duplicated().any() or not (df.date.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError('Свечи содержат дубликаты или пропуски')
    if not ((df[['open', 'high', 'low', 'close']] > 0).all().all() and (df.volume >= 0).all()
            and (df.high >= df[['open', 'close', 'low']].max(axis=1)).all()
            and (df.low <= df[['open', 'close', 'high']].min(axis=1)).all()):
        raise ValueError('Некорректные OHLCV')
    if df.date.min() > START - pd.Timedelta(days=90) or df.date.max() < END - pd.Timedelta(hours=1):
        raise ValueError('Недостаточно данных или прогрева')
    c = df.close
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    df['momentum'] = (c > df.high.shift(1).rolling(20).max()) & (c > ema50)
    df['pullback'] = (c > ema50) & (c.shift(1) < ema20.shift(1)) & (c > ema20)
    df['rebound'] = (c.shift(1) / c.shift(2) < 0.99) & (c > df.high.shift(1))
    df['baseline'] = (c.ewm(span=9, adjust=False).mean() > c.ewm(span=21, adjust=False).mean()) & (c.ewm(span=9, adjust=False).mean().shift(1) <= c.ewm(span=21, adjust=False).mean().shift(1))
    meta = {'sha256': hashlib.sha256(raw).hexdigest(), 'rows': len(df), 'first_utc': str(df.date.min()), 'last_utc': str(df.date.max()), 'duplicates': 0, 'gaps': 0}
    return df, meta


def floor_qty(value: float) -> float:
    return math.floor((value + 1e-14) / STEP) * STEP


def simulate(df: pd.DataFrame, signal: str, sizing: str, slip: float) -> dict:
    """Исполнение по OHLC; неспособность продать ниже минимума остаётся открытой."""
    cash, qty, dust = 10.0, 0.0, 0.0
    entry, age, pending = 0.0, 0, False
    fees, trades, wins, blocked, held, ambiguous = 0.0, 0, 0, 0, 0, 0
    net_at_entry = 0.0
    equity, dates, closed = [], [], []
    view = df[(df.date >= START - pd.Timedelta(hours=1)) & (df.date < END)].reset_index(drop=True)
    for i in range(1, len(view)):
        bar, prev = view.iloc[i], view.iloc[i-1]
        if not qty and bool(prev[signal]) and prev.volume > 0:
            mark = cash + dust * float(bar.open)
            stake = 5.0 if sizing == 'fixed' else mark * .5
            buy_price = float(bar.open) * (1 + slip)
            # Bybit spot market buy by quote value; fee is paid in acquired BTC.
            if stake >= MIN_ORDER and stake <= cash:
                net_at_entry = mark
                cash -= stake
                qty = stake / buy_price * (1 - FEE)
                fees += stake * FEE
                entry, age = buy_price, 0
            else:
                blocked += 1
        if qty:
            held += 1
            age += 1
            stop, target = entry * .993, entry * 1.01
            low_hit, high_hit = bar.low <= stop, bar.high >= target
            ambiguous += int(low_hit and high_hit and not pending)
            exit_price = None
            if pending:
                exit_price = float(bar.open)
            elif bar.open <= stop:
                exit_price = float(bar.open)
            elif low_hit:
                exit_price = stop
            elif high_hit:
                exit_price = target
            elif age >= 12:
                exit_price = float(bar.close)
            if exit_price is not None:
                sell_price = exit_price * (1 - slip)
                sell_qty = floor_qty(qty)
                if sell_qty * sell_price < MIN_ORDER:
                    pending = True
                    blocked += 1
                else:
                    gross = sell_qty * sell_price
                    cash += gross * (1 - FEE)
                    fees += gross * FEE
                    dust += qty - sell_qty
                    qty = 0.0
                    pending = False
                    trades += 1
                    wins += int(cash + dust * bar.close > net_at_entry)
                    closed.append((bar.date.isoformat(), cash + dust * bar.close))
        equity.append(cash + (qty + dust) * float(bar.close))
        dates.append(bar.date)
    values = np.asarray([10.0, *equity])
    peak = np.maximum.accumulate(values)
    windows = []
    series = pd.Series(equity, index=pd.DatetimeIndex(dates))
    begin = START
    prior = 10.0
    while begin < END:
        end = min(begin + pd.Timedelta(days=14), END)
        part = series[(series.index >= begin) & (series.index < end)]
        if not part.empty:
            end_val = float(part.iloc[-1])
            windows.append({'start_utc': begin.isoformat(), 'end_utc': end.isoformat(), 'return_pct': 100 * (end_val / prior - 1)})
            prior = end_val
        begin = end
    return {'final_equity': float(values[-1]), 'return_pct': float((values[-1]/10-1)*100),
            'max_drawdown_pct': float(-np.min(values/peak-1)*100), 'closed_trades': trades,
            'win_rate_pct': 100*wins/trades if trades else None, 'fee_usdt': fees,
            'exposure_pct': 100*held/len(equity), 'blocked_minimum_events': blocked,
            'ambiguous_candles': ambiguous, 'open_position_btc': qty, 'dust_btc': dust,
            'pending_exit': pending, 'windows': windows}


def main() -> None:
    df, meta = prepare(sys.argv[1])
    result = {'data': meta, 'period_utc': [START.isoformat(), END.isoformat()], 'runs': {}}
    for slip in (.0005, .0015):
        for sizing in ('fixed', 'proportional'):
            for signal in ('momentum', 'pullback', 'rebound'):
                result['runs'][f'{signal}_{sizing}_{slip}'] = simulate(df, signal, sizing, slip)
    sub = df[(df.date >= START) & (df.date < END)]
    # Full-capital buy-and-hold: conservative exit subject to minimum and rounding.
    for slip in (.0005, .0015):
        buy = float(sub.open.iloc[0]) * (1+slip)
        purchased = floor_qty(10 / buy)
        cash = 10 - purchased*buy
        acquired = purchased*(1-FEE)
        price = float(sub.close.iloc[-1])*(1-slip)
        sold = floor_qty(acquired)
        final = cash + sold*price*(1-FEE) + (acquired-sold)*float(sub.close.iloc[-1]) if sold*price >= MIN_ORDER else cash + acquired*float(sub.close.iloc[-1])
        eq = cash + acquired*sub.close.to_numpy()
        peaks = np.maximum.accumulate(np.r_[10.,eq])
        result['runs'][f'buy_hold_{slip}'] = {'final_equity': final, 'return_pct': (final/10-1)*100, 'max_drawdown_pct': -float(np.min(np.r_[10.,eq]/peaks-1))*100, 'exposure_pct': 100}
    result['runs']['cash'] = {'final_equity': 10, 'return_pct': 0, 'max_drawdown_pct': 0, 'exposure_pct': 0}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
