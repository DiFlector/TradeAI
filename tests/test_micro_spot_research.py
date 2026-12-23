"""Проверки причинности и ограничений изолированной симуляции."""
import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location('micro_research', Path(__file__).parents[1] / 'scripts/micro_spot_research.py')
micro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(micro)


def test_entry_next_open_and_stop_wins_same_candle(monkeypatch):
    monkeypatch.setattr(micro, 'START', pd.Timestamp('2026-01-01', tz='UTC'))
    monkeypatch.setattr(micro, 'END', pd.Timestamp('2026-01-01 02:00', tz='UTC'))
    df = pd.DataFrame([
        {'date': pd.Timestamp('2025-12-31 23:00', tz='UTC'), 'open': 100, 'high': 100, 'low': 100, 'close': 100, 'volume': 1, 'momentum': True},
        {'date': pd.Timestamp('2026-01-01 00:00', tz='UTC'), 'open': 100, 'high': 102, 'low': 98, 'close': 100, 'volume': 1, 'momentum': False},
        {'date': pd.Timestamp('2026-01-01 01:00', tz='UTC'), 'open': 102, 'high': 102, 'low': 102, 'close': 102, 'volume': 1, 'momentum': False},
    ])
    monkeypatch.setattr(micro, 'STEP', 0.000001)
    result = micro.simulate(df, 'momentum', 'fixed', 0.0005)
    assert result['ambiguous_candles'] == 1
    assert result['blocked_minimum_events'] >= 1
    assert result['closed_trades'] == 1
    assert result['return_pct'] < 1


def test_position_size_below_exchange_minimum_blocks_entry(monkeypatch):
    monkeypatch.setattr(micro, 'START', pd.Timestamp('2026-01-01', tz='UTC'))
    monkeypatch.setattr(micro, 'END', pd.Timestamp('2026-01-01 01:00', tz='UTC'))
    monkeypatch.setattr(micro, 'MIN_ORDER', 5.01)
    df = pd.DataFrame([
        {'date': pd.Timestamp('2025-12-31 23:00', tz='UTC'), 'open': 100, 'high': 100, 'low': 100, 'close': 100, 'volume': 1, 'momentum': True},
        {'date': pd.Timestamp('2026-01-01 00:00', tz='UTC'), 'open': 100, 'high': 101, 'low': 99, 'close': 100, 'volume': 1, 'momentum': False},
    ])
    result = micro.simulate(df, 'momentum', 'fixed', 0)
    assert result['final_equity'] == 10
    assert result['blocked_minimum_events'] == 1
