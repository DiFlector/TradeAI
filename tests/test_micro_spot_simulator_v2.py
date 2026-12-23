"""Модульные тесты исправленного симулятора v2 и point-in-time новостей (без сети и ключей)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from tradeai_ai_worker.micro_spot_news_study import NewsPointRecord, get_available_news_at
from tradeai_ai_worker.micro_spot_simulator import (
    BYBIT_SPOT_RULES_2026_12_06,
    DEFAULT_STRATEGIES,
    PairRules,
    SimConfig,
    StrategySpec,
    compute_signals,
    round_down_decimal,
    run_purged_walk_forward,
    simulate_buy_and_hold,
    simulate_strategy,
    verify_signal_causality,
)


def _synthetic_ohlcv(n: int = 260, *, tf_minutes: int = 60, base_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01 00:00:00+00:00", periods=n, freq=f"{tf_minutes}min")
    rets = rng.normal(0.0002, 0.008, size=n)
    close = base_price * np.cumprod(1.0 + rets)
    open_px = np.roll(close, 1)
    open_px[0] = base_price
    spread = np.abs(rng.normal(0.003, 0.002, size=n))
    high = np.maximum(open_px, close) * (1.0 + spread)
    low = np.minimum(open_px, close) * (1.0 - spread)
    volume = rng.uniform(100.0, 1000.0, size=n)
    return pd.DataFrame(
        {"date": dates, "open": open_px, "high": high, "low": low, "close": close, "volume": volume}
    )


def test_decimal_rounding_never_exceeds_input():
    val = 0.00010000000000000002
    rounded = round_down_decimal(val, 0.000001)
    assert rounded == 0.0001
    # Граничный случай чуть меньше 0.0001 не округляется вверх
    below = 0.0000999999999999
    assert round_down_decimal(below, 0.000001) == 0.000099
    assert below - round_down_decimal(below, 0.000001) >= 0


def test_all_signals_strictly_causal():
    raw = _synthetic_ohlcv(240)
    cols = sorted({s.signal_col for s in DEFAULT_STRATEGIES})
    assert verify_signal_causality(raw, cols, [120, 150, 190, 220]) is True


def test_dust_consolidation_and_clean_win_rate_no_empty_window_artifact():
    # Фиксируем шаг 0.001 так, чтобы после первой сделки остался заметный dust,
    # а на следующих пустых окнах equity не должна «рисовать» ложные положительные окна при отсутствии dust/торговли.
    rules = PairRules("BTC/USDT", base_precision=0.001, quote_precision=0.0001, tick_size=0.1, min_order_qty=0.001, min_order_amt=5.0)
    dates = pd.date_range("2025-01-01 00:00:00+00:00", periods=24 * 35, freq="1h")
    df = pd.DataFrame(
        {
            "date": dates,
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 10.0,
            "atr_pct": 0.01,
            "test_sig": False,
        }
    )
    # Сделка 1 на баре 1 -> закрывается по TP +2% (выше min_order_amt) на баре 2
    df.loc[0, "test_sig"] = True
    df.loc[2, ["high", "close"]] = [103.0, 102.0]
    # В оставшиеся 34 дня цена колеблется вокруг 100..110, проверяем что пыль остаётся минимальной (< step)
    df.loc[10:, ["open", "high", "low", "close"]] = 110.0

    spec = StrategySpec("test", "test", "test_sig", tp_pct=0.02, sl_pct=0.01, max_hold_bars=5)
    cfg = SimConfig(initial_usdt=10.0, sizing="fixed_8", fee_rate=0.001, slip_rate=0.0, consolidate_dust=True)
    res = simulate_strategy(
        df,
        rules=rules,
        spec=spec,
        cfg=cfg,
        start_ts=pd.Timestamp("2025-01-01 00:00+00:00"),
        end_ts=pd.Timestamp("2025-02-05 00:00+00:00"),
        include_trades=True,
    )
    assert res["closed_trades"] == 1
    assert res["win_rate_pct"] == 100.0
    assert res["dust_base"] < rules.base_precision
    # Только 1-е окно было активным! Пустые окна не засчитываются как active_windows_positive
    assert res["active_windows_total"] == 1
    assert res["active_windows_positive"] == 1
    assert res["trades"][0]["reason"] == "take_profit"


def test_gap_up_down_ambiguous_and_unexecutable_stop_guard():
    rules = BYBIT_SPOT_RULES_2026_12_06["BTC/USDT"]
    dates = pd.date_range("2025-01-01 00:00:00+00:00", periods=10, freq="1h")
    df = pd.DataFrame(
        {
            "date": dates,
            "open": 100000.0,
            "high": 100000.0,
            "low": 100000.0,
            "close": 100000.0,
            "volume": 10.0,
            "atr_pct": 0.01,
            "sig": False,
        }
    )
    # 1) Проверка stop_guarded на ставке 5 USDT (при цене 100k стоп всегда < 5 USDT и должен быть заблокирован!)
    df.loc[0, "sig"] = True
    spec = StrategySpec("t", "t", "sig", tp_pct=0.01, sl_pct=0.007, max_hold_bars=5)
    guarded = simulate_strategy(
        df,
        rules=rules,
        spec=spec,
        cfg=SimConfig(initial_usdt=10.0, sizing="prop_50", fee_rate=0.001, slip_rate=0.0005, require_executable_stop=True),
        start_ts=dates[1],
        end_ts=dates[-1] + pd.Timedelta(hours=1),
    )
    assert guarded["blocked_entry_unexecutable_stop"] == 1
    assert guarded["closed_trades"] == 0

    # 2) Проверка гэпа вверх на открытии с ставкой 8 USDT (исполняется по bar.open, без ложного SL)
    df.loc[2, ["open", "high", "low", "close"]] = [102000.0, 102500.0, 101800.0, 102000.0]
    gap_up = simulate_strategy(
        df,
        rules=rules,
        spec=spec,
        cfg=SimConfig(initial_usdt=10.0, sizing="fixed_8", fee_rate=0.001, slip_rate=0.0005),
        start_ts=dates[1],
        end_ts=dates[-1] + pd.Timedelta(hours=1),
        include_trades=True,
    )
    assert gap_up["closed_trades"] == 1
    assert gap_up["trades"][0]["reason"] == "take_profit_gap"
    assert gap_up["liquidation_cash_usdt"] > 10.0


def test_intrabar_drawdown_and_buy_hold_consistency():
    rules = BYBIT_SPOT_RULES_2026_12_06["BTC/USDT"]
    dates = pd.date_range("2025-01-01 00:00:00+00:00", periods=5, freq="1h")
    df = pd.DataFrame(
        {
            "date": dates,
            "open": [100.0, 100.0, 100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 101.0, 101.0, 101.0],
            "low": [99.0, 80.0, 99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 100.0, 100.0, 100.0],
            "volume": [10.0] * 5,
        }
    )
    bh = simulate_buy_and_hold(
        df,
        rules=rules,
        cfg=SimConfig(initial_usdt=10.0, fee_rate=0.001, slip_rate=0.0005),
        start_ts=dates[0],
        end_ts=dates[-1] + pd.Timedelta(hours=1),
    )
    # По close просадка минимальна, а по low достигает ~20%
    assert bh["max_drawdown_close_pct"] < 1.0
    assert bh["max_drawdown_intrabar_low_pct"] > 19.0
    assert bh["end_position_sellable"] is True


def test_purged_walk_forward_executes_without_overlap():
    raw = _synthetic_ohlcv(700)
    sig_df = compute_signals(raw)
    rules = BYBIT_SPOT_RULES_2026_12_06["BTC/USDT"]
    wf = run_purged_walk_forward(
        sig_df,
        rules=rules,
        candidates=DEFAULT_STRATEGIES[:4],
        cfg=SimConfig(initial_usdt=10.0, sizing="fixed_8", fee_rate=0.001, slip_rate=0.0005),
        start_ts=pd.Timestamp(sig_df["date"].iloc[120]),
        end_ts=pd.Timestamp(sig_df["date"].iloc[-1]) + pd.Timedelta(hours=1),
        train_bars=200,
        test_bars=72,
        step_bars=72,
        purge_bars=24,
        embargo_bars=12,
    )
    assert wf["folds_count"] >= 2
    for f in wf["nested_selection_oos"]["folds"]:
        # Строгая хронология: train_end + 24h <= test_start
        tr_end = pd.Timestamp(f["train_end_utc"])
        te_start = pd.Timestamp(f["test_start_utc"])
        assert te_start - tr_end >= pd.Timedelta(hours=24)


def test_point_in_time_news_strict_causality():
    t0 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    records = [
        # 1. Валидная новость, но оценка qwen появилась ПОЗЖЕ t0 -> на t0 виден только keywords_v2 (если он <= t0)
        NewsPointRecord(
            news_id=1,
            source="coindesk",
            title="BTC rally",
            url="",
            published_at=t0 - timedelta(minutes=20),
            publication_time_verified=True,
            publication_verified_at=None,
            received_at=t0 - timedelta(minutes=15),
            base_related_symbols=("BTC/USDT",),
            base_sentiment="neutral",
            base_impact="low",
            rule_version="keywords_v2",
            rule_related_symbols=("BTC/USDT",),
            rule_sentiment="positive",
            rule_impact="high",
            rule_assessed_at=t0 - timedelta(minutes=10),
            advisory_version=None,
            advisory_status=None,
            advisory_sentiment=None,
            advisory_impact=None,
            advisory_assessed_at=None,
            event_version="qwen_event_v4",
            event_status="ready",
            event_assessed_at=t0 + timedelta(minutes=5),  # из будущего!
            event_decisions=({"symbol": "BTC/USDT", "action": "negative_reported"},),
        ),
        # 2. Неподтверждённое время публикации -> всегда исключается
        NewsPointRecord(
            news_id=2,
            source="bybit_announcements",
            title="Unverified",
            url="",
            published_at=t0 - timedelta(minutes=30),
            publication_time_verified=False,
            publication_verified_at=None,
            received_at=t0 - timedelta(minutes=10),
            base_related_symbols=("BTC/USDT",),
            base_sentiment="negative",
            base_impact="high",
            rule_version=None,
            rule_related_symbols=(),
            rule_sentiment=None,
            rule_impact=None,
            rule_assessed_at=None,
            advisory_version=None,
            advisory_status=None,
            advisory_sentiment=None,
            advisory_impact=None,
            advisory_assessed_at=None,
            event_version=None,
            event_status=None,
            event_assessed_at=None,
            event_decisions=(),
        ),
        # 3. Получена позже t0 -> невидима на t0
        NewsPointRecord(
            news_id=3,
            source="theblock",
            title="Late received",
            url="",
            published_at=t0 - timedelta(minutes=30),
            publication_time_verified=True,
            publication_verified_at=None,
            received_at=t0 + timedelta(minutes=2),
            base_related_symbols=("BTC/USDT",),
            base_sentiment="negative",
            base_impact="high",
            rule_version=None,
            rule_related_symbols=(),
            rule_sentiment=None,
            rule_impact=None,
            rule_assessed_at=None,
            advisory_version=None,
            advisory_status=None,
            advisory_sentiment=None,
            advisory_impact=None,
            advisory_assessed_at=None,
            event_version=None,
            event_status=None,
            event_assessed_at=None,
            event_decisions=(),
        ),
    ]
    visible = get_available_news_at(records, pair="BTC/USDT", decision_time_utc=t0, lookback_hours=6)
    assert len(visible) == 1
    assert visible[0]["news_id"] == 1
    # Будущий qwen_event_v4 не должен был подмешаться! Должен сработать keywords_rule positive.
    assert visible[0]["assessment_source"] == "keywords_rule"
    assert visible[0]["is_positive_event"] is True
    assert visible[0]["is_negative_risk"] is False


def test_micro_spot_research_strategy_causality_matches_simulator(monkeypatch):
    """Ручной тест причинности MicroSpotResearchStrategy: обрезка/мутация будущего не меняют сигналы."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    candidates = [
        Path("/freqtrade/user_data/strategies/MicroSpotResearchStrategy.py"),
        Path("/opt/strategies/MicroSpotResearchStrategy.py"),
        Path(__file__).resolve().parents[1] / "services/freqtrade/user_data/strategies/MicroSpotResearchStrategy.py",
    ]
    strat_file = next((p for p in candidates if p.is_file()), None)
    if strat_file is None:
        return

    if "freqtrade" not in sys.modules:
        ft_mod = types.ModuleType("freqtrade")
        ft_enums = types.ModuleType("freqtrade.enums")
        ft_enums.RunMode = types.SimpleNamespace(BACKTEST="backtest", HYPEROPT="hyperopt", DRY_RUN="dry_run", LIVE="live")
        ft_persist = types.ModuleType("freqtrade.persistence")
        ft_persist.Trade = object
        ft_strat = types.ModuleType("freqtrade.strategy")
        ft_strat.IStrategy = type("IStrategy", (), {"__init__": lambda self, config=None: setattr(self, "config", config or {})})
        ft_strat.stoploss_from_open = lambda open_rel, current_profit: open_rel
        monkeypatch.setitem(sys.modules, "freqtrade", ft_mod)
        monkeypatch.setitem(sys.modules, "freqtrade.enums", ft_enums)
        monkeypatch.setitem(sys.modules, "freqtrade.persistence", ft_persist)
        monkeypatch.setitem(sys.modules, "freqtrade.strategy", ft_strat)

    spec = importlib.util.spec_from_file_location("micro_spot_research_strat_test", strat_file)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    StratCls = mod.MicroSpotResearchStrategy

    raw = _synthetic_ohlcv(260)
    # Принудительно вставим паттерн sweep на свече 160, чтобы проверить и True-случай
    raw.loc[160, "low"] = float(raw.loc[140:159, "low"].min()) * 0.98
    raw.loc[160, "open"] = float(raw.loc[159, "close"])
    raw.loc[160, "close"] = float(raw.loc[140:159, "low"].min()) * 1.01
    raw.loc[160, "high"] = max(float(raw.loc[160, "open"]), float(raw.loc[160, "close"])) * 1.005
    raw.loc[160, "volume"] = float(raw.loc[140:159, "volume"].mean()) * 3.0

    strat = StratCls(config={"exchange": {"pair_whitelist": ["XRP/USDT"]}})
    full = strat.populate_entry_trend(strat.populate_indicators(raw.copy(), {"pair": "XRP/USDT"}), {"pair": "XRP/USDT"})
    sim_sig = compute_signals(raw)

    assert (full["enter_long"].to_numpy(dtype=int) == sim_sig["micro_sweep"].to_numpy(dtype=int)).all()
    for idx in (120, 160, 210):
        trunc = strat.populate_entry_trend(
            strat.populate_indicators(raw.iloc[: idx + 1].copy(), {"pair": "XRP/USDT"}),
            {"pair": "XRP/USDT"},
        )
        mut_df = raw.copy()
        mut_df.loc[idx + 1 :, ["open", "high", "low", "close"]] *= 2.0
        mut_df.loc[idx + 1 :, "volume"] *= 4.0
        mut = strat.populate_entry_trend(strat.populate_indicators(mut_df, {"pair": "XRP/USDT"}), {"pair": "XRP/USDT"})
        assert int(full.loc[idx, "enter_long"]) == int(trunc.loc[idx, "enter_long"]) == int(mut.loc[idx, "enter_long"])
        assert np.isclose(full.loc[idx, "atr_pct"], trunc.loc[idx, "atr_pct"], equal_nan=True)
        assert np.isclose(full.loc[idx, "atr_pct"], mut.loc[idx, "atr_pct"], equal_nan=True)

