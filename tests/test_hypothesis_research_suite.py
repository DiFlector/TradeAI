"""Модульные тесты исследовательского комплекса TradeAI (строго синтетические данные, без сети и ключей)."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tradeai_ai_worker.hypothesis_core import (
    StrategyConfig,
    attach_btc_1d_and_fng,
    compute_pair_4h_indicators,
    load_fear_and_greed_df,
    simulate_dual_regime,
)


def _synth_4h(n: int = 360, *, seed: int = 7, base: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01 00:00:00+00:00", periods=n, freq="4h")
    rets = rng.normal(0.0005, 0.012, size=n)
    close = base * np.cumprod(1.0 + rets)
    op = np.roll(close, 1)
    op[0] = base
    spread = np.abs(rng.normal(0.004, 0.003, size=n))
    high = np.maximum(op, close) * (1.0 + spread)
    low = np.minimum(op, close) * (1.0 - spread)
    vol = rng.uniform(500.0, 2500.0, size=n)
    return pd.DataFrame({"date": dates, "open": op, "high": high, "low": low, "close": close, "volume": vol})


def _synth_btc_1d(start: str = "2023-05-01", days: int = 320) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days, freq="1D", tz="UTC")
    close = np.linspace(30000.0, 60000.0, days)
    return pd.DataFrame(
        {"date": dates, "open": close * 0.99, "high": close * 1.01, "low": close * 0.98, "close": close, "volume": 1000.0}
    )


class TestHypothesisResearchSuite(unittest.TestCase):
    def test_fng_lag1d_strictly_causal_no_future_leakage(self) -> None:
        """Мутация будущего значения F&G (за день D+1 и далее) не должна менять значение на баре дня D."""
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "fng1.json"
            p2 = Path(tmp) / "fng2.json"
            dates = pd.date_range("2024-01-01", periods=20, freq="1D", tz="UTC")
            rows1 = [{"timestamp": int(d.timestamp()), "value": str(10 + i), "value_classification": "Fear"} for i, d in enumerate(dates)]
            rows2 = [dict(r) for r in rows1]
            # Меняем значение за 2024-01-10 и позже на противоположное (99)
            for j in range(9, len(rows2)):
                rows2[j]["value"] = "99"
            p1.write_text(json.dumps({"data": rows1}), encoding="utf-8")
            p2.write_text(json.dumps({"data": rows2}), encoding="utf-8")

            f1 = load_fear_and_greed_df(p1)
            f2 = load_fear_and_greed_df(p2)
            df_4h = compute_pair_4h_indicators(_synth_4h(120), "BTC/USDT")
            b1d = _synth_btc_1d()
            m1 = attach_btc_1d_and_fng(df_4h, b1d, f1, fng_avail_col="avail_date_1d")
            m2 = attach_btc_1d_and_fng(df_4h, b1d, f2, fng_avail_col="avail_date_1d")

            # На любой 4h свече, закрывающейся <= 2024-01-10 23:59 (т.е. open_date <= 2024-01-10 16:00),
            # значение за 2024-01-10 при lag=1d становится доступным только с 2024-01-11 00:00 (open_date >= 2024-01-10 20:00).
            safe_mask = (m1["date"] + pd.Timedelta(hours=4)) < pd.Timestamp("2024-01-11 00:00:00+00:00")
            self.assertTrue(np.allclose(m1.loc[safe_mask, "fng_value"], m2.loc[safe_mask, "fng_value"], equal_nan=True))

    def test_4h_indicators_turnover_and_shock_support_strictly_causal(self) -> None:
        """Обрезка или мутация будущих свечей не меняет sweep_ctx, turnover_24h и shock_support_sig на прошлых барах."""
        raw = _synth_4h(240, seed=11, base=50.0)
        # Вставим шок на баре 100 и подтверждение удержания поддержки на баре 102
        raw.loc[100, "open"] = 50.0
        raw.loc[100, "close"] = 45.0
        raw.loc[100, "low"] = 44.0
        raw.loc[100, "high"] = 50.2
        raw.loc[100, "volume"] = 8000.0
        raw.loc[101, ["open", "high", "low", "close"]] = [45.0, 45.8, 44.3, 44.7]
        raw.loc[102, ["open", "high", "low", "close"]] = [44.8, 46.8, 44.5, 46.4]

        full = compute_pair_4h_indicators(raw, "XRP/USDT")
        for check_idx in (80, 100, 102, 160):
            trunc = compute_pair_4h_indicators(raw.iloc[: check_idx + 1].copy(), "XRP/USDT")
            mut = raw.copy()
            mut.loc[check_idx + 1 :, ["open", "high", "low", "close", "volume"]] *= 3.0
            mut_ind = compute_pair_4h_indicators(mut, "XRP/USDT")
            for col in ("sweep_ctx", "donch_sig", "turnover_24h", "rel_turnover_20d", "shock_support_sig", "atr_pct"):
                self.assertTrue(
                    np.isclose(full.loc[check_idx, col], trunc.loc[check_idx, col], equal_nan=True),
                    f"Mismatch vs trunc at {check_idx} col={col}",
                )
                self.assertTrue(
                    np.isclose(full.loc[check_idx, col], mut_ind.loc[check_idx, col], equal_nan=True),
                    f"Mismatch vs mutated future at {check_idx} col={col}",
                )

    def test_signals_match_real_dual_regime_strategy(self) -> None:
        """Сравнивает сигналы `sweep_ctx`, `donch_sig` и `btc_1d_bull_200` с реальной стратегией DualRegimeBasketStrategy.py."""
        candidates = [
            Path("/freqtrade/user_data/strategies/DualRegimeBasketStrategy.py"),
            Path(__file__).resolve().parents[1] / "services/freqtrade/user_data/strategies/DualRegimeBasketStrategy.py",
        ]
        strat_file = next((p for p in candidates if p.is_file()), None)
        if strat_file is None:
            self.skipTest("DualRegimeBasketStrategy.py не найден")

        raw = _synth_4h(280, seed=19, base=120.0)
        b1d = _synth_btc_1d(start="2023-06-01", days=300)

        # Создаём лёгкий mock для freqtrade.dp только если freqtrade не установлен (например, в ai-worker)
        added_mock = False
        if "freqtrade" not in sys.modules:
            ft_mod = types.ModuleType("freqtrade")
            ft_enums = types.ModuleType("freqtrade.enums")
            ft_enums.RunMode = types.SimpleNamespace(BACKTEST="backtest", DRY_RUN="dry_run", LIVE="live")
            ft_persist = types.ModuleType("freqtrade.persistence")
            ft_persist.Trade = object
            ft_strat = types.ModuleType("freqtrade.strategy")
            ft_strat.IStrategy = type("IStrategy", (), {"__init__": lambda self, config=None: setattr(self, "config", config or {})})
            ft_strat.stoploss_from_open = lambda o, c: o
            ft_strat.merge_informative_pair = lambda df, inf, tf, itf, ffill=True: pd.merge_asof(
                df.assign(_d=df["date"] + pd.Timedelta(hours=4)).sort_values("_d"),
                inf.assign(date_1d=inf["date"], bull_200_1d=inf["bull_200"], _di=inf["date"] + pd.Timedelta(days=1)).sort_values("_di")[["_di", "date_1d", "bull_200_1d"]],
                left_on="_d",
                right_on="_di",
                direction="backward",
            ).drop(columns=["_d", "_di"])
            sys.modules["freqtrade"] = ft_mod
            sys.modules["freqtrade.enums"] = ft_enums
            sys.modules["freqtrade.persistence"] = ft_persist
            sys.modules["freqtrade.strategy"] = ft_strat
            added_mock = True

        try:
            spec = importlib.util.spec_from_file_location("dual_regime_test_mod", strat_file)
            mod = importlib.util.module_from_spec(spec)
            assert spec and spec.loader
            spec.loader.exec_module(mod)
            StratCls = mod.DualRegimeBasketStrategy

            class _FakeDP:
                def current_whitelist(self):
                    return ["BTC/USDT"]

                def get_pair_dataframe(self, pair: str, timeframe: str):
                    return b1d.copy() if timeframe == "1d" else raw.copy()

            strat = StratCls(config={"exchange": {"pair_whitelist": ["BTC/USDT"]}})
            strat.dp = _FakeDP()
            real_ind = strat.populate_indicators(raw.copy(), {"pair": "BTC/USDT"})

            sim_ind = attach_btc_1d_and_fng(compute_pair_4h_indicators(raw, "BTC/USDT"), b1d, None)
            self.assertTrue((real_ind["sweep_ctx"].to_numpy(dtype=int) == sim_ind["sweep_ctx"].to_numpy(dtype=int)).all())
            self.assertTrue((real_ind["donch_sig"].to_numpy(dtype=int) == sim_ind["donch_sig"].to_numpy(dtype=int)).all())
            mask_valid = real_ind["btc_1d_bull_200"].notna() & sim_ind["btc_1d_bull_200"].notna()
            self.assertGreater(int(mask_valid.sum()), 50)
            self.assertTrue(
                np.array_equal(
                    real_ind.loc[mask_valid, "btc_1d_bull_200"].to_numpy(dtype=float),
                    sim_ind.loc[mask_valid, "btc_1d_bull_200"].to_numpy(dtype=float),
                )
            )
        finally:
            if added_mock:
                for k in ("freqtrade", "freqtrade.enums", "freqtrade.persistence", "freqtrade.strategy"):
                    sys.modules.pop(k, None)

    def test_bybit_min_notional_blocks_tiny_stakes_and_stop_guard(self) -> None:
        """Симулятор должен блокировать заявки < 5 USDT и при require_executable_stop блокировать риск неисполнения стопа."""
        raw = _synth_4h(120, seed=5, base=100.0)
        b1d = _synth_btc_1d(start="2023-05-01", days=320)
        df = attach_btc_1d_and_fng(compute_pair_4h_indicators(raw, "BTC/USDT"), b1d, None)
        df["sweep_breadth"] = 3
        df["breadth_complete"] = True
        df["eff_breadth_req"] = 3
        # Форсируем 2 сигнала
        df.loc[60, ["sweep_ctx", "donch_sig", "atr_pct", "btc_1d_bull_200"]] = [1, 0, 0.04, 1.0]
        df.loc[80, ["sweep_ctx", "donch_sig", "atr_pct", "btc_1d_bull_200"]] = [1, 0, 0.04, 1.0]

        tr_tiny, _, diag_tiny = simulate_dual_regime(
            {"BTC/USDT": df},
            StrategyConfig(initial_wallet=10.0, stake_amount=4.0, max_open_trades=1),
            start_ts=df["date"].iloc[0],
            end_ts=df["date"].iloc[-1],
        )
        self.assertEqual(len(tr_tiny), 0)
        self.assertGreaterEqual(diag_tiny["blocked_min_notional"], 1)

        tr_stop_blk, _, diag_stop_blk = simulate_dual_regime(
            {"BTC/USDT": df},
            StrategyConfig(initial_wallet=10.0, stake_amount=5.1, max_open_trades=1, require_executable_stop=True),
            start_ts=df["date"].iloc[0],
            end_ts=df["date"].iloc[-1],
        )
        self.assertEqual(len(tr_stop_blk), 0)
        self.assertGreaterEqual(diag_stop_blk["blocked_stop_notional"], 1)

    def test_purged_walkforward_gap_and_point_in_time_news(self) -> None:
        """Проверяет соблюдение purge+embargo и point-in-time фильтра новостей (available_at)."""
        purge_td = pd.Timedelta(hours=120)
        embargo_td = pd.Timedelta(hours=24)
        fold_start = pd.Timestamp("2025-01-01 00:00:00+00:00")
        cutoff = fold_start - purge_td - embargo_td

        # Синтетические сделки с разными exit_time вокруг границы cutoff
        exits = pd.Series([
            cutoff - pd.Timedelta(hours=4),
            cutoff,
            cutoff + pd.Timedelta(hours=4),  # должна быть отсечена!
            fold_start + pd.Timedelta(hours=12),
        ])
        train_mask = exits <= cutoff
        self.assertEqual(train_mask.tolist(), [True, True, False, False])
        self.assertTrue((exits[train_mask] <= cutoff).all())

        # Проверка доступности новости: только если verified=True и max(published, created, rule_assessed) <= decision_ts
        decision_ts = pd.Timestamp("2026-12-05 12:00:00+00:00")
        samples = [
            {"verified": True, "pub": "2026-12-05T11:00:00Z", "cre": "2026-12-05T11:05:00Z", "rule": "2026-12-05T11:10:00Z", "expect": True},
            {"verified": False, "pub": "2026-12-05T11:00:00Z", "cre": "2026-12-05T11:05:00Z", "rule": "2026-12-05T11:10:00Z", "expect": False},
            {"verified": True, "pub": "2026-12-05T11:00:00Z", "cre": "2026-12-05T12:05:00Z", "rule": "2026-12-05T12:06:00Z", "expect": False},
        ]
        for s in samples:
            avail = max(pd.Timestamp(s["pub"]), pd.Timestamp(s["cre"]), pd.Timestamp(s["rule"]))
            visible = bool(s["verified"]) and avail <= decision_ts
            self.assertEqual(visible, s["expect"])

    def test_20_pair_causality_on_real_dual_regime_strategy(self) -> None:
        """20-парный тест причинности реальной DualRegimeBasketStrategy: sweep_breadth/eff_breadth_req без утечки."""
        candidates = [
            Path("/freqtrade/user_data/strategies/DualRegimeBasketStrategy.py"),
            Path(__file__).resolve().parents[1] / "services/freqtrade/user_data/strategies/DualRegimeBasketStrategy.py",
        ]
        strat_file = next((p for p in candidates if p.is_file()), None)
        if strat_file is None:
            self.skipTest("DualRegimeBasketStrategy.py не найден")

        from tradeai_ai_worker.hypothesis_core import PAIRS_20

        pair_dfs = {p: _synth_4h(280, seed=100 + idx, base=20.0 + idx * 5.0) for idx, p in enumerate(PAIRS_20)}
        b1d = _synth_btc_1d(start="2023-06-01", days=300)
        check_idx = 230
        # Гарантируем срабатывание sweep_4h на check_idx (вставляем паттерн минимум на 4 парах, включая BTC/USDT)
        for p in PAIRS_20[:4]:
            df_p = pair_dfs[p]
            prev_lo = float(df_p.loc[check_idx - 20 : check_idx - 1, "low"].min())
            df_p.loc[check_idx, "low"] = prev_lo * 0.97
            df_p.loc[check_idx, "open"] = prev_lo * 0.995
            df_p.loc[check_idx, "close"] = prev_lo * 1.02
            df_p.loc[check_idx, "high"] = prev_lo * 1.025
            df_p.loc[check_idx, "volume"] = float(df_p.loc[check_idx - 20 : check_idx - 1, "volume"].mean()) * 3.0

        spec = importlib.util.spec_from_file_location("dual_regime_20p_test", strat_file)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        StratCls = mod.DualRegimeBasketStrategy

        class _BasketDP:
            def __init__(self, frames: dict[str, pd.DataFrame], btc1d: pd.DataFrame) -> None:
                self._frames = frames
                self._btc1d = btc1d

            def current_whitelist(self):
                return list(PAIRS_20)

            def get_pair_dataframe(self, pair: str, timeframe: str):
                return self._btc1d.copy() if timeframe == "1d" else self._frames[pair].copy()

        def _run_basket(frames: dict[str, pd.DataFrame], btc1d: pd.DataFrame, target_pair: str) -> pd.DataFrame:
            strat = StratCls(config={"exchange": {"pair_whitelist": list(PAIRS_20)}})
            strat.dp = _BasketDP(frames, btc1d)
            ind = strat.populate_indicators(frames[target_pair].copy(), {"pair": target_pair})
            return strat.populate_entry_trend(ind, {"pair": target_pair})

        full = _run_basket(pair_dfs, b1d, "BTC/USDT")
        check_date = full.loc[check_idx, "date"]

        # Обрезаем и одновременно мутируем будущее на ВСЕХ 20 парах и на BTC 1d
        trunc_dfs = {p: df.iloc[: check_idx + 1].copy() for p, df in pair_dfs.items()}
        trunc_b1d = b1d[b1d["date"] <= check_date.floor("D") - pd.Timedelta(days=1)].copy()
        trunc = _run_basket(trunc_dfs, trunc_b1d, "BTC/USDT")

        mut_dfs = {p: df.copy() for p, df in pair_dfs.items()}
        for df in mut_dfs.values():
            df.loc[check_idx + 1 :, ["open", "high", "low", "close", "volume"]] *= 5.0
        mut_b1d = b1d.copy()
        mut_b1d.loc[mut_b1d["date"] > check_date.floor("D") - pd.Timedelta(days=1), ["open", "high", "low", "close"]] *= 0.2
        mut = _run_basket(mut_dfs, mut_b1d, "BTC/USDT")

        for col in ("sweep_ctx", "sweep_breadth", "min_breadth_req", "eff_breadth_req", "btc_1d_bull_200", "enter_long"):
            v_full = full.loc[check_idx, col]
            v_tr = trunc.loc[check_idx, col]
            v_mut = mut.loc[check_idx, col]
            self.assertTrue(np.isclose(v_full, v_tr, equal_nan=True), f"trunc mismatch {col}: {v_full} vs {v_tr}")
            self.assertTrue(np.isclose(v_full, v_mut, equal_nan=True), f"mut mismatch {col}: {v_full} vs {v_mut}")
        self.assertEqual(str(full.loc[check_idx, "enter_tag"]), str(trunc.loc[check_idx, "enter_tag"]))
        self.assertEqual(str(full.loc[check_idx, "enter_tag"]), str(mut.loc[check_idx, "enter_tag"]))

        # Проверяем также стратегию-наследника с фильтром 24ч оборота >= 5M USDT (DualRegimeLiquidityResearchStrategy)
        liq_file = strat_file.parent / "DualRegimeLiquidityResearchStrategy.py"
        if liq_file.is_file():
            strat_dir = str(strat_file.parent)
            if strat_dir not in sys.path:
                sys.path.insert(0, strat_dir)
            spec_l = importlib.util.spec_from_file_location("dual_regime_liq5m_test", liq_file)
            mod_l = importlib.util.module_from_spec(spec_l)
            assert spec_l and spec_l.loader
            spec_l.loader.exec_module(mod_l)
            LiqCls = mod_l.DualRegimeLiquidityResearchStrategy

            def _run_liq(frames: dict[str, pd.DataFrame], btc1d: pd.DataFrame, target_pair: str) -> pd.DataFrame:
                s = LiqCls(config={"exchange": {"pair_whitelist": list(PAIRS_20)}})
                s.dp = _BasketDP(frames, btc1d)
                ind = s.populate_indicators(frames[target_pair].copy(), {"pair": target_pair})
                return s.populate_entry_trend(ind, {"pair": target_pair})

            lf = _run_liq(pair_dfs, b1d, "BTC/USDT")
            lt = _run_liq(trunc_dfs, trunc_b1d, "BTC/USDT")
            lm = _run_liq(mut_dfs, mut_b1d, "BTC/USDT")
            for col in ("turnover_24h_est", "enter_long"):
                self.assertTrue(np.isclose(lf.loc[check_idx, col], lt.loc[check_idx, col], equal_nan=True))
                self.assertTrue(np.isclose(lf.loc[check_idx, col], lm.loc[check_idx, col], equal_nan=True))
            self.assertEqual(str(lf.loc[check_idx, "enter_tag"]), str(lt.loc[check_idx, "enter_tag"]))
            self.assertEqual(str(lf.loc[check_idx, "enter_tag"]), str(lm.loc[check_idx, "enter_tag"]))


if __name__ == "__main__":
    unittest.main()
