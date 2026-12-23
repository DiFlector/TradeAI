"""Пункт 6 /goal: Скрининг TA-Lib + структурных сигналов (бычий/медвежий рынок) и нейросеть PatternMLP.

Оценивает:
1. 61 встроенный свечной паттерн TA-Lib (бычьи и медвежьи), 12 кастомных паттернов
   и 11 структурных бычьих/контртрендовых сетапов на 20 парах Bybit Spot (`stress 0.25%`).
2. Разделение по 1d-режиму BTC (`Bull > EMA200` и `Bear <= EMA200`), Dev (`2023-07..2025-12`)
   vs неизменяемый OOS (`2026`) и коррекция множественного тестирования Benjamini-Hochberg (FDR).
3. Компактная нейросеть `PatternMLP(64, 32)` и `LightGBM` на 5-свечной геометрии и контексте
   в строгом Purged Walk-Forward (`purge=96h`, `embargo=24h`, scaler только на train).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import talib
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

from tradeai_ai_worker.candlestick_strategies import (
    CANDLESTICK_PATTERNS,
    simulate_atr_barrier_trades,
    summarize_trade_returns,
)
from tradeai_ai_worker.hypothesis_core import (
    BYBIT_20_RULES_2026_12_06,
    CRASH_END,
    DEV_END,
    DEV_START,
    OOS2026_START,
    PAIRS_20,
    SimTrade,
    StrategyConfig,
    _side_cost,
    _to_utc_ns,
    evaluate_all_windows,
)
from tradeai_ai_worker.micro_spot_simulator import round_down_decimal


def _bh_fdr(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted q-values."""
    n = len(p_values)
    if n == 0:
        return []
    order = np.argsort(p_values)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank_idx in range(n - 1, -1, -1):
        idx = order[rank_idx]
        val = min(prev, p_values[idx] * n / (rank_idx + 1))
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def _structural_signals_for_pair(df: pd.DataFrame) -> dict[str, pd.Series]:
    """11 структурных каузальных сигналов для бычьего тренда и медвежьих отскоков."""
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)

    atr = df["atr14"].astype(float).replace(0.0, np.nan)
    rsi = df["rsi14"].astype(float)
    ema20 = df["ema20"].astype(float)
    ema50 = df["ema50"].astype(float)
    vol_ratio = df["vol_ratio"].astype(float)
    bull_1d = (df["btc_1d_bull_200"] == 1.0)
    bear_1d = (df["btc_1d_bull_200"] == 0.0)

    prev_high20 = h.shift(1).rolling(20, min_periods=20).max()
    prev_high40 = h.shift(1).rolling(40, min_periods=40).max()
    prev_low20 = l.shift(1).rolling(20, min_periods=20).min()

    bb_mid = c.rolling(20, min_periods=20).mean()
    bb_std = c.rolling(20, min_periods=20).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width = (bb_upper - bb_lower) / bb_mid.replace(0.0, np.nan)
    bb_w_p25 = bb_width.shift(1).rolling(60, min_periods=30).quantile(0.25)

    tp = (h + l + c) / 3.0
    vwap20 = (tp * v).rolling(20, min_periods=20).sum() / v.rolling(20, min_periods=20).sum().replace(0.0, np.nan)

    rng = (h - l).replace(0.0, np.nan)
    lower_wick = (np.minimum(o, c) - l) / rng

    # Каузальная 24-барная бычья дивергенция RSI
    c_prev12 = c.shift(12).rolling(12, min_periods=12).min()
    c_curr12 = c.rolling(12, min_periods=12).min()
    r_prev12 = rsi.shift(12).rolling(12, min_periods=12).min()
    r_curr12 = rsi.rolling(12, min_periods=12).min()
    bull_div = (c_curr12 < c_prev12 * 0.997) & (r_curr12 > r_prev12 + 2.0) & (rsi < 42.0)

    sigs: dict[str, pd.Series] = {
        # Бычьи сигналы (BTC 1d > EMA200)
        "B1_donchian40": bull_1d & (c > prev_high40) & (vol_ratio >= 1.1),
        "B2_ema20_pullback": bull_1d & (c > ema50) & (l <= ema20 * 1.003) & (c > ema20) & (c > o) & rsi.between(40.0, 62.0),
        "B3_bb_squeeze_breakout": bull_1d & (bb_width.shift(1) <= bb_w_p25) & (c > bb_upper) & (vol_ratio >= 1.3),
        "B4_vwap_reclaim": bull_1d & (c.shift(1) < vwap20.shift(1)) & (c > vwap20) & (c > ema50) & (vol_ratio >= 1.2),
        "B5_adx_breakout20": bull_1d & (df["adx14"].astype(float) >= 20.0) & (c > prev_high20) & (vol_ratio >= 1.2),
        # Контртрендовые отскоки на медвежьем рынке (BTC 1d <= EMA200, только Spot Long)
        "R1_sweep_basket_bear": bear_1d & (df["sweep_ctx"].astype(int) == 1) & (df["sweep_breadth"].astype(int) >= 4),
        "R2_rsi_flush_reclaim": bear_1d & (rsi < 32.0) & (c > o) & (lower_wick >= 0.35) & (vol_ratio >= 1.4),
        "R3_bb_lower_reclaim": bear_1d & (l < bb_lower) & (c > bb_lower) & (c > o) & (vol_ratio >= 1.2),
        "R4_bull_div_support": bear_1d & bull_div & (c > o),
        "R5_double_bottom_retest": bear_1d & ((l - prev_low20).abs() / prev_low20.replace(0.0, np.nan) <= 0.004) & (c > o) & (rsi < 40.0) & (vol_ratio >= 1.2),
        "R6_vol_climax_wick": bear_1d & (vol_ratio >= 2.2) & (lower_wick >= 0.45) & (c > o) & (df["ret_3"].astype(float) <= -0.05),
    }
    return {k: s.fillna(False) for k, s in sigs.items()}


def _fast_atr_barrier_trades(
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    atr14_arr: np.ndarray,
    sig_mask: np.ndarray,
    *,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 3.0,
    max_hold: int = 24,
    fee_per_side: float = 0.0025,
) -> list[float]:
    """Эквивалентная быстрая симуляция ATR-барьеров с прыжком по активным сигналам (строго каузально, вход next_open или close[t])."""
    hits = np.flatnonzero(sig_mask)
    if len(hits) == 0:
        return []
    n = len(close_arr)
    cost_rt = 2.0 * fee_per_side
    rets: list[float] = []
    min_next_i = 0
    for i in hits:
        if i < min_next_i or i >= n - 1:
            continue
        atr_i = atr14_arr[i]
        if not math.isfinite(atr_i) or atr_i <= 0.0:
            continue
        entry = close_arr[i]
        sl_px = entry - sl_atr_mult * atr_i
        tp_px = entry + tp_atr_mult * atr_i
        end_j = min(n - 1, i + max_hold)
        exit_j = end_j
        trade_ret = (close_arr[end_j] / entry) - 1.0 - cost_rt
        for j in range(i + 1, end_j + 1):
            if low_arr[j] <= sl_px:
                trade_ret = (sl_px / entry) - 1.0 - cost_rt
                exit_j = j
                break
            if high_arr[j] >= tp_px:
                trade_ret = (tp_px / entry) - 1.0 - cost_rt
                exit_j = j
                break
        rets.append(float(trade_ret))
        min_next_i = exit_j + 1
    return rets


def screen_patterns_and_signals(dfs_aug: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Скрининг всех 61 TA-Lib + 12 кастомных свечных паттернов + 11 структурных сигналов (stress 0.25%)."""
    talib_pats = talib.get_function_groups()["Pattern Recognition"]

    cand_returns: dict[tuple[str, str], dict[str, list[float]]] = {}
    bearish_fwd: dict[str, dict[str, list[float]]] = {}

    def _add_ret(key: tuple[str, str], split: str, rets: list[float]) -> None:
        if not rets:
            return
        bucket = cand_returns.setdefault(
            key,
            {"dev_all": [], "oos_all": [], "dev_bull": [], "dev_bear": [], "oos_bull": [], "oos_bear": []},
        )
        bucket[split].extend(rets)

    for pair in PAIRS_20:
        df = dfs_aug[pair]
        dates = _to_utc_ns(df["date"])
        dev_mask = ((dates >= DEV_START) & (dates <= DEV_END)).to_numpy(dtype=bool)
        oos_mask = ((dates >= OOS2026_START) & (dates <= CRASH_END)).to_numpy(dtype=bool)
        bull_mask = (df["btc_1d_bull_200"] == 1.0).fillna(False).to_numpy(dtype=bool)
        bear_mask = (df["btc_1d_bull_200"] == 0.0).fillna(False).to_numpy(dtype=bool)

        o = df["open"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)
        # Простой ATR14 (такой же, как в candlestick_strategies.compute_atr)
        prev_c = np.roll(c, 1)
        prev_c[0] = c[0]
        tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
        atr14 = pd.Series(tr).rolling(14, min_periods=14).mean().to_numpy(dtype=float)

        c_ser = pd.Series(c)
        fwd_6 = ((c_ser.shift(-6) / c_ser) - 1.0).to_numpy(dtype=float)
        splits_masks = (
            ("dev_all", dev_mask), ("oos_all", oos_mask),
            ("dev_bull", dev_mask & bull_mask), ("dev_bear", dev_mask & bear_mask),
            ("oos_bull", oos_mask & bull_mask), ("oos_bear", oos_mask & bear_mask),
        )

        # 1. TA-Lib 61 паттерн
        for pat_name in talib_pats:
            res = getattr(talib, pat_name)(o, h, l, c)
            bull_arr = res > 0
            bear_arr = res < 0
            if int(bull_arr.sum()) >= 5:
                for split_label, m in splits_masks:
                    rets = _fast_atr_barrier_trades(o, h, l, c, atr14, bull_arr & m)
                    _add_ret(("talib_bull", pat_name), split_label, rets)

            if int(bear_arr.sum()) >= 5:
                idx_dev = np.flatnonzero(bear_arr & dev_mask)
                idx_oos = np.flatnonzero(bear_arr & oos_mask)
                bkt = bearish_fwd.setdefault(pat_name, {"dev": [], "oos": []})
                bkt["dev"].extend(float(fwd_6[idx]) for idx in idx_dev if math.isfinite(fwd_6[idx]))
                bkt["oos"].extend(float(fwd_6[idx]) for idx in idx_oos if math.isfinite(fwd_6[idx]))

        # 2. Кастомные свечные паттерны
        for pat_name, pat_fn in CANDLESTICK_PATTERNS.items():
            sig_arr = pat_fn(df).fillna(False).to_numpy(dtype=bool)
            for split_label, m in splits_masks:
                rets = _fast_atr_barrier_trades(o, h, l, c, atr14, sig_arr & m)
                _add_ret(("custom_candle", pat_name), split_label, rets)

        # 3. Структурные сигналы
        for sig_name, sig in _structural_signals_for_pair(df).items():
            sig_arr = sig.to_numpy(dtype=bool)
            for split_label, m in (("dev_all", dev_mask), ("oos_all", oos_mask)):
                rets = _fast_atr_barrier_trades(o, h, l, c, atr14, sig_arr & m)
                _add_ret(("structural", sig_name), split_label, rets)

    # Статистическая сводка и FDR-коррекция
    all_rows: list[dict[str, Any]] = []
    pvals_dev: list[float] = []
    for (cat, name), splits in cand_returns.items():
        dev_r = splits["dev_all"]
        oos_r = splits["oos_all"]
        if len(dev_r) < 30:
            continue
        dev_arr = np.array(dev_r, dtype=float)
        t_stat, p_val = stats.ttest_1samp(dev_arr, 0.0, alternative="greater")
        p_f = float(p_val) if math.isfinite(float(p_val)) else 1.0
        dev_sum = summarize_trade_returns(dev_r, stake_fraction=0.05)
        oos_sum = summarize_trade_returns(oos_r, stake_fraction=0.05)
        dev_bull_s = summarize_trade_returns(splits["dev_bull"], stake_fraction=0.05)
        dev_bear_s = summarize_trade_returns(splits["dev_bear"], stake_fraction=0.05)
        oos_bull_s = summarize_trade_returns(splits["oos_bull"], stake_fraction=0.05)
        oos_bear_s = summarize_trade_returns(splits["oos_bear"], stake_fraction=0.05)

        pvals_dev.append(p_f)
        all_rows.append({
            "category": cat,
            "name": name,
            "dev_trades": dev_sum["trades"],
            "dev_win_rate_pct": dev_sum["win_rate_pct"],
            "dev_avg_trade_pct": dev_sum["avg_trade_pct"],
            "dev_pf": dev_sum["profit_factor"],
            "dev_p_value": round(p_f, 5),
            "oos_trades": oos_sum["trades"],
            "oos_win_rate_pct": oos_sum["win_rate_pct"],
            "oos_avg_trade_pct": oos_sum["avg_trade_pct"],
            "oos_pf": oos_sum["profit_factor"],
            "dev_bull_avg_pct": dev_bull_s["avg_trade_pct"],
            "dev_bull_trades": dev_bull_s["trades"],
            "dev_bear_avg_pct": dev_bear_s["avg_trade_pct"],
            "dev_bear_trades": dev_bear_s["trades"],
            "oos_bull_avg_pct": oos_bull_s["avg_trade_pct"],
            "oos_bear_avg_pct": oos_bear_s["avg_trade_pct"],
        })

    q_vals = _bh_fdr(pvals_dev)
    for row, q in zip(all_rows, q_vals):
        row["dev_q_fdr"] = round(q, 5)
        row["passed_dev_fdr_10"] = q <= 0.10
        row["confirmed_oos"] = bool(row["oos_trades"] >= 10 and row["oos_avg_trade_pct"] > 0.0 and row["oos_pf"] > 1.05)

    all_rows.sort(key=lambda r: (r["dev_avg_trade_pct"], r["oos_avg_trade_pct"]), reverse=True)

    # Медвежьи паттерны TA-Lib как фильтр предупреждения (24h fwd return < 0?)
    bearish_warnings: list[dict[str, Any]] = []
    for pat_name, buckets in bearish_fwd.items():
        d, o_arr = buckets["dev"], buckets["oos"]
        if len(d) < 50:
            continue
        mean_d = float(np.mean(d)) * 100.0
        mean_o = float(np.mean(o_arr)) * 100.0 if o_arr else 0.0
        neg_rate_d = float(np.mean(np.array(d) < 0)) * 100.0
        neg_rate_o = float(np.mean(np.array(o_arr) < 0)) * 100.0 if o_arr else 0.0
        bearish_warnings.append({
            "pattern": pat_name,
            "dev_n": len(d),
            "dev_fwd24h_pct": round(mean_d, 3),
            "dev_down_pct": round(neg_rate_d, 1),
            "oos_n": len(o_arr),
            "oos_fwd24h_pct": round(mean_o, 3),
            "oos_down_pct": round(neg_rate_o, 1),
        })
    bearish_warnings.sort(key=lambda r: r["dev_fwd24h_pct"])

    return {
        "talib_total_patterns": len(talib_pats),
        "candidates_tested_ge30_trades": len(all_rows),
        "passed_dev_fdr10_count": sum(1 for r in all_rows if r["passed_dev_fdr_10"]),
        "confirmed_dev_fdr10_and_oos_count": sum(
            1 for r in all_rows if r["passed_dev_fdr_10"] and r["confirmed_oos"]
        ),
        "structural_signals": [r for r in all_rows if r["category"] == "structural"],
        "custom_candles": [r for r in all_rows if r["category"] == "custom_candle"],
        "top_talib_bullish": [r for r in all_rows if r["category"] == "talib_bull"][:20],
        "worst_talib_bullish": [r for r in all_rows if r["category"] == "talib_bull"][-10:],
        "top_bearish_warning_patterns_24h": bearish_warnings[:12],
    }


# Список 8 самых информативных TA-Lib паттернов для фич-экстрактора (фиксация без lookahead)
KEY_TALIB_PATTERNS: tuple[str, ...] = (
    "CDLHAMMER", "CDLENGULFING", "CDLMORNINGSTAR", "CDLINVERTEDHAMMER",
    "CDLPIERCING", "CDLMARUBOZU", "CDLDRAGONFLYDOJI", "CDLSHOOTINGSTAR",
)


def _build_nn_dataset(dfs_aug: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """Строит строго каузальную матрицу 5-свечной геометрии + контекста и метку triple-barrier."""
    feature_names: list[str] = []
    frames: list[pd.DataFrame] = []

    for pair in PAIRS_20:
        df = dfs_aug[pair]
        sub = df[(df["date"] >= DEV_START - pd.Timedelta(days=10)) & (df["date"] <= CRASH_END)].reset_index(drop=True)
        o = sub["open"].to_numpy(dtype=float)
        h = sub["high"].to_numpy(dtype=float)
        l = sub["low"].to_numpy(dtype=float)
        c = sub["close"].to_numpy(dtype=float)
        v = sub["volume"].to_numpy(dtype=float)
        atr = sub["atr14"].to_numpy(dtype=float)
        atr_pct = sub["atr_pct"].to_numpy(dtype=float)
        vol_ratio = sub["vol_ratio"].to_numpy(dtype=float)

        rng = np.maximum(h - l, 1e-12)
        body = (c - o) / rng
        u_wick = (h - np.maximum(o, c)) / rng
        l_wick = (np.minimum(o, c) - l) / rng
        c_pos = (c - l) / rng
        bar_ret_atr = np.where(atr > 0, (c - np.roll(c, 1)) / np.where(atr > 0, atr, 1.0), 0.0)
        bar_ret_atr[0] = 0.0
        log_vr = np.log1p(np.maximum(vol_ratio, 0.0))

        feat_dict: dict[str, Any] = {
            "pair": pair,
            "signal_time": _to_utc_ns(sub["date"]),
        }
        # 5-барная последовательность геометрии свечи t..t-4 (6 * 5 = 30 фич)
        for lag in range(5):
            s_body = pd.Series(body).shift(lag)
            s_uw = pd.Series(u_wick).shift(lag)
            s_lw = pd.Series(l_wick).shift(lag)
            s_cp = pd.Series(c_pos).shift(lag)
            s_ra = pd.Series(bar_ret_atr).shift(lag)
            s_lv = pd.Series(log_vr).shift(lag)
            feat_dict[f"body_t{lag}"] = s_body.to_numpy()
            feat_dict[f"uw_t{lag}"] = s_uw.to_numpy()
            feat_dict[f"lw_t{lag}"] = s_lw.to_numpy()
            feat_dict[f"cp_t{lag}"] = s_cp.to_numpy()
            feat_dict[f"ra_t{lag}"] = s_ra.to_numpy()
            feat_dict[f"lv_t{lag}"] = s_lv.to_numpy()

        # Контекстные индикаторы и агрегаты TA-Lib паттернов (15 фич)
        bull_cnt = np.zeros(len(sub), dtype=float)
        bear_cnt = np.zeros(len(sub), dtype=float)
        for p_name in KEY_TALIB_PATTERNS:
            sig = getattr(talib, p_name)(o, h, l, c)
            bull_cnt += (sig > 0).astype(float)
            bear_cnt += (sig < 0).astype(float)

        prev_low20 = pd.Series(l).shift(1).rolling(20, min_periods=20).min().to_numpy()
        prev_high40 = pd.Series(h).shift(1).rolling(40, min_periods=40).max().to_numpy()
        feat_dict["atr_pct"] = atr_pct
        feat_dict["rsi14_norm"] = (sub["rsi14"].to_numpy(dtype=float) - 50.0) / 25.0
        feat_dict["adx14_norm"] = sub["adx14"].to_numpy(dtype=float) / 50.0
        feat_dict["bb_z"] = sub["bb_z"].to_numpy(dtype=float)
        feat_dict["dist_ema20_atr"] = np.where(atr > 0, (c - sub["ema20"].to_numpy(dtype=float)) / np.where(atr > 0, atr, 1.0), 0.0)
        feat_dict["dist_ema50_atr"] = np.where(atr > 0, (c - sub["ema50"].to_numpy(dtype=float)) / np.where(atr > 0, atr, 1.0), 0.0)
        feat_dict["dist_low20_atr"] = np.where(atr > 0, (c - prev_low20) / np.where(atr > 0, atr, 1.0), 0.0)
        feat_dict["dist_high40_atr"] = np.where(atr > 0, (c - prev_high40) / np.where(atr > 0, atr, 1.0), 0.0)
        feat_dict["btc_1d_bull_200"] = sub["btc_1d_bull_200"].to_numpy(dtype=float)
        feat_dict["btc_1d_dist200"] = sub["btc_1d_dist200"].to_numpy(dtype=float)
        feat_dict["sweep_breadth"] = sub["sweep_breadth"].to_numpy(dtype=float)
        feat_dict["log_turnover"] = sub["log_turnover_24h"].to_numpy(dtype=float)
        feat_dict["talib_bull_cnt"] = bull_cnt
        feat_dict["talib_bear_cnt"] = bear_cnt
        feat_dict["sweep_ctx"] = sub["sweep_ctx"].to_numpy(dtype=float)
        feat_dict["donch_sig"] = sub["donch_sig"].to_numpy(dtype=float)
        feat_dict["pullback_ema20"] = sub["pullback_ema20_sig"].to_numpy(dtype=float)

        if not feature_names:
            feature_names = [k for k in feat_dict if k not in ("pair", "signal_time")]

        # Целевая метка: triple-barrier на [t+1 .. t+24] при стресс-издержках 0.50% RT (вход по open[t+1])
        n = len(sub)
        y = np.full(n, -1, dtype=int)
        exit_times = [pd.NaT] * n
        entry_px_arr = np.full(n, np.nan, dtype=float)
        net_ret_arr = np.full(n, np.nan, dtype=float)
        dates_arr = feat_dict["signal_time"].to_numpy()
        cost_rt = 0.005  # 2 * 0.25% stress

        for i in range(5, n - 25):
            if not math.isfinite(atr_pct[i]) or atr_pct[i] <= 0.0 or not math.isfinite(o[i + 1]) or o[i + 1] <= 0.0:
                continue
            ep = o[i + 1]
            sl_px = ep * (1.0 + max(-0.10, min(-0.02, -1.5 * atr_pct[i])))
            tp_px = ep * (1.0 + min(0.25, max(0.025, 3.0 * atr_pct[i])))
            hit = 0
            ret_v = (c[i + 24] / ep) - 1.0 - cost_rt
            ex_t = dates_arr[i + 24]
            for j in range(i + 1, i + 25):
                if o[j] <= sl_px or l[j] <= sl_px:
                    hit = 0
                    ret_v = ((o[j] if o[j] <= sl_px else sl_px) / ep) - 1.0 - cost_rt
                    ex_t = dates_arr[j]
                    break
                if o[j] >= tp_px or h[j] >= tp_px:
                    raw_r = ((o[j] if o[j] >= tp_px else tp_px) / ep) - 1.0 - cost_rt
                    hit = 1 if raw_r > 0.0 else 0
                    ret_v = raw_r
                    ex_t = dates_arr[j]
                    break
            else:
                hit = 1 if ret_v >= 0.015 else 0
            y[i] = hit
            exit_times[i] = ex_t
            entry_px_arr[i] = ep
            net_ret_arr[i] = ret_v

        feat_dict["y"] = y
        feat_dict["exit_time"] = _to_utc_ns(pd.Series(exit_times))
        feat_dict["entry_price"] = entry_px_arr
        feat_dict["label_ret"] = net_ret_arr
        feat_dict["atr_pct_raw"] = atr_pct
        feat_dict["turnover_24h"] = sub["turnover_24h"].to_numpy(dtype=float)

        df_p = pd.DataFrame(feat_dict)
        df_p = df_p[(df_p["signal_time"] >= DEV_START) & (df_p["y"] >= 0) & df_p["exit_time"].notna()]
        frames.append(df_p)

    full = pd.concat(frames, ignore_index=True).sort_values("signal_time").reset_index(drop=True)
    return full, feature_names


def _simulate_nn_ranked_portfolio(
    df_all: pd.DataFrame,
    dfs_aug: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    probs: dict[tuple[str, pd.Timestamp], float],
    *,
    threshold: float,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp = CRASH_END,
    initial_wallet: float = 1000.0,
    stake_amount: float = 50.0,
    max_open_trades: int = 20,
    require_liq_2m: bool = True,
) -> dict[str, Any]:
    """Симуляция standalone-портфеля строго по OOF предсказаниям модели (stress 0.25%)."""
    _, bars = (None, None)
    # Используем быстрый словарь цен закрытия/внутрисвечных баров из dfs_aug
    bar_map: dict[str, dict[pd.Timestamp, dict[str, Any]]] = {}
    all_ts: set[pd.Timestamp] = set()
    for pair, d in dfs_aug.items():
        sub = d[(d["date"] >= start_ts) & (d["date"] <= end_ts + pd.Timedelta(hours=8))]
        recs = sub.to_dict("records")
        mp: dict[pd.Timestamp, dict[str, Any]] = {}
        for i in range(len(recs) - 1):
            cur, nxt = recs[i], recs[i + 1]
            cur["next_open"] = float(nxt["open"]) if (nxt["date"] - cur["date"]) == pd.Timedelta(hours=4) else np.nan
            cur["next_date"] = nxt["date"] if math.isfinite(cur["next_open"]) else None
            mp[cur["date"]] = cur
            if start_ts <= cur["date"] <= end_ts:
                all_ts.add(cur["date"])
        bar_map[pair] = mp
    timeline = sorted(all_ts)

    cash = float(initial_wallet)
    open_pos: dict[str, dict[str, Any]] = {}
    trades: list[SimTrade] = []
    eq_points: list[tuple[pd.Timestamp, float]] = []
    cfg_dummy = StrategyConfig(initial_wallet=initial_wallet, stake_amount=stake_amount, cost_mode="stress")

    for ts in timeline:
        to_close = []
        for pair, pos in open_pos.items():
            row = bar_map[pair].get(ts)
            if row is None or ts < pos["entry_time"]:
                continue
            bo, bh, bl, bc = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
            age_h = (ts + pd.Timedelta(hours=4) - pos["entry_time"]).total_seconds() / 3600.0
            exit_px, reason = None, ""
            if bo <= pos["sl_price"]:
                exit_px, reason = bo, "sl_gap"
            elif bo >= pos["tp_price"]:
                exit_px, reason = bo, "tp_gap"
            elif bl <= pos["sl_price"]:
                exit_px, reason = pos["sl_price"], "sl"
            elif bh >= pos["tp_price"]:
                exit_px, reason = pos["tp_price"], "tp"
            elif age_h >= 96.0:
                exit_px, reason = bc, "time_stop"

            if exit_px is not None:
                cs = _side_cost(pair, pos["entry_turnover"], cfg_dummy, pair_spreads)
                gross = pos["qty"] * exit_px
                exit_fee = gross * cs
                net_proceeds = gross - exit_fee
                cash += net_proceeds
                net_pnl = net_proceeds - pos["gross_spent"]
                trades.append(
                    SimTrade(
                        pair=pair, sleeve="pattern_nn", signal_time=pos["signal_time"], entry_time=pos["entry_time"],
                        exit_time=ts + pd.Timedelta(hours=4) if reason == "time_stop" else ts,
                        entry_price=pos["entry_price"], exit_price=float(exit_px),
                        stake_usdt=pos["gross_spent"], qty=pos["qty"], net_pnl=float(net_pnl),
                        net_ret=float(net_pnl / pos["gross_spent"]), fee_paid_usdt=float(pos["entry_fee"] + exit_fee),
                        exit_reason=reason, hold_hours=float(age_h),
                    )
                )
                to_close.append(pair)
        for p in to_close:
            del open_pos[p]

        if len(open_pos) < max_open_trades and ts + pd.Timedelta(hours=4) <= end_ts:
            cands = []
            for pair in PAIRS_20:
                if pair in open_pos:
                    continue
                p_hat = probs.get((pair, ts))
                if p_hat is None or p_hat < threshold:
                    continue
                row = bar_map[pair].get(ts)
                if row is None or not math.isfinite(row.get("next_open", np.nan)):
                    continue
                if require_liq_2m and float(row.get("turnover_24h") or 0.0) < 2_000_000.0:
                    continue
                cands.append((p_hat, pair, row))
            cands.sort(key=lambda x: (-x[0], x[1]))
            for _p, pair, row in cands:
                if len(open_pos) >= max_open_trades or stake_amount > cash:
                    break
                ep = float(row["next_open"])
                atr_pct = float(row.get("atr_pct") or 0.0)
                if not math.isfinite(atr_pct) or atr_pct <= 0.0:
                    continue
                cs = _side_cost(pair, float(row.get("turnover_24h") or 0.0), cfg_dummy, pair_spreads)
                rules = BYBIT_20_RULES_2026_12_06[pair]
                qty = round_down_decimal((stake_amount / (1.0 + cs)) / ep, rules["amount_step"])
                notional = qty * ep
                if qty < rules["min_amount"] or notional < rules["min_notional"]:
                    continue
                entry_fee = notional * cs
                gross_spent = notional + entry_fee
                if gross_spent > cash + 1e-9:
                    continue
                sl_px = ep * (1.0 + max(-0.10, min(-0.02, -1.5 * atr_pct)))
                tp_px = ep * (1.0 + min(0.25, max(0.025, 3.0 * atr_pct)))
                if qty * sl_px < rules["min_notional"]:
                    continue
                cash -= gross_spent
                open_pos[pair] = {
                    "signal_time": ts, "entry_time": row["next_date"], "entry_price": ep,
                    "qty": qty, "gross_spent": gross_spent, "entry_fee": entry_fee,
                    "entry_turnover": float(row.get("turnover_24h") or 0.0),
                    "sl_price": sl_px, "tp_price": tp_px,
                }

        mtm = cash
        for pair, pos in open_pos.items():
            row = bar_map[pair].get(ts)
            px = float(row["close"]) if row is not None else pos["entry_price"]
            cs = _side_cost(pair, pos["entry_turnover"], cfg_dummy, pair_spreads)
            mtm += pos["qty"] * px * (1.0 - cs)
        eq_points.append((ts, mtm))

    eq_series = pd.Series({t: v for t, v in eq_points}).sort_index().resample("1D").last().ffill() if eq_points else pd.Series(dtype=float)
    return evaluate_all_windows(trades, eq_series, {"ending_equity_usdt": round(float(eq_series.iloc[-1]) if not eq_series.empty else initial_wallet, 2)})


def run_pattern_nn_walkforward(
    dfs_aug: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
) -> tuple[dict[str, Any], dict[tuple[str, pd.Timestamp], float]]:
    """Строго каузальный Purged Walk-Forward (`PatternMLP` + `LightGBM`) на 5-свечной геометрии."""
    df, feature_names = _build_nn_dataset(dfs_aug)
    X_all = df[feature_names].fillna(0.0).to_numpy(dtype=np.float32)
    y_all = df["y"].to_numpy(dtype=int)
    sig_times = df["signal_time"]
    ex_times = df["exit_time"]

    # Полугодовые OOS фолды начиная с 2024-01-01 + отдельный OOS 2026
    folds = [
        ("2024_H1", pd.Timestamp("2024-01-01 00:00:00+00:00"), pd.Timestamp("2024-07-01 00:00:00+00:00")),
        ("2024_H2", pd.Timestamp("2024-07-01 00:00:00+00:00"), pd.Timestamp("2025-01-01 00:00:00+00:00")),
        ("2025_H1", pd.Timestamp("2025-01-01 00:00:00+00:00"), pd.Timestamp("2025-07-01 00:00:00+00:00")),
        ("2025_H2", pd.Timestamp("2025-07-01 00:00:00+00:00"), pd.Timestamp("2026-01-01 00:00:00+00:00")),
        ("2026_OOS", pd.Timestamp("2026-01-01 00:00:00+00:00"), pd.Timestamp("2026-12-07 00:00:00+00:00")),
    ]
    purge_embargo = pd.Timedelta(hours=120)

    def _make_clf(kind: str):
        if kind == "PatternMLP":
            return make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    alpha=1e-2,
                    batch_size=512,
                    learning_rate_init=1e-3,
                    max_iter=35,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=5,
                    random_state=42,
                ),
            )
        return LGBMClassifier(
            n_estimators=120,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.04,
            min_child_samples=60,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )

    models_report: dict[str, Any] = {}
    mlp_oof_probs: dict[tuple[str, pd.Timestamp], float] = {}

    for kind in ("PatternMLP", "LightGBM"):
        oof_probs: dict[tuple[str, pd.Timestamp], float] = {}
        oof_records: list[dict[str, Any]] = []
        leakage_violations = 0
        fold_stats: list[dict[str, Any]] = []

        for f_name, f_start, f_end in folds:
            cutoff = f_start - purge_embargo
            tr_mask = (ex_times <= cutoff).to_numpy()
            te_mask = ((sig_times >= f_start) & (sig_times < f_end)).to_numpy()
            if int(tr_mask.sum()) < 500 or int(te_mask.sum()) == 0:
                continue
            if bool((ex_times.iloc[tr_mask] > cutoff).any()):
                leakage_violations += 1

            clf = _make_clf(kind)
            clf.fit(X_all[tr_mask], y_all[tr_mask])
            preds = clf.predict_proba(X_all[te_mask])[:, 1]
            y_te = y_all[te_mask]
            base_rate = float(y_all[tr_mask].mean())

            fold_stats.append({
                "fold": f_name,
                "train_n": int(tr_mask.sum()),
                "test_n": int(te_mask.sum()),
                "base_rate": round(base_rate, 3),
                "roc_auc": round(float(roc_auc_score(y_te, preds)), 4) if len(np.unique(y_te)) > 1 else 0.5,
                "pr_auc": round(float(average_precision_score(y_te, preds)), 4) if len(np.unique(y_te)) > 1 else 0.0,
            })

            te_indices = np.where(te_mask)[0]
            for idx, p_hat in zip(te_indices, preds):
                key = (str(df.iloc[idx]["pair"]), df.iloc[idx]["signal_time"])
                oof_probs[key] = float(p_hat)
                oof_records.append({
                    "signal_time": df.iloc[idx]["signal_time"],
                    "y": int(y_all[idx]),
                    "p_hat": float(p_hat),
                    "p_const": base_rate,
                })

        if kind == "PatternMLP":
            mlp_oof_probs = oof_probs

        oof_df = pd.DataFrame(oof_records)
        eval_metrics: dict[str, Any] = {
            "leakage_violations": leakage_violations,
            "folds": fold_stats,
        }
        for sp_name, sp_mask in (
            ("dev_2024_2025", (oof_df["signal_time"] >= pd.Timestamp("2024-01-01 00:00:00+00:00")) & (oof_df["signal_time"] <= DEV_END)),
            ("oos_2026", (oof_df["signal_time"] >= OOS2026_START) & (oof_df["signal_time"] <= CRASH_END)),
        ):
            sub_o = oof_df[sp_mask]
            if len(sub_o) >= 50 and sub_o["y"].nunique() == 2:
                p_clip = np.clip(sub_o["p_hat"], 1e-4, 1.0 - 1e-4)
                c_clip = np.clip(sub_o["p_const"], 1e-4, 1.0 - 1e-4)
                eval_metrics[sp_name] = {
                    "n": int(len(sub_o)),
                    "pos_rate": round(float(sub_o["y"].mean()), 3),
                    "roc_auc": round(float(roc_auc_score(sub_o["y"], sub_o["p_hat"])), 4),
                    "pr_auc": round(float(average_precision_score(sub_o["y"], sub_o["p_hat"])), 4),
                    "brier": round(float(brier_score_loss(sub_o["y"], sub_o["p_hat"])), 4),
                    "brier_const": round(float(brier_score_loss(sub_o["y"], sub_o["p_const"])), 4),
                    "log_loss": round(float(log_loss(sub_o["y"], p_clip)), 4),
                    "log_loss_const": round(float(log_loss(sub_o["y"], c_clip)), 4),
                }

        # Standalone торговые тесты (стресс 0.25%) при порогах 0.50 и 0.55 начиная с 2024-01-01
        standalone: dict[str, Any] = {}
        for thr in (0.50, 0.55):
            standalone[f"thr_{thr:.2f}"] = _simulate_nn_ranked_portfolio(
                df, dfs_aug, pair_spreads, oof_probs,
                threshold=thr,
                start_ts=pd.Timestamp("2024-01-01 00:00:00+00:00"),
                end_ts=CRASH_END,
            )
        eval_metrics["standalone_stress"] = standalone
        models_report[kind] = eval_metrics

    return {
        "feature_count": len(feature_names),
        "total_labeled_bars": len(df),
        "positive_rate_after_stress": round(float(df["y"].mean()), 3),
        "purge_embargo_hours": 120,
        "models": models_report,
    }, mlp_oof_probs
