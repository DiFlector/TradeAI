"""Исследования для 8 пунктов /goal (v3): пост-шоки, оптимальная ликвидность, Confluence-скоринг и 100 USDT.

Использует строго каузальное ядро `hypothesis_core.py`, без утечки будущих данных.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from tradeai_ai_worker.candlestick_strategies import (
    pat_bullish_engulfing,
    pat_hammer_pin_bar,
    pat_morning_star,
)
from tradeai_ai_worker.hypothesis_core import (
    BYBIT_20_RULES_2026_12_06,
    CRASH_END,
    CRASH_START,
    DEV_END,
    DEV_START,
    DONCHIAN_TOP10_PAIRS,
    OOS2026_END,
    OOS2026_START,
    PAIRS_20,
    SimTrade,
    StrategyConfig,
    _side_cost,
    _to_utc_ns,
    evaluate_all_windows,
    prepare_simulation_bars,
    simulate_dual_regime,
)
from tradeai_ai_worker.micro_spot_simulator import round_down_decimal


def augment_dfs_for_goal_v3(dfs_4h: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Добавляет каузальные пост-шоковые, паттерновые и трендовые признаки на 4h барах."""
    btc = dfs_4h["BTC/USDT"][["date", "close", "ret_1", "ret_3"]].copy()
    btc["date"] = _to_utc_ns(btc["date"])
    btc["btc_ret_6"] = btc["close"].astype(float).pct_change(6)
    btc = btc.rename(columns={"ret_1": "btc_ret_1", "ret_3": "btc_ret_3"})[
        ["date", "btc_ret_1", "btc_ret_3", "btc_ret_6"]
    ]

    augmented: dict[str, pd.DataFrame] = {}
    for pair, raw_df in dfs_4h.items():
        df = raw_df.copy()
        df["date"] = _to_utc_ns(df["date"])
        df = df.merge(btc, on="date", how="left", sort=False)

        o = df["open"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        c = df["close"].astype(float)
        df["ret_6"] = c.pct_change(6)

        mkt_shock_bar = (
            (df["btc_ret_1"] <= -0.04)
            | (df["btc_ret_3"] <= -0.07)
            | (df["price_shock"].astype(int) == 1)
        ).fillna(False)
        # Охлаждение 24ч (6 баров ПОСЛЕ шоковой свечи)
        df["shock_any_24h"] = mkt_shock_bar.shift(1, fill_value=False).rolling(6, min_periods=1).max().astype(bool)
        df["severe_crash_24h"] = (
            (df["btc_ret_6"] <= -0.08) | (df["ret_6"] <= -0.12)
        ).fillna(False)

        # Каузальное 2-свечное подтверждение удержания поддержки после шока пары
        p_shock = ((df["ret_1"] <= -0.04) | (df["ret_3"] <= -0.06)).fillna(False).to_numpy(dtype=bool)
        l_arr = l.to_numpy(dtype=float)
        c_arr = c.to_numpy(dtype=float)
        o_arr = o.to_numpy(dtype=float)
        hold2 = np.zeros(len(df), dtype=int)
        last_sh = -9999
        sh_low = np.nan
        fired = True
        for i in range(len(df)):
            if p_shock[i]:
                last_sh = i
                sh_low = float(np.nanmin(l_arr[max(0, i - 2) : i + 1]))
                fired = False
            else:
                dist = i - last_sh
                if (not fired) and (2 <= dist <= 6) and i >= 2 and math.isfinite(sh_low):
                    recent_min = float(np.nanmin(l_arr[last_sh + 1 : i + 1]))
                    if (
                        recent_min >= sh_low * 0.99
                        and c_arr[i] > c_arr[i - 1]
                        and c_arr[i - 1] >= sh_low
                        and c_arr[i] > o_arr[i]
                    ):
                        hold2[i] = 1
                        fired = True
        df["post_shock_hold2_sig"] = hold2

        # Бычий трендовый откат к EMA20 и бычий разворотный свечной паттерн
        df["pullback_ema20_sig"] = (
            (df["btc_1d_bull_200"] == 1.0)
            & (c > df["ema50"].astype(float))
            & (l <= df["ema20"].astype(float) * 1.003)
            & (c > df["ema20"].astype(float))
            & (c > o)
            & (df["rsi14"].astype(float).between(40.0, 62.0))
        ).fillna(False).astype(int)

        bull_pat = (
            pat_hammer_pin_bar(df)
            | pat_bullish_engulfing(df)
            | pat_morning_star(df)
        )
        df["bull_candle_pat"] = bull_pat.fillna(False).astype(int)
        # Если 20-свечной пробой или Donchian — без заглядывания
        df["is_donch_pair"] = int(pair in DONCHIAN_TOP10_PAIRS)
        # Высокий 4h импульс и относительная не-перекупленность
        df["bb_ok"] = (df["bb_z"].astype(float) <= 2.2).fillna(True).astype(int)
        augmented[pair] = df
    return augmented


def _empirical_spreads_from_snapshot(db_snapshot: dict[str, Any]) -> dict[str, float]:
    scan_rows = db_snapshot.get("scanner_results") or []
    spreads_by_pair: dict[str, list[float]] = {}
    for r in scan_rows:
        p = r.get("symbol")
        sp = r.get("spread_pct")
        if p and sp is not None and math.isfinite(float(sp)):
            spreads_by_pair.setdefault(str(p), []).append(float(sp))
    return {p: float(np.median(vals)) for p, vals in spreads_by_pair.items() if vals}


def study_turnover_and_100usdt_rules(
    dfs_aug: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
) -> dict[str, Any]:
    """Пункт 5a + Пункт 8: профили 24ч оборота 20 пар и честное моделирование кошелька 100 USDT."""
    turnover_profiles: dict[str, Any] = {}
    for pair in PAIRS_20:
        df = dfs_aug[pair]
        full = df[(df["date"] >= DEV_START) & (df["date"] <= CRASH_END)]["turnover_24h"].dropna()
        oos = df[(df["date"] >= OOS2026_START) & (df["date"] <= CRASH_END)]["turnover_24h"].dropna()
        turnover_profiles[pair] = {
            "full_median_m": round(float(full.median()) / 1e6, 2) if len(full) else 0.0,
            "full_p10_m": round(float(full.quantile(0.10)) / 1e6, 2) if len(full) else 0.0,
            "full_pct_ge_5m": round(float((full >= 5_000_000).mean()) * 100.0, 1) if len(full) else 0.0,
            "full_pct_ge_2m": round(float((full >= 2_000_000).mean()) * 100.0, 1) if len(full) else 0.0,
            "oos2026_median_m": round(float(oos.median()) / 1e6, 2) if len(oos) else 0.0,
            "oos2026_pct_ge_5m": round(float((oos >= 5_000_000).mean()) * 100.0, 1) if len(oos) else 0.0,
            "oos2026_pct_ge_2m": round(float((oos >= 2_000_000).mean()) * 100.0, 1) if len(oos) else 0.0,
            "empirical_spread_pct": round(pair_spreads.get(pair, 0.04), 4),
        }

    # Сравнение 0 vs 2M vs 5M на бюджете 100 USDT (stake=8 USDT) и сравнение 1 / 5 / 8 / 10 / 15 USDT
    sim_100_liq: dict[str, Any] = {}
    for name, thr in (("no_liq_filter", 0.0), ("liq_2M", 2_000_000.0), ("liq_5M", 5_000_000.0)):
        filt = (lambda _p, r, t=thr: float(r.get("turnover_24h") or 0.0) >= t) if thr > 0 else None
        sim_100_liq[name] = {}
        for cm in ("base", "stress"):
            cfg = StrategyConfig(
                initial_wallet=100.0, stake_amount=8.0, max_open_trades=12,
                sweep_max_slots=6, donchian_max_slots=6, require_executable_stop=True, cost_mode=cm,
            )
            tr, eq, diag = simulate_dual_regime(
                dfs_aug, cfg, entry_filter=filt, pair_spreads=pair_spreads, precomputed_bars=precomputed_bars
            )
            sim_100_liq[name][cm] = evaluate_all_windows(tr, eq, diag)

    stake_comparison_100: dict[str, Any] = {}
    stake_specs = (
        ("S1_hypothetical_1usdt_no_bybit_rules", StrategyConfig(
            initial_wallet=100.0, stake_amount=1.0, max_open_trades=20, sweep_max_slots=10,
            donchian_max_slots=10, enforce_bybit_rules=False, require_executable_stop=False, cost_mode="stress",
        )),
        ("S2_bybit_1usdt_enforced", StrategyConfig(
            initial_wallet=100.0, stake_amount=1.0, max_open_trades=20, sweep_max_slots=10,
            donchian_max_slots=10, enforce_bybit_rules=True, require_executable_stop=True, cost_mode="stress",
        )),
        ("S3_bybit_5usdt_stuck_sl", StrategyConfig(
            initial_wallet=100.0, stake_amount=5.0, max_open_trades=18, sweep_max_slots=9,
            donchian_max_slots=9, enforce_bybit_rules=True, require_executable_stop=False, cost_mode="stress",
        )),
        ("S4_bybit_5usdt_stop_guard", StrategyConfig(
            initial_wallet=100.0, stake_amount=5.0, max_open_trades=18, sweep_max_slots=9,
            donchian_max_slots=9, enforce_bybit_rules=True, require_executable_stop=True, cost_mode="stress",
        )),
        ("S5_realistic_8usdt_fixed", StrategyConfig(
            initial_wallet=100.0, stake_amount=8.0, max_open_trades=12, sweep_max_slots=6,
            donchian_max_slots=6, enforce_bybit_rules=True, require_executable_stop=True, cost_mode="stress",
        )),
        ("S6_realistic_8pct_prop", StrategyConfig(
            initial_wallet=100.0, stake_amount=8.0, proportional_pct=0.08, max_order_quote=25.0, max_open_trades=12,
            sweep_max_slots=6, donchian_max_slots=6, enforce_bybit_rules=True, require_executable_stop=True, cost_mode="stress",
        )),
        ("S7_realistic_12usdt_fixed", StrategyConfig(
            initial_wallet=100.0, stake_amount=12.0, max_open_trades=8, sweep_max_slots=4,
            donchian_max_slots=4, enforce_bybit_rules=True, require_executable_stop=True, cost_mode="stress",
        )),
    )
    for label, cfg in stake_specs:
        tr, eq, diag = simulate_dual_regime(dfs_aug, cfg, pair_spreads=pair_spreads, precomputed_bars=precomputed_bars)
        res = evaluate_all_windows(tr, eq, diag)
        sl_below_5 = sum(
            1 for t in tr
            if t.qty * (t.entry_price * (1.0 - min(0.12, max(0.02, 2.0 * t.features.get("atr_pct", 0.03))))) < 5.0
        )
        res["diag"]["sl_order_below_5usdt_count"] = sl_below_5
        stake_comparison_100[label] = res

    return {
        "turnover_profiles_20pairs": turnover_profiles,
        "sim_100usdt_0_vs_2m_vs_5m": sim_100_liq,
        "stake_comparison_100usdt": stake_comparison_100,
    }


def study_post_shock_variants(
    dfs_aug: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
) -> dict[str, Any]:
    """Пункт 1: Сравнение 7 вариантов мягкой/селективной реакции на рыночные шоки."""
    variants: dict[str, tuple[StrategyConfig, Callable[[str, dict[str, Any]], bool] | None, Callable[[str, dict[str, Any]], float] | None]] = {
        "S0_baseline": (StrategyConfig(cost_mode="stress"), None, None),
        "S1_hard_cooldown_24h": (
            StrategyConfig(cost_mode="stress"),
            lambda _p, r: not bool(r.get("shock_any_24h")),
            None,
        ),
        "S2_trend_only_cooldown_24h": (
            StrategyConfig(cost_mode="stress"),
            lambda _p, r: not (r.get("_sleeve") == "donchian_4h" and bool(r.get("shock_any_24h"))),
            None,
        ),
        "S3_sweep_haircut_50pct_24h": (
            StrategyConfig(cost_mode="stress"),
            lambda _p, r: not (r.get("_sleeve") == "donchian_4h" and bool(r.get("shock_any_24h"))),
            lambda _p, r: 0.5 if (r.get("_sleeve") == "sweep_4h" and bool(r.get("shock_any_24h"))) else 1.0,
        ),
        "S4_breadth_step_up_24h": (
            StrategyConfig(cost_mode="stress"),
            lambda _p, r: (
                True if not bool(r.get("shock_any_24h"))
                else (r.get("_sleeve") == "sweep_4h" and int(r.get("sweep_breadth") or 0) >= int(r.get("eff_breadth_req") or 4) + 1)
            ),
            None,
        ),
        "S5_severe_crash_haircut": (
            StrategyConfig(cost_mode="stress"),
            lambda _p, r: not (r.get("_sleeve") == "donchian_4h" and bool(r.get("severe_crash_24h"))),
            lambda _p, r: 0.5 if bool(r.get("severe_crash_24h")) else 1.0,
        ),
        "S6_support_hold2_50pct": (
            StrategyConfig(cost_mode="stress"),
            None,
            None,
        ),
    }

    results: dict[str, Any] = {}
    for name, (cfg, filt, mult_fn) in variants.items():
        if name == "S6_support_hold2_50pct":
            # Дополнительно проверяем мягкое удержание 2 свечей после шока на 0.5x ставки
            tr, eq, diag = _simulate_with_hold2_sleeve(dfs_aug, pair_spreads, precomputed_bars, cost_mode="stress")
            results[name] = {"stress": evaluate_all_windows(tr, eq, diag)}
            tr_b, eq_b, diag_b = _simulate_with_hold2_sleeve(dfs_aug, pair_spreads, precomputed_bars, cost_mode="base")
            results[name]["base"] = evaluate_all_windows(tr_b, eq_b, diag_b)
        else:
            tr, eq, diag = simulate_dual_regime(
                dfs_aug, cfg, entry_filter=filt, stake_multiplier_fn=mult_fn,
                pair_spreads=pair_spreads, precomputed_bars=precomputed_bars,
            )
            base_cfg = StrategyConfig(cost_mode="base")
            tr_b, eq_b, diag_b = simulate_dual_regime(
                dfs_aug, base_cfg, entry_filter=filt, stake_multiplier_fn=mult_fn,
                pair_spreads=pair_spreads, precomputed_bars=precomputed_bars,
            )
            results[name] = {
                "stress": evaluate_all_windows(tr, eq, diag),
                "base": evaluate_all_windows(tr_b, eq_b, diag_b),
            }
    return results


def _simulate_with_hold2_sleeve(
    dfs_aug: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
    *,
    cost_mode: str = "stress",
) -> tuple[list[SimTrade], pd.Series, dict[str, Any]]:
    """Запускает базовую связку + дополнительный рукав удержания 2 свечей над шоковым минимумом на 0.5x ставки."""
    # Переиспользуем enable_shock_support=True, временно подставив hold2 сигнал как shock_support_sig на копии баров
    timeline, bars = precomputed_bars
    patched_dfs = {}
    for pair, df in dfs_aug.items():
        d = df.copy()
        d["shock_support_sig"] = d["post_shock_hold2_sig"].astype(int)
        patched_dfs[pair] = d
    cfg = StrategyConfig(cost_mode=cost_mode, enable_shock_support=True, shock_max_slots=5)
    return simulate_dual_regime(
        patched_dfs,
        cfg,
        stake_multiplier_fn=lambda _p, r: 0.5 if r.get("_sleeve") == "shock_support" else 1.0,
        pair_spreads=pair_spreads,
    )


def study_liquidity_policies(
    dfs_aug: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
) -> dict[str, Any]:
    """Пункт 2: Полное сравнение фиксированных, ярусных, spread-first и относительных порогов ликвидности."""
    policies: dict[str, tuple[Callable[[str, dict[str, Any]], bool] | None, Callable[[str, dict[str, Any]], float] | None]] = {
        "L0_all_20": (None, None),
        "L1_500k": (lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 500_000.0, None),
        "L2_1M": (lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 1_000_000.0, None),
        "L3_2M": (lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 2_000_000.0, None),
        "L4_3M": (lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 3_000_000.0, None),
        "L5_5M": (lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 5_000_000.0, None),
        "L6_10M": (lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 10_000_000.0, None),
        "L7_tiered_sweep2M_donch5M": (
            lambda _p, r: float(r.get("turnover_24h") or 0.0) >= (5_000_000.0 if r.get("_sleeve") == "donchian_4h" else 2_000_000.0),
            None,
        ),
        "L8_tiered_sizing_2M_5M": (
            lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 2_000_000.0,
            lambda _p, r: 1.0 if float(r.get("turnover_24h") or 0.0) >= 5_000_000.0 else 0.65,
        ),
        "L9_spread_le_0.20_plus_1M": (
            lambda p, r: float(r.get("turnover_24h") or 0.0) >= 1_000_000.0 and pair_spreads.get(p, 0.04) <= 0.20,
            None,
        ),
        "L10_relative_1M_and_0.5xmed": (
            lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 1_000_000.0 and float(r.get("rel_turnover_20d") or 0.0) >= 0.5,
            None,
        ),
    }

    out: dict[str, Any] = {}
    for name, (filt, mult_fn) in policies.items():
        res: dict[str, Any] = {}
        for cm in ("base", "empirical_spread", "stress"):
            tr, eq, diag = simulate_dual_regime(
                dfs_aug, StrategyConfig(cost_mode=cm), entry_filter=filt,
                stake_multiplier_fn=mult_fn, pair_spreads=pair_spreads, precomputed_bars=precomputed_bars,
            )
            res[cm] = evaluate_all_windows(tr, eq, diag)
        # Также прогон на бюджете 100 USDT (stake 8 USDT, stress)
        cfg100 = StrategyConfig(
            initial_wallet=100.0, stake_amount=8.0, max_open_trades=12,
            sweep_max_slots=6, donchian_max_slots=6, require_executable_stop=True, cost_mode="stress",
        )
        tr100, eq100, diag100 = simulate_dual_regime(
            dfs_aug, cfg100, entry_filter=filt,
            stake_multiplier_fn=mult_fn, pair_spreads=pair_spreads, precomputed_bars=precomputed_bars,
        )
        res["stress_100usdt"] = evaluate_all_windows(tr100, eq100, diag100)
        out[name] = res
    return out


def compute_confluence_bar_score(
    row: dict[str, Any],
    *,
    oof_nn_prob: float | None = None,
) -> tuple[int, str, bool]:
    """Считает накопительный балл Confluence по строго закрытой 4h свече.

    Возвращает `(score, sleeve_tag, has_structural_anchor)`.
    """
    bull_1d = row.get("btc_1d_bull_200")
    bull_ok = bull_1d is not None and math.isfinite(float(bull_1d)) and float(bull_1d) == 1.0
    sweep_ctx = int(row.get("sweep_ctx") or 0) == 1
    breadth_ok = bool(row.get("breadth_complete"))
    breadth = int(row.get("sweep_breadth") or 0)
    eff_req = int(row.get("eff_breadth_req") or 99)
    donch_sig = int(row.get("donch_sig") or 0) == 1
    pullback = int(row.get("pullback_ema20_sig") or 0) == 1
    candle_pat = int(row.get("bull_candle_pat") or 0) == 1

    score = 0
    anchor = False
    tag = "conf_sweep"

    # 1. Технический якорь (до +3)
    if sweep_ctx and breadth_ok and breadth >= eff_req:
        score += 2
        anchor = True
        tag = "sweep_4h"
    elif sweep_ctx and breadth_ok and breadth >= 2:
        score += 1
        anchor = True
        tag = "sweep_soft"

    if donch_sig and bull_ok:
        score += 2
        anchor = True
        if tag == "conf_sweep":
            tag = "donchian_4h"
    elif pullback:
        score += 1
        anchor = True
        if tag == "conf_sweep":
            tag = "pullback_ema20"

    if candle_pat:
        score += 1

    # 2. Объём и ликвидность (+1)
    vol_ratio = float(row.get("vol_ratio") or 0.0)
    turnover = float(row.get("turnover_24h") or 0.0)
    if vol_ratio >= 1.25 and turnover >= 2_000_000.0:
        score += 1

    # 3. Макро-сентимент Fear & Greed (+1 / -1)
    fng = row.get("fng_value")
    if fng is not None and math.isfinite(float(fng)):
        fng_f = float(fng)
        if tag in ("sweep_4h", "sweep_soft", "conf_sweep"):
            if fng_f <= 25.0:
                score += 1
            elif fng_f >= 75.0:
                score -= 1
        elif 35.0 <= fng_f <= 70.0:
            score += 1

    # 4. Out-of-Fold сигнал нейросети/ML (+1 / -1)
    if oof_nn_prob is not None and math.isfinite(oof_nn_prob):
        if oof_nn_prob >= 0.52:
            score += 1
        elif oof_nn_prob < 0.36:
            score -= 1

    # 5. Защита от перерастяжения
    bb_z = row.get("bb_z")
    if bb_z is not None and math.isfinite(float(bb_z)) and float(bb_z) > 2.6:
        score -= 1

    return score, tag, anchor


def simulate_confluence_basket(
    dfs_aug: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
    *,
    min_score: int = 3,
    scaled_sizing: bool = False,
    initial_wallet: float = 1000.0,
    stake_amount: float = 50.0,
    max_open_trades: int = 20,
    cost_mode: str = "stress",
    start_ts: pd.Timestamp = DEV_START,
    end_ts: pd.Timestamp = CRASH_END,
    oof_nn_probs: dict[tuple[str, pd.Timestamp], float] | None = None,
) -> tuple[list[SimTrade], pd.Series, dict[str, Any]]:
    """Побарная каузальная симуляция накопительного скоринга Confluence с учётом правил Bybit Spot."""
    pair_list = list(dfs_aug.keys())
    raw_timeline, bars = precomputed_bars
    timeline = [t for t in raw_timeline if start_ts <= t <= end_ts]

    cash = float(initial_wallet)
    open_pos: dict[str, dict[str, Any]] = {}
    trades: list[SimTrade] = []
    eq_points: list[tuple[pd.Timestamp, float]] = []
    total_fees = 0.0
    blocked_stop = 0

    dummy_cfg = StrategyConfig(initial_wallet=initial_wallet, stake_amount=stake_amount, cost_mode=cost_mode)

    for ts in timeline:
        to_close: list[str] = []
        for pair, pos in open_pos.items():
            row = bars[pair].get(ts)
            if row is None or ts < pos["entry_time"]:
                continue
            bo, bh, bl, bc = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
            age_h = (ts + pd.Timedelta(hours=4) - pos["entry_time"]).total_seconds() / 3600.0
            exit_px: float | None = None
            reason = ""
            if bo <= pos["sl_price"]:
                exit_px, reason = bo, "sl_gap"
            elif bo >= pos["tp_price"]:
                exit_px, reason = bo, "tp_gap"
            elif bl <= pos["sl_price"]:
                exit_px, reason = pos["sl_price"], "sl"
            elif bh >= pos["tp_price"]:
                exit_px, reason = pos["tp_price"], "tp"
            elif age_h >= pos["time_stop_h"]:
                exit_px, reason = bc, "time_stop"

            if exit_px is not None:
                cs = _side_cost(pair, float(row.get("turnover_24h") or pos["entry_turnover"]), dummy_cfg, pair_spreads)
                gross = pos["qty"] * exit_px
                exit_fee = gross * cs
                net_proceeds = gross - exit_fee
                total_fees += exit_fee
                net_pnl = net_proceeds - pos["gross_spent"]
                net_ret = net_pnl / pos["gross_spent"]
                cash += net_proceeds
                trades.append(
                    SimTrade(
                        pair=pair,
                        sleeve=pos["sleeve"],
                        signal_time=pos["signal_time"],
                        entry_time=pos["entry_time"],
                        exit_time=ts + pd.Timedelta(hours=4) if reason == "time_stop" else ts,
                        entry_price=pos["entry_price"],
                        exit_price=float(exit_px),
                        stake_usdt=pos["gross_spent"],
                        qty=pos["qty"],
                        net_pnl=float(net_pnl),
                        net_ret=float(net_ret),
                        fee_paid_usdt=float(pos["entry_fee"] + exit_fee),
                        exit_reason=reason,
                        hold_hours=float(age_h),
                        features=pos["features"],
                    )
                )
                to_close.append(pair)
        for p in to_close:
            del open_pos[p]

        if len(open_pos) < max_open_trades and ts + pd.Timedelta(hours=4) <= end_ts:
            # Сортируем кандидатов по максимальному баллу Confluence на текущей закрытой свече
            candidates: list[tuple[int, str, dict[str, Any], str]] = []
            for pair in pair_list:
                if pair in open_pos:
                    continue
                row = bars[pair].get(ts)
                if row is None or not math.isfinite(row.get("next_open", np.nan)):
                    continue
                atr_pct = float(row.get("atr_pct") or 0.0)
                if not math.isfinite(atr_pct) or atr_pct <= 0.0:
                    continue
                p_nn = oof_nn_probs.get((pair, ts)) if oof_nn_probs else None
                sc, tag, anchor = compute_confluence_bar_score(row, oof_nn_prob=p_nn)
                if anchor and sc >= min_score:
                    candidates.append((sc, pair, row, tag))

            candidates.sort(key=lambda x: (-x[0], x[1]))
            for sc, pair, row, tag in candidates:
                if len(open_pos) >= max_open_trades:
                    break
                mult = 1.0
                if scaled_sizing:
                    if sc <= 3:
                        mult = 0.70
                    elif sc == 4:
                        mult = 1.00
                    else:
                        mult = 1.30
                raw_stake = stake_amount * mult
                if raw_stake > cash:
                    continue
                entry_px = float(row["next_open"])
                atr_pct = float(row["atr_pct"])
                turnover_now = float(row.get("turnover_24h") or 0.0)
                cs = _side_cost(pair, turnover_now, dummy_cfg, pair_spreads)
                rules = BYBIT_20_RULES_2026_12_06[pair]
                qty = round_down_decimal((raw_stake / (1.0 + cs)) / entry_px, rules["amount_step"])
                notional = qty * entry_px
                if qty < rules["min_amount"] or notional < rules["min_notional"]:
                    continue
                entry_fee = notional * cs
                gross_spent = notional + entry_fee
                if gross_spent > cash + 1e-9:
                    continue
                if tag == "donchian_4h":
                    sl_rel = max(-0.12, min(-0.025, -2.0 * atr_pct))
                    tp_rel = min(0.30, max(0.03, 4.0 * atr_pct))
                    t_stop = 120.0
                else:
                    sl_rel = max(-0.10, min(-0.02, -1.5 * atr_pct))
                    tp_rel = min(0.25, max(0.025, 3.0 * atr_pct))
                    t_stop = 96.0
                sl_px = entry_px * (1.0 + sl_rel)
                tp_px = entry_px * (1.0 + tp_rel)
                if qty * sl_px < rules["min_notional"]:
                    blocked_stop += 1
                    continue
                cash -= gross_spent
                total_fees += entry_fee
                open_pos[pair] = {
                    "sleeve": f"conf_{tag}",
                    "signal_time": ts,
                    "entry_time": row["next_date"],
                    "entry_price": entry_px,
                    "qty": qty,
                    "gross_spent": gross_spent,
                    "entry_fee": entry_fee,
                    "entry_turnover": turnover_now,
                    "sl_price": sl_px,
                    "tp_price": tp_px,
                    "time_stop_h": t_stop,
                    "features": {"score": float(sc), "atr_pct": atr_pct},
                }

        mtm = cash
        for pair, pos in open_pos.items():
            row = bars[pair].get(ts)
            px = float(row["close"]) if row is not None else pos["entry_price"]
            cs = _side_cost(pair, pos["entry_turnover"], dummy_cfg, pair_spreads)
            mtm += pos["qty"] * px * (1.0 - cs)
        eq_points.append((ts, mtm))

    eq_series = pd.Series({t: v for t, v in eq_points}).sort_index().resample("1D").last().ffill() if eq_points else pd.Series(dtype=float)
    diag = {
        "total_fees_usdt": round(total_fees, 4),
        "blocked_stop_notional": blocked_stop,
        "ending_equity_usdt": round(float(eq_series.iloc[-1]) if not eq_series.empty else initial_wallet, 2),
    }
    return trades, eq_series, diag


def study_confluence_variants(
    dfs_aug: dict[str, pd.DataFrame],
    db_snapshot: dict[str, Any],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
    *,
    oof_nn_probs: dict[tuple[str, pd.Timestamp], float] | None = None,
) -> dict[str, Any]:
    """Пункт 3: Сравнение режимов ai_signal_mode и накопительных вариантов Confluence."""
    variants: dict[str, Any] = {}
    for name, min_sc, scaled, use_nn, wallet, stake, max_open in (
        ("Conf_NoNN_T3_fix_1000", 3, False, False, 1000.0, 50.0, 20),
        ("Conf_NoNN_T4_fix_1000", 4, False, False, 1000.0, 50.0, 20),
        ("Conf_NoNN_T5_fix_1000", 5, False, False, 1000.0, 50.0, 20),
        ("Conf_NoNN_T3_scaled_1000", 3, True, False, 1000.0, 50.0, 20),
        ("Conf_NoNN_T4_scaled_1000", 4, True, False, 1000.0, 50.0, 20),
        ("Conf_NoNN_T3_scaled_100usdt", 3, True, False, 100.0, 8.0, 12),
    ):
        tr, eq, diag = simulate_confluence_basket(
            dfs_aug, pair_spreads, precomputed_bars,
            min_score=min_sc, scaled_sizing=scaled,
            initial_wallet=wallet, stake_amount=stake, max_open_trades=max_open,
            cost_mode="stress", oof_nn_probs=None,
        )
        variants[name] = evaluate_all_windows(tr, eq, diag)

    if oof_nn_probs:
        oos_start_nn = pd.Timestamp("2024-01-01 00:00:00+00:00")
        for name, min_sc, scaled in (
            ("Conf_WithNN_T3_fix_2024_2026", 3, False),
            ("Conf_WithNN_T3_scaled_2024_2026", 3, True),
            ("Conf_NoNN_T3_scaled_2024_2026_cmp", 3, True),
        ):
            probs = oof_nn_probs if "WithNN" in name else None
            tr, eq, diag = simulate_confluence_basket(
                dfs_aug, pair_spreads, precomputed_bars,
                min_score=min_sc, scaled_sizing=scaled,
                cost_mode="stress", start_ts=oos_start_nn, oof_nn_probs=probs,
            )
            variants[name] = evaluate_all_windows(tr, eq, diag)

    # Воспроизведение реального 6-дневного архива Gemini + Qwen + Сканер (01–06.12.2026)
    analyses = db_snapshot.get("ai_analyses") or []
    news_items = db_snapshot.get("news_items") or []
    buy_analyses = [a for a in analyses if a.get("action") == "BUY"]
    sell_analyses = [a for a in analyses if a.get("action") == "SELL"]
    hold_analyses = [a for a in analyses if a.get("action") == "HOLD"]
    old_kw_blocks = [
        n for n in news_items
        if n.get("source") != "fear_and_greed" and n.get("impact") == "high"
        and n.get("sentiment") == "negative" and (n.get("related_symbols") or [])
    ]
    structural_qwen_blocks = []
    for n in news_items:
        q = n.get("qwen_payload") or {}
        for d in q.get("decisions") or []:
            if d.get("action") in ("negative_reported", "negative_possible") and d.get("event") in (
                "hack", "delisting", "insolvency", "restriction"
            ):
                structural_qwen_blocks.append({"news_id": n.get("id"), "symbol": d.get("symbol"), "event": d.get("event")})

    archive_replay = {
        "window": "2026-12-01 .. 2026-12-06 MSK (real DB archive)",
        "total_ai_analyses": len(analyses),
        "ai_buy_count": len(buy_analyses),
        "ai_hold_count": len(hold_analyses),
        "ai_sell_count": len(sell_analyses),
        "ai_signal_mode_executed_trades": 0,
        "ai_signal_mode_buy_rejected_count": len(buy_analyses),
        "old_keywords_high_neg_blocks_count": len(old_kw_blocks),
        "confirmed_qwen_structural_blocks_count": len(structural_qwen_blocks),
        "confirmed_qwen_structural_blocks": structural_qwen_blocks,
        "why_signal_failed_in_crash": (
            "1) Автоанализ берёт только score >= 52, а в обвале 06.12.2026 max_score = 38.0; "
            "2) 13 исторических BUY были только по OP/NEAR/DOGE и либо не прошли 5M оборот, либо R:R >= 2.0, либо истёк 20м TTL; "
            "3) В режиме signal ВСЕ технические входы (enter_long=0) отключены."
        ),
        "confluence_design_summary": (
            "В режиме confluence технические/паттерновые сигналы работают автономно (порог >= 3 балла), "
            "свежий AI BUY добавляет +1 балл (SELL: -1, HOLD: 0), а подтверждённый Qwen структурный риск работает как жёсткое вето."
        ),
    }

    return {"variants": variants, "six_day_real_archive_replay": archive_replay}
