"""Строго каузальное исследование рыночных фаз (`market_phase`) и сравнительный бэктест стратегий."""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from tradeai_ai_worker.goal_v3_studies import augment_dfs_for_goal_v3, compute_confluence_bar_score
from tradeai_ai_worker.hypothesis_core import (
    BYBIT_20_RULES_2026_12_06,
    CRASH_END,
    CRASH_START,
    DEV_END,
    DEV_START,
    OOS2026_END,
    OOS2026_START,
    PAIRS_20,
    SimTrade,
    StrategyConfig,
    _side_cost,
    compute_window_metrics,
    evaluate_all_windows,
    load_ohlcv_feather,
    prepare_simulation_bars,
    simulate_dual_regime,
)
from tradeai_ai_worker.micro_spot_simulator import round_down_decimal
from tradeai_ai_worker.ta_engine import compute_market_phases_df, compute_ta_snapshot

PHASE_ORDER: tuple[str, ...] = (
    "breakout_up",
    "pullback_in_uptrend",
    "uptrend",
    "rebound",
    "support_test",
    "squeeze",
    "accumulation",
    "resistance_test",
    "downtrend",
    "breakdown",
    "capitulation",
)

POSITIVE_PHASES: frozenset[str] = frozenset(
    {"rebound", "support_test", "pullback_in_uptrend", "breakout_up", "squeeze"}
)
NEGATIVE_PHASES: frozenset[str] = frozenset({"capitulation", "breakdown", "resistance_test"})


def enrich_with_market_phases(dfs_aug: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Добавляет строго каузальные фазы и счётчики к аугментированным 4ч барам."""
    enriched: dict[str, pd.DataFrame] = {}
    for pair, raw_df in dfs_aug.items():
        with_ph = compute_market_phases_df(raw_df)
        sq = (with_ph["market_phase"] == "squeeze").astype(int)
        with_ph["squeeze_prev_3"] = sq.shift(1, fill_value=0).rolling(3, min_periods=1).max().astype(int)
        enriched[pair] = with_ph
    return enriched


def audit_phase_causality(data_dir: Any, dfs_enriched: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Проверяет отсутствие lookahead в compute_market_phases_df и compute_ta_snapshot на 4 срезах."""
    cutoffs = (
        pd.Timestamp("2024-06-01 00:00:00+00:00"),
        pd.Timestamp("2025-06-01 00:00:00+00:00"),
        pd.Timestamp("2026-06-01 00:00:00+00:00"),
        pd.Timestamp("2026-12-01 00:00:00+00:00"),
    )
    check_cols = (
        "market_phase",
        "ta_trend_regime",
        "ta_prior_high_20",
        "ta_prior_low_20",
        "ta_bb_width_pct",
        "ta_macd_turning_up",
    )
    phase_diffs = 0
    snapshot_diffs = 0
    rows_checked = 0

    for pair in PAIRS_20:
        raw = load_ohlcv_feather(data_dir, pair, "4h")
        full_ph = compute_market_phases_df(raw)
        for cut in cutoffs:
            sub_raw = raw[raw["date"] <= cut].reset_index(drop=True)
            sub_ph = compute_market_phases_df(sub_raw)
            full_prefix = full_ph[full_ph["date"] <= cut].reset_index(drop=True)
            rows_checked += len(sub_ph)
            for col in check_cols:
                a = sub_ph[col]
                b = full_prefix[col]
                if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
                    eq = np.isclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True)
                    phase_diffs += int((~eq).sum())
                else:
                    phase_diffs += int((a.astype(str) != b.astype(str)).sum())

            if pair in ("BTC/USDT", "ETH/USDT") and len(sub_raw) >= 35:
                snap = compute_ta_snapshot(sub_raw, timeframe="4h", now_utc=cut.to_pydatetime() + pd.Timedelta(hours=4))
                # Последняя закрытая свеча с close <= cut + 4h это та же последняя строка sub_raw
                expected_ph = str(sub_ph["market_phase"].iloc[-1])
                if snap.market_phase != expected_ph:
                    snapshot_diffs += 1

    return {
        "cutoffs": [c.isoformat() for c in cutoffs],
        "pairs_checked": len(PAIRS_20),
        "rows_checked": rows_checked,
        "phase_df_diffs": phase_diffs,
        "snapshot_equivalence_diffs": snapshot_diffs,
        "passed": phase_diffs == 0 and snapshot_diffs == 0,
    }


def _compute_rsi_divergence_mask(close: pd.Series, rsi: pd.Series, lookback: int = 24) -> tuple[pd.Series, pd.Series]:
    half = lookback // 2
    prev_min_c = close.shift(half).rolling(half, min_periods=half).min()
    curr_min_c = close.rolling(half, min_periods=half).min()
    prev_min_r = rsi.shift(half).rolling(half, min_periods=half).min()
    curr_min_r = rsi.rolling(half, min_periods=half).min()

    prev_max_c = close.shift(half).rolling(half, min_periods=half).max()
    curr_max_c = close.rolling(half, min_periods=half).max()
    prev_max_r = rsi.shift(half).rolling(half, min_periods=half).max()
    curr_max_r = rsi.rolling(half, min_periods=half).max()

    bull_div = ((curr_min_c < prev_min_c * 0.997) & (curr_min_r > prev_min_r + 2.0) & (rsi < 45.0)).fillna(False)
    bear_div = ((curr_max_c > prev_max_c * 1.003) & (curr_max_r < prev_max_r - 2.0) & (rsi > 55.0)).fillna(False)
    return bull_div, bear_div


def _spearman(x: pd.Series, y: pd.Series) -> float | None:
    sub = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(sub) < 10 or sub["x"].nunique() < 2 or sub["y"].nunique() < 2:
        return None
    val = float(sub["x"].rank().corr(sub["y"].rank()))
    return round(val, 4) if math.isfinite(val) else None


def validate_phases_and_scanner_scoring(
    dfs_enriched: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
) -> dict[str, Any]:
    """Валидирует 11 фаз рынка и корреляцию рейтингов v2 vs market_phase_v3 на Dev, 2026 OOS и Crash."""
    frames: list[pd.DataFrame] = []
    for pair, df in dfs_enriched.items():
        d = df.copy()
        c = d["close"].astype(float)
        h = d["high"].astype(float)
        l = d["low"].astype(float)
        v = d["volume"].astype(float)

        # Каузальный рейтинг v2 и v3 по правилам market_scanner.py
        delta = c.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        rsi = 100.0 - (100.0 / (1.0 + gain / loss.replace(0.0, np.nan)))
        rsi = rsi.where(loss > 0.0, 100.0).where(~(gain.isna() | loss.isna()))

        macd_hist = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        macd_hist = macd_hist - macd_hist.ewm(span=9, adjust=False).mean()
        macd_bullish = ((macd_hist > 0.0) & (macd_hist > macd_hist.shift(1))).fillna(False)

        bull_brk = (c > d["ta_prior_high_20"].astype(float)).fillna(False)
        bear_brk = (c < d["ta_prior_low_20"].astype(float)).fillna(False)
        vol_spike = (d["ta_volume_zscore"].astype(float) >= 2.0).fillna(False)
        above_vwap = (c > d["ta_vwap_20"].astype(float)).fillna(False)
        bull_div, bear_div = _compute_rsi_divergence_mask(c, rsi)

        score_v2 = np.full(len(d), 50.0, dtype=float)
        tr = d["ta_trend_regime"].astype(str)
        score_v2 += np.where(tr == "uptrend", 14.0, np.where(tr == "downtrend", -14.0, 0.0))
        score_v2 += np.where(d["ta_is_high_volatility"].astype(bool), -6.0, 0.0)
        score_v2 += np.where(bull_brk, 12.0, np.where(bear_brk, -12.0, 0.0))
        score_v2 += np.where(macd_bullish, 7.0, 0.0)
        score_v2 += np.where(rsi <= 32.0, 8.0, np.where(rsi >= 70.0, -7.0, 0.0))
        score_v2 += np.where(bull_div, 9.0, np.where(bear_div, -9.0, 0.0))
        score_v2 += np.where(vol_spike & (bull_brk | above_vwap), 8.0, np.where(vol_spike, 2.0, 0.0))
        score_v2 += np.where(above_vwap, 4.0, 0.0)
        score_v2 += np.where(d["turnover_24h"].astype(float) < 5_000_000.0, -12.0, 0.0)
        spr = float(pair_spreads.get(pair, 0.04))
        if spr > 0.35:
            score_v2 -= 15.0

        ph = d["market_phase"].astype(str)
        phase_delta = np.zeros(len(d), dtype=float)
        phase_delta += np.where(ph == "rebound", 10.0, 0.0)
        phase_delta += np.where(ph == "support_test", 8.0, 0.0)
        phase_delta += np.where(ph == "pullback_in_uptrend", 6.0, 0.0)
        phase_delta += np.where(ph == "squeeze", 5.0, 0.0)
        phase_delta += np.where(ph == "resistance_test", -4.0, 0.0)
        phase_delta += np.where(ph == "capitulation", -10.0, 0.0)

        score_v3 = np.clip(score_v2 + phase_delta, 0.0, 100.0)
        score_v2_clamped = np.clip(score_v2, 0.0, 100.0)

        # Форвард-доходности (строго только для анализа валидации; в торговых правилах не используются!)
        fwd_4h = c.shift(-1) / c - 1.0
        fwd_12h = c.shift(-3) / c - 1.0
        fwd_24h = c.shift(-6) / c - 1.0
        fwd_48h = c.shift(-12) / c - 1.0
        future_min_low_6 = pd.concat([l.shift(-k) for k in range(1, 7)], axis=1).min(axis=1)
        mae_24h = future_min_low_6 / c - 1.0

        sub = pd.DataFrame(
            {
                "date": d["date"],
                "pair": pair,
                "valid_4h": d["valid_4h"].astype(bool),
                "market_phase": ph,
                "score_v2": score_v2_clamped,
                "score_v3": score_v3,
                "fwd_4h": fwd_4h,
                "fwd_12h": fwd_12h,
                "fwd_24h": fwd_24h,
                "fwd_48h": fwd_48h,
                "mae_24h": mae_24h,
            }
        )
        frames.append(sub[sub["valid_4h"] & (sub["market_phase"] != "unknown")])

    all_df = pd.concat(frames, ignore_index=True)

    windows = {
        "dev": (DEV_START, DEV_END),
        "oos_2026": (OOS2026_START, OOS2026_END),
        "crash_6d": (CRASH_START, CRASH_END),
    }

    phase_stats: dict[str, Any] = {}
    score_comparison: dict[str, Any] = {}

    for w_name, (w_s, w_e) in windows.items():
        wdf = all_df[(all_df["date"] >= w_s) & (all_df["date"] <= w_e)].dropna(subset=["fwd_24h"])
        total_n = max(1, len(wdf))
        per_phase: dict[str, Any] = {}
        for ph_name in PHASE_ORDER:
            sub = wdf[wdf["market_phase"] == ph_name]
            n_rows = len(sub)
            if n_rows == 0:
                per_phase[ph_name] = {"bars": 0, "share_pct": 0.0}
                continue
            per_phase[ph_name] = {
                "bars": int(n_rows),
                "share_pct": round(n_rows / total_n * 100.0, 2),
                "mean_4h_pct": round(float(sub["fwd_4h"].mean() * 100.0), 3),
                "mean_12h_pct": round(float(sub["fwd_12h"].mean() * 100.0), 3),
                "mean_24h_pct": round(float(sub["fwd_24h"].mean() * 100.0), 3),
                "med_24h_pct": round(float(sub["fwd_24h"].median() * 100.0), 3),
                "mean_48h_pct": round(float(sub["fwd_48h"].mean() * 100.0), 3),
                "win_24h_gt0_pct": round(float((sub["fwd_24h"] > 0.0).mean() * 100.0), 1),
                "win_24h_gt03_pct": round(float((sub["fwd_24h"] > 0.003).mean() * 100.0), 1),
                "med_mae_24h_pct": round(float(sub["mae_24h"].median() * 100.0), 2),
            }
        phase_stats[w_name] = {"total_bars": int(len(wdf)), "phases": per_phase}

        comp: dict[str, Any] = {}
        for ver_col in ("score_v2", "score_v3"):
            sc_s = wdf[ver_col]
            q20 = float(sc_s.quantile(0.20))
            q80 = float(sc_s.quantile(0.80))
            top_q = wdf[sc_s >= q80]["fwd_24h"]
            bot_q = wdf[sc_s <= q20]["fwd_24h"]
            ge52 = wdf[sc_s >= 52.0]["fwd_24h"]
            comp[ver_col] = {
                "spearman_24h": _spearman(sc_s, wdf["fwd_24h"]),
                "q5_mean_24h_pct": round(float(top_q.mean() * 100.0), 3) if len(top_q) else None,
                "q1_mean_24h_pct": round(float(bot_q.mean() * 100.0), 3) if len(bot_q) else None,
                "q5_minus_q1_pct": round(float((top_q.mean() - bot_q.mean()) * 100.0), 3) if len(top_q) and len(bot_q) else None,
                "ge52_bars": int(len(ge52)),
                "ge52_mean_24h_pct": round(float(ge52.mean() * 100.0), 3) if len(ge52) else None,
            }
        score_comparison[w_name] = comp

    return {"phase_forward_stats": phase_stats, "scanner_v2_vs_v3": score_comparison}


def _compute_buy_and_hold_benchmarks(
    dfs_enriched: dict[str, pd.DataFrame],
    *,
    initial_wallet: float,
    cost_mode: str,
) -> dict[str, Any]:
    fee_s = 0.001 if cost_mode == "base" else 0.0025
    windows = {"dev": (DEV_START, DEV_END), "oos_2026": (OOS2026_START, OOS2026_END), "crash_6d": (CRASH_START, CRASH_END)}
    out: dict[str, Any] = {}
    for label, pairs_sub in (("BuyHold_BTC", ["BTC/USDT"]), ("BuyHold_EW_20", list(PAIRS_20))):
        out[label] = {}
        for w_name, (ws, we) in windows.items():
            curves = []
            for p in pairs_sub:
                sub = dfs_enriched[p][(dfs_enriched[p]["date"] >= ws) & (dfs_enriched[p]["date"] <= we)].copy()
                if sub.empty:
                    continue
                sub = sub.set_index("date")["close"].resample("1D").last().ffill()
                if len(sub) < 2:
                    continue
                eq_p = (initial_wallet / len(pairs_sub)) * (1.0 - fee_s) * (sub / float(sub.iloc[0])) * (1.0 - fee_s)
                curves.append(eq_p)
            if not curves:
                out[label][w_name] = {"ret_pct": 0.0, "max_dd_pct": 0.0, "net_profit_usdt": 0.0}
                continue
            tot_eq = pd.concat(curves, axis=1).ffill().sum(axis=1)
            ret_pct = (float(tot_eq.iloc[-1]) / initial_wallet - 1.0) * 100.0
            max_dd = abs(float(((tot_eq / tot_eq.cummax()) - 1.0).min() * 100.0))
            out[label][w_name] = {
                "net_profit_usdt": round(float(tot_eq.iloc[-1] - initial_wallet), 2),
                "ret_pct": round(float(ret_pct), 2),
                "max_dd_pct": round(float(max_dd), 2),
            }
    return out


def _simulate_custom_phase_basket(
    dfs_enriched: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
    *,
    mode: str,  # "conf" | "p4_rebound_sleeve" | "p5_squeeze_sleeve"
    min_score: int = 4,
    use_phase_bonus: bool = False,
    initial_wallet: float = 1000.0,
    stake_amount: float = 50.0,
    max_open_trades: int = 20,
    max_slots_per_sleeve: int = 10,
    cost_mode: str = "stress",
) -> tuple[list[SimTrade], pd.Series, dict[str, Any]]:
    """Каузальный портфельный симулятор для Confluence с фазами и новых фазовых рукавов (P4/P5)."""
    pair_list = list(dfs_enriched.keys())
    raw_timeline, bars = precomputed_bars
    timeline = [t for t in raw_timeline if DEV_START <= t <= CRASH_END]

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

        if len(open_pos) < max_open_trades and ts + pd.Timedelta(hours=4) <= CRASH_END:
            sleeve_counts: dict[str, int] = {}
            for pos in open_pos.values():
                sleeve_counts[pos["sleeve"]] = sleeve_counts.get(pos["sleeve"], 0) + 1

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
                turnover_now = float(row.get("turnover_24h") or 0.0)
                bull_1d = row.get("btc_1d_bull_200")
                bull_valid = bull_1d is not None and math.isfinite(float(bull_1d))
                phase = str(row.get("market_phase") or "unknown")
                shock = bool(row.get("shock_any_24h"))

                if mode == "conf":
                    sc, tag, anchor = compute_confluence_bar_score(row)
                    if use_phase_bonus:
                        if phase in POSITIVE_PHASES:
                            sc += 1
                        elif phase in NEGATIVE_PHASES:
                            sc -= 1
                    # Применяем политику ликвидности L7 (2M / 5M) и S4 (мягкий пост-шок)
                    liq_ok = turnover_now >= (5_000_000.0 if tag == "donchian_4h" else 2_000_000.0)
                    s4_ok = (not shock) or (
                        tag != "donchian_4h" and int(row.get("sweep_breadth") or 0) >= int(row.get("eff_breadth_req") or 99) + 1
                    )
                    if anchor and liq_ok and s4_ok and sc >= min_score:
                        candidates.append((sc, pair, row, tag))
                else:
                    # Базовые рукава B0 (L7 + S4)
                    is_sweep = (
                        int(row.get("sweep_ctx") or 0) == 1
                        and bool(row.get("breadth_complete"))
                        and bull_valid
                        and turnover_now >= 2_000_000.0
                        and int(row.get("sweep_breadth") or 0) >= int(row.get("eff_breadth_req") or 99) + (1 if shock else 0)
                    )
                    is_donch = (
                        (not is_sweep)
                        and (not shock)
                        and int(row.get("donch_sig") or 0) == 1
                        and bull_valid
                        and float(bull_1d) == 1.0
                        and turnover_now >= 5_000_000.0
                    )
                    if is_sweep and sleeve_counts.get("sweep_4h", 0) < max_slots_per_sleeve:
                        candidates.append((2, pair, row, "sweep_4h"))
                    elif is_donch and sleeve_counts.get("donchian_4h", 0) < max_slots_per_sleeve:
                        candidates.append((2, pair, row, "donchian_4h"))
                    elif mode == "p4_rebound_sleeve":
                        is_p4 = (
                            phase in ("rebound", "support_test")
                            and turnover_now >= 2_000_000.0
                            and float(row.get("vol_ratio") or 0.0) >= 1.25
                            and (int(row.get("bull_candle_pat") or 0) == 1 or float(row["close"]) > float(row["open"]))
                            and sleeve_counts.get("rebound_support", 0) < max_slots_per_sleeve
                        )
                        if is_p4:
                            candidates.append((1, pair, row, "rebound_support"))
                    elif mode == "p5_squeeze_sleeve":
                        is_p5 = (
                            phase == "breakout_up"
                            and int(row.get("squeeze_prev_3") or 0) == 1
                            and turnover_now >= 5_000_000.0
                            and float(row.get("vol_ratio") or 0.0) >= 1.25
                            and sleeve_counts.get("squeeze_breakout", 0) < max_slots_per_sleeve
                        )
                        if is_p5:
                            candidates.append((1, pair, row, "squeeze_breakout"))
                    elif mode == "p6_pullback_sleeve":
                        is_p6 = (
                            phase == "pullback_in_uptrend"
                            and (not shock)
                            and bull_valid
                            and float(bull_1d) == 1.0
                            and turnover_now >= 5_000_000.0
                            and float(row["close"]) > float(row["open"])
                            and sleeve_counts.get("pullback_in_uptrend", 0) < max_slots_per_sleeve
                        )
                        if is_p6:
                            candidates.append((1, pair, row, "pullback_in_uptrend"))

            candidates.sort(key=lambda x: (-x[0], x[1]))
            for sc, pair, row, sleeve_tag in candidates:
                if len(open_pos) >= max_open_trades:
                    break
                if mode != "conf" and sleeve_counts.get(sleeve_tag, 0) >= max_slots_per_sleeve:
                    continue
                if stake_amount > cash:
                    continue
                entry_px = float(row["next_open"])
                atr_pct = float(row["atr_pct"])
                turnover_now = float(row.get("turnover_24h") or 0.0)
                cs = _side_cost(pair, turnover_now, dummy_cfg, pair_spreads)
                rules = BYBIT_20_RULES_2026_12_06[pair]
                qty = round_down_decimal((stake_amount / (1.0 + cs)) / entry_px, rules["amount_step"])
                notional = qty * entry_px
                if qty < rules["min_amount"] or notional < rules["min_notional"]:
                    continue
                entry_fee = notional * cs
                gross_spent = notional + entry_fee
                if gross_spent > cash + 1e-9:
                    continue

                if sleeve_tag in ("donchian_4h", "squeeze_breakout", "pullback_in_uptrend"):
                    sl_rel = max(-0.12, min(-0.025, -2.0 * atr_pct))
                    tp_rel = min(0.30, max(0.03, 4.0 * atr_pct))
                    t_stop = 120.0
                elif sleeve_tag == "rebound_support":
                    sl_rel = max(-0.12, min(-0.025, -2.5 * atr_pct))
                    tp_rel = min(0.30, max(0.035, 4.5 * atr_pct))
                    t_stop = 72.0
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
                sleeve_counts[sleeve_tag] = sleeve_counts.get(sleeve_tag, 0) + 1
                open_pos[pair] = {
                    "sleeve": sleeve_tag,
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
                    "features": {"score": float(sc), "atr_pct": atr_pct, "phase": str(row.get("market_phase") or "")},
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


def _b0_filter(_pair: str, row: dict[str, Any]) -> bool:
    turnover = float(row.get("turnover_24h") or 0.0)
    shock = bool(row.get("shock_any_24h"))
    if row.get("_sleeve") == "donchian_4h":
        return turnover >= 5_000_000.0 and not shock
    req = int(row.get("eff_breadth_req") or 99) + (1 if shock else 0)
    return turnover >= 2_000_000.0 and int(row.get("sweep_breadth") or 0) >= req


def _p1_filter(pair: str, row: dict[str, Any]) -> bool:
    if not _b0_filter(pair, row):
        return False
    if str(row.get("market_phase") or "") in ("capitulation", "breakdown", "resistance_test"):
        return False
    return True


def run_portfolio_phase_comparison(
    dfs_enriched: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
) -> dict[str, Any]:
    """Сравнительный бэктест 8 вариантов стратегий + Buy-and-Hold на 1000 и 200 USDT (base/stress)."""
    profiles = {
        "wallet_1000": {"wallet": 1000.0, "stake": 50.0, "max_open": 20, "max_slots": 10},
        "wallet_200": {"wallet": 200.0, "stake": 10.0, "max_open": 20, "max_slots": 5},
    }
    out: dict[str, Any] = {}
    for prof_name, pcfg in profiles.items():
        w = pcfg["wallet"]
        st = pcfg["stake"]
        mo = pcfg["max_open"]
        ms = pcfg["max_slots"]
        prof_res: dict[str, Any] = {"config": pcfg, "costs": {}}
        for cm in ("base", "stress"):
            benchmarks = _compute_buy_and_hold_benchmarks(dfs_enriched, initial_wallet=w, cost_mode=cm)
            variants: dict[str, Any] = {}

            for vname, filt in (
                ("B0_baseline_tiered_softshock", _b0_filter),
                ("P1_phase_filter_dual_regime", _p1_filter),
            ):
                cfg = StrategyConfig(
                    initial_wallet=w,
                    stake_amount=st,
                    max_open_trades=mo,
                    sweep_max_slots=ms,
                    donchian_max_slots=ms,
                    require_executable_stop=True,
                    cost_mode=cm,
                )
                tr, eq, diag = simulate_dual_regime(
                    dfs_enriched,
                    cfg,
                    entry_filter=filt,
                    pair_spreads=pair_spreads,
                    precomputed_bars=precomputed_bars,
                )
                variants[vname] = evaluate_all_windows(tr, eq, diag)

            for vname, kw in (
                ("B1_baseline_confluence_4", {"mode": "conf", "min_score": 4, "use_phase_bonus": False}),
                ("P2_phase_confluence_v2_thr4", {"mode": "conf", "min_score": 4, "use_phase_bonus": True}),
                ("P3_phase_confluence_v2_thr3", {"mode": "conf", "min_score": 3, "use_phase_bonus": True}),
                ("P4_phase_rebound_support_sleeve", {"mode": "p4_rebound_sleeve"}),
                ("P5_phase_squeeze_breakout_sleeve", {"mode": "p5_squeeze_sleeve"}),
                ("P6_phase_pullback_uptrend_sleeve", {"mode": "p6_pullback_sleeve"}),
            ):
                tr, eq, diag = _simulate_custom_phase_basket(
                    dfs_enriched,
                    pair_spreads,
                    precomputed_bars,
                    initial_wallet=w,
                    stake_amount=st,
                    max_open_trades=mo,
                    max_slots_per_sleeve=ms,
                    cost_mode=cm,
                    **kw,
                )
                variants[vname] = evaluate_all_windows(tr, eq, diag)

            prof_res["costs"][cm] = {"benchmarks": benchmarks, "variants": variants}
        out[prof_name] = prof_res
    return out
