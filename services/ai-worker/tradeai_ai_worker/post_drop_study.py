"""Эмпирическое исследование пост-обвальных сценариев рынка и сравнительный бэктест."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from tradeai_ai_worker.goal_v3_studies import compute_confluence_bar_score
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
    evaluate_all_windows,
    load_ohlcv_feather,
    simulate_dual_regime,
)
from tradeai_ai_worker.market_phases_study import _b0_filter, _compute_buy_and_hold_benchmarks
from tradeai_ai_worker.micro_spot_simulator import round_down_decimal
from tradeai_ai_worker.post_drop_analyzer import (
    add_cross_market_post_drop_context,
    compute_post_drop_df,
)

POST_DROP_STAGES: tuple[str, ...] = (
    "crash_selloff",
    "drop_resistance",
    "weak_relief_bounce",
    "failed_bounce_risk",
    "base_higher_low",
    "confirmed_recovery",
)


def enrich_with_post_drop(dfs_aug: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Добавляет каузальные пост-обвальные признаки и рыночный контекст к 4ч барам."""
    enriched: dict[str, pd.DataFrame] = {
        pair: compute_post_drop_df(df) for pair, df in dfs_aug.items()
    }
    add_cross_market_post_drop_context(enriched)
    return enriched


def audit_post_drop_causality(data_dir: Any) -> dict[str, Any]:
    """Часть 1: Проверка отсутствия lookahead на 4 исторических срезах."""
    cutoffs = (
        pd.Timestamp("2024-06-01 00:00:00+00:00"),
        pd.Timestamp("2025-06-01 00:00:00+00:00"),
        pd.Timestamp("2026-06-01 00:00:00+00:00"),
        pd.Timestamp("2026-12-01 00:00:00+00:00"),
    )
    single_cols = (
        "in_post_drop_context",
        "post_drop_stage",
        "pd_drop_depth_pct",
        "pd_retrace_pct",
        "pd_bounce_vol_ratio",
        "pd_higher_low_formed",
        "pd_dist_to_overhead_pct",
        "pd_absorption_flag",
        "pd_range_contracting",
        "pd_bars_above_ema20_vwap",
    )
    cross_cols = (
        "btc_post_drop_stage",
        "btc_above_ema20",
        "mkt_above_ema20_pct",
        "mkt_crash_selloff_pct",
    )

    single_diffs = 0
    cross_diffs = 0
    rows_checked = 0
    full_cross: dict[str, pd.DataFrame] = {}
    prefix_cross_cut = pd.Timestamp("2026-06-01 00:00:00+00:00")
    prefix_cross: dict[str, pd.DataFrame] = {}

    for pair in PAIRS_20:
        raw = load_ohlcv_feather(data_dir, pair, "4h")
        full_pd = compute_post_drop_df(raw)
        full_cross[pair] = full_pd
        for cut in cutoffs:
            sub_raw = raw[raw["date"] <= cut].reset_index(drop=True)
            sub_pd = compute_post_drop_df(sub_raw)
            if cut == prefix_cross_cut:
                prefix_cross[pair] = sub_pd.copy()
            full_pref = full_pd[full_pd["date"] <= cut].reset_index(drop=True)
            rows_checked += len(sub_pd)
            for col in single_cols:
                a = sub_pd[col]
                b = full_pref[col]
                if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
                    eq = np.isclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True)
                    single_diffs += int((~eq).sum())
                else:
                    single_diffs += int((a.astype(str) != b.astype(str)).sum())

    add_cross_market_post_drop_context(full_cross)
    add_cross_market_post_drop_context(prefix_cross)
    for pair in PAIRS_20:
        full_pref = full_cross[pair][full_cross[pair]["date"] <= prefix_cross_cut].reset_index(drop=True)
        sub_pd = prefix_cross[pair]
        for col in cross_cols:
            a = sub_pd[col]
            b = full_pref[col]
            if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
                eq = np.isclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True)
                cross_diffs += int((~eq).sum())
            else:
                cross_diffs += int((a.astype(str) != b.astype(str)).sum())

    return {
        "cutoffs": [c.isoformat() for c in cutoffs],
        "cross_market_cutoff": prefix_cross_cut.isoformat(),
        "pairs_checked": len(PAIRS_20),
        "rows_checked": rows_checked,
        "single_pair_diffs": single_diffs,
        "cross_market_diffs": cross_diffs,
        "passed": single_diffs == 0 and cross_diffs == 0,
    }


def _build_evaluation_frame(dfs_pd: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Формирует единую таблицу с форвард-исходами исключительно для анализа пост-фактум."""
    frames: list[pd.DataFrame] = []
    for pair, d in dfs_pd.items():
        c = d["close"].astype(float)
        h = d["high"].astype(float)
        l = d["low"].astype(float)
        drop_low = d["pd_drop_low"].astype(float)

        fwd_24h = c.shift(-6) / c - 1.0
        fwd_48h = c.shift(-12) / c - 1.0
        fwd_72h = c.shift(-18) / c - 1.0
        fwd_7d = c.shift(-42) / c - 1.0

        fut_low_72h = pd.concat([l.shift(-k) for k in range(1, 19)], axis=1).min(axis=1)
        fut_high_72h = pd.concat([h.shift(-k) for k in range(1, 19)], axis=1).max(axis=1)
        fut_low_7d = pd.concat([l.shift(-k) for k in range(1, 43)], axis=1).min(axis=1)

        break_low_72h = (fut_low_72h < drop_low).where(fut_low_72h.notna() & drop_low.notna())
        break_low_7d = (fut_low_7d < drop_low).where(fut_low_7d.notna() & drop_low.notna())
        mae_72h = fut_low_72h / c - 1.0
        mfe_72h = fut_high_72h / c - 1.0

        sub = pd.DataFrame(
            {
                "date": d["date"],
                "pair": pair,
                "valid_4h": d["valid_4h"].astype(bool),
                "in_post_drop_context": d["in_post_drop_context"].astype(bool),
                "post_drop_stage": d["post_drop_stage"].astype(str),
                "pd_drop_depth_pct": d["pd_drop_depth_pct"].astype(float),
                "pd_bars_since_low": d["pd_bars_since_low"].astype(int),
                "pd_absorption_flag": d["pd_absorption_flag"].astype(bool),
                "pd_range_contracting": d["pd_range_contracting"].astype(bool),
                "pd_dist_to_overhead_pct": d["pd_dist_to_overhead_pct"].astype(float),
                "pd_bounce_vol_ratio": d["pd_bounce_vol_ratio"].astype(float),
                "pd_higher_low_formed": d["pd_higher_low_formed"].astype(bool),
                "pd_bars_above_ema20_vwap": d["pd_bars_above_ema20_vwap"].astype(int),
                "btc_above_ema20": d["btc_above_ema20"].astype(bool),
                "mkt_above_ema20_pct": d["mkt_above_ema20_pct"].astype(float),
                "fng_value": pd.to_numeric(d.get("fng_value"), errors="coerce"),
                "fwd_24h": fwd_24h,
                "fwd_48h": fwd_48h,
                "fwd_72h": fwd_72h,
                "fwd_7d": fwd_7d,
                "break_low_72h": break_low_72h,
                "break_low_7d": break_low_7d,
                "mae_72h": mae_72h,
                "mfe_72h": mfe_72h,
            }
        )
        frames.append(sub[sub["valid_4h"]])
    return pd.concat(frames, ignore_index=True)


def _summarize_stage_slice(sub: pd.DataFrame, total_post_drop: int) -> dict[str, Any]:
    n_bars = int(len(sub))
    if n_bars == 0:
        return {"bars": 0, "share_of_post_drop_pct": 0.0}

    out: dict[str, Any] = {
        "bars": n_bars,
        "share_of_post_drop_pct": round(n_bars / max(1, total_post_drop) * 100.0, 2),
    }

    v24 = sub["fwd_24h"].dropna()
    v48 = sub["fwd_48h"].dropna()
    out["mean_24h_pct"] = round(float(v24.mean() * 100.0), 3) if len(v24) else None
    out["mean_48h_pct"] = round(float(v48.mean() * 100.0), 3) if len(v48) else None

    v72 = sub.dropna(subset=["fwd_72h", "break_low_72h"])
    out["eval_72h_bars"] = int(len(v72))
    if len(v72):
        brk72 = v72["break_low_72h"].astype(bool)
        fwd72 = v72["fwd_72h"].astype(float)
        fell72 = (fwd72 <= -0.03) | brk72
        rec72 = (~brk72) & (fwd72 >= 0.03)
        p_fell = float(fell72.mean() * 100.0)
        p_rec = float(rec72.mean() * 100.0)
        p_chop = max(0.0, 100.0 - p_fell - p_rec)
        out.update(
            {
                "p_break_drop_low_72h_pct": round(float(brk72.mean() * 100.0), 2),
                "p_fell_below_3pct_72h_pct": round(p_fell, 2),
                "p_sustained_recovery_72h_pct": round(p_rec, 2),
                "p_small_bounce_or_chop_72h_pct": round(p_chop, 2),
                "mean_72h_pct": round(float(fwd72.mean() * 100.0), 3),
                "med_72h_pct": round(float(fwd72.median() * 100.0), 3),
                "med_mae_72h_pct": round(float(v72["mae_72h"].median() * 100.0), 2),
                "med_mfe_72h_pct": round(float(v72["mfe_72h"].median() * 100.0), 2),
            }
        )

    v7d = sub.dropna(subset=["fwd_7d", "break_low_7d"])
    out["eval_7d_bars"] = int(len(v7d))
    if len(v7d):
        brk7d = v7d["break_low_7d"].astype(bool)
        fwd7d = v7d["fwd_7d"].astype(float)
        rec7d = (~brk7d) & (fwd7d >= 0.05)
        out["p_sustained_recovery_7d_pct"] = round(float(rec7d.mean() * 100.0), 2)
        out["mean_7d_pct"] = round(float(fwd7d.mean() * 100.0), 3)
    return out


def analyze_post_drop_outcomes(eval_df: pd.DataFrame) -> dict[str, Any]:
    """Часть 2: Матрица пост-обвальных исходов по стадиям на Dev, 2026 OOS и Crash 6d."""
    windows = {
        "dev": (DEV_START, DEV_END),
        "oos_2026": (OOS2026_START, OOS2026_END),
        "crash_6d": (CRASH_START, CRASH_END),
    }
    res: dict[str, Any] = {}
    for wname, (ws, we) in windows.items():
        wdf = eval_df[(eval_df["date"] >= ws) & (eval_df["date"] <= we)]
        pd_df = wdf[wdf["in_post_drop_context"]]
        norm_df = wdf[~wdf["in_post_drop_context"]]
        tot_pd = len(pd_df)

        stages_out: dict[str, Any] = {}
        for st in POST_DROP_STAGES:
            stages_out[st] = _summarize_stage_slice(pd_df[pd_df["post_drop_stage"] == st], tot_pd)

        # Нормальный фон для честного сравнения (+24/+48/+72ч без drop_low)
        nv72 = norm_df.dropna(subset=["fwd_72h"])
        nv24 = norm_df["fwd_24h"].dropna()
        normal_ref = {
            "bars": int(len(norm_df)),
            "share_of_all_bars_pct": round(len(norm_df) / max(1, len(wdf)) * 100.0, 2),
            "mean_24h_pct": round(float(nv24.mean() * 100.0), 3) if len(nv24) else None,
            "mean_72h_pct": round(float(nv72["fwd_72h"].mean() * 100.0), 3) if len(nv72) else None,
            "p_up_3pct_72h_pct": round(float((nv72["fwd_72h"] >= 0.03).mean() * 100.0), 2) if len(nv72) else None,
            "p_down_3pct_72h_pct": round(float((nv72["fwd_72h"] <= -0.03).mean() * 100.0), 2) if len(nv72) else None,
        }
        res[wname] = {
            "total_valid_bars": int(len(wdf)),
            "post_drop_bars": int(tot_pd),
            "post_drop_share_pct": round(tot_pd / max(1, len(wdf)) * 100.0, 2),
            "stages": stages_out,
            "normal_reference": normal_ref,
        }
    return res


def _summarize_factor_bucket(sub: pd.DataFrame) -> dict[str, Any]:
    n = int(len(sub))
    if n == 0:
        return {"bars": 0}
    brk = sub["break_low_72h"].astype(bool)
    fwd72 = sub["fwd_72h"].astype(float)
    rec = (~brk) & (fwd72 >= 0.03)
    return {
        "bars": n,
        "p_break_drop_low_72h_pct": round(float(brk.mean() * 100.0), 2),
        "p_sustained_recovery_72h_pct": round(float(rec.mean() * 100.0), 2),
        "mean_72h_pct": round(float(fwd72.mean() * 100.0), 3),
        "med_72h_pct": round(float(fwd72.median() * 100.0), 3),
        "med_mae_72h_pct": round(float(sub["mae_72h"].median() * 100.0), 2),
    }


def _factor_buckets_for_window(wdf: pd.DataFrame) -> dict[str, dict[str, Any]]:
    d = wdf[wdf["in_post_drop_context"]].dropna(subset=["fwd_72h", "break_low_72h"]).copy()

    depth = d["pd_drop_depth_pct"]
    depth_cat = np.where(
        depth <= -18.0,
        "extreme (<-18%)",
        np.where(depth <= -12.0, "deep (-12..-18%)", np.where(depth <= -8.0, "moderate (-8..-12%)", "ret6_shock (>-8%)")),
    )
    d["_drop_depth_bucket"] = depth_cat
    d["_absorption_flag"] = np.where(d["pd_absorption_flag"], "yes", "no")
    d["_range_contracting"] = np.where(d["pd_range_contracting"], "yes", "no")
    d["_overhead_proximity"] = np.where(d["pd_dist_to_overhead_pct"] <= 2.5, "near_ceiling (<= 2.5%)", "room_above (> 2.5%)")

    b_vol = d["pd_bounce_vol_ratio"]
    d_bounces = d[d["pd_bars_since_low"] >= 1].copy()
    d_bounces["_bounce_vol_bucket"] = np.where(
        d_bounces["pd_bounce_vol_ratio"] >= 1.0,
        "strong (>= 1.0)",
        np.where(d_bounces["pd_bounce_vol_ratio"] >= 0.75, "medium (0.75..1.0)", "weak_empty (< 0.75)"),
    )
    d["_higher_low_formed"] = np.where(d["pd_higher_low_formed"], "yes", "no")
    d["_ema20_vwap_hold"] = np.where(
        d["pd_bars_above_ema20_vwap"] >= 2,
        "2plus_bars_above",
        np.where(d["pd_bars_above_ema20_vwap"] == 1, "1_bar_above", "0_below"),
    )
    d["_btc_and_breadth"] = np.where(
        d["btc_above_ema20"] & (d["mkt_above_ema20_pct"] >= 40.0),
        "btc_above_ema20 & breadth>=40%",
        np.where((~d["btc_above_ema20"]) & (d["mkt_above_ema20_pct"] < 25.0), "btc_below_ema20 & breadth<25%", "mixed"),
    )
    d_fng = d.dropna(subset=["fng_value"]).copy()
    d_fng["_fng_bucket"] = np.where(
        d_fng["fng_value"] < 25.0,
        "extreme_fear (<25)",
        np.where(d_fng["fng_value"] < 45.0, "fear (25..45)", "neutral_greed (>=45)"),
    )

    specs: list[tuple[str, pd.DataFrame, str, tuple[str, ...]]] = [
        ("drop_depth_bucket", d, "_drop_depth_bucket", ("moderate (-8..-12%)", "deep (-12..-18%)", "extreme (<-18%)", "ret6_shock (>-8%)")),
        ("absorption_flag", d, "_absorption_flag", ("yes", "no")),
        ("range_contracting", d, "_range_contracting", ("yes", "no")),
        ("overhead_proximity", d, "_overhead_proximity", ("room_above (> 2.5%)", "near_ceiling (<= 2.5%)")),
        ("bounce_vol_bucket", d_bounces, "_bounce_vol_bucket", ("strong (>= 1.0)", "medium (0.75..1.0)", "weak_empty (< 0.75)")),
        ("higher_low_formed", d, "_higher_low_formed", ("yes", "no")),
        ("ema20_vwap_hold", d, "_ema20_vwap_hold", ("2plus_bars_above", "1_bar_above", "0_below")),
        ("btc_and_breadth", d, "_btc_and_breadth", ("btc_above_ema20 & breadth>=40%", "mixed", "btc_below_ema20 & breadth<25%")),
        ("fng_bucket", d_fng, "_fng_bucket", ("extreme_fear (<25)", "fear (25..45)", "neutral_greed (>=45)")),
    ]

    out: dict[str, dict[str, Any]] = {}
    for fname, df_src, col, order in specs:
        out[fname] = {
            bname: _summarize_factor_bucket(df_src[df_src[col] == bname])
            for bname in order
            if (df_src[col] == bname).any()
        }
    return out


def analyze_post_drop_factors(eval_df: pd.DataFrame) -> dict[str, Any]:
    """Часть 3: Факторный анализ («что и как где на что влияет») на Dev и 2026 OOS."""
    dev_df = eval_df[(eval_df["date"] >= DEV_START) & (eval_df["date"] <= DEV_END)]
    oos_df = eval_df[(eval_df["date"] >= OOS2026_START) & (eval_df["date"] <= OOS2026_END)]

    dev_factors = _factor_buckets_for_window(dev_df)
    oos_factors = _factor_buckets_for_window(oos_df)

    # Пара «благоприятное vs неблагоприятное значение» для проверки устойчивости знака эффекта Dev -> OOS
    pairs_to_compare: dict[str, tuple[str, str]] = {
        "drop_depth_bucket": ("extreme (<-18%)", "moderate (-8..-12%)"),
        "absorption_flag": ("yes", "no"),
        "range_contracting": ("yes", "no"),
        "overhead_proximity": ("room_above (> 2.5%)", "near_ceiling (<= 2.5%)"),
        "bounce_vol_bucket": ("strong (>= 1.0)", "weak_empty (< 0.75)"),
        "higher_low_formed": ("yes", "no"),
        "ema20_vwap_hold": ("2plus_bars_above", "0_below"),
        "btc_and_breadth": ("btc_above_ema20 & breadth>=40%", "btc_below_ema20 & breadth<25%"),
        "fng_bucket": ("extreme_fear (<25)", "neutral_greed (>=45)"),
    }

    consistency: dict[str, Any] = {}
    for fname, (pos_b, neg_b) in pairs_to_compare.items():
        d_pos = dev_factors.get(fname, {}).get(pos_b)
        d_neg = dev_factors.get(fname, {}).get(neg_b)
        o_pos = oos_factors.get(fname, {}).get(pos_b)
        o_neg = oos_factors.get(fname, {}).get(neg_b)
        if not (d_pos and d_neg and o_pos and o_neg):
            continue
        dev_rec_pp = round(d_pos["p_sustained_recovery_72h_pct"] - d_neg["p_sustained_recovery_72h_pct"], 2)
        oos_rec_pp = round(o_pos["p_sustained_recovery_72h_pct"] - o_neg["p_sustained_recovery_72h_pct"], 2)
        dev_brk_pp = round(d_pos["p_break_drop_low_72h_pct"] - d_neg["p_break_drop_low_72h_pct"], 2)
        oos_brk_pp = round(o_pos["p_break_drop_low_72h_pct"] - o_neg["p_break_drop_low_72h_pct"], 2)
        dev_mean_pp = round(d_pos["mean_72h_pct"] - d_neg["mean_72h_pct"], 3)
        oos_mean_pp = round(o_pos["mean_72h_pct"] - o_neg["mean_72h_pct"], 3)

        same_rec_sign = (dev_rec_pp > 0 and oos_rec_pp > 0) or (dev_rec_pp < 0 and oos_rec_pp < 0)
        same_brk_sign = (dev_brk_pp > 0 and oos_brk_pp > 0) or (dev_brk_pp < 0 and oos_brk_pp < 0)
        same_mean_sign = (dev_mean_pp > 0 and oos_mean_pp > 0) or (dev_mean_pp < 0 and oos_mean_pp < 0)

        if same_rec_sign and same_brk_sign and same_mean_sign:
            verdict = "confirmed_both"
        elif same_rec_sign or same_brk_sign:
            verdict = "partial_same_direction"
        else:
            verdict = "not_confirmed_oos"

        consistency[fname] = {
            "comparison": f"{pos_b} vs {neg_b}",
            "dev_recovery_diff_pp": dev_rec_pp,
            "oos_recovery_diff_pp": oos_rec_pp,
            "dev_break_low_diff_pp": dev_brk_pp,
            "oos_break_low_diff_pp": oos_brk_pp,
            "dev_mean_72h_diff_pct": dev_mean_pp,
            "oos_mean_72h_diff_pct": oos_mean_pp,
            "verdict": verdict,
        }

    return {"dev": dev_factors, "oos_2026": oos_factors, "consistency": consistency}


def _is_post_drop_veto(row: dict[str, Any]) -> bool:
    stage = str(row.get("post_drop_stage") or "normal")
    if stage == "failed_bounce_risk":
        return True
    if (
        stage == "weak_relief_bounce"
        and float(row.get("pd_dist_to_overhead_pct") or 0.0) <= 2.5
        and float(row.get("pd_bounce_vol_ratio") or 0.0) < 0.85
    ):
        return True
    return False


def _d1_veto_filter(pair: str, row: dict[str, Any]) -> bool:
    return _b0_filter(pair, row) and not _is_post_drop_veto(row)


def _simulate_post_drop_basket(
    dfs_pd: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
    *,
    mode: str,  # "b1_conf" | "d2_conf_veto" | "d3_confirmed_rec_sleeve" | "d4_hl_base_sleeve"
    initial_wallet: float,
    stake_amount: float,
    max_open_trades: int,
    max_slots_per_sleeve: int,
    cost_mode: str,
) -> tuple[list[SimTrade], pd.Series, dict[str, Any]]:
    """Единый каузальный симулятор для D2, D3, D4 и эталона B1."""
    pair_list = list(dfs_pd.keys())
    pair_rank = {p: idx for idx, p in enumerate(pair_list)}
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
                        net_ret=float(net_pnl / pos["gross_spent"]),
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
                shock = bool(row.get("shock_any_24h"))
                pd_stage = str(row.get("post_drop_stage") or "normal")

                if mode in ("b1_conf", "d2_conf_veto"):
                    sc, tag, anchor = compute_confluence_bar_score(row)
                    liq_ok = turnover_now >= (5_000_000.0 if tag == "donchian_4h" else 2_000_000.0)
                    s4_ok = (not shock) or (
                        tag != "donchian_4h"
                        and int(row.get("sweep_breadth") or 0) >= int(row.get("eff_breadth_req") or 99) + 1
                    )
                    veto = _is_post_drop_veto(row) if mode == "d2_conf_veto" else False
                    if anchor and liq_ok and s4_ok and sc >= 4 and not veto:
                        candidates.append((sc, pair, row, tag))
                else:
                    is_sweep = (
                        int(row.get("sweep_ctx") or 0) == 1
                        and bool(row.get("breadth_complete"))
                        and bull_valid
                        and _b0_filter(pair, {**row, "_sleeve": "sweep_4h"})
                    )
                    is_donch = (
                        (not is_sweep)
                        and int(row.get("donch_sig") or 0) == 1
                        and bull_valid
                        and float(bull_1d) == 1.0
                        and _b0_filter(pair, {**row, "_sleeve": "donchian_4h"})
                    )
                    if is_sweep and sleeve_counts.get("sweep_4h", 0) < max_slots_per_sleeve:
                        candidates.append((2, pair, row, "sweep_4h"))
                    elif is_donch and sleeve_counts.get("donchian_4h", 0) < max_slots_per_sleeve:
                        candidates.append((2, pair, row, "donchian_4h"))
                    elif mode == "d3_confirmed_rec_sleeve":
                        is_d3 = (
                            pd_stage == "confirmed_recovery"
                            and (not shock)
                            and bool(row.get("btc_above_ema20"))
                            and turnover_now >= 5_000_000.0
                            and sleeve_counts.get("confirmed_recovery", 0) < max_slots_per_sleeve
                        )
                        if is_d3:
                            candidates.append((1, pair, row, "confirmed_recovery"))
                    elif mode == "d4_hl_base_sleeve":
                        is_d4 = (
                            pd_stage == "base_higher_low"
                            and (not shock)
                            and float(row["close"]) > float(row["open"])
                            and float(row.get("pd_bounce_vol_ratio") or 0.0) >= 0.85
                            and turnover_now >= 5_000_000.0
                            and sleeve_counts.get("higher_low_base", 0) < max_slots_per_sleeve
                        )
                        if is_d4:
                            candidates.append((1, pair, row, "higher_low_base"))

            candidates.sort(
                key=lambda x: (-x[0], x[1])
                if mode in ("b1_conf", "d2_conf_veto")
                else (-x[0], pair_rank.get(x[1], 999))
            )
            for sc, pair, row, sleeve_tag in candidates:
                if len(open_pos) >= max_open_trades:
                    break
                if mode not in ("b1_conf", "d2_conf_veto") and sleeve_counts.get(sleeve_tag, 0) >= max_slots_per_sleeve:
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

                if sleeve_tag in ("donchian_4h", "confirmed_recovery"):
                    sl_rel = max(-0.12, min(-0.025, -2.0 * atr_pct))
                    tp_rel = min(0.30, max(0.03, 4.0 * atr_pct))
                    t_stop = 120.0
                elif sleeve_tag == "higher_low_base":
                    sl_rel = max(-0.12, min(-0.025, -2.0 * atr_pct))
                    tp_rel = min(0.30, max(0.03, 4.0 * atr_pct))
                    t_stop = 96.0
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
                    "features": {"score": float(sc), "atr_pct": atr_pct, "post_drop_stage": str(row.get("post_drop_stage") or "normal")},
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


def run_post_drop_backtest(
    dfs_pd: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
) -> dict[str, Any]:
    """Часть 4: Сравнительный портфельный бэктест 6 вариантов + Buy-and-Hold."""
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
            benchmarks = _compute_buy_and_hold_benchmarks(dfs_pd, initial_wallet=w, cost_mode=cm)
            variants: dict[str, Any] = {}

            for vname, filt in (
                ("B0_baseline_tiered_softshock", _b0_filter),
                ("D1_b0_veto_failed_bounce", _d1_veto_filter),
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
                    dfs_pd,
                    cfg,
                    entry_filter=filt,
                    pair_spreads=pair_spreads,
                    precomputed_bars=precomputed_bars,
                )
                variants[vname] = evaluate_all_windows(tr, eq, diag)

            for vname, mode_name in (
                ("B1_baseline_confluence_4", "b1_conf"),
                ("D2_b1_veto_failed_bounce", "d2_conf_veto"),
                ("D3_b0_plus_confirmed_recovery_sleeve", "d3_confirmed_rec_sleeve"),
                ("D4_b0_plus_higher_low_base_sleeve", "d4_hl_base_sleeve"),
            ):
                tr, eq, diag = _simulate_post_drop_basket(
                    dfs_pd,
                    pair_spreads,
                    precomputed_bars,
                    mode=mode_name,
                    initial_wallet=w,
                    stake_amount=st,
                    max_open_trades=mo,
                    max_slots_per_sleeve=ms,
                    cost_mode=cm,
                )
                variants[vname] = evaluate_all_windows(tr, eq, diag)

            prof_res["costs"][cm] = {"benchmarks": benchmarks, "variants": variants}
        out[prof_name] = prof_res
    return out


def extract_december_crash_chronology(dfs_pd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Часть 5: Хронологический кейс-разбор декабрьского обвала 2026 (время закрытия свечи в МСК)."""
    focus_pairs = ("BTC/USDT", "ETH/USDT", "XRP/USDT", "SOL/USDT", "XLM/USDT")
    out: dict[str, Any] = {}
    for pair in focus_pairs:
        d = dfs_pd[pair].copy()
        d["fwd_24h"] = (d["close"].shift(-6) / d["close"] - 1.0) * 100.0
        d["fwd_48h"] = (d["close"].shift(-12) / d["close"] - 1.0) * 100.0
        win = d[(d["date"] >= CRASH_START) & (d["date"] <= CRASH_END)].reset_index(drop=True)
        events: list[dict[str, Any]] = []
        prev_stage = None
        for idx, row in win.iterrows():
            st = str(row["post_drop_stage"])
            is_edge = idx == 0 or idx == len(win) - 1
            is_transition = st != prev_stage
            prev_stage = st
            # Сохраняем все смены стадий + каждый 3-й бар (12ч шаг) + крайние точки
            if is_transition or is_edge or (idx % 3 == 0):
                close_msk = (row["date"] + pd.Timedelta(hours=7)).strftime("%d.%m.%Y %H:%M МСК")
                events.append(
                    {
                        "candle_close_msk": close_msk,
                        "close": round(float(row["close"]), 4),
                        "post_drop_stage": st,
                        "transition": is_transition,
                        "drop_depth_pct": round(float(row["pd_drop_depth_pct"]), 2),
                        "retrace_pct": round(float(row["pd_retrace_pct"]), 1),
                        "bounce_vol_ratio": round(float(row["pd_bounce_vol_ratio"]), 2),
                        "dist_to_overhead_pct": round(float(row["pd_dist_to_overhead_pct"]), 2),
                        "higher_low_formed": bool(row["pd_higher_low_formed"]),
                        "bars_above_ema20_vwap": int(row["pd_bars_above_ema20_vwap"]),
                        "fwd_24h_pct": round(float(row["fwd_24h"]), 2) if pd.notna(row["fwd_24h"]) else None,
                        "fwd_48h_pct": round(float(row["fwd_48h"]), 2) if pd.notna(row["fwd_48h"]) else None,
                    }
                )
        out[pair] = events
    return out
