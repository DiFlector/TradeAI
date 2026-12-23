"""Сравнительный бэктест рейтингов v2 vs v3 vs post_drop_v4 и стратегий V1–V4 против B0/B1."""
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
    simulate_dual_regime,
)
from tradeai_ai_worker.market_phases_study import (
    _b0_filter,
    _compute_buy_and_hold_benchmarks,
    _compute_rsi_divergence_mask,
    _spearman,
)
from tradeai_ai_worker.micro_spot_simulator import round_down_decimal
from tradeai_ai_worker.post_drop_analyzer import (
    add_cross_market_post_drop_context,
    compute_post_drop_df,
)
from tradeai_ai_worker.ta_engine import compute_market_phases_df


def enrich_for_v4_backtest(dfs_aug: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Строго каузально добавляет фазы v3, пост-обвальные признаки v4 и prev_post_drop_stage."""
    enriched: dict[str, pd.DataFrame] = {}
    for pair, raw_df in dfs_aug.items():
        with_ph = compute_market_phases_df(raw_df)
        with_pd = compute_post_drop_df(with_ph)
        with_pd["prev_post_drop_stage"] = (
            with_pd["post_drop_stage"].astype(str).shift(1, fill_value="normal")
        )
        enriched[pair] = with_pd
    add_cross_market_post_drop_context(enriched)
    return enriched


def compare_scanner_v2_v3_v4(
    dfs_v4: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
) -> dict[str, Any]:
    """Часть 1: Валидация сканера v2 vs market_phase_v3 vs post_drop_v4 (Dev, 2026 OOS, Crash 6d)."""
    frames: list[pd.DataFrame] = []
    for pair, d in dfs_v4.items():
        c = d["close"].astype(float)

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

        # Базовый v2 (без clamp)
        score_raw = np.full(len(d), 50.0, dtype=float)
        tr = d["ta_trend_regime"].astype(str)
        score_raw += np.where(tr == "uptrend", 14.0, np.where(tr == "downtrend", -14.0, 0.0))
        score_raw += np.where(d["ta_is_high_volatility"].astype(bool), -6.0, 0.0)
        score_raw += np.where(bull_brk, 12.0, np.where(bear_brk, -12.0, 0.0))
        score_raw += np.where(macd_bullish, 7.0, 0.0)
        score_raw += np.where(rsi <= 32.0, 8.0, np.where(rsi >= 70.0, -7.0, 0.0))
        score_raw += np.where(bull_div, 9.0, np.where(bear_div, -9.0, 0.0))
        score_raw += np.where(vol_spike & (bull_brk | above_vwap), 8.0, np.where(vol_spike, 2.0, 0.0))
        score_raw += np.where(above_vwap, 4.0, 0.0)
        score_raw += np.where(d["turnover_24h"].astype(float) < 5_000_000.0, -12.0, 0.0)
        spr = float(pair_spreads.get(pair, 0.04))
        if spr > 0.35:
            score_raw -= 15.0

        # Дельты фаз v3
        ph = d["market_phase"].astype(str)
        phase_delta = (
            np.where(ph == "rebound", 10.0, 0.0)
            + np.where(ph == "support_test", 8.0, 0.0)
            + np.where(ph == "pullback_in_uptrend", 6.0, 0.0)
            + np.where(ph == "squeeze", 5.0, 0.0)
            + np.where(ph == "resistance_test", -4.0, 0.0)
            + np.where(ph == "capitulation", -10.0, 0.0)
        )

        # Пост-обвальные дельты v4 (идентично market_scanner.py)
        pd_stage = d["post_drop_stage"].astype(str)
        ovh = d["pd_dist_to_overhead_pct"].astype(float)
        bvol = d["pd_bounce_vol_ratio"].astype(float)
        btc_above = d["btc_above_ema20"].astype(bool)

        pd_delta = np.zeros(len(d), dtype=float)
        pd_delta += np.where(pd_stage == "crash_selloff", -8.0, 0.0)
        pd_delta += np.where(pd_stage == "failed_bounce_risk", -10.0, 0.0)
        pd_delta += np.where(
            (pd_stage == "weak_relief_bounce") & (ovh <= 2.5) & (bvol < 0.75),
            -6.0,
            np.where((pd_stage == "weak_relief_bounce") & (bvol >= 1.0) & (ovh > 2.5), 4.0, 0.0),
        )
        pd_delta += np.where(pd_stage == "drop_resistance", -3.0, 0.0)
        pd_delta += np.where(
            (pd_stage == "base_higher_low") & (bvol >= 1.0) & (ovh > 2.5),
            5.0,
            np.where((pd_stage == "base_higher_low") & (bvol < 0.75) & (ovh <= 2.5), -3.0, 0.0),
        )
        pd_delta += np.where(
            (pd_stage == "confirmed_recovery") & (bvol >= 1.0) & (ovh > 2.5) & btc_above,
            6.0,
            np.where((pd_stage == "confirmed_recovery") & (ovh <= 2.5) & (bvol < 0.75), -2.0, 0.0),
        )

        score_v2 = np.clip(score_raw, 0.0, 100.0)
        score_v3 = np.clip(score_raw + phase_delta, 0.0, 100.0)
        score_v4 = np.clip(score_raw + phase_delta + pd_delta, 0.0, 100.0)

        bad_postdrop = (
            (pd_stage == "crash_selloff")
            | (pd_stage == "failed_bounce_risk")
            | ((pd_stage == "weak_relief_bounce") & (ovh <= 2.5) & (bvol < 0.75))
        )

        fwd_24h = c.shift(-6) / c - 1.0
        fwd_72h = c.shift(-18) / c - 1.0

        sub = pd.DataFrame(
            {
                "date": d["date"],
                "pair": pair,
                "valid_4h": d["valid_4h"].astype(bool),
                "market_phase": ph,
                "post_drop_stage": pd_stage,
                "bad_postdrop": bad_postdrop,
                "score_v2": score_v2,
                "score_v3": score_v3,
                "score_v4": score_v4,
                "fwd_24h": fwd_24h,
                "fwd_72h": fwd_72h,
            }
        )
        frames.append(sub[sub["valid_4h"] & (sub["market_phase"] != "unknown")])

    all_df = pd.concat(frames, ignore_index=True)
    windows = {
        "dev": (DEV_START, DEV_END),
        "oos_2026": (OOS2026_START, OOS2026_END),
        "crash_6d": (CRASH_START, CRASH_END),
    }

    out: dict[str, Any] = {}
    for wname, (ws, we) in windows.items():
        wdf = all_df[(all_df["date"] >= ws) & (all_df["date"] <= we)].dropna(subset=["fwd_24h"])
        wcomp: dict[str, Any] = {"total_bars": int(len(wdf)), "versions": {}}
        for vcol in ("score_v2", "score_v3", "score_v4"):
            sc = wdf[vcol]
            q20 = float(sc.quantile(0.20))
            q80 = float(sc.quantile(0.80))
            top24 = wdf[sc >= q80]["fwd_24h"]
            bot24 = wdf[sc <= q20]["fwd_24h"]

            wdf72 = wdf.dropna(subset=["fwd_72h"])
            sc72 = wdf72[vcol]
            top72 = wdf72[sc72 >= q80]["fwd_72h"]
            bot72 = wdf72[sc72 <= q20]["fwd_72h"]

            ge52 = wdf[sc >= 52.0]
            ge52_72 = ge52["fwd_72h"].dropna()
            wcomp["versions"][vcol] = {
                "spearman_24h": _spearman(sc, wdf["fwd_24h"]),
                "spearman_72h": _spearman(sc72, wdf72["fwd_72h"]) if len(wdf72) >= 10 else None,
                "q5_mean_24h_pct": round(float(top24.mean() * 100.0), 3) if len(top24) else None,
                "q1_mean_24h_pct": round(float(bot24.mean() * 100.0), 3) if len(bot24) else None,
                "q5_minus_q1_24h_pct": round(float((top24.mean() - bot24.mean()) * 100.0), 3) if len(top24) and len(bot24) else None,
                "q5_minus_q1_72h_pct": round(float((top72.mean() - bot72.mean()) * 100.0), 3) if len(top72) and len(bot72) else None,
                "ge52_bars": int(len(ge52)),
                "ge52_mean_24h_pct": round(float(ge52["fwd_24h"].mean() * 100.0), 3) if len(ge52) else None,
                "ge52_mean_72h_pct": round(float(ge52_72.mean() * 100.0), 3) if len(ge52_72) else None,
                "ge52_bad_postdrop_share_pct": round(float(ge52["bad_postdrop"].mean() * 100.0), 2) if len(ge52) else None,
            }
        out[wname] = wcomp
    return out


def _is_v4_quality_veto(row: dict[str, Any]) -> bool:
    stage = str(row.get("post_drop_stage") or "normal")
    if stage == "failed_bounce_risk":
        return True
    if stage == "crash_selloff" and not bool(row.get("pd_absorption_flag")):
        return True
    if stage == "weak_relief_bounce":
        dist_ovh = float(row.get("pd_dist_to_overhead_pct") or 0.0)
        bvol = float(row.get("pd_bounce_vol_ratio") or 0.0)
        if dist_ovh <= 2.5 or bvol < 0.75:
            return True
    return False


def _v2_b0_filter(pair: str, row: dict[str, Any]) -> bool:
    return _b0_filter(pair, row) and not _is_v4_quality_veto(row)


def _is_recovery_transition_entry(row: dict[str, Any]) -> bool:
    return (
        str(row.get("post_drop_stage") or "normal") == "confirmed_recovery"
        and str(row.get("prev_post_drop_stage") or "normal") != "confirmed_recovery"
        and float(row.get("pd_bounce_vol_ratio") or 0.0) >= 1.0
        and float(row.get("pd_dist_to_overhead_pct") or 0.0) > 2.5
        and bool(row.get("btc_above_ema20"))
        and float(row.get("mkt_above_ema20_pct") or 0.0) >= 40.0
        and not bool(row.get("shock_any_24h"))
        and float(row.get("turnover_24h") or 0.0) >= 5_000_000.0
    )


def _simulate_v4_basket(
    dfs_v4: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
    *,
    mode: str,  # "b1_conf" | "v1_b1_veto" | "v3_b1_trans" | "v4_b0_trans"
    initial_wallet: float,
    stake_amount: float,
    max_open_trades: int,
    max_slots_per_sleeve: int,
    cost_mode: str,
) -> tuple[list[SimTrade], pd.Series, dict[str, Any]]:
    pair_list = list(dfs_v4.keys())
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

                if mode in ("b1_conf", "v1_b1_veto", "v3_b1_trans"):
                    sc, tag, anchor = compute_confluence_bar_score(row)
                    liq_ok = turnover_now >= (5_000_000.0 if tag == "donchian_4h" else 2_000_000.0)
                    s4_ok = (not shock) or (
                        tag != "donchian_4h"
                        and int(row.get("sweep_breadth") or 0) >= int(row.get("eff_breadth_req") or 99) + 1
                    )
                    veto = _is_v4_quality_veto(row) if mode == "v1_b1_veto" else False
                    if anchor and liq_ok and s4_ok and sc >= 4 and not veto:
                        candidates.append((sc, pair, row, tag))
                    elif mode == "v3_b1_trans" and _is_recovery_transition_entry(row):
                        if sleeve_counts.get("vol_recovery_transition", 0) < max_slots_per_sleeve:
                            candidates.append((1, pair, row, "vol_recovery_transition"))
                else:
                    # v4_b0_trans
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
                    elif _is_recovery_transition_entry(row):
                        if sleeve_counts.get("vol_recovery_transition", 0) < max_slots_per_sleeve:
                            candidates.append((1, pair, row, "vol_recovery_transition"))

            candidates.sort(
                key=lambda x: (-x[0], x[1])
                if mode in ("b1_conf", "v1_b1_veto", "v3_b1_trans")
                else (-x[0], pair_rank.get(x[1], 999))
            )
            for sc, pair, row, sleeve_tag in candidates:
                if len(open_pos) >= max_open_trades:
                    break
                if sleeve_tag == "vol_recovery_transition" and sleeve_counts.get(sleeve_tag, 0) >= max_slots_per_sleeve:
                    continue
                if mode == "v4_b0_trans" and sleeve_counts.get(sleeve_tag, 0) >= max_slots_per_sleeve:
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

                if sleeve_tag in ("donchian_4h", "vol_recovery_transition"):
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


def run_v4_portfolio_comparison(
    dfs_v4: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
) -> dict[str, Any]:
    """Часть 2: Сравнительный портфельный бэктест 6 вариантов + Buy-and-Hold."""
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
            benchmarks = _compute_buy_and_hold_benchmarks(dfs_v4, initial_wallet=w, cost_mode=cm)
            variants: dict[str, Any] = {}

            for vname, filt in (
                ("B0_baseline_tiered_softshock", _b0_filter),
                ("V2_b0_postdrop_quality_veto", _v2_b0_filter),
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
                    dfs_v4,
                    cfg,
                    entry_filter=filt,
                    pair_spreads=pair_spreads,
                    precomputed_bars=precomputed_bars,
                )
                variants[vname] = evaluate_all_windows(tr, eq, diag)

            for vname, mode_name in (
                ("B1_baseline_confluence_4", "b1_conf"),
                ("V1_b1_postdrop_quality_veto", "v1_b1_veto"),
                ("V3_b1_plus_vol_recovery_transition", "v3_b1_trans"),
                ("V4_b0_plus_vol_recovery_transition", "v4_b0_trans"),
            ):
                tr, eq, diag = _simulate_v4_basket(
                    dfs_v4,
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
