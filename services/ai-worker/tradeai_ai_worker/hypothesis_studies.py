"""Четыре исследовательских блока проверки гипотез TradeAI (Bybit Spot, dry-run/research).

Блок 1: Негативные новости (high+negative 6ч) и механика «падение -> поддержка -> отскок».
Блок 2: Порог ликвидности (`MIN_TURNOVER_USDT = 5M`) — эмпирика сканера, судьба AI BUY и 8 теорий.
Блок 3: Стресс-аудит ядра, Purged WF ML мета-фильтр, фильтры волатильности, капитал, Maker/Taker.
Блок 4: Fear & Greed Index («покупай в страхе, бойся в жадности») с блочным бутстрэпом и оверлеями.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from tradeai_ai_worker.hypothesis_core import (
    CRASH_END,
    CRASH_START,
    DEV_END,
    DEV_START,
    OOS2026_END,
    OOS2026_START,
    PAIRS_10,
    PAIRS_20,
    StrategyConfig,
    add_cross_sweep_breadth,
    compute_window_metrics,
    evaluate_all_windows,
    load_fear_and_greed_df,
    load_full_20pair_bundle,
    load_ohlcv_feather,
    prepare_simulation_bars,
    simulate_dual_regime,
)

LESS_LIQUID_MEDIAN_5M: frozenset[str] = frozenset({
    "TRX/USDT", "AVAX/USDT", "XLM/USDT", "DOT/USDT",
    "BCH/USDT", "ICP/USDT", "FIL/USDT", "OP/USDT",
})


def _parse_utc(raw: str | None) -> pd.Timestamp | None:
    if not raw:
        return None
    ts = pd.Timestamp(raw)
    return ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")


def _forward_trajectory(df_1h: pd.DataFrame, ts_utc: pd.Timestamp) -> dict[str, Any]:
    """Считает движение цены строго ПОСЛЕ момента `ts_utc` по закрытым 1h свечам."""
    # Первая 1h свеча, закрывшаяся не раньше `ts_utc`, имеет open_time >= ts_utc.ceil('1h') - 1h?
    # Строго без lookahead: опорная цена = закрытие последней завершённой к `ts_utc` 1h свечи (или open следующей).
    dates = df_1h["date"]
    next_idx = int(dates.searchsorted(ts_utc, side="left"))
    if next_idx <= 0 or next_idx + 24 >= len(df_1h):
        return {}
    anchor_px = float(df_1h.iloc[next_idx]["open"])
    if anchor_px <= 0:
        return {}
    res: dict[str, Any] = {"anchor_price": round(anchor_px, 6), "entry_bar_utc": str(df_1h.iloc[next_idx]["date"])}
    for h_bars, label in ((1, "h1"), (4, "h4"), (12, "h12"), (24, "h24")):
        close_end = float(df_1h.iloc[next_idx + h_bars - 1]["close"])
        hi = float(df_1h.iloc[next_idx : next_idx + h_bars]["high"].max())
        lo = float(df_1h.iloc[next_idx : next_idx + h_bars]["low"].min())
        res[f"{label}_ret_pct"] = round((close_end / anchor_px - 1.0) * 100.0, 2)
        res[f"{label}_mfe_pct"] = round((hi / anchor_px - 1.0) * 100.0, 2)
        res[f"{label}_mae_pct"] = round((lo / anchor_px - 1.0) * 100.0, 2)
    return res


def _load_1h_map(data_dir: Path, pairs: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for p in pairs:
        path = data_dir / f"{p.replace('/', '_')}-1h.feather"
        if path.is_file():
            out[p] = load_ohlcv_feather(data_dir, p, "1h")
    return out


# ============================================================================
# БЛОК 1. НЕГАТИВНЫЕ НОВОСТИ (6ч вето) И «ПАДЕНИЕ -> ПОДДЕРЖКА -> ОТСКОК»
# ============================================================================

def study_negative_news_and_shocks(
    dfs_4h: dict[str, pd.DataFrame],
    data_dir: Path,
    db_snapshot: dict[str, Any],
    *,
    precomputed_bars: Any | None = None,
) -> dict[str, Any]:
    if precomputed_bars is None:
        precomputed_bars = prepare_simulation_bars(dfs_4h)
    news_items = db_snapshot.get("news_items") or []
    obs_rows = db_snapshot.get("news_price_observations") or []
    h1_map = _load_1h_map(data_dir, ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT"))

    # 1A. Аудит реального архива новостей (01-06.12.2026)
    neg_records: list[dict[str, Any]] = []
    qwen_events_stats: dict[str, int] = {}
    false_high_neg_examples: list[dict[str, Any]] = []

    for item in news_items:
        if item.get("source") == "fear_and_greed":
            continue
        qwen_payload = item.get("qwen_payload") or {}
        decisions = qwen_payload.get("decisions") or []
        for d in decisions:
            ev = str(d.get("event") or "none")
            qwen_events_stats[f"{ev}:{d.get('action')}"] = qwen_events_stats.get(f"{ev}:{d.get('action')}", 0) + 1

        syms = item.get("related_symbols") or []
        if not isinstance(syms, list) or not syms:
            continue
        if item.get("sentiment") != "negative":
            continue
        pub_ts = _parse_utc(item.get("published_at"))
        cre_ts = _parse_utc(item.get("created_at"))
        rule_ts = _parse_utc(item.get("rule_assessed_at"))
        qwen_ts = _parse_utc(item.get("qwen_assessed_at"))
        verified = bool(item.get("publication_time_verified")) and pub_ts is not None
        avail_candidates = [t for t in (pub_ts, cre_ts, rule_ts) if t is not None]
        avail_ts = max(avail_candidates) if avail_candidates else None

        is_existential = any(
            d.get("action") == "block" and d.get("event") in {"hack", "delisting", "insolvency", "restriction"}
            for d in decisions
        )
        if item.get("impact") == "high" and not is_existential and len(false_high_neg_examples) < 5:
            false_high_neg_examples.append({
                "id": item.get("id"),
                "title": str(item.get("title") or "")[:110],
                "symbols": syms,
                "keywords_impact": item.get("impact"),
                "qwen_decisions": decisions,
            })

        traj: dict[str, Any] = {}
        primary_sym = next((s for s in syms if s in h1_map), None)
        if verified and avail_ts is not None and primary_sym is not None:
            traj = _forward_trajectory(h1_map[primary_sym], avail_ts)

        neg_records.append({
            "id": item.get("id"),
            "source": item.get("source"),
            "symbols": syms,
            "impact": item.get("impact"),
            "verified": verified,
            "avail_ts_utc": str(avail_ts) if avail_ts is not None else None,
            "qwen_existential_block": is_existential,
            "qwen_decisions": decisions,
            "title": str(item.get("title") or "")[:100],
            "traj": traj,
        })

    # Агрегация траекторий по уровню impact для верифицированных негативных новостей с доступной 1h историей
    traj_summary: dict[str, dict[str, Any]] = {}
    for imp_grp, filt in (
        ("all_negative", lambda r: True),
        ("high_negative", lambda r: r["impact"] == "high"),
        ("medium_or_high_negative", lambda r: r["impact"] in ("high", "medium")),
        ("low_negative", lambda r: r["impact"] == "low"),
    ):
        sub = [r for r in neg_records if r["verified"] and r["traj"] and filt(r)]
        row_sum: dict[str, Any] = {"n": len(sub)}
        for hor in ("h1", "h4", "h12", "h24"):
            vals = [r["traj"][f"{hor}_ret_pct"] for r in sub if f"{hor}_ret_pct" in r["traj"]]
            maes = [r["traj"][f"{hor}_mae_pct"] for r in sub if f"{hor}_mae_pct" in r["traj"]]
            mfes = [r["traj"][f"{hor}_mfe_pct"] for r in sub if f"{hor}_mfe_pct" in r["traj"]]
            if vals:
                row_sum[hor] = {
                    "mean_ret_pct": round(float(np.mean(vals)), 2),
                    "median_ret_pct": round(float(np.median(vals)), 2),
                    "win_rate_pct": round(float(np.mean([v > 0 for v in vals]) * 100.0), 1),
                    "mean_mae_pct": round(float(np.mean(maes)), 2),
                    "mean_mfe_pct": round(float(np.mean(mfes)), 2),
                }
        traj_summary[imp_grp] = row_sum

    # Симуляция N1 (покупка сразу после high/med negative на BTC 1h) и N2 (ждать падения >=1.5% и удержания поддержки на 1h)
    btc_1h = h1_map["BTC/USDT"].copy()
    btc_dates = btc_1h["date"].tolist()
    btc_news_events = [
        _parse_utc(r["avail_ts_utc"])
        for r in neg_records
        if r["verified"] and "BTC/USDT" in r["symbols"] and r["impact"] in ("high", "medium") and r["avail_ts_utc"]
    ]
    news_sim_01_06 = _simulate_news_support_policies_1h(btc_1h, [t for t in btc_news_events if t is not None])

    # Анализ наблюдений из самой БД (app.news_price_observations)
    db_obs_by_imp: dict[str, Any] = {}
    neg_ids_by_imp = {
        "high": {r["id"] for r in neg_records if r["impact"] == "high"},
        "medium": {r["id"] for r in neg_records if r["impact"] == "medium"},
        "low": {r["id"] for r in neg_records if r["impact"] == "low"},
    }
    for imp_key, ids in neg_ids_by_imp.items():
        db_obs_by_imp[imp_key] = {}
        for hor in (15, 60, 240, 1440):
            vals = [float(o["change_pct"]) for o in obs_rows if o["news_id"] in ids and o["horizon_minutes"] == hor and o["change_pct"] is not None]
            if vals:
                db_obs_by_imp[imp_key][f"{hor}m"] = {
                    "n": len(vals),
                    "mean_pct": round(float(np.mean(vals)), 2),
                    "median_pct": round(float(np.median(vals)), 2),
                    "pct_positive": round(float(np.mean([v > 0 for v in vals]) * 100.0), 1),
                }

    # 1B. Долгосрочный price-shock proxy (3.9 года, 20 пар 4h) — проверка механики «падение -> поддержка -> отскок»
    proxy_variants: dict[str, Any] = {}
    configs = {
        "P0_dual_regime_base": (StrategyConfig(cost_mode="stress"), None),
        "P1_cooldown_6h": (StrategyConfig(cost_mode="stress"), lambda _p, row: not bool(row.get("shock_cooldown_6h"))),
        "P1_cooldown_12h": (StrategyConfig(cost_mode="stress"), lambda _p, row: not bool(row.get("shock_cooldown_12h"))),
        "P1_cooldown_24h": (StrategyConfig(cost_mode="stress"), lambda _p, row: not bool(row.get("shock_cooldown_24h"))),
        "P2_buy_immediate_on_shock": (
            StrategyConfig(cost_mode="stress", enable_sweep=False, enable_donchian=False, enable_shock_support=False),
            None,
        ),
        "P3_shock_support_standalone": (
            StrategyConfig(cost_mode="stress", enable_sweep=False, enable_donchian=False, enable_shock_support=True, shock_max_slots=10),
            None,
        ),
        "P4_dual_plus_shock_support": (
            StrategyConfig(cost_mode="stress", enable_sweep=True, enable_donchian=True, enable_shock_support=True, shock_max_slots=10),
            None,
        ),
    }

    for name, (cfg, filt) in configs.items():
        if name == "P2_buy_immediate_on_shock":
            proxy_variants[name] = _simulate_immediate_price_shock_proxy(dfs_4h)
            continue
        tr_s, eq_s, diag_s = simulate_dual_regime(dfs_4h, cfg, entry_filter=filt, precomputed_bars=precomputed_bars)
        cfg_b = StrategyConfig(
            cost_mode="base", enable_sweep=cfg.enable_sweep, enable_donchian=cfg.enable_donchian,
            enable_shock_support=cfg.enable_shock_support, shock_max_slots=cfg.shock_max_slots,
        )
        tr_b, eq_b, diag_b = simulate_dual_regime(dfs_4h, cfg_b, entry_filter=filt, precomputed_bars=precomputed_bars)
        proxy_variants[name] = {
            "base": evaluate_all_windows(tr_b, eq_b, diag_b),
            "stress": evaluate_all_windows(tr_s, eq_s, diag_s),
        }

    return {
        "real_news_archive_01_06": {
            "total_negative_whitelist_links": len(neg_records),
            "verified_negative_count": sum(1 for r in neg_records if r["verified"]),
            "qwen_event_action_counts": qwen_events_stats,
            "false_high_negative_examples": false_high_neg_examples,
            "forward_1h_trajectories": traj_summary,
            "db_observations_by_impact": db_obs_by_imp,
            "policy_simulation_btc_1h_01_06": news_sim_01_06,
            "limitation": "Малая выборка (~5-6 дней одного медвежьего обвала 01-06.12.2026); непригодно для окончательного статистического вывода без накопления >=30-60 дней.",
        },
        "price_shock_proxy_3_9y": {
            "note": "СИНТЕТИЧЕСКИЙ ПРОКСИ ЦЕНОВОГО ШОКА (ret_1<=-4% или ret_3<=-7% при vol>=1.5x), не заменяет реальные заголовки новостей.",
            "variants": proxy_variants,
        },
    }


def _simulate_news_support_policies_1h(btc_1h: pd.DataFrame, event_times: list[pd.Timestamp]) -> dict[str, Any]:
    """Сравнивает N1 (вход сразу после high/med negative) и N2 (ждать удержания поддержки) на BTC 1h 01-06.12.2026."""
    df = btc_1h[btc_1h["date"] >= pd.Timestamp("2026-11-30 00:00:00+00:00")].reset_index(drop=True)
    if len(df) < 30 or not event_times:
        return {"events": len(event_times), "note": "Недостаточно свечей/событий"}

    results: dict[str, Any] = {}
    for policy in ("N1_buy_immediate", "N2_wait_support_hold"):
        for fee_mode, fee_s in (("base", 0.001), ("stress", 0.0025)):
            trades_ret: list[float] = []
            # Сопоставляем каждое уникальное 1h окно (не чаще 1 входа в 6ч для исключения дублей кластера новостей)
            last_entry_i = -999
            for ev_ts in sorted(event_times):
                start_i = int(df["date"].searchsorted(ev_ts, side="left"))
                if start_i <= 1 or start_i + 1 >= len(df) or start_i - last_entry_i < 6:
                    continue
                anchor_px = float(df.loc[start_i - 1, "close"])
                entry_idx: int | None = None
                if policy == "N1_buy_immediate":
                    entry_idx = start_i
                else:
                    # Ждём просадку минимум на 1.5% от цены в момент новости, затем бычью свечу, удерживающую минимум
                    post_low = float(df.loc[start_i - 1, "low"])
                    for k in range(start_i, min(len(df) - 1, start_i + 12)):
                        cur_lo = float(df.loc[k, "low"])
                        cur_o = float(df.loc[k, "open"])
                        cur_c = float(df.loc[k, "close"])
                        prev_h = float(df.loc[k - 1, "high"])
                        drop_ok = (post_low / anchor_px - 1.0) <= -0.015 or (cur_lo / anchor_px - 1.0) <= -0.015
                        if drop_ok and cur_lo >= post_low * 0.99 and cur_c > cur_o and cur_c > prev_h:
                            entry_idx = k + 1
                            break
                        post_low = min(post_low, cur_lo)
                if entry_idx is None or entry_idx >= len(df):
                    continue
                last_entry_i = entry_idx
                entry_px = float(df.loc[entry_idx, "open"])
                sl_px = entry_px * 0.975  # -2.5%
                tp_px = entry_px * 1.050  # +5.0%
                exit_px = float(df.loc[min(len(df) - 1, entry_idx + 23), "close"])
                for j in range(entry_idx, min(len(df), entry_idx + 24)):
                    if float(df.loc[j, "open"]) <= sl_px:
                        exit_px = float(df.loc[j, "open"])
                        break
                    if float(df.loc[j, "low"]) <= sl_px:
                        exit_px = sl_px
                        break
                    if float(df.loc[j, "high"]) >= tp_px:
                        exit_px = tp_px
                        break
                net_r = (exit_px * (1.0 - fee_s)) / (entry_px * (1.0 + fee_s)) - 1.0
                trades_ret.append(net_r)

            comp_ret = (float(np.prod([1.0 + r for r in trades_ret])) - 1.0) * 100.0 if trades_ret else 0.0
            results[f"{policy}_{fee_mode}"] = {
                "trades": len(trades_ret),
                "win_rate_pct": round(float(np.mean([r > 0 for r in trades_ret]) * 100.0), 1) if trades_ret else 0.0,
                "sum_ret_pct": round(sum(trades_ret) * 100.0, 2),
                "comp_ret_pct": round(comp_ret, 2),
            }
    return results


def _simulate_immediate_price_shock_proxy(dfs_4h: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Временно подменяет shock_support_sig на price_shock, не мутируя исходные DataFrame."""
    temp_dfs = {}
    for p, df in dfs_4h.items():
        d = df.copy()
        d["shock_support_sig"] = d["price_shock"].astype(int)
        temp_dfs[p] = d
    out = {}
    for cm in ("base", "stress"):
        cfg = StrategyConfig(cost_mode=cm, enable_sweep=False, enable_donchian=False, enable_shock_support=True, shock_max_slots=10)
        tr, eq, diag = simulate_dual_regime(temp_dfs, cfg)
        out[cm] = evaluate_all_windows(tr, eq, diag)
    return out


# ============================================================================
# БЛОК 2. ПОРОГ ЛИКВИДНОСТИ (MIN_TURNOVER_USDT = 5M)
# ============================================================================

def study_liquidity_theories(
    dfs_4h: dict[str, pd.DataFrame],
    data_dir: Path,
    db_snapshot: dict[str, Any],
    *,
    precomputed_bars: Any | None = None,
) -> dict[str, Any]:
    if precomputed_bars is None:
        precomputed_bars = prepare_simulation_bars(dfs_4h)
    raw_scan = db_snapshot.get("scanner_raw_for_corr") or []
    scan_df = pd.DataFrame(raw_scan)
    spearman_res = {"rho": None, "p_value": None, "n": int(len(scan_df))}
    if not scan_df.empty:
        vols = pd.to_numeric(scan_df["volume_24h_usdt"], errors="coerce")
        sprs = pd.to_numeric(scan_df["spread_pct"], errors="coerce")
        mask = np.isfinite(vols) & np.isfinite(sprs) & (vols > 0) & (sprs >= 0)
        rho, pval = stats.spearmanr(np.log10(vols[mask]), sprs[mask])
        spearman_res = {"rho": round(float(rho), 4), "p_value": float(pval), "n": int(mask.sum())}

    pair_spreads = {
        r["symbol"]: float(r["med_spread_pct"])
        for r in (db_snapshot.get("scanner_summary_by_pair") or [])
        if r.get("med_spread_pct") is not None
    }

    # Судьба всех 13 BUY-разборов из app.ai_analyses
    h1_map = _load_1h_map(data_dir, PAIRS_20)
    ai_buy_outcomes: list[dict[str, Any]] = []
    for a in db_snapshot.get("ai_analyses") or []:
        if a.get("action") != "BUY":
            continue
        sym = str(a.get("symbol") or "")
        created_ts = _parse_utc(a.get("created_at"))
        vol24 = a.get("snap_vol_24h")
        spr = a.get("snap_spread_pct")
        passed_risk = bool(a.get("risk_check_passed"))
        liq_ok = (vol24 is not None and float(vol24) >= 5_000_000.0 and spr is not None and float(spr) <= 0.35)
        outcome: dict[str, Any] = {
            "id": a.get("id"),
            "symbol": sym,
            "created_at_utc": str(created_ts),
            "confidence": a.get("confidence"),
            "risk_check_passed": passed_risk,
            "risk_notes": a.get("risk_check_notes"),
            "snap_vol_24h_usdt": round(float(vol24), 0) if vol24 is not None else None,
            "snap_spread_pct": spr,
            "passed_5m_liq_gate": liq_ok,
            "entry_price": a.get("entry_price"),
            "sl": a.get("stop_loss"),
            "tp": a.get("take_profit"),
        }
        src_df = h1_map.get(sym)
        src_tf = "1h"
        if src_df is None and sym in dfs_4h:
            src_df = dfs_4h[sym]
            src_tf = "4h"
        if created_ts is not None and src_df is not None:
            idx = int(src_df["date"].searchsorted(created_ts, side="left"))
            if 0 < idx < len(src_df):
                epx = float(src_df.iloc[idx]["open"])
                sl_px = float(a["stop_loss"]) if a.get("stop_loss") else epx * 0.96
                tp_px = float(a["take_profit"]) if a.get("take_profit") else epx * 1.08
                max_bars = 96 if src_tf == "1h" else 24
                res_lbl = "open"
                res_ret = 0.0
                for j in range(idx, min(len(src_df), idx + max_bars)):
                    lo_j = float(src_df.iloc[j]["low"])
                    hi_j = float(src_df.iloc[j]["high"])
                    if lo_j <= sl_px:
                        res_lbl = "SL_hit"
                        res_ret = (sl_px * 0.999) / (epx * 1.001) - 1.0
                        break
                    if hi_j >= tp_px:
                        res_lbl = "TP_hit"
                        res_ret = (tp_px * 0.999) / (epx * 1.001) - 1.0
                        break
                if res_lbl == "open":
                    last_c = float(src_df.iloc[min(len(src_df) - 1, idx + max_bars - 1)]["close"])
                    res_ret = (last_c * 0.999) / (epx * 1.001) - 1.0
                outcome["horizon_sim_96h"] = {
                    "timeframe": src_tf,
                    "market_open_px": round(epx, 6),
                    "outcome": res_lbl,
                    "net_ret_base_pct": round(res_ret * 100.0, 2),
                }
        ai_buy_outcomes.append(outcome)

    # 8 теорий порога ликвидности на 3.9-летней истории
    liq_filters = {
        "L0_no_filter": lambda _p, r: True,
        "L1_fixed_5M": lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 5_000_000.0,
        "L2_fixed_2M": lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 2_000_000.0,
        "L3_fixed_1M": lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 1_000_000.0,
        "L4_fixed_500k": lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 500_000.0,
        "L5_stake_2k_100k": lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 100_000.0,
        "L5_stake_5k_250k": lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 250_000.0,
        "L6_spread_first_008_plus_500k": lambda p, r: (
            float(r.get("turnover_24h") or 0.0) >= 500_000.0 and pair_spreads.get(p, 0.05) <= 0.08
        ),
        "L6_spread_first_010_plus_500k": lambda p, r: (
            float(r.get("turnover_24h") or 0.0) >= 500_000.0 and pair_spreads.get(p, 0.05) <= 0.10
        ),
        "L7_rel_activity_05x_plus_500k": lambda _p, r: (
            float(r.get("turnover_24h") or 0.0) >= 500_000.0 and float(r.get("rel_turnover_20d") or 1.0) >= 0.50
        ),
        "L8_8_low_liq_pairs_only": lambda p, r: p in LESS_LIQUID_MEDIAN_5M,
    }

    theories_res: dict[str, Any] = {}
    for t_name, filt in liq_filters.items():
        by_cost: dict[str, Any] = {}
        for cm in ("base", "empirical_spread", "stress"):
            cfg = StrategyConfig(cost_mode=cm)
            tr, eq, diag = simulate_dual_regime(
                dfs_4h, cfg, entry_filter=filt, pair_spreads=pair_spreads, precomputed_bars=precomputed_bars,
            )
            by_cost[cm] = evaluate_all_windows(tr, eq, diag)
        theories_res[t_name] = by_cost

    # Абляция влияния исключения <5M из расчёта sweep_breadth (а не только из входа)
    dfs_br = {p: d.copy() for p, d in dfs_4h.items()}
    for d in dfs_br.values():
        d["_elig_5m"] = d["turnover_24h"].fillna(0.0) >= 5_000_000.0
    add_cross_sweep_breadth(dfs_br, eligible_col="_elig_5m", out_col="sweep_breadth_5m")
    tr_br, eq_br, diag_br = simulate_dual_regime(
        dfs_br,
        StrategyConfig(cost_mode="stress"),
        entry_filter=lambda _p, r: float(r.get("turnover_24h") or 0.0) >= 5_000_000.0,
        breadth_col="sweep_breadth_5m",
        pair_spreads=pair_spreads,
    )
    theories_res["L1_fixed_5M_excl_from_breadth"] = {"stress": evaluate_all_windows(tr_br, eq_br, diag_br)}

    return {
        "scanner_spearman_logvol_vs_spread": spearman_res,
        "scanner_buckets": db_snapshot.get("scanner_buckets") or [],
        "scanner_pairs": db_snapshot.get("scanner_summary_by_pair") or [],
        "ai_buy_analyses_outcomes": ai_buy_outcomes,
        "backtest_theories": theories_res,
    }


# ============================================================================
# БЛОК 3. ЯДРО TRADEAI, ML МЕТА-ФИЛЬТР, ВОЛАТИЛЬНОСТЬ, КАПИТАЛ, MAKER/TAKER
# ============================================================================

def study_core_ml_vol_capital(
    dfs_4h: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    *,
    precomputed_bars: Any | None = None,
) -> dict[str, Any]:
    if precomputed_bars is None:
        precomputed_bars = prepare_simulation_bars(dfs_4h)
    # 3A. Эталоны и декомпозиция ядра TradeAI
    benchmarks: dict[str, Any] = {}
    btc_close = dfs_4h["BTC/USDT"].set_index("date")["close"].resample("1D").last().ffill()
    b20_close = pd.concat(
        [dfs_4h[p].set_index("date")["close"].resample("1D").last().ffill().rename(p) for p in PAIRS_20],
        axis=1,
    ).ffill()

    def _bh(s: pd.Series, st: pd.Timestamp, en: pd.Timestamp, fee_side: float) -> dict[str, Any]:
        sub = s[(s.index >= st) & (s.index <= en)]
        ret = (sub.iloc[-1] * (1.0 - fee_side)) / (sub.iloc[0] * (1.0 + fee_side)) - 1.0
        dd = abs(float(((sub / sub.cummax()) - 1.0).min() * 100.0))
        dr = sub.pct_change().dropna()
        sh = float((dr.mean() / dr.std()) * math.sqrt(365.0)) if len(dr) > 1 and dr.std() > 0 else 0.0
        return {"ret_pct": round(float(ret * 100.0), 2), "max_dd_pct": round(dd, 2), "sharpe": round(sh, 2)}

    for label, s_ts, e_ts in (("dev", DEV_START, DEV_END), ("oos_2026", OOS2026_START, OOS2026_END), ("crash_6d", CRASH_START, CRASH_END)):
        b20_sub = b20_close[(b20_close.index >= s_ts) & (b20_close.index <= e_ts)]
        b20_idx = (b20_sub / b20_sub.iloc[0]).mean(axis=1)
        benchmarks[label] = {
            "Cash": {"ret_pct": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0},
            "BTC_BH_base": _bh(btc_close, s_ts, e_ts, 0.001),
            "BTC_BH_stress": _bh(btc_close, s_ts, e_ts, 0.0025),
            "Basket20_BH_base": _bh(b20_idx, s_ts, e_ts, 0.001),
            "Basket20_BH_stress": _bh(b20_idx, s_ts, e_ts, 0.0025),
        }

    core_runs: dict[str, Any] = {}
    for variant, kw in (
        ("DualRegime_full", dict(enable_sweep=True, enable_donchian=True)),
        ("Sweep_only_sleeve", dict(enable_sweep=True, enable_donchian=False)),
        ("Donchian_only_sleeve", dict(enable_sweep=False, enable_donchian=True)),
    ):
        core_runs[variant] = {}
        for cm in ("base", "empirical_spread", "stress"):
            tr, eq, diag = simulate_dual_regime(dfs_4h, StrategyConfig(cost_mode=cm, **kw), pair_spreads=pair_spreads, precomputed_bars=precomputed_bars)
            core_runs[variant][cm] = evaluate_all_windows(tr, eq, diag)

    # 3B. Purged Walk-Forward ML мета-фильтр поверх всех кандидатов sweep_4h
    ml_results = _run_ml_meta_filter_study(dfs_4h, pair_spreads, precomputed_bars=precomputed_bars)

    # 3C-1. Фильтры волатильности (ATR% и ADX14) на DualRegimeBasketStrategy (stress + base)
    vol_filters = {
        "V1_atr_le_4pct": lambda _p, r: float(r.get("atr_pct") or 0.0) <= 0.04,
        "V2_atr_le_5pct": lambda _p, r: float(r.get("atr_pct") or 0.0) <= 0.05,
        "V3_atr_le_6pct": lambda _p, r: float(r.get("atr_pct") or 0.0) <= 0.06,
        "V4_adx_le_45": lambda _p, r: float(r.get("adx14") or 0.0) <= 45.0,
        "V5_sweep_only_atr_le_5pct": lambda _p, r: r.get("_sleeve") != "sweep_4h" or float(r.get("atr_pct") or 0.0) <= 0.05,
    }
    vol_results: dict[str, Any] = {}
    for v_name, filt in vol_filters.items():
        vol_results[v_name] = {}
        for cm in ("base", "stress"):
            tr, eq, diag = simulate_dual_regime(dfs_4h, StrategyConfig(cost_mode=cm), entry_filter=filt, pair_spreads=pair_spreads, precomputed_bars=precomputed_bars)
            vol_results[v_name][cm] = evaluate_all_windows(tr, eq, diag)

    # 3C-2. Масштабирование капитала и реинвестирование (с точными правилами Bybit minOrderAmt = 5 USDT)
    capital_configs = {
        "Cap_100_fixed_5x20": StrategyConfig(initial_wallet=100.0, stake_amount=20.0, max_open_trades=5, sweep_max_slots=3, donchian_max_slots=2, cost_mode="stress"),
        "Cap_100_prop_20pct_stop_guard": StrategyConfig(initial_wallet=100.0, stake_amount=20.0, proportional_pct=0.20, max_order_quote=150.0, max_open_trades=5, sweep_max_slots=3, donchian_max_slots=2, require_executable_stop=True, cost_mode="stress"),
        "Cap_200_fixed_10x20": StrategyConfig(initial_wallet=200.0, stake_amount=20.0, max_open_trades=10, sweep_max_slots=5, donchian_max_slots=5, cost_mode="stress"),
        "Cap_200_prop_10pct_stop_guard": StrategyConfig(initial_wallet=200.0, stake_amount=20.0, proportional_pct=0.10, max_order_quote=150.0, max_open_trades=10, sweep_max_slots=5, donchian_max_slots=5, require_executable_stop=True, cost_mode="stress"),
        "Cap_500_fixed_20x25": StrategyConfig(initial_wallet=500.0, stake_amount=25.0, max_open_trades=20, sweep_max_slots=10, donchian_max_slots=10, cost_mode="stress"),
        "Cap_500_prop_5pct": StrategyConfig(initial_wallet=500.0, stake_amount=25.0, proportional_pct=0.05, max_order_quote=150.0, max_open_trades=20, sweep_max_slots=10, donchian_max_slots=10, cost_mode="stress"),
        "Cap_1000_fixed_20x50": StrategyConfig(initial_wallet=1000.0, stake_amount=50.0, max_open_trades=20, sweep_max_slots=10, donchian_max_slots=10, cost_mode="stress"),
        "Cap_1000_prop_5pct_cap150": StrategyConfig(initial_wallet=1000.0, stake_amount=50.0, proportional_pct=0.05, max_order_quote=150.0, max_open_trades=20, sweep_max_slots=10, donchian_max_slots=10, cost_mode="stress"),
    }
    capital_results: dict[str, Any] = {}
    for c_name, cfg in capital_configs.items():
        tr, eq, diag = simulate_dual_regime(dfs_4h, cfg, pair_spreads=pair_spreads, precomputed_bars=precomputed_bars)
        capital_results[c_name] = evaluate_all_windows(tr, eq, diag)

    # 3C-3. Чувствительность Maker vs Taker и частичного неисполнения лимитных ордеров TP
    execution_sensitivity: dict[str, Any] = {}
    for label, cost_side, tp_prob in (
        ("fee_0.05pct_maker_blend", 0.0005, 1.0),
        ("fee_0.10pct_bybit_base", 0.0010, 1.0),
        ("fee_0.175pct_mid", 0.00175, 1.0),
        ("fee_0.25pct_stress", 0.0025, 1.0),
        ("base_tp_fill_85pct", 0.0010, 0.85),
        ("stress_tp_fill_85pct", 0.0025, 0.85),
        ("stress_tp_fill_70pct", 0.0025, 0.70),
    ):
        cfg = StrategyConfig(cost_mode="custom", fee_per_side=cost_side, slip_per_side=0.0, tp_fill_prob=tp_prob)
        tr, eq, diag = simulate_dual_regime(dfs_4h, cfg, pair_spreads=pair_spreads, precomputed_bars=precomputed_bars)
        execution_sensitivity[label] = evaluate_all_windows(tr, eq, diag)

    return {
        "benchmarks": benchmarks,
        "core_runs": core_runs,
        "ml_meta_filter": ml_results,
        "volatility_filters": vol_results,
        "capital_scaling": capital_results,
        "execution_sensitivity": execution_sensitivity,
    }


def _run_ml_meta_filter_study(
    dfs_4h: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    *,
    precomputed_bars: Any | None = None,
) -> dict[str, Any]:
    """Строгий Purged Walk-Forward ML мета-фильтр поверх сигналов `sweep_4h` (no_fng vs with_fng)."""
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    # Генерируем неограниченное число слотов для обучающей выборки кандидатов sweep_4h
    raw_trades, _, _ = simulate_dual_regime(
        dfs_4h,
        StrategyConfig(initial_wallet=10_000.0, stake_amount=50.0, max_open_trades=100, sweep_max_slots=100, cost_mode="stress", enable_donchian=False),
        pair_spreads=pair_spreads,
        compute_equity_curve=False,
        precomputed_bars=precomputed_bars,
    )
    if len(raw_trades) < 120:
        return {"error": f"Мало сделок sweep_4h для ML ({len(raw_trades)})"}

    rows = []
    for t in raw_trades:
        r = dict(t.features)
        r["pair"] = t.pair
        r["signal_time"] = t.signal_time
        r["exit_time"] = t.exit_time
        r["y"] = 1 if t.net_pnl > 0 else 0
        r["net_ret"] = t.net_ret
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("signal_time").reset_index(drop=True)

    base_feats = [
        "atr_pct", "rsi14", "vol_ratio", "bb_z", "lower_wick_ratio", "dist_ema50_pct",
        "ret_1", "ret_3", "ret_12", "adx14", "btc_1d_bull_200", "btc_1d_dist200",
        "sweep_breadth", "log_turnover_24h", "rel_turnover_20d",
    ]
    fng_feats = base_feats + ["fng_value", "fng_ma7", "fng_delta_7d"]

    # Квартальные фолды начиная с 2024-01-01 (первые 6 месяцев 2023 H2 — стартовый train)
    fold_bounds = pd.date_range("2024-01-01", "2027-01-01", freq="QS", tz="UTC")
    purge_td = pd.Timedelta(hours=120)
    embargo_td = pd.Timedelta(hours=24)

    def make_model(name: str):
        if name == "LogReg":
            return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=42))
        if name == "LightGBM":
            return LGBMClassifier(
                n_estimators=70, max_depth=3, num_leaves=7, learning_rate=0.05,
                min_child_samples=20, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
            )
        return XGBClassifier(
            n_estimators=70, max_depth=3, learning_rate=0.05, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42, verbosity=0,
        )

    out: dict[str, Any] = {"raw_sweep_candidates": len(df), "models": {}}
    for feat_set_name, feat_cols in (("no_fng", base_feats), ("with_fng", fng_feats)):
        for m_name in ("LogReg", "LightGBM", "XGBoost"):
            oof_probs: dict[tuple[str, pd.Timestamp], tuple[float, float]] = {}
            oof_rows: list[dict[str, Any]] = []
            max_train_exit_violations = 0

            for k in range(len(fold_bounds) - 1):
                f_start, f_end = fold_bounds[k], fold_bounds[k + 1]
                test_df = df[(df["signal_time"] >= f_start) & (df["signal_time"] < f_end)]
                if test_df.empty:
                    continue
                cutoff = f_start - purge_td - embargo_td
                train_df = df[df["exit_time"] <= cutoff]
                if len(train_df) < 60 or train_df["y"].nunique() < 2:
                    continue
                if bool((train_df["exit_time"] > cutoff).any()):
                    max_train_exit_violations += 1

                # Вложенный подбор порога на последних 30% train строго с purge
                val_cut_idx = int(len(train_df) * 0.7)
                in_val = train_df.iloc[val_cut_idx:]
                in_tr_cutoff = in_val["signal_time"].min() - purge_td - embargo_td
                in_tr = train_df[train_df["exit_time"] <= in_tr_cutoff]
                chosen_thr = 0.50
                if len(in_tr) >= 40 and len(in_val) >= 15 and in_tr["y"].nunique() == 2:
                    vm = make_model(m_name)
                    vm.fit(in_tr[feat_cols].fillna(0.0), in_tr["y"])
                    vp = vm.predict_proba(in_val[feat_cols].fillna(0.0))[:, 1]
                    best_score = -1e9
                    for thr in (0.45, 0.50, 0.55, 0.60):
                        sel = vp >= thr
                        if int(sel.sum()) >= 8:
                            sc = float(in_val.loc[sel, "net_ret"].mean() * math.sqrt(float(sel.sum())))
                            if sc > best_score:
                                best_score = sc
                                chosen_thr = thr

                clf = make_model(m_name)
                clf.fit(train_df[feat_cols].fillna(0.0), train_df["y"])
                preds = clf.predict_proba(test_df[feat_cols].fillna(0.0))[:, 1]
                base_rate = float(train_df["y"].mean())
                for (_, row_t), p_hat in zip(test_df.iterrows(), preds):
                    oof_probs[(str(row_t["pair"]), row_t["signal_time"])] = (float(p_hat), float(chosen_thr))
                    oof_rows.append({
                        "signal_time": row_t["signal_time"],
                        "y": int(row_t["y"]),
                        "p_hat": float(p_hat),
                        "p_const": base_rate,
                        "thr": chosen_thr,
                        "selected_nested": float(p_hat) >= chosen_thr,
                    })

            if not oof_rows:
                continue
            oof_df = pd.DataFrame(oof_rows)
            prob_metrics: dict[str, Any] = {"leakage_violations": max_train_exit_violations}
            for split_name, mask in (
                ("dev_2024_2025", (oof_df["signal_time"] >= pd.Timestamp("2024-01-01 00:00:00+00:00")) & (oof_df["signal_time"] <= DEV_END)),
                ("oos_2026", (oof_df["signal_time"] >= OOS2026_START) & (oof_df["signal_time"] <= CRASH_END)),
            ):
                sub = oof_df[mask]
                if len(sub) >= 10 and sub["y"].nunique() == 2:
                    prob_metrics[split_name] = {
                        "n": int(len(sub)),
                        "pos_rate": round(float(sub["y"].mean()), 3),
                        "roc_auc": round(float(roc_auc_score(sub["y"], sub["p_hat"])), 4),
                        "brier": round(float(brier_score_loss(sub["y"], sub["p_hat"])), 4),
                        "brier_const": round(float(brier_score_loss(sub["y"], sub["p_const"])), 4),
                        "log_loss": round(float(log_loss(sub["y"], np.clip(sub["p_hat"], 1e-4, 1 - 1e-4))), 4),
                        "log_loss_const": round(float(log_loss(sub["y"], np.clip(sub["p_const"], 1e-4, 1 - 1e-4))), 4),
                    }

            # Торговый тест в DualRegimeBasketStrategy (фильтр применяется начиная с 2024-01-01)
            raw_prob_map = {k: v[0] for k, v in oof_probs.items()}
            # Сдвигаем вероятность так, чтобы >= 0.50 соответствовало p_hat >= chosen_thr каждого фолда
            nested_score_map = {k: (v[0] - v[1] + 0.50) for k, v in oof_probs.items()}
            fold_thrs = sorted({round(v[1], 2) for v in oof_probs.values()})

            trade_eval: dict[str, Any] = {"nested_thresholds_used": fold_thrs}
            for thr_label, p_map, thr_val in (
                ("nested_thr", nested_score_map, 0.50),
                ("thr_0.50", raw_prob_map, 0.50),
                ("thr_0.55", raw_prob_map, 0.55),
            ):
                tr_s, eq_s, diag_s = simulate_dual_regime(
                    dfs_4h,
                    StrategyConfig(cost_mode="stress"),
                    start_ts=pd.Timestamp("2024-01-01 00:00:00+00:00"),
                    ml_probs=p_map,
                    ml_threshold=thr_val,
                    pair_spreads=pair_spreads,
                    precomputed_bars=precomputed_bars,
                )
                trade_eval[thr_label] = {
                    "dev_2024_2025": compute_window_metrics(tr_s, eq_s, pd.Timestamp("2024-01-01 00:00:00+00:00"), DEV_END),
                    "oos_2026": compute_window_metrics(tr_s, eq_s, OOS2026_START, OOS2026_END),
                    "crash_6d": compute_window_metrics(tr_s, eq_s, CRASH_START, CRASH_END),
                    "diag": diag_s,
                }
            # Эталон без ML на том же окне 2024-2026
            out["models"][f"{m_name}_{feat_set_name}"] = {
                "prob_metrics": prob_metrics,
                "trading_stress": trade_eval,
            }

    tr_no_ml, eq_no_ml, diag_no_ml = simulate_dual_regime(
        dfs_4h,
        StrategyConfig(cost_mode="stress"),
        start_ts=pd.Timestamp("2024-01-01 00:00:00+00:00"),
        pair_spreads=pair_spreads,
        precomputed_bars=precomputed_bars,
    )
    out["baseline_no_ml_2024_2026_stress"] = {
        "dev_2024_2025": compute_window_metrics(tr_no_ml, eq_no_ml, pd.Timestamp("2024-01-01 00:00:00+00:00"), DEV_END),
        "oos_2026": compute_window_metrics(tr_no_ml, eq_no_ml, OOS2026_START, OOS2026_END),
        "crash_6d": compute_window_metrics(tr_no_ml, eq_no_ml, CRASH_START, CRASH_END),
        "diag": diag_no_ml,
    }
    return out


# ============================================================================
# БЛОК 4. FEAR & GREED («ПОКУПАЙ В СТРАХЕ, БОЙСЯ В ЖАДНОСТИ»)
# ============================================================================

def _block_bootstrap_diff_mean(
    a: np.ndarray,
    b: np.ndarray,
    *,
    block_len: int = 14,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Двухвыборочный блочный бутстрэп разницы средних (учитывает автокорреляцию перекрывающихся горизонтов)."""
    if len(a) < 5 or len(b) < 5:
        return {"diff": None, "ci_low": None, "ci_high": None, "p_two_sided": None}
    rng = np.random.default_rng(seed)
    obs = float(np.mean(a) - np.mean(b))

    def _boot_means(arr: np.ndarray) -> np.ndarray:
        n = len(arr)
        n_blocks = max(1, math.ceil(n / block_len))
        starts = np.arange(0, max(1, n - block_len + 1))
        means = np.empty(n_boot, dtype=float)
        for j in range(n_boot):
            idx_blocks = rng.choice(starts, size=n_blocks, replace=True)
            sample = np.concatenate([arr[s : s + block_len] for s in idx_blocks])[:n]
            means[j] = float(np.mean(sample))
        return means

    diffs = _boot_means(a) - _boot_means(b)
    ci_l, ci_h = np.percentile(diffs, [2.5, 97.5])
    centered = diffs - float(np.mean(diffs))
    p_val = float(np.mean(np.abs(centered) >= abs(obs)))
    return {
        "obs_diff_pct": round(obs, 2),
        "ci95_low_pct": round(float(ci_l), 2),
        "ci95_high_pct": round(float(ci_h), 2),
        "p_value_two_sided": round(p_val, 4),
    }


def _build_daily_asset_and_fng(data_dir: Path, fng_path: Path, *, avail_col: str = "avail_date_1d") -> pd.DataFrame:
    fng = load_fear_and_greed_df(fng_path)
    btc_1d = load_ohlcv_feather(data_dir, "BTC/USDT", "1d")[["date", "open", "close"]].rename(
        columns={"open": "btc_open", "close": "btc_close"}
    )
    b20_frames = [
        load_ohlcv_feather(data_dir, p, "1d")[["date", "close"]].set_index("date")["close"].rename(p)
        for p in PAIRS_20
    ]
    b20 = pd.concat(b20_frames, axis=1).sort_index().ffill()
    b20_ret = b20.pct_change().fillna(0.0).mean(axis=1)
    b20_idx = (1.0 + b20_ret).cumprod() * 100.0
    btc_1d["b20_close"] = btc_1d["date"].map(b20_idx)
    btc_1d["btc_ema9"] = btc_1d["btc_close"].ewm(span=9, adjust=False).mean()
    btc_1d["b20_ema9"] = btc_1d["b20_close"].ewm(span=9, adjust=False).mean()

    # Свеча дня D (00:00..23:59) закрывается в D+1 00:00 UTC -> решение по закрытой свече D принимается в D+1 00:00
    btc_1d["decision_ts"] = pd.to_datetime(btc_1d["date"] + pd.Timedelta(days=1), utc=True).dt.as_unit("ns")
    fng[avail_col] = pd.to_datetime(fng[avail_col], utc=True).dt.as_unit("ns")
    merged = pd.merge_asof(
        btc_1d.sort_values("decision_ts"),
        fng[[avail_col, "fng_value", "fng_ma3", "fng_ma7", "fng_delta_1d", "fng_delta_3d", "fng_delta_7d"]].sort_values(avail_col),
        left_on="decision_ts",
        right_on=avail_col,
        direction="backward",
        tolerance=pd.Timedelta(days=3),
    )
    for hor in (1, 3, 7, 14, 30):
        merged[f"btc_fwd_{hor}d"] = (merged["btc_close"].shift(-hor) / merged["btc_close"] - 1.0) * 100.0
        merged[f"b20_fwd_{hor}d"] = (merged["b20_close"].shift(-hor) / merged["b20_close"] - 1.0) * 100.0
    return merged


def _simulate_daily_fng_strategy(
    daily_df: pd.DataFrame,
    *,
    asset_col: str,
    ema_col: str,
    mode: str,
    buy_thr: float = 20.0,
    sell_thr: float = 75.0,
    stop_pct: float | None = None,
    fee_side: float = 0.0025,
    start_ts: pd.Timestamp = DEV_START,
    end_ts: pd.Timestamp = CRASH_END,
) -> dict[str, Any]:
    sub = daily_df[(daily_df["decision_ts"] >= start_ts) & (daily_df["decision_ts"] <= end_ts)].reset_index(drop=True)
    if len(sub) < 10:
        return {}
    cash = 1000.0
    qty = 0.0
    entry_px = 0.0
    trades = 0
    wins = 0
    eq_rows: list[tuple[pd.Timestamp, float]] = []
    in_pos_days = 0

    for i in range(len(sub) - 1):
        row = sub.iloc[i]
        cur_px = float(row[asset_col])
        fng = float(row["fng_value"]) if pd.notna(row["fng_value"]) else 50.0
        d3 = float(row["fng_delta_3d"]) if pd.notna(row["fng_delta_3d"]) else 0.0
        ema9 = float(row[ema_col])
        ts = row["decision_ts"]

        if qty > 0:
            in_pos_days += 1
            hit_stop = stop_pct is not None and (cur_px / entry_px - 1.0) <= stop_pct
            should_exit = False
            if mode in ("FG1_blind_contrarian", "FG2_fear_stabilization"):
                should_exit = hit_stop or fng >= sell_thr
            elif mode == "FG3_greed_risk_off":
                should_exit = fng >= sell_thr

            if should_exit:
                proceeds = qty * cur_px * (1.0 - fee_side)
                if proceeds > entry_px * qty * (1.0 + fee_side):
                    wins += 1
                cash += proceeds
                qty = 0.0
                trades += 1
        else:
            should_enter = False
            if mode == "FG1_blind_contrarian":
                should_enter = fng <= buy_thr
            elif mode == "FG2_fear_stabilization":
                should_enter = fng <= buy_thr and (d3 > 0 or cur_px > ema9)
            elif mode == "FG3_greed_risk_off":
                should_enter = fng < buy_thr  # Возврат в актив когда жадность спала ниже buy_thr
            if should_enter and cash > 10.0:
                qty = (cash / (1.0 + fee_side)) / cur_px
                entry_px = cur_px
                cash = 0.0

        eq_rows.append((ts, cash + qty * cur_px * (1.0 - fee_side)))

    eq_s = pd.Series({t: v for t, v in eq_rows}).sort_index()
    out = {}
    for w_name, ws, we in (("dev", DEV_START, DEV_END), ("oos_2026", OOS2026_START, OOS2026_END), ("crash_6d", CRASH_START, CRASH_END)):
        w_eq = eq_s[(eq_s.index >= ws) & (eq_s.index <= we)]
        if len(w_eq) < 2:
            continue
        ret = (w_eq.iloc[-1] / w_eq.iloc[0] - 1.0) * 100.0
        dd = abs(float(((w_eq / w_eq.cummax()) - 1.0).min() * 100.0))
        dr = w_eq.pct_change().dropna()
        sh = float((dr.mean() / dr.std()) * math.sqrt(365.0)) if len(dr) > 1 and dr.std() > 0 else 0.0
        out[w_name] = {"ret_pct": round(float(ret), 2), "max_dd_pct": round(dd, 2), "sharpe": round(sh, 2)}
    out["closed_trades"] = trades
    out["win_rate_pct"] = round((wins / trades * 100.0), 1) if trades else 0.0
    out["time_in_market_pct"] = round((in_pos_days / max(1, len(sub) - 1)) * 100.0, 1)
    return out


def study_fear_and_greed(
    dfs_4h: dict[str, pd.DataFrame],
    data_dir: Path,
    fng_path: Path,
    pair_spreads: dict[str, float],
    *,
    precomputed_bars: Any | None = None,
) -> dict[str, Any]:
    if precomputed_bars is None:
        precomputed_bars = prepare_simulation_bars(dfs_4h)
    daily_df = _build_daily_asset_and_fng(data_dir, fng_path, avail_col="avail_date_1d")

    # 4A. Условные форвардные доходности по бакетам F&G
    buckets = (
        ("00_20_ExtremeFear", 0, 20),
        ("21_40_Fear", 21, 40),
        ("41_59_Neutral", 41, 59),
        ("60_74_Greed", 60, 74),
        ("75_100_ExtremeGreed", 75, 100),
    )
    cond_stats: dict[str, Any] = {}
    bootstrap_tests: dict[str, Any] = {}
    for w_name, ws, we in (("dev", DEV_START, DEV_END), ("oos_2026", OOS2026_START, OOS2026_END)):
        sub = daily_df[(daily_df["decision_ts"] >= ws) & (daily_df["decision_ts"] <= we)]
        cond_stats[w_name] = {}
        for b_name, lo_v, hi_v in buckets:
            b_df = sub[(sub["fng_value"] >= lo_v) & (sub["fng_value"] <= hi_v)]
            b_stat: dict[str, Any] = {"days": int(len(b_df))}
            for hor in (1, 7, 14, 30):
                for asset in ("btc", "b20"):
                    vals = b_df[f"{asset}_fwd_{hor}d"].dropna().to_numpy(dtype=float)
                    if len(vals) > 0:
                        b_stat[f"{asset}_{hor}d"] = {
                            "n": int(len(vals)),
                            "mean_pct": round(float(np.mean(vals)), 2),
                            "median_pct": round(float(np.median(vals)), 2),
                            "p10_pct": round(float(np.percentile(vals, 10)), 2),
                            "win_rate_pct": round(float(np.mean(vals > 0) * 100.0), 1),
                        }
            cond_stats[w_name][b_name] = b_stat

        # Падающий страх vs стабилизирующийся страх (на 7d/14d)
        falling_fear = sub[(sub["fng_value"] <= 25) & (sub["fng_delta_3d"] < 0)]
        rising_fear = sub[(sub["fng_value"] <= 25) & (sub["fng_delta_3d"] > 0)]
        cond_stats[w_name]["fear_falling_vs_stabilizing_7d"] = {
            "falling_n": int(len(falling_fear)),
            "falling_btc_7d_mean": round(float(falling_fear["btc_fwd_7d"].mean()), 2) if len(falling_fear) else None,
            "falling_b20_7d_mean": round(float(falling_fear["b20_fwd_7d"].mean()), 2) if len(falling_fear) else None,
            "stabilizing_n": int(len(rising_fear)),
            "stabilizing_btc_7d_mean": round(float(rising_fear["btc_fwd_7d"].mean()), 2) if len(rising_fear) else None,
            "stabilizing_b20_7d_mean": round(float(rising_fear["b20_fwd_7d"].mean()), 2) if len(rising_fear) else None,
        }

        ef = sub[sub["fng_value"] <= 20]["btc_fwd_14d"].dropna().to_numpy(dtype=float)
        eg = sub[sub["fng_value"] >= 75]["btc_fwd_14d"].dropna().to_numpy(dtype=float)
        bootstrap_tests[w_name] = {
            "btc_14d_extreme_fear_minus_greed": _block_bootstrap_diff_mean(ef, eg, block_len=14, n_boot=1000),
            "b20_14d_extreme_fear_minus_greed": _block_bootstrap_diff_mean(
                sub[sub["fng_value"] <= 20]["b20_fwd_14d"].dropna().to_numpy(dtype=float),
                sub[sub["fng_value"] >= 75]["b20_fwd_14d"].dropna().to_numpy(dtype=float),
                block_len=14,
                n_boot=1000,
            ),
        }

    # 4B. Самостоятельные стратегии F&G
    standalone: dict[str, Any] = {}
    for s_name, kw in (
        ("FG1_blind_contrarian_20_75_stop10", dict(mode="FG1_blind_contrarian", buy_thr=20, sell_thr=75, stop_pct=-0.10)),
        ("FG1_blind_contrarian_25_70_nostop", dict(mode="FG1_blind_contrarian", buy_thr=25, sell_thr=70, stop_pct=None)),
        ("FG2_fear_stabilization_25_70_stop8", dict(mode="FG2_fear_stabilization", buy_thr=25, sell_thr=70, stop_pct=-0.08)),
        ("FG3_greed_risk_off_75_reenter55", dict(mode="FG3_greed_risk_off", buy_thr=55, sell_thr=75)),
        ("FG3_greed_risk_off_80_reenter60", dict(mode="FG3_greed_risk_off", buy_thr=60, sell_thr=80)),
    ):
        standalone[s_name] = {}
        for asset, a_col, e_col in (("BTC", "btc_close", "btc_ema9"), ("Basket20", "b20_close", "b20_ema9")):
            for cm, f_side in (("base", 0.001), ("stress", 0.0025)):
                standalone[s_name][f"{asset}_{cm}"] = _simulate_daily_fng_strategy(
                    daily_df, asset_col=a_col, ema_col=e_col, fee_side=f_side, **kw,
                )

    # 4C. Наложение F&G на DualRegimeBasketStrategy
    overlays_spec = {
        "FG_O1_block_all_greed_ge75": (lambda _p, r: float(r.get("fng_value") or 50.0) < 75.0, None),
        "FG_O1b_block_all_greed_ge80": (lambda _p, r: float(r.get("fng_value") or 50.0) < 80.0, None),
        "FG_O2_block_sweep_greed_ge75": (
            lambda _p, r: r.get("_sleeve") != "sweep_4h" or float(r.get("fng_value") or 50.0) < 75.0, None,
        ),
        "FG_O3_sweep_only_fear_le35": (
            lambda _p, r: r.get("_sleeve") != "sweep_4h" or float(r.get("fng_value") or 50.0) <= 35.0, None,
        ),
        "FG_O3b_sweep_only_fear_le25": (
            lambda _p, r: r.get("_sleeve") != "sweep_4h" or float(r.get("fng_value") or 50.0) <= 25.0, None,
        ),
        "FG_O4_sizing_fear125_greed05": (
            None,
            lambda _p, r: 1.25 if float(r.get("fng_value") or 50.0) <= 30.0 else (0.50 if float(r.get("fng_value") or 50.0) >= 75.0 else 1.0),
        ),
        "FG_O5_block_falling_extreme_fear": (
            lambda _p, r: not (float(r.get("fng_value") or 50.0) <= 15.0 and float(r.get("fng_value") or 50.0) < float(r.get("fng_ma3") or 50.0)),
            None,
        ),
    }
    overlays_res: dict[str, Any] = {}
    for o_name, (ef, mf) in overlays_spec.items():
        overlays_res[o_name] = {}
        for cm in ("base", "stress"):
            tr, eq, diag = simulate_dual_regime(
                dfs_4h, StrategyConfig(cost_mode=cm), entry_filter=ef, stake_multiplier_fn=mf, pair_spreads=pair_spreads,
                precomputed_bars=precomputed_bars,
            )
            overlays_res[o_name][cm] = evaluate_all_windows(tr, eq, diag)

    # Проверка чувствительности выравнивания F&G: lag = 1h (оперативное время сбора в БД) против строгого lag = 1d
    dfs_1h_lag, _ = load_full_20pair_bundle(data_dir, fng_path, fng_avail_col="avail_date_1h")
    lag_1h_sensitivity: dict[str, Any] = {}
    for o_name in ("FG_O1_block_all_greed_ge75", "FG_O3_sweep_only_fear_le35"):
        ef, _ = overlays_spec[o_name]
        tr, eq, diag = simulate_dual_regime(
            dfs_1h_lag, StrategyConfig(cost_mode="stress"), entry_filter=ef, pair_spreads=pair_spreads,
        )
        lag_1h_sensitivity[o_name] = evaluate_all_windows(tr, eq, diag)

    return {
        "conditional_forward_returns": cond_stats,
        "block_bootstrap_14d": bootstrap_tests,
        "standalone_strategies": standalone,
        "dual_regime_overlays": overlays_res,
        "lag_1h_sensitivity_stress": lag_1h_sensitivity,
    }
