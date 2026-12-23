"""Полный исследовательский конвейер micro-spot v2 (10 USDT, Bybit Spot, dry-run/research).

Запуск из контейнера `ai-worker`:
  docker compose exec -T ai-worker python /scripts/micro_spot_research_v2.py --save-db
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from tradeai_ai_worker.experiments import record_experiment
from tradeai_ai_worker.micro_spot_news_study import (
    export_news_snapshot,
    load_point_in_time_news,
    run_point_in_time_news_study,
)
from tradeai_ai_worker.micro_spot_simulator import (
    BYBIT_SPOT_RULES_2026_12_06,
    DEFAULT_STRATEGIES,
    SimConfig,
    StrategySpec,
    compute_signals,
    run_purged_walk_forward,
    simulate_buy_and_hold,
    simulate_strategy,
    validate_ohlcv_clean,
    verify_signal_causality,
)

V1_AUDIT_START = pd.Timestamp("2025-01-01 00:00:00+00:00")
V1_AUDIT_END = pd.Timestamp("2026-11-30 00:00:00+00:00")
WF_1H_START = pd.Timestamp("2023-07-01 00:00:00+00:00")
HOLDOUT_START = pd.Timestamp("2026-11-30 00:00:00+00:00")
HOLDOUT_END = pd.Timestamp("2026-12-06 00:00:00+00:00")

PAIRS_1H = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT")
PAIRS_15M = ("BTC/USDT", "ETH/USDT", "SOL/USDT")
SIZINGS = ("fixed_5", "prop_50", "fixed_8", "prop_80", "prop_80_stop_guarded")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_prepared(path: Path, *, tf_min: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_df = pd.read_feather(path)
    meta = validate_ohlcv_clean(raw_df, timeframe_minutes=tf_min)
    meta["sha256"] = _file_sha256(path)
    meta["path"] = str(path)
    sig_df = compute_signals(raw_df)
    return sig_df, meta


def _safe_slice_for_holdout(sig_df: pd.DataFrame) -> pd.DataFrame:
    return sig_df


def _run_block_a_audit(v1_path: Path, v1_results_path: Path) -> dict[str, Any]:
    """Блок A: точная сверка v1 vs v2 на исходном файле BTC_USDT-1h.feather."""
    df_v1, meta_v1 = _load_prepared(v1_path, tf_min=60)
    rules = BYBIT_SPOT_RULES_2026_12_06["BTC/USDT"]
    v1_json = json.loads(v1_results_path.read_text(encoding="utf-8")) if v1_results_path.is_file() else {"runs": {}}

    audit_specs = [
        s for s in DEFAULT_STRATEGIES
        if s.name in ("H1a_momentum_fixed", "H2a_pullback_fixed", "H3a_rebound_c2c_fixed", "B1_baseline_ema9_21")
    ]
    v1_name_map = {
        "H1a_momentum_fixed": "momentum",
        "H2a_pullback_fixed": "pullback",
        "H3a_rebound_c2c_fixed": "rebound",
    }

    comparisons: list[dict[str, Any]] = []
    for slip in (0.0005, 0.0015):
        for spec in audit_specs:
            for sizing_v2, sizing_v1 in (("fixed_5", "fixed"), ("prop_50", "proportional")):
                v1_key = f"{v1_name_map.get(spec.name, spec.name)}_{sizing_v1}_{slip}"
                v1_entry = v1_json.get("runs", {}).get(v1_key)

                # Шаг 1 абляции: исправления без консолидации dust (поведение кошелька как в v1)
                iso_res = simulate_strategy(
                    df_v1,
                    rules=rules,
                    spec=spec,
                    cfg=SimConfig(initial_usdt=10.0, sizing=sizing_v2, fee_rate=0.001, slip_rate=slip, consolidate_dust=False, timeframe_minutes=60),
                    start_ts=V1_AUDIT_START,
                    end_ts=V1_AUDIT_END,
                )
                # Шаг 2: реальный единый спотовый баланс (консолидация dust)
                cons_res = simulate_strategy(
                    df_v1,
                    rules=rules,
                    spec=spec,
                    cfg=SimConfig(initial_usdt=10.0, sizing=sizing_v2, fee_rate=0.001, slip_rate=slip, consolidate_dust=True, timeframe_minutes=60),
                    start_ts=V1_AUDIT_START,
                    end_ts=V1_AUDIT_END,
                )
                # Шаг 3: пред-входная блокировка неисполнимого стопа
                guard_res = simulate_strategy(
                    df_v1,
                    rules=rules,
                    spec=spec,
                    cfg=SimConfig(initial_usdt=10.0, sizing=sizing_v2, fee_rate=0.001, slip_rate=slip, consolidate_dust=True, require_executable_stop=True, timeframe_minutes=60),
                    start_ts=V1_AUDIT_START,
                    end_ts=V1_AUDIT_END,
                )
                comparisons.append(
                    {
                        "strategy": spec.name,
                        "sizing": sizing_v2,
                        "slip_rate": slip,
                        "v1_reported": {
                            "return_pct": round(v1_entry["return_pct"], 4),
                            "max_drawdown_pct": round(v1_entry["max_drawdown_pct"], 4),
                            "closed_trades": v1_entry["closed_trades"],
                            "win_rate_pct": round(v1_entry["win_rate_pct"], 2) if v1_entry["win_rate_pct"] is not None else None,
                            "blocked_minimum_events": v1_entry["blocked_minimum_events"],
                            "dust_btc": v1_entry["dust_btc"],
                            "open_position_btc": v1_entry["open_position_btc"],
                            "windows_positive": sum(1 for w in v1_entry["windows"] if w["return_pct"] > 0),
                            "windows_total": len(v1_entry["windows"]),
                        } if v1_entry else None,
                        "v2_ablation_isolated_dust": {
                            "return_mark_pct": iso_res["return_mark_pct"],
                            "return_liquidation_pct": iso_res["return_liquidation_pct"],
                            "max_dd_close_pct": iso_res["max_drawdown_close_pct"],
                            "max_dd_low_pct": iso_res["max_drawdown_intrabar_low_pct"],
                            "closed_trades": iso_res["closed_trades"],
                            "win_rate_pct": iso_res["win_rate_pct"],
                            "active_windows": f"{iso_res['active_windows_positive']}/{iso_res['active_windows_total']}",
                            "dust_base": iso_res["dust_base"],
                            "blocked_exit_min_order": iso_res["blocked_exit_min_order"],
                        },
                        "v2_consolidated_dust": {
                            "return_mark_pct": cons_res["return_mark_pct"],
                            "return_liquidation_pct": cons_res["return_liquidation_pct"],
                            "max_dd_close_pct": cons_res["max_drawdown_close_pct"],
                            "max_dd_low_pct": cons_res["max_drawdown_intrabar_low_pct"],
                            "closed_trades": cons_res["closed_trades"],
                            "win_rate_pct": cons_res["win_rate_pct"],
                            "active_windows": f"{cons_res['active_windows_positive']}/{cons_res['active_windows_total']}",
                            "dust_base": cons_res["dust_base"],
                            "blocked_exit_min_order": cons_res["blocked_exit_min_order"],
                        },
                        "v2_stop_guarded": {
                            "return_liquidation_pct": guard_res["return_liquidation_pct"],
                            "closed_trades": guard_res["closed_trades"],
                            "blocked_entry_unexecutable_stop": guard_res["blocked_entry_unexecutable_stop"],
                        },
                    }
                )

        bh_v1 = v1_json.get("runs", {}).get(f"buy_hold_{slip}")
        bh_v2 = simulate_buy_and_hold(
            df_v1,
            rules=rules,
            cfg=SimConfig(initial_usdt=10.0, fee_rate=0.001, slip_rate=slip, timeframe_minutes=60),
            start_ts=V1_AUDIT_START,
            end_ts=V1_AUDIT_END,
        )
        comparisons.append(
            {
                "strategy": "buy_and_hold",
                "sizing": "full_10",
                "slip_rate": slip,
                "v1_reported": {
                    "return_pct": round(bh_v1["return_pct"], 4),
                    "max_drawdown_pct": round(bh_v1["max_drawdown_pct"], 4),
                } if bh_v1 else None,
                "v2_consolidated_dust": {
                    "return_mark_pct": bh_v2["return_mark_pct"],
                    "return_liquidation_pct": bh_v2["return_liquidation_pct"],
                    "max_dd_close_pct": bh_v2["max_drawdown_close_pct"],
                    "max_dd_low_pct": bh_v2["max_drawdown_intrabar_low_pct"],
                    "fee_usdt": bh_v2["fee_usdt"],
                },
            }
        )

    return {"source_dataset": meta_v1, "period_utc": [V1_AUDIT_START.isoformat(), V1_AUDIT_END.isoformat()], "comparisons": comparisons}


def _load_v2_datasets(data_dir: Path) -> tuple[dict[tuple[str, str], pd.DataFrame], dict[str, Any]]:
    datasets: dict[tuple[str, str], pd.DataFrame] = {}
    metas: dict[str, Any] = {}
    causality_checks: dict[str, bool] = {}
    sig_cols = sorted({s.signal_col for s in DEFAULT_STRATEGIES})

    for tf, tf_min, pairs in (("1h", 60, PAIRS_1H), ("15m", 15, PAIRS_15M)):
        for pair in pairs:
            slug = pair.replace("/", "_")
            fp = data_dir / f"{slug}-{tf}.feather"
            sig_df, meta = _load_prepared(fp, tf_min=tf_min)
            # Гарантируем проверку причинности на реальных данных
            n = len(sig_df)
            sample_idx = [max(120, n // 4), n // 2, (3 * n) // 4, n - 5]
            causality_checks[f"{pair}_{tf}"] = verify_signal_causality(
                sig_df[["date", "open", "high", "low", "close", "volume"]].copy(),
                sig_cols,
                sample_idx,
            )
            datasets[(pair, tf)] = sig_df
            metas[f"{pair}_{tf}"] = meta
    return datasets, {"files": metas, "causality_checks_passed": causality_checks}


def _run_block_b_matrix(datasets: dict[tuple[str, str], pd.DataFrame]) -> dict[str, Any]:
    """Блок B: матрица гипотез, сайзинга и эталонов на периоде до 2026-11-30."""
    matrix_runs: list[dict[str, Any]] = []
    benchmarks: list[dict[str, Any]] = []

    for (pair, tf), sig_df in datasets.items():
        tf_min = 15 if tf == "15m" else 60
        rules = BYBIT_SPOT_RULES_2026_12_06[pair]
        first_ts = pd.Timestamp(sig_df["date"].iloc[0])
        if first_ts + pd.Timedelta(minutes=int(120 * tf_min)) <= V1_AUDIT_START:
            eval_start = V1_AUDIT_START
        else:
            eval_start = first_ts + pd.Timedelta(minutes=int(120 * tf_min))
        eval_end = V1_AUDIT_END
        print(f"  [Matrix] {pair} {tf}...", flush=True)

        for slip in (0.0005, 0.0015):
            bh = simulate_buy_and_hold(
                sig_df,
                rules=rules,
                cfg=SimConfig(initial_usdt=10.0, fee_rate=0.001, slip_rate=slip, timeframe_minutes=tf_min),
                start_ts=eval_start,
                end_ts=eval_end,
            )
            bh["timeframe"] = tf
            bh["eval_start_utc"] = eval_start.isoformat()
            bh["eval_end_utc"] = eval_end.isoformat()
            benchmarks.append(bh)

            for sizing in SIZINGS:
                for spec in DEFAULT_STRATEGIES:
                    res = simulate_strategy(
                        sig_df,
                        rules=rules,
                        spec=spec,
                        cfg=SimConfig(initial_usdt=10.0, sizing=sizing, fee_rate=0.001, slip_rate=slip, consolidate_dust=True, timeframe_minutes=tf_min),
                        start_ts=eval_start,
                        end_ts=eval_end,
                    )
                    res["timeframe"] = tf
                    res["eval_start_utc"] = eval_start.isoformat()
                    res["eval_end_utc"] = eval_end.isoformat()
                    # Удаляем детальные 14-дневные списки окон из общей матрицы, чтобы JSON оставался компактным и быстрым
                    res.pop("windows", None)
                    matrix_runs.append(res)

    base_runs = [r for r in matrix_runs if r["slip_rate"] == 0.0005]
    stress_map = {
        (r["pair"], r["timeframe"], r["strategy"], r["sizing"]): r
        for r in matrix_runs if r["slip_rate"] == 0.0015
    }
    for r in base_runs:
        st = stress_map.get((r["pair"], r["timeframe"], r["strategy"], r["sizing"]))
        r["stress_return_liquidation_pct"] = st["return_liquidation_pct"] if st else None

    # Сортировка по ликвидационной доходности (без отбора на будущее — чисто для отчётности и анализа множественного тестирования)
    ranked = sorted(
        [r for r in base_runs if r["closed_trades"] >= 10],
        key=lambda x: (x["return_liquidation_pct"], -x["max_drawdown_intrabar_low_pct"]),
        reverse=True,
    )

    # Чувствительность: limit_strict TP и проектные риск-лимиты (3% daily / 10% DD) на топ-3 и BTC эталонных кандидатах
    sensitivity_runs: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    probe_targets: list[tuple[str, str, str, str]] = []
    for r in ranked[:5]:
        probe_targets.append((r["pair"], r["timeframe"], r["strategy"], r["sizing"]))
    for extra in (
        ("BTC/USDT", "1h", "H6_micro_sweep_atr", "fixed_8"),
        ("BTC/USDT", "1h", "H6_micro_sweep_atr", "prop_80_stop_guarded"),
        ("BTC/USDT", "1h", "H3a_rebound_c2c_fixed", "fixed_8"),
    ):
        probe_targets.append(extra)

    spec_by_name = {s.name: s for s in DEFAULT_STRATEGIES}
    for pair, tf, sname, sizing in probe_targets:
        key = (pair, tf, sname, sizing)
        if key in seen_keys or (pair, tf) not in datasets:
            continue
        seen_keys.add(key)
        tf_min = 15 if tf == "15m" else 60
        sig_df = datasets[(pair, tf)]
        first_ts = pd.Timestamp(sig_df["date"].iloc[0])
        eval_start = V1_AUDIT_START if first_ts + pd.Timedelta(minutes=int(120 * tf_min)) <= V1_AUDIT_START else first_ts + pd.Timedelta(minutes=int(120 * tf_min))
        rules = BYBIT_SPOT_RULES_2026_12_06[pair]
        spec = spec_by_name[sname]
        for label, extra_kw in (
            ("market_no_risk_limit", {"tp_mode": "market", "max_daily_loss_pct": None, "max_drawdown_pct": None}),
            ("limit_strict_tp", {"tp_mode": "limit_strict", "max_daily_loss_pct": None, "max_drawdown_pct": None}),
            ("risk_limits_3d_10dd", {"tp_mode": "market", "max_daily_loss_pct": 3.0, "max_drawdown_pct": 10.0}),
        ):
            res = simulate_strategy(
                sig_df,
                rules=rules,
                spec=spec,
                cfg=SimConfig(initial_usdt=10.0, sizing=sizing, fee_rate=0.001, slip_rate=0.0005, timeframe_minutes=tf_min, **extra_kw),
                start_ts=eval_start,
                end_ts=V1_AUDIT_END,
            )
            res["timeframe"] = tf
            res["variant_label"] = label
            res.pop("windows", None)
            sensitivity_runs.append(res)

    positive_base_count = sum(1 for r in base_runs if r["return_liquidation_pct"] > 0 and r["closed_trades"] >= 10)
    positive_stress_count = sum(1 for r in base_runs if r["return_liquidation_pct"] > 0 and (r["stress_return_liquidation_pct"] or -999) > 0 and r["closed_trades"] >= 10)

    return {
        "n_trials_base": len(base_runs),
        "positive_trials_base_ge10trades": positive_base_count,
        "positive_trials_both_base_and_stress_ge10trades": positive_stress_count,
        "benchmarks": [{k: v for k, v in b.items() if k != "windows"} for b in benchmarks],
        "top_15_by_return": ranked[:15],
        "bottom_10_by_return": ranked[-10:] if len(ranked) >= 10 else [],
        "all_base_runs": base_runs,
        "sensitivity_runs": sensitivity_runs,
    }


def _run_block_c_walkforward(datasets: dict[tuple[str, str], pd.DataFrame]) -> dict[str, Any]:
    """Блок C: строгий хронологический Purged Walk-Forward с вложенным отбором."""
    wf_results: list[dict[str, Any]] = []
    candidates = tuple(s for s in DEFAULT_STRATEGIES if s.family != "baseline")

    for (pair, tf), sig_df in datasets.items():
        tf_min = 15 if tf == "15m" else 60
        rules = BYBIT_SPOT_RULES_2026_12_06[pair]
        first_ts = pd.Timestamp(sig_df["date"].iloc[0])

        if tf == "1h":
            wf_start = WF_1H_START
            train_bars, test_bars, step_bars, purge_bars, embargo_bars = 180 * 24, 30 * 24, 30 * 24, 24, 12
        else:
            # 15m: начинаем после 15 дней прогрева от первой доступной 15m свечи
            wf_start = max(first_ts + pd.Timedelta(days=15), pd.Timestamp("2023-07-01 00:00:00+00:00"))
            train_bars, test_bars, step_bars, purge_bars, embargo_bars = 90 * 96, 14 * 96, 14 * 96, 48, 16

        # Проверяем, хватает ли свечей хотя бы на 2 фолда
        avail = int(((sig_df["date"] >= wf_start) & (sig_df["date"] < V1_AUDIT_END)).sum())
        if avail < train_bars + purge_bars + test_bars:
            continue

        for sizing in ("fixed_8", "prop_80", "prop_80_stop_guarded"):
            for slip in (0.0005, 0.0015):
                print(f"  [WF] {pair} {tf} {sizing} slip={slip}...", flush=True)
                wf = run_purged_walk_forward(
                    sig_df,
                    rules=rules,
                    candidates=candidates,
                    cfg=SimConfig(initial_usdt=10.0, sizing=sizing, fee_rate=0.001, slip_rate=slip, timeframe_minutes=tf_min),
                    start_ts=wf_start,
                    end_ts=V1_AUDIT_END,
                    train_bars=train_bars,
                    test_bars=test_bars,
                    step_bars=step_bars,
                    purge_bars=purge_bars,
                    embargo_bars=embargo_bars,
                    min_train_trades=5,
                )
                wf["timeframe"] = tf
                wf["wf_start_utc"] = wf_start.isoformat()
                wf["wf_end_utc"] = V1_AUDIT_END.isoformat()
                wf_results.append(wf)

    # Агрегированная сводка по каждому кандидату и вложенному отбору на 1h и 15m
    nested_summary = [
        {
            "pair": w["pair"],
            "timeframe": w["timeframe"],
            "sizing": w["sizing"],
            "slip_rate": w["slip_rate"],
            "folds_count": w["folds_count"],
            **{k: v for k, v in w["nested_selection_oos"].items() if k != "folds"},
        }
        for w in wf_results
    ]
    fixed_best_summary: list[dict[str, Any]] = []
    for w in wf_results:
        if w["slip_rate"] != 0.0005:
            continue
        for sname, sdata in w["fixed_oos"].items():
            if sdata["total_closed_trades"] >= 20 and sdata["oos_compounded_return_pct"] > 0:
                fixed_best_summary.append(
                    {
                        "pair": w["pair"],
                        "timeframe": w["timeframe"],
                        "sizing": w["sizing"],
                        "strategy": sname,
                        "folds_count": sdata["folds_count"],
                        "active_folds": sdata["active_folds"],
                        "positive_active_folds": sdata["positive_active_folds"],
                        "total_closed_trades": sdata["total_closed_trades"],
                        "oos_compounded_return_pct": sdata["oos_compounded_return_pct"],
                        "worst_fold_dd_pct": sdata["worst_fold_dd_pct"],
                    }
                )
    fixed_best_summary.sort(key=lambda x: x["oos_compounded_return_pct"], reverse=True)
    return {
        "nested_summary": nested_summary,
        "positive_fixed_oos_ge20trades": fixed_best_summary,
        "detailed_runs": wf_results,
    }


def _run_block_d_holdout(datasets: dict[tuple[str, str], pd.DataFrame], focus_items: list[tuple[str, str, str]]) -> dict[str, Any]:
    """Блок D: однократный пост-выборочный тест на свежем периоде 2026-11-30..2026-12-06."""
    spec_map = {s.name: s for s in DEFAULT_STRATEGIES}
    runs: list[dict[str, Any]] = []
    bhs: list[dict[str, Any]] = []

    for (pair, tf), sig_df in datasets.items():
        tf_min = 15 if tf == "15m" else 60
        rules = BYBIT_SPOT_RULES_2026_12_06[pair]
        for slip in (0.0005, 0.0015):
            bh = simulate_buy_and_hold(
                sig_df,
                rules=rules,
                cfg=SimConfig(initial_usdt=10.0, fee_rate=0.001, slip_rate=slip, timeframe_minutes=tf_min),
                start_ts=HOLDOUT_START,
                end_ts=HOLDOUT_END,
            )
            bh["timeframe"] = tf
            bh.pop("windows", None)
            bhs.append(bh)

    # Запускаем базовый baseline + все стратегии на fixed_8 и prop_80_stop_guarded однократно
    for (pair, tf), sig_df in datasets.items():
        tf_min = 15 if tf == "15m" else 60
        rules = BYBIT_SPOT_RULES_2026_12_06[pair]
        for sname in sorted({*[x[2] for x in focus_items], "B1_baseline_ema9_21", "H6_micro_sweep_atr", "H4a_bb_rsi_mr_fixed", "H3a_rebound_c2c_fixed", "H1a_momentum_fixed"}):
            spec = spec_map[sname]
            for sizing in ("fixed_8", "prop_80_stop_guarded"):
                for slip in (0.0005, 0.0015):
                    res = simulate_strategy(
                        sig_df,
                        rules=rules,
                        spec=spec,
                        cfg=SimConfig(initial_usdt=10.0, sizing=sizing, fee_rate=0.001, slip_rate=slip, timeframe_minutes=tf_min),
                        start_ts=HOLDOUT_START,
                        end_ts=HOLDOUT_END,
                        include_trades=True,
                    )
                    res["timeframe"] = tf
                    res.pop("windows", None)
                    runs.append(res)

    return {
        "status": "needs_more_data",
        "reason": "Доступный абсолютно новый период составляет 6 дней (2026-11-30..2026-12-06 UTC); требуется >= 30 дней для статистически значимого holdout.",
        "period_utc": [HOLDOUT_START.isoformat(), HOLDOUT_END.isoformat()],
        "benchmarks": bhs,
        "runs": runs,
    }


def _persist_experiments(engine: Any, results: dict[str, Any]) -> list[int]:
    """Записывает карточки всех ключевых и отрицательных экспериментов в app.experiments."""
    saved_ids: list[int] = []
    b_res = results["block_b_matrix"]
    c_res = results["block_c_walkforward"]
    d_res = results["block_d_holdout"]
    e_res = results["block_e_news"]

    # 1. Аудит v1 -> v2 на BTC/USDT 1h (по одному итоговому эксперименту на стратегию/сайзинг при базовом slip=0.0005)
    for row in results["block_a_audit"]["comparisons"]:
        if row["slip_rate"] != 0.0005 or row["strategy"] == "buy_and_hold":
            continue
        slug = f"{row['strategy']}-{row['sizing']}".lower().replace("_", "-")
        eid = record_experiment(
            engine,
            run_id=f"micro-v2-20261206-audit-{slug}",
            name="10 USDT micro-spot v2: аудит v1 vs v2",
            stage="stage2_baseline",
            hypothesis="Сверка исправленного симулятора v2 (единый баланс dust, Decimal, честные wins/окна/гэпы) с v1 на BTC/USDT 1h.",
            strategy_name=row["strategy"],
            model_name=None,
            pair="BTC/USDT",
            timeframe="1h",
            status="rejected" if row["v2_consolidated_dust"]["return_liquidation_pct"] <= 0 else "needs_more_data",
            config_snapshot={
                "protocol": "docs/micro_spot_v2_protocol_2026-12-06.md",
                "sizing": row["sizing"],
                "slip_rate": 0.0005,
                "fee_rate": 0.001,
                "period_utc": results["block_a_audit"]["period_utc"],
                "data_sha256": results["block_a_audit"]["source_dataset"]["sha256"],
            },
            metrics={
                "v1_reported": row["v1_reported"],
                "v2_isolated_dust": row["v2_ablation_isolated_dust"],
                "v2_consolidated_dust": row["v2_consolidated_dust"],
                "v2_stop_guarded": row["v2_stop_guarded"],
            },
            limitations="Разведочная проверка на уже исследованном периоде 2025-01-01..2026-11-30; текущие ограничения Bybit применены ретроспективно.",
        )
        saved_ids.append(eid)

    # 2. Лучшие и показательные прогоны из матрицы (включая отрицательные и baseline)
    seen_exp: set[tuple[str, str, str, str]] = set()
    to_record = list(b_res["top_15_by_return"][:6]) + list(b_res["bottom_10_by_return"][:3])
    for r in b_res["all_base_runs"]:
        if r["pair"] == "BTC/USDT" and r["timeframe"] == "1h" and r["sizing"] in ("fixed_8", "prop_80_stop_guarded"):
            to_record.append(r)
    for r in to_record:
        key = (r["pair"], r["timeframe"], r["strategy"], r["sizing"])
        if key in seen_exp:
            continue
        seen_exp.add(key)
        slug = f"{r['pair'].replace('/', '')}-{r['timeframe']}-{r['strategy']}-{r['sizing']}".lower().replace("_", "-")
        eid = record_experiment(
            engine,
            run_id=f"micro-v2-20261206-mat-{slug}",
            name="10 USDT micro-spot v2: матрица гипотез и сайзинга",
            stage="stage2_baseline",
            hypothesis=f"Фиксированная гипотеза {r['strategy']} ({r['family']}) с сайзингом {r['sizing']} на капитале 10 USDT.",
            strategy_name=r["strategy"],
            model_name=None,
            pair=r["pair"],
            timeframe=r["timeframe"],
            status="rejected" if r["return_liquidation_pct"] <= 0 or (r["stress_return_liquidation_pct"] or -1) <= 0 else "needs_more_data",
            config_snapshot={
                "protocol": "docs/micro_spot_v2_protocol_2026-12-06.md",
                "sizing": r["sizing"],
                "fee_rate": r["fee_rate"],
                "slip_rate_base": r["slip_rate"],
                "n_trials_total": b_res["n_trials_base"],
                "period_utc": [r["eval_start_utc"], r["eval_end_utc"]],
            },
            metrics={
                "return_mark_pct": r["return_mark_pct"],
                "return_liquidation_pct": r["return_liquidation_pct"],
                "stress_return_liquidation_pct": r["stress_return_liquidation_pct"],
                "max_drawdown_close_pct": r["max_drawdown_close_pct"],
                "max_drawdown_intrabar_low_pct": r["max_drawdown_intrabar_low_pct"],
                "closed_trades": r["closed_trades"],
                "win_rate_pct": r["win_rate_pct"],
                "profit_factor": r["profit_factor"],
                "exposure_pct": r["exposure_pct"],
                "fee_usdt": r["fee_usdt"],
            },
            limitations="In-sample матрица с множественным тестированием (N_trials); без независимого 30-дневного holdout и без подтверждения исторических лимитов Bybit.",
        )
        saved_ids.append(eid)

    # 3. Purged Walk-Forward сводки
    for nw in c_res["nested_summary"]:
        if nw["slip_rate"] != 0.0005:
            continue
        slug = f"{nw['pair'].replace('/', '')}-{nw['timeframe']}-{nw['sizing']}".lower().replace("_", "-")
        eid = record_experiment(
            engine,
            run_id=f"micro-v2-20261206-wf-{slug}",
            name="10 USDT micro-spot v2: Purged Walk-Forward (вложенный отбор)",
            stage="stage3_walkforward",
            hypothesis="Вложенный отбор лучшей фиксированной стратегии строго на train с purge и embargo против Cash/B&H на OOS test.",
            strategy_name="nested_train_selector",
            model_name=None,
            pair=nw["pair"],
            timeframe=nw["timeframe"],
            status="rejected" if nw["compounded_return_pct"] <= 0 or nw["total_closed_trades"] < 20 else "needs_more_data",
            config_snapshot={
                "protocol": "docs/micro_spot_v2_protocol_2026-12-06.md",
                "sizing": nw["sizing"],
                "folds_count": nw["folds_count"],
            },
            metrics=nw,
            limitations="Использован исторический период до 2026-11-30; вложенный отбор выбирает только среди 12 заранее заданных правил.",
        )
        saved_ids.append(eid)

    # 4. Пост-выборочный срез 6 дней и point-in-time новости
    eid_h = record_experiment(
        engine,
        run_id="micro-v2-20261206-holdout-6d",
        name="10 USDT micro-spot v2: однократный свежий срез 6 дней",
        stage="stage3_holdout",
        hypothesis="Однократная проверка зафиксированных правил на ранее не виденных свечах 2026-11-30..2026-12-06 UTC.",
        strategy_name="micro_spot_v2_candidates",
        model_name=None,
        pair="BTC/USDT",
        timeframe="1h",
        status="needs_more_data",
        config_snapshot={"period_utc": d_res["period_utc"], "protocol": "docs/micro_spot_v2_protocol_2026-12-06.md"},
        metrics={"benchmarks": d_res["benchmarks"], "runs_count": len(d_res["runs"]), "sample_runs": d_res["runs"][:8]},
        limitations="Отрезок составляет лишь 6 календарных дней; статистически недостаточен для независимого holdout.",
    )
    saved_ids.append(eid_h)

    eid_n = record_experiment(
        engine,
        run_id="micro-v2-20261206-news-pit",
        name="10 USDT micro-spot v2: point-in-time анализ новостей",
        stage="stage3_news_pit",
        hypothesis="Сравнение no_news, news_risk_filter и news_positive_entry строго по времени фактической доступности новостей и оценок.",
        strategy_name="news_variants_pit",
        model_name="qwen3:4b-instruct-2507-q4_K_M + keywords_v2",
        pair="BTC/USDT",
        timeframe="1h",
        status="needs_more_data",
        config_snapshot={"coverage": e_res.get("coverage"), "covered_window_utc": e_res.get("covered_window_utc")},
        metrics={
            "ta_signals_in_covered_window": e_res.get("ta_signals_in_covered_window"),
            "risk_filtered_signals": e_res.get("risk_filtered_signals"),
            "positive_event_signals": e_res.get("positive_event_signals"),
            "logged_decisions_count": e_res.get("logged_decisions_count"),
            "simulations": e_res.get("simulations"),
        },
        limitations="Покрытие фактических point-in-time новостей в БД составляет только ~5 дней (01.12..06.12.2026); исторический архив отсутствует.",
    )
    saved_ids.append(eid_n)
    return saved_ids


def main() -> int:
    parser = argparse.ArgumentParser(description="Полное исследование micro-spot v2")
    parser.add_argument("--v1-btc-path", default="/data/bybit/BTC_USDT-1h.feather")
    parser.add_argument("--v1-results-path", default="/docs/micro_spot_results_2026-12-06.json")
    parser.add_argument("--v2-data-dir", default="/data/bybit_micro_v2")
    parser.add_argument("--out-json", default="/docs/micro_spot_v2_results_2026-12-06.json")
    parser.add_argument("--out-news-json", default="/docs/micro_spot_v2_news_snapshot_2026-12-06.json")
    parser.add_argument("--save-db", action="store_true")
    args = parser.parse_args()

    print("[1/5] Блок A: Аудит v1 vs v2...", flush=True)
    block_a = _run_block_a_audit(Path(args.v1_btc_path), Path(args.v1_results_path))

    print("[2/5] Загрузка и проверка причинности свежих данных v2...", flush=True)
    datasets, v2_data_meta = _load_v2_datasets(Path(args.v2_data_dir))
    assert all(v2_data_meta["causality_checks_passed"].values()), f"Провал проверки причинности: {v2_data_meta['causality_checks_passed']}"

    print("[3/5] Блок B: Матрица гипотез и сайзинга...", flush=True)
    block_b = _run_block_b_matrix(datasets)

    print("[4/5] Блок C: Purged Walk-Forward...", flush=True)
    block_c = _run_block_c_walkforward(datasets)

    focus = [
        (r["pair"], r["timeframe"], r["strategy"])
        for r in (block_b["top_15_by_return"][:3] if block_b["top_15_by_return"] else [])
    ]
    print("[5/5] Блок D (6d holdout) и Блок E (point-in-time новости)...", flush=True)
    block_d = _run_block_d_holdout(datasets, focus)

    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True) if args.save_db or os.getenv("DATABASE_URL") else None
    news_records, coverage_meta = load_point_in_time_news(engine)
    best_1h_spec = next((s for s in DEFAULT_STRATEGIES if s.name == "H6_micro_sweep_atr"), DEFAULT_STRATEGIES[0])
    block_e_1h = run_point_in_time_news_study(
        engine=engine,
        df=datasets[("BTC/USDT", "1h")],
        pair="BTC/USDT",
        timeframe="1h",
        timeframe_minutes=60,
        spec=best_1h_spec,
        cfg=SimConfig(initial_usdt=10.0, sizing="fixed_8", fee_rate=0.001, slip_rate=0.0005, timeframe_minutes=60),
        run_id="micro-v2-20261206-news-btc-1h",
        records=news_records,
        coverage_meta=coverage_meta,
        save_to_db=args.save_db,
    )
    block_e_15m = run_point_in_time_news_study(
        engine=engine,
        df=datasets[("BTC/USDT", "15m")],
        pair="BTC/USDT",
        timeframe="15m",
        timeframe_minutes=15,
        spec=best_1h_spec,
        cfg=SimConfig(initial_usdt=10.0, sizing="fixed_8", fee_rate=0.001, slip_rate=0.0005, timeframe_minutes=15),
        run_id="micro-v2-20261206-news-btc-15m",
        records=news_records,
        coverage_meta=coverage_meta,
        save_to_db=args.save_db,
    )
    news_sha = export_news_snapshot({"btc_1h": block_e_1h, "btc_15m": block_e_15m}, Path(args.out_news_json))
    block_e = {
        "coverage": coverage_meta,
        "snapshot_sha256": news_sha,
        "btc_1h": {k: v for k, v in block_e_1h.items() if k != "sample_decisions"},
        "btc_15m": {k: v for k, v in block_e_15m.items() if k != "sample_decisions"},
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "docs/micro_spot_v2_protocol_2026-12-06.md",
        "v2_datasets": v2_data_meta,
        "block_a_audit": block_a,
        "block_b_matrix": block_b,
        "block_c_walkforward": block_c,
        "block_d_holdout": block_d,
        "block_e_news": block_e,
    }

    if args.save_db and engine is not None:
        exp_ids = _persist_experiments(engine, payload)
        payload["recorded_experiment_ids"] = exp_ids

    Path(args.out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Готово. JSON сохранён в {args.out_json}; N_trials={block_b['n_trials_base']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
