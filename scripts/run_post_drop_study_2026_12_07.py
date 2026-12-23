"""Запуск каузального аудита, исследования пост-обвальных стадий/факторов и бэктеста."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine

from tradeai_ai_worker.experiments import record_experiment
from tradeai_ai_worker.goal_v3_studies import augment_dfs_for_goal_v3
from tradeai_ai_worker.hypothesis_core import load_full_20pair_bundle, prepare_simulation_bars
from tradeai_ai_worker.post_drop_study import (
    _build_evaluation_frame,
    analyze_post_drop_factors,
    analyze_post_drop_outcomes,
    audit_post_drop_causality,
    enrich_with_post_drop,
    extract_december_crash_chronology,
    run_post_drop_backtest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Исследование пост-обвальных фаз и факторов TradeAI")
    parser.add_argument("--data-dir", default="/data/bybit_micro_v2")
    parser.add_argument("--fng-path", required=True)
    parser.add_argument("--db-snapshot", required=True)
    parser.add_argument("--out-json", default="-")
    parser.add_argument("--persist-db", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    data_dir = Path(args.data_dir)
    fng_path = Path(args.fng_path)
    db_snap = json.loads(Path(args.db_snapshot).read_text(encoding="utf-8"))
    pair_spreads = {
        r["symbol"]: float(r["med_spread_pct"])
        for r in (db_snap.get("scanner_summary_by_pair") or [])
        if r.get("med_spread_pct") is not None
    }

    print("[1/5] Загрузка 20 пар (4h/1d) + F&G + пост-обвальные признаки...", file=sys.stderr, flush=True)
    dfs_4h, _ = load_full_20pair_bundle(data_dir, fng_path, fng_avail_col="avail_date_1d")
    dfs_aug = augment_dfs_for_goal_v3(dfs_4h)
    dfs_pd = enrich_with_post_drop(dfs_aug)
    precomputed = prepare_simulation_bars(dfs_pd)
    eval_df = _build_evaluation_frame(dfs_pd)
    print(f"      Готово за {time.monotonic() - t0:.1f}s", file=sys.stderr, flush=True)

    print("[2/5] Часть 1: Аудит строгой каузальности на 4 срезах...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    causality = audit_post_drop_causality(data_dir)
    print(
        f"      Готово за {time.monotonic() - t1:.1f}s (diffs={causality['single_pair_diffs']}/{causality['cross_market_diffs']})",
        file=sys.stderr,
        flush=True,
    )

    print("[3/5] Часть 2 и 3: Матрица исходов по стадиям + факторный анализ...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    stage_outcomes = analyze_post_drop_outcomes(eval_df)
    factor_analysis = analyze_post_drop_factors(eval_df)
    chronology = extract_december_crash_chronology(dfs_pd)
    print(f"      Готово за {time.monotonic() - t1:.1f}s", file=sys.stderr, flush=True)

    print("[4/5] Часть 4: Портфельный бэктест 6 вариантов x 2 бюджета x base/stress...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    backtest = run_post_drop_backtest(dfs_pd, pair_spreads, precomputed)
    print(f"      Готово за {time.monotonic() - t1:.1f}s", file=sys.stderr, flush=True)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_secs": round(time.monotonic() - t0, 2),
        "causality_audit": causality,
        "stage_outcomes": stage_outcomes,
        "factor_analysis": factor_analysis,
        "portfolio_backtest": backtest,
        "december_2026_chronology": chronology,
    }

    if args.persist_db and os.getenv("DATABASE_URL"):
        print("[5/5] Запись результатов в app.experiments...", file=sys.stderr, flush=True)
        engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
        w1000_stress = backtest["wallet_1000"]["costs"]["stress"]["variants"]
        w1000_base = backtest["wallet_1000"]["costs"]["base"]["variants"]
        w200_stress = backtest["wallet_200"]["costs"]["stress"]["variants"]
        bh_stress = backtest["wallet_1000"]["costs"]["stress"]["benchmarks"]

        record_experiment(
            engine,
            run_id="postdrop-20261207-dynamics-and-factors",
            name="Аудит каузальности, матрица стадий и факторный анализ пост-обвальных фаз",
            stage="post_drop_dynamics_v1",
            hypothesis=(
                "Явное разделение пост-обвальных стадий (обвал -> сопротивление падению -> "
                "слабый отскок под потолком -> риск слома -> база higher low -> подтверждённое восстановление) "
                "и 8 структурных факторов объясняет вероятность пробоя ниже дна vs устойчивого восстановления."
            ),
            strategy_name="PostDropAnalyzerV1",
            model_name=None,
            pair="BASKET_20_BYBIT",
            timeframe="4h",
            status="passed_research" if causality["passed"] else "failed",
            config_snapshot={"pairs": 20, "timeframe": "4h", "period": "2023-07..2026-12-06"},
            metrics={
                "causality_audit": causality,
                "factor_consistency": factor_analysis["consistency"],
                "oos_post_drop_bars": stage_outcomes["oos_2026"]["post_drop_bars"],
            },
            limitations="Только закрытые 4h свечи Bybit Spot; оценка переходов выполнена на исторической выборке 20 пар.",
        )

        for vname, m1000 in w1000_stress.items():
            m200 = w200_stress[vname]
            m1000_b = w1000_base[vname]
            record_experiment(
                engine,
                run_id=f"postdrop-20261207-{vname.lower().replace('_', '-')}",
                name=f"Пост-обвальный бэктест: {vname} (1000 и 200 USDT)",
                stage="post_drop_dynamics_v1",
                hypothesis="Пост-обвальное вето на слабые отскоки или рукава подтверждённого восстановления улучшают OOS.",
                strategy_name=vname,
                model_name=None,
                pair="BASKET_20_BYBIT",
                timeframe="4h",
                status="completed",
                config_snapshot={
                    "market": "bybit_spot_research",
                    "fee_base_per_side": 0.001,
                    "fee_stress_per_side": 0.0025,
                    "min_notional_usdt": 5.0,
                },
                metrics={
                    "wallet_1000_stress": {
                        "dev": m1000["dev"],
                        "oos_2026": m1000["oos_2026"],
                        "crash_6d": m1000["crash_6d"],
                    },
                    "wallet_1000_base": {
                        "dev": m1000_b["dev"],
                        "oos_2026": m1000_b["oos_2026"],
                        "crash_6d": m1000_b["crash_6d"],
                    },
                    "wallet_200_stress": {
                        "dev": m200["dev"],
                        "oos_2026": m200["oos_2026"],
                        "crash_6d": m200["crash_6d"],
                    },
                    "benchmarks_1000_stress": bh_stress,
                },
                limitations="Эмпирические спреды зафиксированы по снимку 06.12.2026; симуляция по 4h свечам.",
            )
        print("      Записаны эксперименты в app.experiments (stage=post_drop_dynamics_v1).", file=sys.stderr, flush=True)

    raw_json = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out_json == "-":
        sys.stdout.write(raw_json + "\n")
    else:
        Path(args.out_json).write_text(raw_json, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
