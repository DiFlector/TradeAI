"""Запуск каузального аудита, валидации фаз/скоринга и сравнительного бэктеста (Step 7)."""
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
from tradeai_ai_worker.market_phases_study import (
    audit_phase_causality,
    enrich_with_market_phases,
    run_portfolio_phase_comparison,
    validate_phases_and_scanner_scoring,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Сравнительный бэктест рыночных фаз TradeAI")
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

    print("[1/4] Загрузка 20 пар (4h/1d) + F&G + фазы рынка...", file=sys.stderr, flush=True)
    dfs_4h, _ = load_full_20pair_bundle(data_dir, fng_path, fng_avail_col="avail_date_1d")
    dfs_aug = augment_dfs_for_goal_v3(dfs_4h)
    dfs_enriched = enrich_with_market_phases(dfs_aug)
    precomputed = prepare_simulation_bars(dfs_enriched)
    print(f"      Готово за {time.monotonic() - t0:.1f}s", file=sys.stderr, flush=True)

    print("[2/4] Часть А: Аудит каузальности на 4 срезах...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    causality = audit_phase_causality(data_dir, dfs_enriched)
    print(f"      Готово за {time.monotonic() - t1:.1f}s (diffs={causality['phase_df_diffs']}/{causality['snapshot_equivalence_diffs']})", file=sys.stderr, flush=True)

    print("[3/4] Часть Б: Валидация 11 фаз и скоринга v2 vs v3...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    validation = validate_phases_and_scanner_scoring(dfs_enriched, pair_spreads)
    print(f"      Готово за {time.monotonic() - t1:.1f}s", file=sys.stderr, flush=True)

    print("[4/4] Часть В: Портфельный бэктест 8 вариантов x 2 бюджета x base/stress...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    comparison = run_portfolio_phase_comparison(dfs_enriched, pair_spreads, precomputed)
    print(f"      Готово за {time.monotonic() - t1:.1f}s (всего {time.monotonic() - t0:.1f}s)", file=sys.stderr, flush=True)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_secs": round(time.monotonic() - t0, 2),
        "causality_audit": causality,
        "phase_and_scanner_validation": validation,
        "portfolio_comparison": comparison,
    }

    if args.persist_db and os.getenv("DATABASE_URL"):
        engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
        w1000_stress = comparison["wallet_1000"]["costs"]["stress"]["variants"]
        w200_stress = comparison["wallet_200"]["costs"]["stress"]["variants"]
        w1000_base = comparison["wallet_1000"]["costs"]["base"]["variants"]
        bh_1000_stress = comparison["wallet_1000"]["costs"]["stress"]["benchmarks"]

        record_experiment(
            engine,
            run_id="phases-20261207-causality-and-scanner-v3",
            name="Аудит каузальности и валидация 11 фаз + скоринга v2 vs market_phase_v3",
            stage="market_phases_comparison_v1",
            hypothesis=(
                "Явная каузальная классификация фаз рынка (отскок, тест поддержки/сопротивления, "
                "сжатие, откат в росте, пробой, капитуляция) улучшает ранжирование пар сканером "
                "по форвард-доходности +24ч по сравнению со старым режимом trend_regime v2."
            ),
            strategy_name="MarketPhaseScannerV3",
            model_name=None,
            pair="BASKET_20_BYBIT",
            timeframe="4h",
            status="passed_research" if causality["passed"] else "failed",
            config_snapshot={"pairs": 20, "timeframe": "4h", "period": "2023-07..2026-12-06"},
            metrics={"causality_audit": causality, "scanner_v2_vs_v3": validation["scanner_v2_vs_v3"]},
            limitations="Только исторические закрытые свечи без учёта живого bid-ask стакана.",
        )

        for vname, m1000 in w1000_stress.items():
            m200 = w200_stress[vname]
            m1000_b = w1000_base[vname]
            record_experiment(
                engine,
                run_id=f"phases-20261207-{vname.lower().replace('_', '-')}",
                name=f"Сравнение фазовой логики: {vname} (1000 и 200 USDT)",
                stage="market_phases_comparison_v1",
                hypothesis="Интеграция рыночных фаз (фильтр/скор/рукав) улучшает OOS риск-доходность vs baseline.",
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
                    "benchmarks_1000_stress": bh_1000_stress,
                },
                limitations="Эмпирические спреды зафиксированы по снимку 06.12.2026; симуляция по 4h свечам.",
            )
        print("      Записаны эксперименты в app.experiments (stage=market_phases_comparison_v1).", file=sys.stderr, flush=True)

    raw_json = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out_json == "-":
        sys.stdout.write(raw_json + "\n")
    else:
        Path(args.out_json).write_text(raw_json, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
