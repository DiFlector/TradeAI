"""Запуск интегрированного бэктеста post_drop_v4 (сканер v2 vs v3 vs v4 и V1–V4 vs B0/B1)."""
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
from tradeai_ai_worker.post_drop_v4_backtest import (
    compare_scanner_v2_v3_v4,
    enrich_for_v4_backtest,
    run_v4_portfolio_comparison,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Сравнительный бэктест интеграции post_drop_v4")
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

    print("[1/3] Загрузка 20 пар (4h/1d) + F&G + фазы v3 + пост-обвальные признаки v4...", file=sys.stderr, flush=True)
    dfs_4h, _ = load_full_20pair_bundle(data_dir, fng_path, fng_avail_col="avail_date_1d")
    dfs_aug = augment_dfs_for_goal_v3(dfs_4h)
    dfs_v4 = enrich_for_v4_backtest(dfs_aug)
    precomputed = prepare_simulation_bars(dfs_v4)
    print(f"      Готово за {time.monotonic() - t0:.1f}s", file=sys.stderr, flush=True)

    print("[2/3] Часть 1: Сравнение рейтингов сканера v2 vs v3 vs post_drop_v4...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    scanner_cmp = compare_scanner_v2_v3_v4(dfs_v4, pair_spreads)
    print(f"      Готово за {time.monotonic() - t1:.1f}s", file=sys.stderr, flush=True)

    print("[3/3] Часть 2: Портфельный бэктест 6 вариантов x 2 бюджета x base/stress...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    portfolio_cmp = run_v4_portfolio_comparison(dfs_v4, pair_spreads, precomputed)
    print(f"      Готово за {time.monotonic() - t1:.1f}s (всего {time.monotonic() - t0:.1f}s)", file=sys.stderr, flush=True)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_secs": round(time.monotonic() - t0, 2),
        "scanner_v2_vs_v3_vs_v4": scanner_cmp,
        "portfolio_comparison": portfolio_cmp,
    }

    if args.persist_db and os.getenv("DATABASE_URL"):
        engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
        w1000_stress = portfolio_cmp["wallet_1000"]["costs"]["stress"]["variants"]
        w1000_base = portfolio_cmp["wallet_1000"]["costs"]["base"]["variants"]
        w200_stress = portfolio_cmp["wallet_200"]["costs"]["stress"]["variants"]
        bh_stress = portfolio_cmp["wallet_1000"]["costs"]["stress"]["benchmarks"]

        record_experiment(
            engine,
            run_id="pdv4-20261207-scanner-v2-v3-v4",
            name="Сравнение рейтингов сканера: trend_v2 vs market_phase_v3 vs post_drop_v4",
            stage="post_drop_v4_integration_v1",
            hypothesis=(
                "Учёт пост-обвальных стадий и объёма/потолка в score_version='post_drop_v4' "
                "очищает верхнюю зону >= 52 от ложных отскоков и улучшает ранжирование vs v2 и v3."
            ),
            strategy_name="MarketScannerPostDropV4",
            model_name=None,
            pair="BASKET_20_BYBIT",
            timeframe="4h",
            status="completed",
            config_snapshot={"pairs": 20, "timeframe": "4h", "period": "2023-07..2026-12-06"},
            metrics={"scanner_v2_vs_v3_vs_v4": scanner_cmp},
            limitations="Только исторические закрытые свечи Bybit Spot.",
        )

        for vname, m1000 in w1000_stress.items():
            m200 = w200_stress[vname]
            m1000_b = w1000_base[vname]
            record_experiment(
                engine,
                run_id=f"pdv4-20261207-{vname.lower().replace('_', '-')}",
                name=f"Интеграция post_drop_v4: {vname} (1000 и 200 USDT)",
                stage="post_drop_v4_integration_v1",
                hypothesis="Пост-обвальный фильтр качества V1/V2 или транзитный вход V3/V4 улучшают OOS vs B0/B1.",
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
        print("      Записаны эксперименты в app.experiments (stage=post_drop_v4_integration_v1).", file=sys.stderr, flush=True)

    raw_json = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out_json == "-":
        sys.stdout.write(raw_json + "\n")
    else:
        Path(args.out_json).write_text(raw_json, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
