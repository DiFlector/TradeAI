"""Запуск всех вычислительных исследований /goal (v3): 5M/2M, шоки, ликвидность, Confluence, паттерны TA-Lib + PatternMLP, 100 USDT.

Запуск внутри контейнера `freqtrade` (lightgbm + talib + sklearn):
  docker compose run --rm --no-deps -T --entrypoint python3 \
    -v "$PWD:/work:ro" -e PYTHONPATH=/work/services/ai-worker:/work/services/shared \
    freqtrade /work/scripts/run_goal_v3_research_2026_12_06.py --out-json - > docs/goal_v3_results_2026-12-06.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tradeai_ai_worker.goal_v3_studies import (
    augment_dfs_for_goal_v3,
    study_confluence_variants,
    study_liquidity_policies,
    study_post_shock_variants,
    study_turnover_and_100usdt_rules,
)
from tradeai_ai_worker.hypothesis_core import load_full_20pair_bundle, prepare_simulation_bars
from tradeai_ai_worker.pattern_nn_study import run_pattern_nn_walkforward, screen_patterns_and_signals


def main() -> int:
    parser = argparse.ArgumentParser(description="Исследование v3 (8 пунктов /goal)")
    parser.add_argument("--data-dir", default="/freqtrade/user_data/data/bybit_micro_v2")
    parser.add_argument("--fng-path", default="/work/docs/datasets/fear_and_greed_20221028_20261206.json")
    parser.add_argument("--db-snapshot", default="/work/docs/datasets/db_research_snapshot_2026-12-06.json")
    parser.add_argument("--out-json", default="-")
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

    print("[1/6] Загрузка 20 пар (4h/1d) + F&G (lag=1d)...", file=sys.stderr, flush=True)
    dfs_4h, _ = load_full_20pair_bundle(data_dir, fng_path, fng_avail_col="avail_date_1d")
    dfs_aug = augment_dfs_for_goal_v3(dfs_4h)
    precomputed = prepare_simulation_bars(dfs_aug)
    print(f"      Готово за {time.monotonic() - t0:.1f}s", file=sys.stderr, flush=True)

    print("[2/6] Пункт 5a & 8: Профили 24ч оборота и моделирование 100 USDT (1/5/8/12 USDT)...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    turnover_and_100 = study_turnover_and_100usdt_rules(dfs_aug, pair_spreads, precomputed)
    print(f"      Готово за {time.monotonic() - t1:.1f}s", file=sys.stderr, flush=True)

    print("[3/6] Пункт 1: Сравнение 7 мягких/селективных пост-шоковых правил...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    post_shock = study_post_shock_variants(dfs_aug, pair_spreads, precomputed)
    print(f"      Готово за {time.monotonic() - t1:.1f}s", file=sys.stderr, flush=True)

    print("[4/6] Пункт 2: Оптимальная политика ликвидности (11 политик, 1000 и 100 USDT)...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    liquidity = study_liquidity_policies(dfs_aug, pair_spreads, precomputed)
    print(f"      Готово за {time.monotonic() - t1:.1f}s", file=sys.stderr, flush=True)

    print("[5/6] Пункт 6: Скрининг 61 TA-Lib + 12 кастомных + 11 структурных + Purged WF PatternMLP/LGBM...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    pattern_screening = screen_patterns_and_signals(dfs_aug)
    nn_report, mlp_oof_probs = run_pattern_nn_walkforward(dfs_aug, pair_spreads)
    print(f"      Готово за {time.monotonic() - t1:.1f}s", file=sys.stderr, flush=True)

    print("[6/6] Пункт 3: Варианты Confluence (с/без PatternMLP) + реальный 6-дневный архив AI...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    confluence = study_confluence_variants(
        dfs_aug, db_snap, pair_spreads, precomputed, oof_nn_probs=mlp_oof_probs
    )
    print(f"      Готово за {time.monotonic() - t1:.1f}s (всего {time.monotonic() - t0:.1f}s)", file=sys.stderr, flush=True)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_secs": round(time.monotonic() - t0, 2),
        "turnover_and_100usdt": turnover_and_100,
        "post_shock_variants": post_shock,
        "liquidity_policies": liquidity,
        "pattern_screening": pattern_screening,
        "pattern_nn_walkforward": nn_report,
        "confluence_and_ai_modes": confluence,
    }
    raw_json = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out_json == "-":
        sys.stdout.write(raw_json + "\n")
    else:
        Path(args.out_json).write_text(raw_json, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
