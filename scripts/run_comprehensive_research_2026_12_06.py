"""Полный запуск комплексного исследования гипотез TradeAI (Bybit Spot, dry-run/research).

Запуск (рекомендуется внутри контейнера `freqtrade` с lightgbm/xgboost/sklearn):
  docker compose run --rm --no-deps -T --entrypoint python3 \
    -v "$PWD:/work" -e PYTHONPATH=/work/services/ai-worker:/work/services/shared \
    freqtrade /work/scripts/run_comprehensive_research_2026_12_06.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tradeai_ai_worker.hypothesis_core import load_full_20pair_bundle, prepare_simulation_bars
from tradeai_ai_worker.hypothesis_studies import (
    study_core_ml_vol_capital,
    study_fear_and_greed,
    study_liquidity_theories,
    study_negative_news_and_shocks,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Комплексное исследование гипотез TradeAI (2026-12-06)")
    parser.add_argument("--data-dir", default="/freqtrade/user_data/data/bybit_micro_v2")
    parser.add_argument("--fng-path", default="/work/docs/datasets/fear_and_greed_20221028_20261206.json")
    parser.add_argument("--db-snapshot", default="/work/docs/datasets/db_research_snapshot_2026-12-06.json")
    parser.add_argument("--out-json", default="/work/docs/comprehensive_hypotheses_results_2026-12-06.json")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    fng_path = Path(args.fng_path)
    db_snap = json.loads(Path(args.db_snapshot).read_text(encoding="utf-8"))

    pair_spreads = {
        r["symbol"]: float(r["med_spread_pct"])
        for r in (db_snap.get("scanner_summary_by_pair") or [])
        if r.get("med_spread_pct") is not None
    }

    print("[1/5] Загрузка 20 пар Bybit Spot (4h), 1d BTC и F&G (lag=1d)...", file=sys.stderr, flush=True)
    dfs_4h, fng_df = load_full_20pair_bundle(data_dir, fng_path, fng_avail_col="avail_date_1d")
    precomputed_bars = prepare_simulation_bars(dfs_4h)
    print(f"      Загружено пар: {len(dfs_4h)}, строк F&G: {len(fng_df)}", file=sys.stderr, flush=True)

    print("[2/5] Блок 1: Негативные новости (6ч) и механика «падение -> поддержка -> отскок»...", file=sys.stderr, flush=True)
    block1 = study_negative_news_and_shocks(dfs_4h, data_dir, db_snap, precomputed_bars=precomputed_bars)

    print("[3/5] Блок 2: Порог ликвидности (MIN_TURNOVER_USDT = 5M) и 8 альтернативных теорий...", file=sys.stderr, flush=True)
    block2 = study_liquidity_theories(dfs_4h, data_dir, db_snap, precomputed_bars=precomputed_bars)

    print("[4/5] Блок 3: Ядро TradeAI, Purged WF ML, волатильность, капитал 100-1000, Maker/Taker...", file=sys.stderr, flush=True)
    block3 = study_core_ml_vol_capital(dfs_4h, pair_spreads, precomputed_bars=precomputed_bars)

    print("[5/5] Блок 4: Fear & Greed (условные доходности, бутстрэп, стратегии, оверлеи)...", file=sys.stderr, flush=True)
    block4 = study_fear_and_greed(dfs_4h, data_dir, fng_path, pair_spreads, precomputed_bars=precomputed_bars)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "docs/comprehensive_hypotheses_protocol_2026-12-06.md",
        "data_summary": {
            "pairs_count": len(dfs_4h),
            "bars_4h_per_pair": len(next(iter(dfs_4h.values()))),
            "ohlcv_range_utc": [
                str(next(iter(dfs_4h.values()))["date"].min()),
                str(next(iter(dfs_4h.values()))["date"].max()),
            ],
            "fng_count": len(fng_df),
            "fng_range_utc": [str(fng_df["date"].min()), str(fng_df["date"].max())],
            "db_snapshot_generated_at": db_snap.get("generated_at_utc"),
        },
        "block1_negative_news_and_shocks": block1,
        "block2_liquidity_theories": block2,
        "block3_core_ml_vol_capital": block3,
        "block4_fear_and_greed": block4,
    }

    text_out = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    if args.out_json == "-":
        sys.stdout.write(text_out)
        sys.stdout.flush()
        print("ГОТОВО. JSON отправлен в stdout.", file=sys.stderr, flush=True)
    else:
        out_path = Path(args.out_json)
        out_path.write_text(text_out, encoding="utf-8")
        print(f"ГОТОВО. Результаты сохранены в {out_path}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
