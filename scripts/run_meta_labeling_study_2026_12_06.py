"""Запуск исследования Meta-Labeling ML + деривативы Bybit V5 внутри контейнера freqtrade.

Пример:
  docker compose run --rm --no-deps -T --entrypoint python3 \
    -v "$PWD:/work:ro" -e PYTHONPATH=/work/services/ai-worker:/work/services/shared \
    freqtrade /work/scripts/run_meta_labeling_study_2026_12_06.py --out-json - > docs/meta_labeling_study_2026-12-06.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from tradeai_ai_worker.meta_labeling_study import run_meta_labeling_study


def main() -> int:
    parser = argparse.ArgumentParser(description="Causal Meta-Labeling ML + Bybit Derivatives Study")
    parser.add_argument("--data-dir", default="/freqtrade/user_data/data/bybit_micro_v2")
    parser.add_argument("--fng-path", default="/work/docs/datasets/fear_and_greed_20221028_20261206.json")
    parser.add_argument("--deriv-dir", default="/work/docs/datasets/bybit_derivatives")
    parser.add_argument("--db-snapshot", default="/work/docs/datasets/db_research_snapshot_2026-12-06.json")
    parser.add_argument("--out-json", default="-")
    args = parser.parse_args()

    t0 = time.monotonic()
    db_snap = json.loads(Path(args.db_snapshot).read_text(encoding="utf-8"))
    pair_spreads = {
        r["symbol"]: float(r["med_spread_pct"])
        for r in (db_snap.get("scanner_summary_by_pair") or [])
        if r.get("med_spread_pct") is not None
    }

    print("[Meta-Labeling] Запуск строго каузального исследования (Set A vs Set B)...", file=sys.stderr, flush=True)
    result = run_meta_labeling_study(
        Path(args.data_dir),
        Path(args.fng_path),
        Path(args.deriv_dir),
        pair_spreads,
    )
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_secs": round(time.monotonic() - t0, 2),
        **result,
    }
    print(f"[Meta-Labeling] Готово за {payload['elapsed_secs']}s", file=sys.stderr, flush=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out_json == "-":
        sys.stdout.write(raw + "\n")
    else:
        Path(args.out_json).write_text(raw, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
