"""CLI-запуск исследования пост-обвального восстановления ниже BTC 1D EMA200 (П.2) + аудит AI BUY."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine

from tradeai_ai_worker.bear_recovery_study import (
    HYPOTHESIS_SPECS,
    audit_bear_recovery_causality,
    evaluate_historical_ai_buys,
    fetch_forward_bybit_tail,
    load_bundle_with_forward_tail,
    run_bear_recovery_comparison,
)
from tradeai_ai_worker.experiments import record_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description="Исследование стратегий пост-обвального восстановления ниже 1D EMA200")
    parser.add_argument("--data-dir", default="/data/bybit_micro_v2")
    parser.add_argument("--fng-path", default="/docs/datasets/fear_and_greed_20221028_20261206.json")
    parser.add_argument("--db-snapshot", default="/docs/datasets/db_research_snapshot_2026-12-06.json")
    parser.add_argument("--tail-out", default="/docs/datasets/bybit_forward_tail_2026_12_10.json")
    parser.add_argument("--skip-fetch-tail", action="store_true")
    parser.add_argument("--out-json", default="/docs/bear_recovery_study_2026-12-10.json")
    parser.add_argument("--persist-db", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    data_dir = Path(args.data_dir)
    fng_path = Path(args.fng_path)
    tail_path = Path(args.tail_out)
    db_snap = json.loads(Path(args.db_snapshot).read_text(encoding="utf-8"))
    pair_spreads = {
        r["symbol"]: float(r["med_spread_pct"])
        for r in (db_snap.get("scanner_summary_by_pair") or [])
        if r.get("med_spread_pct") is not None
    }

    if not args.skip_fetch_tail:
        print("[1/5] Загрузка закрытого forward-хвоста Bybit Spot (06.12..сегодня)...", file=sys.stderr, flush=True)
        tail_payload = fetch_forward_bybit_tail(out_path=tail_path)
    else:
        print("[1/5] Чтение кэша forward-хвоста...", file=sys.stderr, flush=True)
        tail_payload = json.loads(tail_path.read_text(encoding="utf-8"))

    print("[2/5] Склейка в памяти и расчёт всех признаков (v3/v4 + R1..R7)...", file=sys.stderr, flush=True)
    dfs_enriched, end_ts, raw_4h, raw_btc_1d, fng_df = load_bundle_with_forward_tail(
        data_dir, fng_path, tail_payload
    )
    print(f"      Конец окна по закрытым 4h свечам: {end_ts.isoformat()} ({time.monotonic() - t0:.1f}s)", file=sys.stderr, flush=True)

    print("[3/5] Аудит каузальности (prefix-invariance на 20 парах x 4 срезах)...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    causality = audit_bear_recovery_causality(raw_4h, raw_btc_1d, fng_df)
    print(
        f"      causality_passed={causality['passed']}, total_diffs={causality['total_diffs']} ({time.monotonic() - t1:.1f}s)",
        file=sys.stderr,
        flush=True,
    )

    print("[4/5] Сравнительный бэктест R1..R7 (standalone + plus_b1, 200 и 1000 USDT, base/stress)...", file=sys.stderr, flush=True)
    t1 = time.monotonic()
    comparison = run_bear_recovery_comparison(
        dfs_enriched, pair_spreads, end_ts, causality_passed=bool(causality["passed"])
    )
    print(f"      Готово за {time.monotonic() - t1:.1f}s", file=sys.stderr, flush=True)

    ai_buy_eval: dict[str, Any] = {"total_buy_analyses": 0, "eligible_count": 0, "rejected_count": 0, "items": []}
    if os.getenv("DATABASE_URL"):
        print("[5/5] Аудит исторических AI BUY из app.ai_analyses на 1h свечах Bybit...", file=sys.stderr, flush=True)
        engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
        with engine.connect() as conn:
            ai_buy_eval = evaluate_historical_ai_buys(conn, dfs_enriched)
    else:
        print("[5/5] DATABASE_URL не задан — аудит app.ai_analyses пропущен.", file=sys.stderr, flush=True)

    now_utc = datetime.now(timezone.utc)
    now_msk = (now_utc + timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S МСК")
    payload: dict[str, Any] = {
        "generated_at_utc": now_utc.isoformat(),
        "generated_at_msk": now_msk,
        "elapsed_secs": round(time.monotonic() - t0, 2),
        "forward_end_4h_utc": end_ts.isoformat(),
        "causality_audit": causality,
        "portfolio_comparison": comparison,
        "historical_ai_buy_eval": ai_buy_eval,
    }

    if args.persist_db and os.getenv("DATABASE_URL"):
        engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
        w200_stress = comparison["wallet_200"]["costs"]["stress"]
        w200_base = comparison["wallet_200"]["costs"]["base"]
        w1000_stress = comparison["wallet_1000"]["costs"]["stress"]
        w1000_base = comparison["wallet_1000"]["costs"]["base"]

        for spec in HYPOTHESIS_SPECS:
            k = spec.key
            gate_200 = w200_stress["gates"][k]
            gate_1000 = w1000_stress["gates"][k]
            # Единый статус по строгой проверке на боевом бюджете 200 USDT (и с учётом 1000 USDT)
            accepted = bool(gate_200["passed_gate"] or gate_1000["passed_gate"])
            status_val = "accepted" if accepted else "rejected"
            record_experiment(
                engine,
                run_id=f"bear-rec-20261210-{k.lower().replace('_', '-')}",
                name=spec.title,
                stage="bear_recovery_study_v1",
                hypothesis=spec.description,
                strategy_name=k,
                model_name=None,
                pair="BASKET_20_BYBIT",
                timeframe="4h",
                status=status_val,
                config_snapshot={
                    "market": "bybit_spot_research",
                    "fee_base_per_side": 0.001,
                    "fee_stress_per_side": 0.0025,
                    "min_notional_usdt": 5.0,
                    "sl_atr_mult": spec.sl_atr_mult,
                    "tp_atr_mult": spec.tp_atr_mult,
                    "time_stop_h": spec.time_stop_h,
                },
                metrics={
                    "causality_passed": causality["passed"],
                    "gate_wallet_200": gate_200,
                    "gate_wallet_1000": gate_1000,
                    "wallet_200_stress_standalone": w200_stress["standalone"][k],
                    "wallet_200_base_standalone": w200_base["standalone"][k],
                    "wallet_200_stress_plus_b1": w200_stress["plus_b1"][k],
                    "wallet_1000_stress_standalone": w1000_stress["standalone"][k],
                    "wallet_1000_base_standalone": w1000_base["standalone"][k],
                    "wallet_1000_stress_plus_b1": w1000_stress["plus_b1"][k],
                    "benchmarks_200_stress": {
                        "B0": w200_stress["benchmarks"]["B0_baseline_tiered_softshock"],
                        "B1": w200_stress["benchmarks"]["B1_baseline_confluence_4"],
                        "BuyHold_BTC": w200_stress["benchmarks"]["BuyHold_BTC"],
                    },
                },
                limitations="Симуляция по закрытым 4h свечам Bybit Spot (2023-07..2026-12-10); не гарантирует будущую доходность.",
            )
        print("      Записаны 7 экспериментов R1..R7 в app.experiments (stage=bear_recovery_study_v1).", file=sys.stderr, flush=True)

    raw_json = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out_json == "-":
        sys.stdout.write(raw_json + "\n")
    else:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(raw_json, encoding="utf-8")

    # Краткий отчёт в stdout
    print("\n=== CAUSALITY ===", causality["passed"], "diffs=", causality["total_diffs"])
    for prof in ("wallet_200", "wallet_1000"):
        print(f"\n=== {prof} STRESS (0.25%/side) ===")
        st = comparison[prof]["costs"]["stress"]
        for bname, bm in st["benchmarks"].items():
            if bname.startswith("BuyHold"):
                print(f"  [BM] {bname:34s} | Dev {bm['dev']['ret_pct']:+6.2f}% | OOS {bm['oos_2026']['ret_pct']:+6.2f}% | Crash {bm['crash_6d']['ret_pct']:+6.2f}% | Fwd {bm.get('forward_4d',{}).get('ret_pct',0):+6.2f}%")
            else:
                print(f"  [BM] {bname:34s} | Dev {bm['dev']['trades']:4d} {bm['dev']['ret_pct']:+6.2f}% PF={bm['dev']['pf']:.2f} DD={bm['dev']['max_dd_pct']:.2f}% | OOS {bm['oos_2026']['trades']:3d} {bm['oos_2026']['ret_pct']:+6.2f}% PF={bm['oos_2026']['pf']:.2f} DD={bm['oos_2026']['max_dd_pct']:.2f}% | Crash {bm['crash_6d']['ret_pct']:+6.2f}% | Fwd {bm['forward_4d']['trades']} {bm['forward_4d']['ret_pct']:+6.2f}%")
        for spec in HYPOTHESIS_SPECS:
            k = spec.key
            m = st["standalone"][k]
            g = st["gates"][k]
            p = st["plus_b1"][k]
            print(
                f"  [SA] {k:34s} | GATE={str(g['passed_gate']):5s} (halves={g['positive_dev_halves']}/5) | "
                f"Dev {m['dev']['trades']:4d} {m['dev']['ret_pct']:+6.2f}% PF={m['dev']['pf']:.2f} DD={m['dev']['max_dd_pct']:.2f}% | "
                f"OOS {m['oos_2026']['trades']:3d} {m['oos_2026']['ret_pct']:+6.2f}% PF={m['oos_2026']['pf']:.2f} DD={m['oos_2026']['max_dd_pct']:.2f}% | "
                f"Crash {m['crash_6d']['ret_pct']:+6.2f}% | Fwd {m['forward_4d']['trades']} {m['forward_4d']['ret_pct']:+6.2f}%"
            )
            print(
                f"  [+B] {k:34s} | "
                f"Dev {p['dev']['trades']:4d} {p['dev']['ret_pct']:+6.2f}% PF={p['dev']['pf']:.2f} DD={p['dev']['max_dd_pct']:.2f}% | "
                f"OOS {p['oos_2026']['trades']:3d} {p['oos_2026']['ret_pct']:+6.2f}% PF={p['oos_2026']['pf']:.2f} DD={p['oos_2026']['max_dd_pct']:.2f}% | "
                f"Fwd {p['forward_4d']['trades']} {p['forward_4d']['ret_pct']:+6.2f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
