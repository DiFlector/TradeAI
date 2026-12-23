#!/usr/bin/env python3
"""Сохраняет результаты этапа 4 (06.12.2026 МСК) в app.experiments (сохраняя все прежние строки)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text

from tradeai_ai_worker.experiments import record_experiment


def _load_json(rel_path: str) -> dict[str, Any]:
    candidates = [
        Path("/srv/tradeAI") / rel_path,
        Path("/work") / rel_path,
        Path(__file__).resolve().parent.parent / rel_path,
    ]
    for p in candidates:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Не найден файл: {rel_path}")


def main() -> None:
    db_url = os.environ["DATABASE_URL"]
    engine = create_engine(db_url, pool_pre_ping=True)

    ml = _load_json("docs/meta_labeling_study_2026-12-06.json")
    manifest = _load_json("docs/datasets/bybit_derivatives/manifest.json")

    with engine.connect() as conn:
        before_cnt = int(conn.execute(text("SELECT COUNT(*) FROM app.experiments")).scalar_one())
        src_rows = conn.execute(text(
            "SELECT source, status, item_count FROM app.news_source_health ORDER BY source"
        )).mappings().all()
        adv_rows = conn.execute(text("""
            SELECT analysis_version,
                   COALESCE(elem->>'direction', '(no_assets)') AS asset_dir,
                   COUNT(*) FILTER (WHERE elem IS NOT NULL) AS asset_rows,
                   COUNT(*) AS total_rows
            FROM (
              SELECT analysis_version, payload FROM app.news_advisory
              UNION ALL
              SELECT analysis_version, payload FROM app.news_advisory_history
            ) u
            LEFT JOIN LATERAL jsonb_array_elements(COALESCE(u.payload->'assets', '[]'::jsonb)) elem ON TRUE
            WHERE u.analysis_version IN ('grounded_v5_compact', 'grounded_v6_directional')
            GROUP BY 1, 2
            ORDER BY 1, 3 DESC
        """)).mappings().all()
        ev_rows = conn.execute(text("""
            SELECT analysis_version, status, COUNT(*) AS cnt
            FROM app.news_event_assessments
            WHERE analysis_version IN ('qwen_event_v4', 'qwen_event_v5')
            GROUP BY 1, 2 ORDER BY 1, 2
        """)).mappings().all()

    u5 = ml["universes"]["DualRegime_5M_S4"]
    u2 = ml["universes"]["DualRegime_2M_S4"]

    experiments: list[dict[str, Any]] = [
        {
            "run_id": "goal4-20261206-news-sources-v2",
            "name": "Расширение базы новостей: 15 проверенных источников (RSS + Telegram t.me/s/) + кириллица",
            "stage": "data_pipeline",
            "hypothesis": (
                "Подключение 5 качественных RSS (DL News, Bitcoin Magazine, Unchained, ForkLog RU, SEC Press) "
                "и 4 оперативных Telegram-каналов (Wu Blockchain, Tree of Alpha, Unfolded, Binance Ann) через санкционированный прокси "
                "повысит полноту новостей без спама и без обхода блокировок (403/410)."
            ),
            "strategy_name": "NewsEngineV2",
            "model_name": "keywords_v2_cyrillic",
            "pair": "BASKET_20_BYBIT",
            "timeframe": "news",
            "status": "completed",
            "config_snapshot": {
                "total_sources": len(src_rows),
                "rss_feeds": 9,
                "telegram_channels": 4,
                "exchange_and_fng": 2,
                "proxy_env": "TELEGRAM_HTTPS_PROXY/GEMINI_HTTPS_PROXY",
            },
            "metrics": {
                "sources_health": [dict(r) for r in src_rows],
                "all_ok": all(r["status"] == "ok" and int(r["item_count"]) > 0 for r in src_rows),
                "total_items_per_sync": sum(int(r["item_count"]) for r in src_rows),
                "rejected_candidates": {
                    "cryptoslate_ambcrypto": "HTTP 403 / anti-bot (не обходится)",
                    "cointelegraph_ru": "HTTP 410 Gone",
                    "wu_substack": "SSL timeout",
                    "blockworks_rekt": "устарели (Jan/Apr 2026)",
                    "tg_whale_alert": "спам переводов (перегружает 6ч лимит Qwen 401)",
                    "tg_incrypted_watcherguru": "мемы/промо/кликбейт",
                    "tg_coindesk_cointelegraph_bybit_forklog": "дубликаты или голые ссылки без текста",
                },
            },
            "limitations": (
                "Telegram t.me/s/ и DL News из Docker требуют TELEGRAM_HTTPS_PROXY/GEMINI_HTTPS_PROXY; "
                "общие некриптовалютные заголовки SEC/ForkLog отфильтровываются по белому списку пар."
            ),
        },
        {
            "run_id": "goal4-20261206-qwen-v5-advisory-v6",
            "name": "Переработка промптов Qwen: qwen_event_v5 и grounded_v6_directional",
            "stage": "feature_screening",
            "hypothesis": (
                "Чёткие критерии положительного/отрицательного/нейтрального эффектов и нормализация "
                "типографских кавычек/дефисов снимут 99.1% паралич 'uncertain' в grounded_v5_compact, "
                "а qwen_event_v5 исключит срабатывания на общих мнениях и промо."
            ),
            "strategy_name": "QwenNewsPipeline",
            "model_name": "qwen3:4b-instruct-2507-q4_K_M",
            "pair": "BASKET_20_BYBIT",
            "timeframe": "news",
            "status": "completed",
            "config_snapshot": {
                "advisory_version": "grounded_v6_directional",
                "event_version": "qwen_event_v5",
                "model": "qwen3:4b-instruct-2507-q4_K_M",
            },
            "metrics": {
                "advisory_asset_directions": [dict(r) for r in adv_rows],
                "event_assessments": [dict(r) for r in ev_rows],
                "live_blocked_count": 0,
            },
            "limitations": (
                "Статистика grounded_v6_directional собрана на первой партии свежих новостей сразу после перезапуска; "
                "для долгосрочной калибровки по app.news_price_observations требуется накопление исходов 24ч+."
            ),
        },
        {
            "run_id": "goal4-20261206-dryrun-200usdt-min6",
            "name": "Конфигурация Dry-Run 200 USDT (4x50 USDT рукава, ставка от 6 USDT, 20 слотов)",
            "stage": "deployment_dry_run",
            "hypothesis": (
                "Баланс 200 USDT (4 рукава по 50 USDT) и безопасная минимальная ставка 6 USDT "
                "(выше порога Bybit Spot 5 USDT даже при -12% SL -> 5.28 USDT) устраняют блокировки выходов и пыль."
            ),
            "strategy_name": "MultiSleeveDryRunStrategy_v3",
            "model_name": "confluence_qwen_v5",
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "passed_research",
            "config_snapshot": {
                "dry_run": True,
                "trading_mode": "spot",
                "dry_run_wallet": 200.0,
                "sleeves": 4,
                "sleeve_budget_usdt": 50.0,
                "sleeve_max_slots": 5,
                "max_open_trades": 20,
                "stake_amount": 6.0,
                "bybit_min_order_amt": 5.0,
                "ai_signal_mode": "confluence",
            },
            "metrics": {
                "sim_200_5M_baseline_stress": u5["baseline_portfolio"]["wallet_200_stake10"],
                "sim_50_sleeve_5M_stress": u5["baseline_portfolio"]["sleeve_50_stake6"],
                "min_order_amt_exit_sl12_usdt": 5.28,
            },
            "limitations": (
                "Сигналы live-результатов в dry-run только начинают собираться с нового бейзлайна 200 USDT (id=9); "
                "историческая симуляция выполнена с stress-комиссией 0.25%/сторону и require_executable_stop=True."
            ),
        },
        {
            "run_id": "goal4-20261206-meta-labeling-set-a-vs-b",
            "name": "Meta-Labeling ML (LogReg / LightGBM / MetaMLP) + деривативы Bybit V5: Set A vs Set B",
            "stage": "walk_forward",
            "hypothesis": (
                "Вторичный Meta-Labeling классификатор на реальных кандидатах DualRegime с добавлением "
                "исторических Funding/OI/Long-Short Bybit V5 (Set B vs Set A) улучшит OOS 2026 отбор входов и Sharpe."
            ),
            "strategy_name": "MetaLabelingDualRegimeStudy",
            "model_name": "LogReg_LightGBM_MetaMLP",
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "rejected",
            "config_snapshot": {
                "deriv_pairs": len(manifest["pairs"]),
                "deriv_start_utc": manifest["range_start_utc"],
                "deriv_end_utc": manifest["range_end_utc"],
                "purge_embargo_hours": ml["purge_embargo_hours"],
                "fee_stress_per_side": 0.0025,
                "require_executable_stop": True,
            },
            "metrics": {
                "causality_verification": ml["causality_verification"],
                "btc_buy_and_hold_stress": ml["btc_buy_and_hold_stress"],
                "DualRegime_5M_S4": {
                    "candidates": u5["total_candidates"],
                    "deriv_coverage_pct": u5["deriv_coverage_pct_all"],
                    "baseline_200": u5["baseline_portfolio"]["wallet_200_stake10"],
                    "set_b_minus_set_a_oos2026": u5["set_b_minus_set_a_oos2026"],
                    "logreg_a": {k: u5["feature_sets"]["SetA_OHLCV_Context"]["models"]["LogisticRegression"][k] for k in ("dev_oof", "oos_2026", "selected_dev_threshold", "oos_vs_baseline_perm_p", "leakage_violations")},
                    "lgbm_b": {k: u5["feature_sets"]["SetB_Plus_BybitDerivs"]["models"]["LightGBM"][k] for k in ("dev_oof", "oos_2026", "selected_dev_threshold", "oos_vs_baseline_perm_p", "leakage_violations", "top_10_features_fit_before_2026")},
                    "lgbm_b_port_200": u5["feature_sets"]["SetB_Plus_BybitDerivs"]["models"]["LightGBM"]["portfolio_filtered_dev_thr"]["wallet_200_stake10"],
                },
                "DualRegime_2M_S4": {
                    "candidates": u2["total_candidates"],
                    "baseline_200": u2["baseline_portfolio"]["wallet_200_stake10"],
                    "set_b_minus_set_a_oos2026": u2["set_b_minus_set_a_oos2026"],
                },
            },
            "limitations": (
                "Несмотря на рост OOS 2026 AUC (до 0.7496 LogReg Set B и +0.0283 для LightGBM от деривативов при leak=0 и diffs=0), "
                "на совокупном Dev OOF (2024-2025) все 12 моделей имеют отрицательный Brier Skill (-0.013..-0.145), LightGBM теряет -71% "
                "прибыли на Dev (+26.9% -> +7.9%), а p-value разницы доходов vs baseline в 2026 OOS у LogReg (0.46-0.70) незначимо. "
                "Автоматическая ML-блокировка входов отклонена для прод-стратегии; MultiSleeveDryRunStrategy оставлена без изменений."
            ),
        },
    ]

    ids: list[tuple[str, int, str]] = []
    for item in experiments:
        exp_id = record_experiment(engine, **item)
        ids.append((item["run_id"], exp_id, item["status"]))

    with engine.connect() as conn:
        after_cnt = int(conn.execute(text("SELECT COUNT(*) FROM app.experiments")).scalar_one())

    print(f"app.experiments rows: before={before_cnt}, after={after_cnt}, upserted={len(ids)}")
    for rid, eid, st in ids:
        print(f"  id={eid} status={st} run_id={rid}")


if __name__ == "__main__":
    main()
