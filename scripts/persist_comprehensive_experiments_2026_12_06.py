"""Запись карточек комплексного исследования гипотез (hyp-20261206-*) в app.experiments PostgreSQL.

Запуск в контейнере `ai-worker`:
  docker compose exec -T ai-worker python /work/scripts/persist_comprehensive_experiments_2026_12_06.py
  (или монтирование/чтение через /scripts и /docs, так как /docs может не быть в ai-worker — передаём --results-json)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine

from tradeai_ai_worker.experiments import record_experiment


def _compact_eval(ev: dict[str, Any]) -> dict[str, Any]:
    return {
        "dev": ev.get("dev"),
        "oos_2026": ev.get("oos_2026"),
        "crash_6d": ev.get("crash_6d"),
        "subwindows": ev.get("subwindows"),
        "diag": {
            "total_fees_usdt": (ev.get("diag") or {}).get("total_fees_usdt"),
            "open_positions_end_count": (ev.get("diag") or {}).get("open_positions_end_count"),
            "blocked_min_notional": (ev.get("diag") or {}).get("blocked_min_notional"),
            "blocked_stop_notional": (ev.get("diag") or {}).get("blocked_stop_notional"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Сохранение карточек hyp-20261206-* в app.experiments")
    parser.add_argument("--results-json", default="/docs/comprehensive_hypotheses_results_2026-12-06.json")
    args = parser.parse_args()

    d = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    saved_ids: list[int] = []

    b1 = d["block1_negative_news_and_shocks"]
    b2 = d["block2_liquidity_theories"]
    b3 = d["block3_core_ml_vol_capital"]
    b4 = d["block4_fear_and_greed"]

    # Блок 1A: реальные новости (01-06.12.2026)
    eid = record_experiment(
        engine,
        run_id="hyp-20261206-b1-news-archive",
        name="Блок 1A: Негативные новости (6ч) и вход на удержании поддержки (01-06.12.2026)",
        stage="stage3_news_pit",
        hypothesis="Покупка сразу после негативной новости или при ожидании удержания поддержки лучше 6ч вето; также аудит ложных срабатываний keywords_v2 vs Qwen.",
        strategy_name="NewsNegativeSupportPolicies_1h",
        model_name="keywords_v2 + qwen3:4b-instruct",
        pair="BTC/USDT",
        timeframe="1h",
        status="needs_more_data",
        config_snapshot={"archive_links": b1["real_news_archive_01_06"]["total_negative_whitelist_links"], "verified": b1["real_news_archive_01_06"]["verified_negative_count"]},
        metrics={
            "forward_1h_trajectories": b1["real_news_archive_01_06"]["forward_1h_trajectories"],
            "db_observations_by_impact": b1["real_news_archive_01_06"]["db_observations_by_impact"],
            "policy_simulation_btc_1h_01_06": b1["real_news_archive_01_06"]["policy_simulation_btc_1h_01_06"],
        },
        limitations="Окно архива новостей всего ~5-6 дней одного медвежьего обвала (01-06.12.2026); выявлены ложные high+negative срабатывания keywords_v2.",
    )
    saved_ids.append(eid)

    # Блок 1B: 3.9-летний ценовой прокси
    for v_name, v_data in b1["price_shock_proxy_3_9y"]["variants"].items():
        if v_name == "P0_dual_regime_base":
            continue
        stress_ev = v_data["stress"]
        dev_net = stress_ev["dev"]["net_profit_usdt"]
        oos_net = stress_ev["oos_2026"]["net_profit_usdt"]
        base_dev = b3["core_runs"]["DualRegime_full"]["stress"]["dev"]["net_profit_usdt"]
        base_oos = b3["core_runs"]["DualRegime_full"]["stress"]["oos_2026"]["net_profit_usdt"]
        status = "passed_research" if (dev_net > base_dev and oos_net > base_oos) else "rejected"
        eid = record_experiment(
            engine,
            run_id=f"hyp-20261206-b1-{v_name.lower().replace('_', '-')}",
            name=f"Блок 1B (Price-Shock Proxy): {v_name}",
            stage="stage2_baseline",
            hypothesis=f"Проверка механики шока падения/удержания поддержки/кулдауна ({v_name}) на 20 парах 4h за 2023-2026.",
            strategy_name=v_name,
            model_name=None,
            pair="Basket20",
            timeframe="4h",
            status=status,
            config_snapshot={"proxy_rule": "ret_1<=-4% or ret_3<=-7% with vol_ratio>=1.5", "cost_mode": "stress_0.25pct"},
            metrics={"base": _compact_eval(v_data["base"]), "stress": _compact_eval(stress_ev)},
            limitations="Синтетический ценовой прокси шока, не заменяет реальный point-in-time архив новостей.",
        )
        saved_ids.append(eid)

    # Блок 2: Ликвидность (L0..L8)
    for t_name, t_data in b2["backtest_theories"].items():
        if "stress" not in t_data:
            continue
        stress_ev = t_data["stress"]
        base_dev = b3["core_runs"]["DualRegime_full"]["stress"]["dev"]["net_profit_usdt"]
        base_oos = b3["core_runs"]["DualRegime_full"]["stress"]["oos_2026"]["net_profit_usdt"]
        base_dd_dev = b3["core_runs"]["DualRegime_full"]["stress"]["dev"]["max_dd_pct"]
        base_dd_oos = b3["core_runs"]["DualRegime_full"]["stress"]["oos_2026"]["max_dd_pct"]
        passed = (
            t_name not in ("L0_no_filter", "L8_8_low_liq_pairs_only")
            and stress_ev["dev"]["net_profit_usdt"] > base_dev
            and stress_ev["oos_2026"]["net_profit_usdt"] > base_oos
            and stress_ev["dev"]["max_dd_pct"] <= base_dd_dev
            and stress_ev["oos_2026"]["max_dd_pct"] <= base_dd_oos
        )
        eid = record_experiment(
            engine,
            run_id=f"hyp-20261206-b2-{t_name.lower().replace('_', '-')}",
            name=f"Блок 2 (Ликвидность): {t_name}",
            stage="stage4_risk_liquidity",
            hypothesis=f"Проверка влияния фильтра ликвидности {t_name} вместо или наряду с порогом 5M USDT.",
            strategy_name=f"DualRegime_{t_name}",
            model_name=None,
            pair="Basket20",
            timeframe="4h",
            status="passed_research" if passed else "rejected",
            config_snapshot={"theory": t_name, "spearman_rho": b2["scanner_spearman_logvol_vs_spread"].get("rho")},
            metrics={
                cm: _compact_eval(t_data[cm])
                for cm in ("base", "empirical_spread", "stress")
                if cm in t_data
            },
            limitations="24ч оборот в 2023-2026 восстановлен по OHLCV (close*volume); фактические спреды сканера доступны только за 30.11-06.12.2026.",
        )
        saved_ids.append(eid)

    # Блок 3A: Базовое ядро и рукава
    for c_name, c_data in b3["core_runs"].items():
        eid = record_experiment(
            engine,
            run_id=f"hyp-20261206-b3-{c_name.lower().replace('_', '-')}",
            name=f"Блок 3A (Ядро): {c_name}",
            stage="stage2_baseline",
            hypothesis=f"Стресс-аудит технического ядра {c_name} на данных Bybit 2023-2026 (включая обвал 30.11-06.12.2026).",
            strategy_name=c_name,
            model_name=None,
            pair="Basket20",
            timeframe="4h",
            status="passed_research" if c_name == "DualRegime_full" else "recorded",
            config_snapshot={"cost_modes": ["base", "empirical_spread", "stress"]},
            metrics={cm: _compact_eval(c_data[cm]) for cm in ("base", "empirical_spread", "stress")},
            limitations="OOS 2026 (01.01-29.11.2026) ранее просматривался при разработке C4; независимым остается только 6-дневный срез и будущий dry-run.",
        )
        saved_ids.append(eid)

    # Блок 3B: ML Meta-Filter (Purged WF)
    ml_base = b3["ml_meta_filter"]["baseline_no_ml_2024_2026_stress"]
    for m_name, m_data in b3["ml_meta_filter"]["models"].items():
        nested = m_data["trading_stress"]["nested_thr"]
        beats_both = (
            nested["dev_2024_2025"]["net_profit_usdt"] > ml_base["dev_2024_2025"]["net_profit_usdt"]
            and nested["oos_2026"]["net_profit_usdt"] > ml_base["oos_2026"]["net_profit_usdt"]
            and nested["dev_2024_2025"]["max_dd_pct"] <= ml_base["dev_2024_2025"]["max_dd_pct"]
        )
        eid = record_experiment(
            engine,
            run_id=f"hyp-20261206-b3-ml-{m_name.lower().replace('_', '-')}",
            name=f"Блок 3B (Purged WF ML): {m_name}",
            stage="stage3_freqai_ml",
            hypothesis=f"Мета-фильтрация сигналов sweep_4h моделью {m_name} с purge=120h, embargo=24h и вложенным подбором порога.",
            strategy_name="DualRegime_ML_MetaFilter",
            model_name=m_name,
            pair="Basket20",
            timeframe="4h",
            status="passed_research" if beats_both else "rejected",
            config_snapshot={"purge_hours": 120, "embargo_hours": 24, "thresholds": m_data["trading_stress"].get("nested_thresholds_used")},
            metrics={"prob_metrics": m_data["prob_metrics"], "trading_stress": m_data["trading_stress"], "baseline_no_ml": ml_base},
            limitations="Оценка с 2024-01-01 после прогрева train на 2023 H2; не показала стабильного снижения просадки относительно базовой стратегии без ML.",
        )
        saved_ids.append(eid)

    # Блок 3C: Волатильность и масштабирование капитала
    for v_name, v_data in b3["volatility_filters"].items():
        st = v_data["stress"]
        eid = record_experiment(
            engine,
            run_id=f"hyp-20261206-b3-{v_name.lower().replace('_', '-')}",
            name=f"Блок 3C (Волатильность): {v_name}",
            stage="stage4_risk_volatility",
            hypothesis=f"Отсечение экстремальной волатильности ({v_name}) снижает просадку без потери доходности.",
            strategy_name=f"DualRegime_{v_name}",
            model_name=None,
            pair="Basket20",
            timeframe="4h",
            status="rejected",
            config_snapshot={"filter": v_name},
            metrics={"base": _compact_eval(v_data["base"]), "stress": _compact_eval(st)},
            limitations="Фильтры ATR/ADX ухудшили оба окна (Dev и OOS 2026), т.к. отсекают именно волатильные контртрендовые проколы.",
        )
        saved_ids.append(eid)

    eid_cap = record_experiment(
        engine,
        run_id="hyp-20261206-b3-capital-and-exec",
        name="Блок 3C: Масштабирование капитала (100-1000 USDT) и Maker/Taker",
        stage="stage4_capital_execution",
        hypothesis="Сравнение фиксированной ставки vs реинвестирования доли капитала и чувствительности к комиссиям/неисполнению TP.",
        strategy_name="DualRegime_CapitalAndExecution",
        model_name=None,
        pair="Basket20",
        timeframe="4h",
        status="recorded",
        config_snapshot={"wallets_tested": [100, 200, 500, 1000], "fee_range": [0.0005, 0.0025], "tp_fill_probs": [1.0, 0.85, 0.70]},
        metrics={
            "capital_scaling": {k: {"dev": v["dev"], "oos_2026": v["oos_2026"], "diag": v["diag"]} for k, v in b3["capital_scaling"].items()},
            "execution_sensitivity": {k: {"dev": v["dev"], "oos_2026": v["oos_2026"]} for k, v in b3["execution_sensitivity"].items()},
        },
        limitations="Ограничения Bybit Spot (min_notional=5 USDT) применимы по снимку 06.12.2026; вероятностное неисполнение лимитного TP моделируется случайно (seed=42).",
    )
    saved_ids.append(eid_cap)

    # Блок 4: Fear & Greed (условная статистика + standalone + оверлеи)
    eid_fg_stat = record_experiment(
        engine,
        run_id="hyp-20261206-b4-fng-conditional",
        name="Блок 4A/4B: Fear & Greed (условная статистика, бутстрэп и standalone)",
        stage="stage2_baseline",
        hypothesis="Покупка при экстремальном страхе (F&G<=20) и продажа/выход при жадности (>=75) дают положительное преимущество самостоятельно.",
        strategy_name="FearAndGreed_Standalone",
        model_name=None,
        pair="BTC/USDT + Basket20",
        timeframe="1d",
        status="rejected",
        config_snapshot={"fng_lag": "1d", "bootstrap_block_days": 14, "n_boot": 1000},
        metrics={
            "block_bootstrap_14d": b4["block_bootstrap_14d"],
            "standalone_strategies": b4["standalone_strategies"],
        },
        limitations="Индекс F&G за 1500 дней включает пропуск 2024-10-26 (1 день); длительные медвежьи тренды в Extreme Fear ломают наивные контртрендовые входы.",
    )
    saved_ids.append(eid_fg_stat)

    base_stress_dev = b3["core_runs"]["DualRegime_full"]["stress"]["dev"]["net_profit_usdt"]
    base_stress_oos = b3["core_runs"]["DualRegime_full"]["stress"]["oos_2026"]["net_profit_usdt"]
    base_stress_dd = b3["core_runs"]["DualRegime_full"]["stress"]["dev"]["max_dd_pct"]
    for o_name, o_data in b4["dual_regime_overlays"].items():
        st = o_data["stress"]
        passed = (
            st["dev"]["net_profit_usdt"] > base_stress_dev
            and st["oos_2026"]["net_profit_usdt"] > base_stress_oos
            and st["dev"]["max_dd_pct"] <= base_stress_dd
        )
        eid = record_experiment(
            engine,
            run_id=f"hyp-20261206-b4-{o_name.lower().replace('_', '-')}",
            name=f"Блок 4C (F&G оверлей): {o_name}",
            stage="stage3_regime_overlay",
            hypothesis=f"Наложение фильтра/сайзинга Fear & Greed ({o_name}, lag=1d) на DualRegimeBasketStrategy.",
            strategy_name=f"DualRegime_{o_name}",
            model_name=None,
            pair="Basket20",
            timeframe="4h",
            status="passed_research" if passed else "rejected",
            config_snapshot={"fng_lag": "1d", "overlay": o_name},
            metrics={"base": _compact_eval(o_data["base"]), "stress": _compact_eval(st)},
            limitations="Для 2026 OOS (01.01-29.11.2026) был только 1 день с F&G>=75; оверлей FG_O3b провалил 2024 H1; требует проверки на будущем holdout.",
        )
        saved_ids.append(eid)

    print(f"Сохранено/обновлено {len(saved_ids)} карточек в app.experiments: {saved_ids[0]}..{saved_ids[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
